"""Moteur de carry en papier : long spot / short perpetuel, live ou replay.

Regle de selection, reprise telle quelle du backtest valide :

  - classement des marches sur le carry REALISE des 12 derniers mois
    (moyenne / ecart-type des rendements de funding), recalcule chaque
    trimestre, sans jamais regarder le futur ;
  - on ne detient que les marches dont le funding lisse annualise depasse le
    seuil d'entree ; on sort quand il repasse sous le seuil de sortie ;
  - notionnel reparti a parts egales sur les marches retenus.

Le backtest donnait +12.0 %/an pour -2.2 % de drawdown sur un panier top 6.
Ce moteur ajoute les deux choses que le backtest ignorait : la BASE reelle
(spot et perp cotent a des prix differents) et la LIQUIDATION de la jambe
short. Les chiffres affiches seront donc moins beaux que le backtest -- c'est
le but.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import json
from pathlib import Path

from ..backtest.costs import MAKER_ONLY, CostModel
from ..config import BARS_PER_YEAR, DATA_RAW
from ..data import binance
from .carry_book import CarryBook

# `feed` tire websockets et aiohttp. Le mode une-passe (GitHub Actions) n'en a
# pas besoin : import differe pour garder l'installation CI legere et rapide.


PAYMENTS_PER_YEAR = 3 * 365


@dataclass
class CarryConfig:
    symbols: list[str]
    interval: str = "1h"
    initial_equity: float = 10_000.0
    top_n: int = 6
    entry_threshold: float = 0.10      # funding annualise lisse a l'entree
    exit_threshold: float = 0.02       # sortie quand il retombe sous ce seuil
    smooth_events: int = 21            # lissage du funding (21 paiements = 7 j)
    rank_lookback_days: int = 365
    reselect_days: int = 90            # trimestriel, comme valide
    use_ranking: bool = True           # False = le seuil de funding decide seul
    target_leverage: float = 1.0       # notionnel total / equity
    margin_leverage: float = 3.0       # levier nominal de la jambe short
    max_adv_participation: float = 0.005   # taille max = 0.5 % du volume 24 h
    min_daily_volume: float = 5_000_000.0  # on ignore les marches trop fins
    max_basis: float = 0.02                # base plausible maximale (2 %)
    max_weight: float = 0.0                # concentration max par marche
                                           # (0 = 1/top_n, le defaut prudent)
    borrow_rate: float = 0.08              # interet sur le spot achete a credit
    cost_model: CostModel = MAKER_ONLY
    mode: str = "replay"
    replay_start: str = "2024-01-01"
    replay_speed: float = 300.0
    then_live: bool = True
    transport: str = "auto"
    state_file: str = ""               # chemin de sauvegarde ; vide = desactive
    save_every_s: float = 60.0


def load_spot(symbol: str, interval: str = "1h") -> pd.DataFrame | None:
    p = DATA_RAW / f"spot_{symbol}_{interval}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p).set_index("ts").sort_index()


class CarryEngine:
    def __init__(self, cfg: CarryConfig):
        self.cfg = cfg
        self.bpy = BARS_PER_YEAR[cfg.interval]
        self.book = CarryBook(cfg.initial_equity, cfg.cost_model,
                              leverage=cfg.margin_leverage,
                              borrow_rate=cfg.borrow_rate)
        self.phase = cfg.mode
        self.running = False
        self.started_at = time.time()
        self.clock: pd.Timestamp | None = None
        self.last_decision: pd.Timestamp | None = None
        self.replay_progress = 0.0
        self.selected: list[str] = []
        self.last_reselect: pd.Timestamp | None = None
        self.feed = None
        self.spot_feed: SpotFeed | None = None
        self.decision_log: list[dict] = []
        self.smoothed_funding: dict[str, float] = {}
        self.live_funding: dict[str, float] = {}
        self.next_funding: dict[str, int] = {}
        self.missing_spot: list[str] = []
        self.stale_spot: set[str] = set()
        self.bad_basis: set[str] = set()
        self.last_error: str | None = None
        self.saved_venue: str | None = None
        self.errors: list[dict] = []
        self._funding_hist: dict[str, pd.Series] = {}
        self._last_funding_ts: dict[str, int] = {}
        self._adv_live: dict[str, float] = {}
        # paiements de funding par an, marche par marche (defaut : 8 h)
        self.payments_per_year: dict[str, float] = {}
        self.venue: str = "binance"
        self._last_save = 0.0
        self.resumed_from: str | None = None

    # ------------------------------------------------------------ historique

    def load_history(self) -> None:
        keep = []
        for sym in self.cfg.symbols:
            spot = load_spot(sym, self.cfg.interval)
            if spot is None:
                self.missing_spot.append(sym)
                continue
            try:
                f = binance.load_funding(sym)
            except FileNotFoundError:
                continue
            if not len(f):
                continue
            self._funding_hist[sym] = f["funding_rate"]
            keep.append(sym)
        self.cfg.symbols = keep
        if self.missing_spot:
            print(f"  sans historique spot, ecartes : {', '.join(self.missing_spot)}")
        print(f"  carry : {len(keep)} marches avec spot + funding")

    # --------------------------------------------------------------- scoring

    def _score_and_select(self, ts: pd.Timestamp) -> list[str]:
        """Choisit le panier.

        Deux regles possibles, et c'est une vraie question :

        - use_ranking=True  : classement sur le carry REALISE des 12 derniers
          mois (moyenne / ecart-type). On privilegie la REGULARITE passee, au
          risque d'ecarter un marche qui paie beaucoup aujourd'hui.
        - use_ranking=False : on retient simplement les marches qui paient le
          plus MAINTENANT. Plus reactif, potentiellement plus instable.

        La question ne se tranche pas a l'intuition : elle se mesure.
        """
        if not self.cfg.use_ranking:
            current = {sym: self._smoothed_annual(sym, ts)
                       for sym in self._funding_hist}
            ranked = sorted(current, key=lambda k: -current[k])
            return ranked[:self.cfg.top_n]

        lo = ts - pd.Timedelta(days=self.cfg.rank_lookback_days)
        scores = {}
        for sym, s in self._funding_hist.items():
            past = s[(s.index > lo) & (s.index <= ts)]
            if len(past) < 100:
                continue
            sd = float(past.std())
            if sd <= 0:
                continue
            scores[sym] = float(past.mean()) / sd
        ranked = sorted(scores, key=lambda k: -scores[k])
        return ranked[:self.cfg.top_n]

    def _smoothed_annual(self, sym: str, ts: pd.Timestamp) -> float:
        s = self._funding_hist.get(sym)
        if s is None:
            return 0.0
        past = s[s.index <= ts].tail(self.cfg.smooth_events)
        if not len(past):
            return 0.0
        # Le nombre de paiements par an depend du contrat : 8 h chez Binance,
        # mais 1 h, 2 h, 4 h ou 8 h chez Bybit. Annualiser en supposant 8 h
        # partout surestime le rendement d'un facteur allant jusqu'a 8.
        per_year = self.payments_per_year.get(sym, PAYMENTS_PER_YEAR)
        return float(past.mean()) * per_year

    # -------------------------------------------------------------- decision

    def decide(self, ts: pd.Timestamp, spot: dict[str, float],
               perp: dict[str, float], advs: dict[str, float]) -> None:
        """Reselection trimestrielle, puis entrees/sorties sur seuil."""
        if (self.last_reselect is None
                or (ts - self.last_reselect).days >= self.cfg.reselect_days):
            self.selected = self._score_and_select(ts)
            self.last_reselect = ts

        self.smoothed_funding = {s: self._smoothed_annual(s, ts)
                                 for s in self.cfg.symbols}

        eq = self.book.equity()
        actions = 0

        # --- Garde-fou sur la base ------------------------------------------
        # Une base plausible vaut quelques centiemes de pourcent. Au-dela, ce
        # n'est pas une opportunite, c'est une donnee fausse ou un marche
        # disloque. Cas rencontre en live : le ticker spot de Binance renvoie
        # un prix fige pour XMRUSDT, delistee du spot en fevrier 2024, pendant
        # que le perpetuel continue de coter -- soit une base apparente de
        # 243 %. Sans ce filtre le bot ouvre une position dont les deux jambes
        # ne se compensent pas du tout.
        suspect = set()
        for sym in list(spot):
            sp, pp = spot.get(sym), perp.get(sym)
            if not sp or not pp or sp <= 0:
                suspect.add(sym)
                continue
            if abs(pp / sp - 1.0) > self.cfg.max_basis:
                suspect.add(sym)
        if suspect != self.bad_basis:
            self.bad_basis = suspect

        # on ferme ce qui est deja ouvert sur un marche devenu suspect
        for sym in list(self.book.legs):
            lg = self.book.legs[sym]
            if lg.qty != 0 and sym in suspect:
                sp = spot.get(sym) or self.book._spot.get(sym, lg.spot_entry)
                pp = perp.get(sym) or self.book._perp.get(sym, lg.perp_entry)
                self.book.close_carry(sym, sp, pp, advs.get(sym, 1e9),
                                      ts.timestamp(), reason="base aberrante")
                actions += 1

        # Un marche trop fin ne peut pas porter la position : le modele
        # d'impact facture alors plus que le funding ne rapporte. Mesure sur
        # ONEUSDT : 102 bp de cout d'entree pour 1 666 $, contre 1.8 bp de
        # frais maker. On ecarte ces marches au lieu de les subir.
        wanted = [s for s in self.selected
                  if self.smoothed_funding.get(s, 0.0) > self.cfg.entry_threshold
                  and s in spot and s in perp and s not in self.stale_spot
                  and s not in suspect
                  and advs.get(s, 0.0) >= self.cfg.min_daily_volume]
        # Plafond par marche : jamais plus que 1/top_n de l'enveloppe, meme si
        # un seul marche passe le seuil. Sans cela, un unique carry portait
        # 132 % de l'equity -- toute la diversification promise disparaissait
        # et le risque de contrepartie se concentrait sur un seul marche.
        envelope = eq * self.cfg.target_leverage
        # Plafond de concentration. Par defaut 1/top_n, ce qui est prudent mais
        # laisse le capital inutilise quand peu de marches passent le seuil :
        # mesure en live, 2 marches eligibles sur 6 => seulement 33 % du
        # capital au travail. max_weight permet de remonter ce plafond en
        # connaissance de cause.
        cap_w = self.cfg.max_weight or (1.0 / self.cfg.top_n)
        per_leg = min(envelope / len(wanted), eq * cap_w) if wanted else 0.0

        # sorties : plus selectionne, ou funding retombe sous le seuil
        for sym, lg in list(self.book.legs.items()):
            if lg.qty == 0:
                continue
            fund = self.smoothed_funding.get(sym, 0.0)
            if sym not in self.selected or fund < self.cfg.exit_threshold:
                sp, pp = spot.get(sym), perp.get(sym)
                if sp and pp:
                    self.book.close_carry(sym, sp, pp, advs.get(sym, 1e9),
                                          ts.timestamp(),
                                          reason="funding sous seuil"
                                          if sym in self.selected else "hors panier")
                    actions += 1

        # entrees / ajustements
        for sym in wanted:
            lg = self.book.leg(sym)
            cur = lg.qty * spot[sym]
            # plafond de liquidite : on ne prend jamais plus qu'une fraction
            # du volume quotidien du marche
            cap = self.cfg.max_adv_participation * advs.get(sym, 0.0)
            target = min(per_leg, cap)
            gap = target - cur
            # on n'ajuste que si l'ecart depasse 25 % de la taille cible
            if gap > max(25.0, 0.25 * target):
                self.book.open_carry(sym, gap, spot[sym], perp[sym],
                                     advs.get(sym, 1e9), ts.timestamp())
                actions += 1

        self.book.check_liquidations(ts.timestamp())
        self.last_decision = ts
        self.decision_log.append({
            "ts": ts.isoformat(),
            "selected": len(self.selected),
            "held": sum(1 for l in self.book.legs.values() if l.qty != 0),
            "best_funding": max(self.smoothed_funding.values(), default=0.0),
            "actions": actions,
        })
        self.decision_log = self.decision_log[-500:]

    # ---------------------------------------------------------------- replay

    async def run_replay(self) -> None:
        self.running = True
        self.phase = "replay"
        spots, perps = {}, {}
        for sym in self.cfg.symbols:
            sp = load_spot(sym, self.cfg.interval)
            pp = binance.load_klines(sym, self.cfg.interval)
            if sp is None or pp is None:
                continue
            spots[sym], perps[sym] = sp, pp
        if not spots:
            raise RuntimeError("aucune donnee spot pour le replay")

        idx = None
        for d in perps.values():
            idx = d.index if idx is None else idx.union(d.index)
        idx = idx.sort_values()
        start = pd.Timestamp(self.cfg.replay_start, tz="UTC")
        play_from = idx.searchsorted(start)

        # Volume sur 24 h glissantes, pas le volume d'une barre : une entree de
        # carry se construit sur la journee, pas en une heure. Utiliser le
        # volume horaire surestime la participation d'un facteur ~24 et donc
        # l'impact d'un facteur ~5.
        adv_cache = {s: d["quote_volume"].rolling(24, min_periods=1).sum()
                     for s, d in perps.items()}
        fund_events = {s: {t: v for t, v in ser.items()}
                       for s, ser in self._funding_hist.items()}

        total = max(len(idx) - play_from, 1)
        delay = 1.0 / max(self.cfg.replay_speed, 1.0)
        batch = max(1, int(self.cfg.replay_speed // 50))

        for n, i in enumerate(range(play_from, len(idx))):
            if not self.running:
                break
            ts = idx[i]
            self.clock = ts
            spot_px, perp_px, advs = {}, {}, {}
            for sym in spots:
                if ts in perps[sym].index and ts in spots[sym].index:
                    perp_px[sym] = float(perps[sym]["close"].at[ts])
                    spot_px[sym] = float(spots[sym]["close"].at[ts])
                    advs[sym] = float(adv_cache[sym].at[ts] or 1e9)
            if not spot_px:
                continue

            # Jambe spot disparue (delisting : XMR en fevrier 2024, par
            # exemple). On ne peut plus tenir le carry : on le ferme aux
            # derniers prix connus plutot que de le laisser en l'air.
            for sym, lg in list(self.book.legs.items()):
                if lg.qty != 0 and sym not in spot_px:
                    last_sp = self.book._spot.get(sym, lg.spot_entry)
                    last_pp = self.book._perp.get(sym, lg.perp_entry)
                    self.book.close_carry(sym, last_sp, last_pp, 1e9,
                                          ts.timestamp(),
                                          reason="spot indisponible")
                    self.stale_spot.add(sym)

            self.book.mark(spot_px, perp_px, ts.timestamp(), record=False)
            due = {s: ev[ts] for s, ev in fund_events.items() if ts in ev}
            if due:
                self.live_funding.update(due)
                self.book.apply_funding(due, ts.timestamp())

            self.book.apply_borrow_cost(1.0)
            self.decide(ts, spot_px, perp_px, advs)
            self.book.mark(spot_px, perp_px, ts.timestamp())
            self.replay_progress = (n + 1) / total

            if n % batch == 0:
                await asyncio.sleep(delay * batch)

        if self.running and self.cfg.then_live:
            self.replay_progress = 1.0
            print("  replay carry termine -> bascule en live")
            await self.run_live()
        else:
            self.running = False

    # ------------------------------------------------------------------ live

    async def run_live(self) -> None:
        from .feed import SpotFeed, make_feed

        self.running = True
        self.phase = "live"
        self.feed = await make_feed(self.cfg.symbols, self.cfg.interval,
                                    self.cfg.transport)
        self.spot_feed = SpotFeed(self.cfg.symbols)
        tasks = [asyncio.create_task(self.feed.run()),
                 asyncio.create_task(self.spot_feed.run())]
        await asyncio.sleep(4)

        last_decision_hour: pd.Timestamp | None = None
        while self.running:
            spot_px = dict(self.spot_feed.prices)
            perp_px = dict(self.feed.prices)
            common = {s for s in spot_px if s in perp_px}
            if common:
                sp = {s: spot_px[s] for s in common}
                pp = {s: perp_px[s] for s in common}
                self.live_funding.update({
                    s: self.feed.funding.get(s, 0.0) for s in common})
                self.next_funding.update({
                    s: self.feed.next_funding.get(s, 0) for s in common})

                # paiement de funding : l'horodatage du prochain a change
                due = {}
                for s in common:
                    nxt = self.feed.next_funding.get(s, 0)
                    prev = self._last_funding_ts.get(s)
                    if prev is None:
                        self._last_funding_ts[s] = nxt
                    elif nxt != prev:
                        due[s] = self.feed.funding.get(s, 0.0)
                        self._last_funding_ts[s] = nxt
                self.book.mark(sp, pp, time.time(), record=False)
                if due:
                    self.book.apply_funding(due, time.time())

                now = pd.Timestamp.now(tz="UTC")
                hour = now.floor(self.cfg.interval)
                if last_decision_hour is None or hour > last_decision_hour:
                    last_decision_hour = hour
                    # Une exception ici tuait la boucle en silence : les flux
                    # continuaient de tourner, l'interface restait "connectee",
                    # mais plus aucune decision n'etait prise. On l'attrape, on
                    # la remonte a l'ecran, et on reessaie a l'heure suivante.
                    try:
                        self.book.apply_borrow_cost(1.0)
                        self._refresh_funding_history()
                        self.decide(now, sp, pp, self._live_advs(common))
                        self.last_error = None
                    except Exception as exc:
                        import traceback
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        self.errors.append({"ts": now.isoformat(),
                                            "error": self.last_error})
                        self.errors = self.errors[-20:]
                        traceback.print_exc()
                self.book.check_liquidations(time.time())
                self.book.mark(sp, pp, time.time())
                self.save_state()
            await asyncio.sleep(1)
        for t in tasks:
            t.cancel()

    # ------------------------------------------------------- persistance

    def state_path(self) -> Path | None:
        if not self.cfg.state_file:
            return None
        return Path(self.cfg.state_file)

    def save_state(self, force: bool = False) -> None:
        p = self.state_path()
        if p is None:
            return
        now = time.time()
        if not force and now - self._last_save < self.cfg.save_every_s:
            return
        self._last_save = now
        payload = {
            "saved_at": now,
            "book": self.book.to_dict(),
            "selected": self.selected,
            "last_reselect": (self.last_reselect.isoformat()
                              if self.last_reselect is not None else None),
            "last_funding_ts": self._last_funding_ts,
            "venue": self.venue,
            "rule": {"use_ranking": self.cfg.use_ranking,
                     "top_n": self.cfg.top_n,
                     "entry_threshold": self.cfg.entry_threshold},
            "stale_spot": sorted(self.stale_spot),
            "decision_log": self.decision_log[-200:],
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        # ecriture atomique : une coupure pendant la sauvegarde ne doit pas
        # laisser un fichier d'etat tronque, donc inexploitable
        tmp.write_text(json.dumps(payload, default=str), encoding="utf-8")
        tmp.replace(p)

    def load_state(self) -> bool:
        p = self.state_path()
        if p is None or not p.exists():
            return False
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  etat illisible, demarrage a neuf ({exc})")
            return False
        self.book.load_dict(d.get("book") or {})
        self.selected = d.get("selected") or []
        lr = d.get("last_reselect")
        self.last_reselect = pd.Timestamp(lr) if lr else None

        # La reselection n'a lieu que tous les reselect_days. Si la REGLE de
        # selection a change depuis la sauvegarde, garder l'ancien panier
        # revient a ignorer le changement pendant un trimestre entier : on
        # force donc un recalcul immediat.
        saved = d.get("rule") or {}
        current = {"use_ranking": self.cfg.use_ranking,
                   "top_n": self.cfg.top_n,
                   "entry_threshold": self.cfg.entry_threshold}
        if saved and saved != current:
            diff = [k for k in current if saved.get(k) != current[k]]
            print(f"  regle modifiee ({', '.join(diff)}) -> panier recalcule")
            self.last_reselect = None
            self.selected = []
        self._last_funding_ts = {k: int(v) for k, v
                                 in (d.get("last_funding_ts") or {}).items()}
        self.stale_spot = set(d.get("stale_spot") or [])
        self.saved_venue = d.get("venue")
        self.decision_log = list(d.get("decision_log") or [])
        self.resumed_from = pd.to_datetime(d.get("saved_at"), unit="s",
                                           utc=True).isoformat()
        eq = self.book.equity()
        print(f"  etat repris : equity {eq:,.2f} | "
              f"{sum(1 for l in self.book.legs.values() if l.qty != 0)} carry(s) "
              f"ouvert(s) | sauvegarde du {self.resumed_from[:19]}")
        return True

    def _live_advs(self, symbols) -> dict[str, float]:
        """Volume 24 h par marche, lu dans l'historique local des perps."""
        out = {}
        for s in symbols:
            cached = self._adv_live.get(s)
            if cached is not None:
                out[s] = cached
                continue
            try:
                d = binance.load_klines(s, self.cfg.interval)
                v = float(d["quote_volume"].tail(24).sum())
            except Exception:
                v = 0.0
            self._adv_live[s] = v
            out[s] = v
        return out

    def _refresh_funding_history(self) -> None:
        """Ajoute le funding courant a l'historique pour que le lissage et le
        classement restent a jour en live."""
        now = pd.Timestamp.now(tz="UTC")
        for sym, rate in self.live_funding.items():
            s = self._funding_hist.get(sym)
            if s is None:
                continue
            if len(s) and (now - s.index[-1]) < pd.Timedelta(hours=8):
                continue
            self._funding_hist[sym] = pd.concat(
                [s, pd.Series([rate], index=[now])])

    # ---------------------------------------------------------------- etat

    def snapshot(self) -> dict:
        stats = self.book.stats(self.bpy)
        curve = self.book.equity_curve
        step = max(1, len(curve) // 600)
        now_ms = time.time() * 1000
        return {
            "engine": "carry",
            "mode": self.phase,
            "configured_mode": self.cfg.mode,
            "running": self.running,
            "venue": self.venue,
            "strategy": (f"carry top-{self.cfg.top_n} "
                         f"seuil {self.cfg.entry_threshold:.0%} "
                         f"levier {self.cfg.target_leverage:.1f}x "
                         f"{'classement 12 m' if self.cfg.use_ranking else 'seuil seul'}"),
            "clock": (pd.Timestamp.now(tz="UTC").isoformat() if self.phase == "live"
                      else (self.clock.isoformat() if self.clock is not None else None)),
            "last_decision": (self.last_decision.isoformat()
                              if self.last_decision is not None else None),
            "replay_progress": self.replay_progress,
            "resumed_from": self.resumed_from,
            "last_error": self.last_error,
            "errors": self.errors[-5:],
            "uptime_s": time.time() - self.started_at,
            "feed": (self.feed.status() if self.feed
                     else {"connected": False, "messages": 0}),
            "spot_feed": (self.spot_feed.status() if self.spot_feed
                          else {"connected": False}),
            "stats": stats,
            "positions": self.book.positions_snapshot(),
            "fills": [vars(t) for t in self.book.trades[-80:]][::-1],
            "equity_curve": [
                {"ts": p["ts"], "equity": p["equity"], "gross": p["gross"],
                 "net": p["net"], "unrealized": p["unrealized"]}
                for p in curve[::step]
            ],
            "targets": [
                {"symbol": s,
                 "weight": self.smoothed_funding.get(s, 0.0),
                 "price": None,
                 "funding": self.live_funding.get(s)}
                for s in sorted(self.smoothed_funding,
                                key=lambda k: -self.smoothed_funding.get(k, 0))[:12]
            ],
            "carry": {
                "selected": self.selected,
                "last_reselect": (self.last_reselect.isoformat()
                                  if self.last_reselect is not None else None),
                "entry_threshold": self.cfg.entry_threshold,
                "exit_threshold": self.cfg.exit_threshold,
                "smoothed": [
                    {"symbol": s,
                     "annual": self.smoothed_funding.get(s, 0.0),
                     "current": self.live_funding.get(s),
                     "selected": s in self.selected,
                     "held": bool(self.book.legs.get(s)
                                  and self.book.legs[s].qty != 0),
                     "next_funding_min": (
                         (self.next_funding.get(s, 0) - now_ms) / 60000.0
                         if self.next_funding.get(s) else None)}
                    for s in sorted(self.smoothed_funding,
                                    key=lambda k: -self.smoothed_funding.get(k, 0))
                ],
                "margin_used": stats["margin_used"],
                "margin_ratio": stats["margin_ratio"],
                "margin_health": stats["margin_ratio_health"],
                "margin_buffer": stats["margin_buffer"],
                "basis_room": stats["basis_room"],
                "max_basis_drift": stats["max_basis_drift"],
                "liquidations": stats["liquidations"],
                "basis_pnl": stats["basis_pnl"],
                "stale_spot": sorted(self.stale_spot),
                "bad_basis": sorted(self.bad_basis),
                "max_basis": self.cfg.max_basis,
                "use_ranking": self.cfg.use_ranking,
                "borrow_cost": stats.get("borrow_cost", 0.0),
                "max_weight": self.cfg.max_weight or (1.0 / self.cfg.top_n),
            },
            "signals": [
                {"ts": d["ts"], "n_targets": d["held"],
                 "gross_target": d["best_funding"], "fills": d["actions"]}
                for d in self.decision_log[-20:][::-1]
            ],
            "prices": {},
        }
