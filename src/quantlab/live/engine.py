"""Moteur de trading papier : live sur flux Binance, ou replay accelere.

Les deux modes partagent EXACTEMENT le meme code de decision. C'est le point
important : ce que montre le replay est ce que fera le live, et inversement.
La seule difference est la provenance des prix et l'ecoulement du temps.

Mode live    : attend la cloture reelle de chaque bougie horaire.
Mode replay  : rejoue l'historique a la vitesse demandee, pour voir le systeme
               travailler en quelques minutes au lieu de quelques mois.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest.costs import REALISTIC, CostModel
from ..config import BARS_PER_YEAR
from ..data import binance
from ..strategies.momentum import DonchianBreakout, EMACross, TimeSeriesMomentum
from ..validation.wf_portfolio import Panels, compute_portfolio_weights
from .broker import PaperBroker
from .feed import Bar, MarketFeed, make_feed

STRATEGIES = {
    "ema_cross": EMACross,
    "donchian": DonchianBreakout,
    "tsmom": TimeSeriesMomentum,
}

# Fenetre d'historique conservee en memoire pour le calcul des signaux.
# Doit couvrir largement le plus long lookback utilise (720 barres).
HISTORY_BARS = 2_200


@dataclass
class EngineConfig:
    symbols: list[str]
    strategy: str = "ema_cross"
    params: dict = field(default_factory=lambda: {"fast": 96, "slow": 720,
                                                  "smooth": 1.0})
    interval: str = "1h"
    initial_equity: float = 10_000.0
    target_vol_asset: float = 0.20
    target_vol_pf: float = 0.15
    max_weight: float = 0.25
    max_gross: float = 2.0
    rebalance_band: float = 0.40
    cost_model: CostModel = REALISTIC
    mode: str = "live"              # live | replay
    replay_start: str = "2024-01-01"
    replay_speed: float = 500.0     # barres par seconde
    then_live: bool = True          # bascule en live a la fin du replay
    transport: str = "auto"         # auto | ws | rest


class LiveEngine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.bpy = BARS_PER_YEAR[cfg.interval]
        self.broker = PaperBroker(cfg.initial_equity, cfg.cost_model)
        self.history: dict[str, pd.DataFrame] = {}
        self.feed: MarketFeed | None = None
        self.started_at = time.time()
        self.last_decision: pd.Timestamp | None = None
        self.target_weights: dict[str, float] = {}
        self.signal_log: list[dict] = []
        self.clock: pd.Timestamp | None = None
        self.replay_progress = 0.0
        self.running = False
        self.phase = cfg.mode           # replay -> live quand le replay rattrape le present
        self._last_funding_ts: dict[str, int] = {}
        self.last_funding: dict[str, float] = {}
        strat_cls = STRATEGIES[cfg.strategy]
        self.strategy = strat_cls(**cfg.params)

    # ------------------------------------------------------------ historique

    def seed_history(self) -> None:
        """Charge l'historique local pour que les indicateurs soient chauds
        des la premiere barre. Sans cela, le systeme passerait plusieurs
        semaines sans signal, ce qui est inexploitable pour un test."""
        loaded, missing = [], []
        for sym in self.cfg.symbols:
            try:
                df = binance.load_klines(sym, self.cfg.interval)
            except FileNotFoundError:
                missing.append(sym)
                continue
            self.history[sym] = df.tail(HISTORY_BARS).copy()
            loaded.append(sym)
        self.cfg.symbols = loaded
        if missing:
            print(f"  symboles sans historique local, ignores : {', '.join(missing)}")
        print(f"  historique charge : {len(loaded)} marches x "
              f"{HISTORY_BARS} barres max")

    @staticmethod
    def _panels_from(frames: dict[str, pd.DataFrame],
                     index: pd.DatetimeIndex) -> Panels:
        def panel(col: str) -> pd.DataFrame:
            return pd.DataFrame({s: d[col] for s, d in frames.items()}).reindex(index)
        cols = {c: panel(c) for c in ("open", "high", "low", "close", "quote_volume")}
        zero = pd.DataFrame(0.0, index=index, columns=cols["close"].columns)
        return Panels(open=cols["open"], high=cols["high"], low=cols["low"],
                      close=cols["close"],
                      dollar_volume=cols["quote_volume"].fillna(0.0),
                      funding=zero)

    def _panels(self) -> Panels:
        def panel(col: str) -> pd.DataFrame:
            return pd.DataFrame({s: d[col] for s, d in self.history.items()})
        idx = None
        for d in self.history.values():
            idx = d.index if idx is None else idx.union(d.index)
        frames = {c: panel(c).reindex(idx.sort_values())
                  for c in ("open", "high", "low", "close", "quote_volume")}
        zero = pd.DataFrame(0.0, index=frames["close"].index,
                            columns=frames["close"].columns)
        return Panels(open=frames["open"], high=frames["high"],
                      low=frames["low"], close=frames["close"],
                      dollar_volume=frames["quote_volume"].fillna(0.0),
                      funding=zero)

    # -------------------------------------------------------------- decision

    def decide_and_trade(self, ts: pd.Timestamp) -> None:
        """Recalcule les poids cibles et envoie les ordres. Appele uniquement
        a la cloture d'une bougie, jamais sur un tick."""
        if len(self.history) == 0:
            return
        panels = self._panels()
        if len(panels.index) < 200:
            return

        w = compute_portfolio_weights(
            panels, self.strategy,
            target_vol_asset=self.cfg.target_vol_asset,
            target_vol_pf=self.cfg.target_vol_pf,
            vol_window=168, bars_per_year=self.bpy,
            max_weight=self.cfg.max_weight, max_gross=self.cfg.max_gross)
        if w.empty:
            return

        last = w.iloc[-1].to_dict()
        self.target_weights = {k: float(v) for k, v in last.items()
                               if np.isfinite(v)}

        prices, advs = {}, {}
        for sym, df in self.history.items():
            px = (self.feed.prices.get(sym) if self.feed else None) \
                or float(df["close"].iloc[-1])
            prices[sym] = px
            advs[sym] = float(df["quote_volume"].tail(24).median() or 1e9)

        fills = self.broker.rebalance_to_weights(
            self.target_weights, prices, advs,
            ts=ts.timestamp(), band=self.cfg.rebalance_band)

        self.broker.mark(prices, ts=ts.timestamp())
        self.last_decision = ts
        self.signal_log.append({
            "ts": ts.isoformat(),
            "n_targets": sum(1 for v in self.target_weights.values() if abs(v) > 1e-6),
            "gross_target": sum(abs(v) for v in self.target_weights.values()),
            "fills": len(fills),
        })
        self.signal_log = self.signal_log[-500:]

    # ------------------------------------------------------------------ live

    def _on_bar(self, bar: Bar) -> None:
        df = self.history.get(bar.symbol)
        row = pd.DataFrame([{
            "open": bar.open, "high": bar.high, "low": bar.low,
            "close": bar.close, "volume": bar.volume,
            "quote_volume": bar.quote_volume,
        }], index=[bar.ts])
        if df is None:
            self.history[bar.symbol] = row
        else:
            self.history[bar.symbol] = pd.concat(
                [df[~df.index.isin(row.index)], row]).tail(HISTORY_BARS)
        # on ne decide qu'une fois par horodatage de barre, pas par symbole
        if self.last_decision is None or bar.ts > self.last_decision:
            self.clock = bar.ts
            self.decide_and_trade(bar.ts)

    def _apply_live_funding(self) -> None:
        """Applique le funding quand l'horodatage de paiement a change."""
        if not self.feed:
            return
        due = {}
        for sym, nxt in self.feed.next_funding.items():
            prev = self._last_funding_ts.get(sym)
            if prev is None:
                self._last_funding_ts[sym] = nxt
                continue
            if nxt != prev:
                due[sym] = self.feed.funding.get(sym, 0.0)
                self._last_funding_ts[sym] = nxt
        if due:
            self.last_funding.update(due)
            self.broker.apply_funding(due, self.feed.prices, time.time())

    async def run_live(self) -> None:
        self.running = True
        self.phase = "live"
        self.feed = await make_feed(self.cfg.symbols, self.cfg.interval,
                                    self.cfg.transport)
        self.feed.on_bar_close(self._on_bar)
        task = asyncio.create_task(self.feed.run())

        # premiere decision immediate sur l'historique charge, pour que
        # l'interface ne soit pas vide pendant une heure
        await asyncio.sleep(3)
        if self.history:
            last_ts = max(d.index[-1] for d in self.history.values())
            self.clock = last_ts
            self.decide_and_trade(last_ts)

        while self.running:
            await asyncio.sleep(1)
            if self.feed.prices:
                self._apply_live_funding()
                self.broker.mark(dict(self.feed.prices), ts=time.time())
        task.cancel()

    # ---------------------------------------------------------------- replay

    async def run_replay(self) -> None:
        """Rejoue l'historique barre par barre, a vitesse acceleree."""
        self.running = True
        full: dict[str, pd.DataFrame] = {}
        fundings: dict[str, pd.Series] = {}
        for sym in self.cfg.symbols:
            try:
                full[sym] = binance.load_klines(sym, self.cfg.interval)
                f = binance.load_funding(sym)
                fundings[sym] = f["funding_rate"] if len(f) else pd.Series(dtype=float)
            except FileNotFoundError:
                continue
        if not full:
            raise RuntimeError("aucune donnee locale pour le replay")

        idx = None
        for d in full.values():
            idx = d.index if idx is None else idx.union(d.index)
        idx = idx.sort_values()
        start = pd.Timestamp(self.cfg.replay_start, tz="UTC")
        warm = max(0, idx.searchsorted(start) - HISTORY_BARS)
        play_from = idx.searchsorted(start)

        # prechauffage silencieux des indicateurs
        for sym, d in full.items():
            self.history[sym] = d.loc[idx[warm]:idx[max(play_from - 1, warm)]].copy()

        adv_cache = {sym: d["quote_volume"].rolling(24, min_periods=1).median()
                     for sym, d in full.items()}

        fund_events: dict[str, dict] = {}
        for sym, s in fundings.items():
            if len(s):
                fund_events[sym] = {t: v for t, v in s.items()}

        # --- precalcul des poids sur toute la fenetre de replay ---------------
        # Toutes les operations de compute_portfolio_weights sont CAUSALES
        # (ewm, rolling, shift) : la valeur a la barre t ne depend que de
        # l'information <= t. Les calculer d'un coup donne donc exactement les
        # memes poids que le recalcul barre par barre, mais ~50x plus vite.
        # Cette equivalence est verifiee par tests/test_replay_equivalence.py.
        full_panels = self._panels_from(full, idx[warm:])
        w_all = compute_portfolio_weights(
            full_panels, self.strategy,
            target_vol_asset=self.cfg.target_vol_asset,
            target_vol_pf=self.cfg.target_vol_pf,
            vol_window=168, bars_per_year=self.bpy,
            max_weight=self.cfg.max_weight, max_gross=self.cfg.max_gross)

        total = len(idx) - play_from
        delay = 1.0 / max(self.cfg.replay_speed, 1.0)
        batch = max(1, int(self.cfg.replay_speed // 50))

        for n, i in enumerate(range(play_from, len(idx))):
            if not self.running:
                break
            ts = idx[i]
            self.clock = ts
            prices, advs = {}, {}
            for sym, d in full.items():
                if ts not in d.index:
                    continue
                prices[sym] = float(d["close"].at[ts])
                advs[sym] = float(adv_cache[sym].at[ts] or 1e9)

            # funding du par cette barre
            due = {s: ev[ts] for s, ev in fund_events.items() if ts in ev}
            if due:
                self.last_funding.update(due)
                self.broker.apply_funding(due, prices, ts.timestamp())

            if ts in w_all.index:
                row = w_all.loc[ts]
                self.target_weights = {k: float(v) for k, v in row.items()
                                       if np.isfinite(v) and abs(v) > 1e-9}
                fills = self.broker.rebalance_to_weights(
                    self.target_weights, prices, advs, ts=ts.timestamp(),
                    band=self.cfg.rebalance_band)
                self.signal_log.append({
                    "ts": ts.isoformat(),
                    "n_targets": len(self.target_weights),
                    "gross_target": float(np.abs(row.to_numpy()).sum()),
                    "fills": len(fills),
                })
                self.signal_log = self.signal_log[-500:]
            self.broker.mark(prices, ts=ts.timestamp())
            self.last_decision = ts
            self.replay_progress = (n + 1) / total

            if n % batch == 0:
                await asyncio.sleep(delay * batch)

        # Le replay a rattrape le present. S'arreter ici laisse une interface
        # morte sans explication : on enchaine sur le flux temps reel, avec
        # l'historique et le portefeuille deja constitues.
        if self.running and self.cfg.then_live:
            self.replay_progress = 1.0
            # Le replay precalcule les poids et ne touche donc pas a
            # self.history : il faut la recharger AVANT de passer en live,
            # sinon le modele raisonnerait sur un historique arrete au debut
            # de la fenetre de replay.
            for sym, d in full.items():
                self.history[sym] = d.tail(HISTORY_BARS).copy()
            print(f"  replay termine -> bascule en live "
                  f"(historique recale sur {idx[-1]:%Y-%m-%d %H:%M})")
            await self.run_live()
        else:
            self.running = False

    # ---------------------------------------------------------------- etat

    def snapshot(self) -> dict:
        prices = dict(self.feed.prices) if self.feed else {
            s: float(d["close"].iloc[-1]) for s, d in self.history.items()}
        stats = self.broker.stats(self.bpy)
        curve = self.broker.equity_curve
        step = max(1, len(curve) // 600)
        return {
            "mode": self.phase,
            "configured_mode": self.cfg.mode,
            "running": self.running,
            "strategy": f"{self.cfg.strategy}({', '.join(f'{k}={v}' for k, v in self.cfg.params.items())})",
            "clock": (pd.Timestamp.now(tz="UTC").isoformat()
                      if self.phase == "live"
                      else (self.clock.isoformat() if self.clock is not None else None)),
            "last_decision": (self.last_decision.isoformat()
                              if self.last_decision is not None else None),
            "started_at": self.started_at,
            "uptime_s": time.time() - self.started_at,
            "replay_progress": self.replay_progress,
            "feed": self.feed.status() if self.feed else {"connected": False,
                                                          "messages": 0},
            "stats": stats,
            "positions": self.broker.positions_snapshot(prices),
            "fills": [vars(f) for f in self.broker.fills[-80:]][::-1],
            "equity_curve": [
                {"ts": p.ts, "equity": p.equity, "gross": p.gross,
                 "net": p.net, "unrealized": p.unrealized}
                for p in curve[::step]
            ],
            "targets": [
                {"symbol": s, "weight": w,
                 "price": prices.get(s),
                 "funding": (self.feed.funding.get(s) if self.feed
                             else self.last_funding.get(s))}
                for s, w in sorted(self.target_weights.items(),
                                   key=lambda kv: -abs(kv[1]))
                if abs(w) > 1e-6
            ],
            "prices": prices,
            "signals": self.signal_log[-20:][::-1],
        }
