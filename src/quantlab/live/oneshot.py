"""Mode « une passe » : tout le cycle de decision en un seul appel, sans serveur.

Pense pour GitHub Actions. Contraintes de cet environnement :
  - la machine est detruite a la fin du job -> tout l'etat doit etre persiste
  - aucun fichier Parquet local -> tout vient de l'API publique Binance
  - pas de processus long -> une passe, puis on rend la main

Une passe fait exactement ce que fait la boucle horaire du serveur :
  1. lire l'etat sauvegarde
  2. recuperer prix spot, prix perp, funding et volumes
  3. crediter le funding du par les paiements survenus depuis la derniere passe
  4. decider (entrees / sorties)
  5. sauvegarder l'etat et ecrire le tableau de bord statique

Aucune cle API, aucun ordre reel : endpoints publics et broker papier.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import requests

from ..config import BARS_PER_YEAR
from .carry_engine import CarryConfig, CarryEngine

from .venues import Venue, pick_venue

PAYMENTS_PER_YEAR = 3 * 365
HOURS_PER_YEAR = 365 * 24


def _get(url: str, params: dict | None = None, retries: int = 4):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30,
                             headers={"User-Agent": "quantlab/0.1"})
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"echec {url}: {last}")


def fetch_market(symbols: list[str]) -> dict:
    """Un instantane complet du marche en trois appels."""
    wanted = set(symbols)
    prem = _get(f"{FAPI}/fapi/v1/premiumIndex")
    spot = _get(f"{SAPI}/api/v3/ticker/price")
    tick24 = _get(f"{FAPI}/fapi/v1/ticker/24hr")

    perp_px, funding, next_funding = {}, {}, {}
    for row in prem:
        s = row.get("symbol")
        if s in wanted:
            px = float(row.get("markPrice") or 0)
            if px > 0:
                perp_px[s] = px
                funding[s] = float(row.get("lastFundingRate") or 0)
                next_funding[s] = int(row.get("nextFundingTime") or 0)

    spot_px = {}
    for row in spot:
        s = row.get("symbol")
        if s in wanted:
            px = float(row.get("price") or 0)
            if px > 0:
                spot_px[s] = px

    advs = {}
    for row in tick24:
        s = row.get("symbol")
        if s in wanted:
            advs[s] = float(row.get("quoteVolume") or 0)

    return {"spot": spot_px, "perp": perp_px, "funding": funding,
            "next_funding": next_funding, "advs": advs}


def fetch_funding_history(symbols: list[str], limit: int = 60) -> dict:
    """Derniers paiements de funding par marche.

    On ne charge que ce dont la regle a besoin : le lissage porte sur 21
    paiements (7 jours). Inutile de rapatrier des annees d'historique a
    chaque passe -- 21 petites requetes suffisent et le depot reste leger.
    """
    out = {}
    for sym in symbols:
        try:
            rows = _get(f"{FAPI}/fapi/v1/fundingRate",
                        {"symbol": sym, "limit": limit})
        except RuntimeError:
            continue
        if not rows:
            continue
        idx = pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True)
        vals = [float(r["fundingRate"]) for r in rows]
        out[sym] = pd.Series(vals, index=idx).sort_index()
        time.sleep(0.05)
    return out


def _saved_venue(state_path: Path) -> str | None:
    """Place utilisee lors de la derniere passe, s'il reste des positions."""
    if not state_path.exists():
        return None
    try:
        d = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    legs = (d.get("book") or {}).get("legs") or {}
    return d.get("venue") if legs else None


def run_once(cfg: CarryConfig, state_path: Path,
             venue_pref: str = "auto") -> dict:
    """Execute une passe complete et renvoie l'instantane a afficher."""
    cfg.state_file = str(state_path)
    engine = CarryEngine(cfg)

    # La place inscrite dans l'etat prime : on ne bascule pas de place avec des
    # positions ouvertes, leurs prix d'entree viennent de l'autre carnet.
    pinned = _saved_venue(state_path)
    venue: Venue = pick_venue(venue_pref, pinned=pinned)
    engine.venue = venue.name
    print(f"  place : {venue.name}" + (" (imposee par l'etat)" if pinned else ""))

    market = venue.fetch_market(cfg.symbols)
    engine._funding_hist = venue.fetch_funding_history(cfg.symbols)
    engine.payments_per_year = {
        s: HOURS_PER_YEAR / h
        for s, h in (market.get("funding_interval_h") or {}).items() if h > 0}
    engine.cfg.symbols = [s for s in cfg.symbols
                          if s in market["spot"] and s in market["perp"]
                          and s in engine._funding_hist]
    if not engine.cfg.symbols:
        raise RuntimeError("aucun marche exploitable")

    resumed = engine.load_state()
    engine.phase = "live"
    engine.live_funding.update(market["funding"])
    engine.next_funding.update(market["next_funding"])

    spot = {s: market["spot"][s] for s in engine.cfg.symbols}
    perp = {s: market["perp"][s] for s in engine.cfg.symbols}
    advs = {s: market["advs"].get(s, 0.0) for s in engine.cfg.symbols}

    engine.book.mark(spot, perp, time.time(), record=False)

    # --- funding du depuis la derniere passe ---------------------------------
    # On ne peut pas se fier a un compteur local : le job peut sauter une
    # execution. On compare donc l'horodatage du prochain paiement a celui
    # memorise ; s'il a change, un paiement a eu lieu entre-temps.
    due = {}
    for s in engine.cfg.symbols:
        nxt = market["next_funding"].get(s, 0)
        prev = engine._last_funding_ts.get(s)
        if prev is None:
            engine._last_funding_ts[s] = nxt
        elif nxt != prev:
            hist = engine._funding_hist.get(s)
            # on prend le taux reellement paye, pas le taux courant
            rate = float(hist.iloc[-1]) if hist is not None and len(hist) \
                else market["funding"].get(s, 0.0)
            due[s] = rate
            engine._last_funding_ts[s] = nxt
    if due:
        engine.book.apply_funding(due, time.time())

    hours = 1.0
    engine.book.apply_borrow_cost(hours)

    now = pd.Timestamp.now(tz="UTC")
    engine.clock = now
    engine.decide(now, spot, perp, advs)
    engine.book.check_liquidations(time.time())
    engine.book.mark(spot, perp, time.time())
    engine.save_state(force=True)

    snap = engine.snapshot()
    # En mode une-passe il n'y a pas de flux persistant : l'etat "deconnecte"
    # qu'afficherait le gabarit serait trompeur. On reporte ce qui s'est
    # reellement passe : une recuperation REST reussie sur N marches.
    snap["feed"] = {
        "connected": True,
        "transport": f"{venue.name} REST (passe horaire)",
        "messages": 3,
        "symbols": len(engine.cfg.symbols),
        "live_symbols": len(spot),
        "stale": [],
        "errors": [],
    }
    snap["spot_feed"] = {"connected": True, "live_symbols": len(spot)}
    snap["funding_paid_this_run"] = sorted(due)
    snap["resumed"] = resumed
    return snap
