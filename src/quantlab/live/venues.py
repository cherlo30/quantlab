"""Sources de donnees interchangeables : Binance ou Bybit.

Pourquoi cette abstraction existe : Binance refuse les requetes venant des
adresses IP americaines (HTTP 451), et les serveurs de GitHub Actions sont
majoritairement aux Etats-Unis. Le robot deployé dans le cloud doit donc
pouvoir basculer sur une place qui ne geobloque pas.

Contrainte structurante : **les deux jambes d'un carry doivent etre sur la
MEME place**. Acheter le spot chez Binance et vendre le perpetuel chez Bybit
n'est pas un carry couvert, c'est un arbitrage inter-places, avec un risque de
transfert et de marge completement different. Une place est donc choisie une
fois pour toutes, et inscrite dans l'etat.

Autre piege traite ici : l'intervalle de funding n'est pas toujours de 8 h.
Bybit paie toutes les 1 h, 2 h, 4 h ou 8 h selon le contrat. Annualiser en
supposant 3 paiements par jour surestime alors le rendement d'un facteur 8.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

import pandas as pd
import requests

HOURS_PER_YEAR = 365 * 24


def _get(url: str, params: dict | None = None, retries: int = 4,
         timeout: int = 25):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout,
                             headers={"User-Agent": "quantlab/0.1"})
            if r.status_code in (429, 418) or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"echec {url}: {last}")


def _median_interval_h(series: "pd.Series", default: float = 8.0) -> float:
    """Intervalle de funding deduit des horodatages reellement observes.

    Plus robuste que de lire un champ de metadonnees : marche sur toutes les
    places, et reste juste si un contrat change d'intervalle.
    """
    if len(series) < 3:
        return default
    diffs = series.index.to_series().diff().dropna()
    if diffs.empty:
        return default
    h = float(diffs.median().total_seconds()) / 3600.0
    return h if 0.5 <= h <= 24.0 else default


class Venue(ABC):
    name: str = "?"

    @abstractmethod
    def probe(self) -> bool:
        """La place est-elle joignable depuis cette machine ?"""

    @abstractmethod
    def fetch_market(self, symbols: list[str]) -> dict:
        """spot, perp, funding, next_funding, advs, funding_interval_h."""

    @abstractmethod
    def fetch_funding_history(self, symbols: list[str],
                              limit: int = 60) -> dict[str, pd.Series]:
        """Derniers taux de funding payes, par marche."""


class BinanceVenue(Venue):
    name = "binance"
    FAPI = "https://fapi.binance.com"
    SAPI = "https://api.binance.com"

    def probe(self) -> bool:
        try:
            _get(f"{self.FAPI}/fapi/v1/ping", retries=1, timeout=12)
            _get(f"{self.SAPI}/api/v3/ping", retries=1, timeout=12)
            return True
        except RuntimeError:
            return False

    def fetch_market(self, symbols: list[str]) -> dict:
        wanted = set(symbols)
        prem = _get(f"{self.FAPI}/fapi/v1/premiumIndex")
        spot = _get(f"{self.SAPI}/api/v3/ticker/price")
        t24 = _get(f"{self.FAPI}/fapi/v1/ticker/24hr")

        perp, funding, nxt = {}, {}, {}
        for row in prem:
            s = row.get("symbol")
            if s in wanted and float(row.get("markPrice") or 0) > 0:
                perp[s] = float(row["markPrice"])
                funding[s] = float(row.get("lastFundingRate") or 0)
                nxt[s] = int(row.get("nextFundingTime") or 0)

        spot_px = {r["symbol"]: float(r["price"]) for r in spot
                   if r.get("symbol") in wanted and float(r.get("price") or 0) > 0}
        advs = {r["symbol"]: float(r.get("quoteVolume") or 0) for r in t24
                if r.get("symbol") in wanted}

        # Binance : 8 h pour l'immense majorite des contrats.
        interval = {s: 8.0 for s in perp}
        return {"spot": spot_px, "perp": perp, "funding": funding,
                "next_funding": nxt, "advs": advs,
                "funding_interval_h": interval}

    def fetch_funding_history(self, symbols, limit: int = 60):
        out = {}
        for sym in symbols:
            try:
                rows = _get(f"{self.FAPI}/fapi/v1/fundingRate",
                            {"symbol": sym, "limit": limit})
            except RuntimeError:
                continue
            if not rows:
                continue
            idx = pd.to_datetime([r["fundingTime"] for r in rows],
                                 unit="ms", utc=True)
            out[sym] = pd.Series([float(r["fundingRate"]) for r in rows],
                                 index=idx).sort_index()
            time.sleep(0.05)
        return out


class BybitVenue(Venue):
    name = "bybit"
    BASE = "https://api.bybit.com"

    def probe(self) -> bool:
        try:
            d = _get(f"{self.BASE}/v5/market/time", retries=1, timeout=12)
            return str(d.get("retCode")) == "0"
        except RuntimeError:
            return False

    def _intervals(self, wanted: set[str]) -> dict[str, float]:
        """Intervalle de funding par contrat, en heures.

        Bybit melange 1 h, 2 h, 4 h et 8 h. Supposer 8 h partout fausserait
        l'annualisation d'un facteur allant jusqu'a 8.
        """
        out, cursor = {}, None
        while True:
            params = {"category": "linear", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            d = _get(f"{self.BASE}/v5/market/instruments-info", params)
            res = d.get("result") or {}
            for it in res.get("list") or []:
                s = it.get("symbol")
                if s in wanted:
                    mins = float(it.get("fundingInterval") or 480)
                    out[s] = mins / 60.0
            cursor = res.get("nextPageCursor")
            if not cursor or len(out) >= len(wanted):
                break
        return out

    def fetch_market(self, symbols: list[str]) -> dict:
        wanted = set(symbols)
        lin = _get(f"{self.BASE}/v5/market/tickers", {"category": "linear"})
        spo = _get(f"{self.BASE}/v5/market/tickers", {"category": "spot"})

        perp, funding, nxt, advs = {}, {}, {}, {}
        for r in lin["result"]["list"]:
            s = r.get("symbol")
            if s not in wanted:
                continue
            mark = float(r.get("markPrice") or 0)
            if mark <= 0:
                continue
            perp[s] = mark
            funding[s] = float(r.get("fundingRate") or 0)
            nxt[s] = int(r.get("nextFundingTime") or 0)
            advs[s] = float(r.get("turnover24h") or 0)

        spot_px = {}
        for r in spo["result"]["list"]:
            s = r.get("symbol")
            if s in wanted:
                px = float(r.get("lastPrice") or 0)
                if px > 0:
                    spot_px[s] = px

        interval = self._intervals(set(perp))
        return {"spot": spot_px, "perp": perp, "funding": funding,
                "next_funding": nxt, "advs": advs,
                "funding_interval_h": {s: interval.get(s, 8.0) for s in perp}}

    def fetch_funding_history(self, symbols, limit: int = 60):
        out = {}
        for sym in symbols:
            try:
                d = _get(f"{self.BASE}/v5/market/funding/history",
                         {"category": "linear", "symbol": sym,
                          "limit": min(limit, 200)})
            except RuntimeError:
                continue
            rows = (d.get("result") or {}).get("list") or []
            if not rows:
                continue
            idx = pd.to_datetime([int(r["fundingRateTimestamp"]) for r in rows],
                                 unit="ms", utc=True)
            out[sym] = pd.Series([float(r["fundingRate"]) for r in rows],
                                 index=idx).sort_index()
            time.sleep(0.05)
        return out


class OKXVenue(Venue):
    """OKX : spot + swaps perpetuels, joignable depuis les serveurs GitHub.

    Mesure du 2026-11-28 depuis un runner americain : Binance repond 451,
    Bybit 403 (CloudFront), OKX 200. C'est donc la place du deploiement
    cloud, et elle couvre 20 des 21 marches de l'univers.

    Nommage : BTCUSDT chez nous, BTC-USDT-SWAP et BTC-USDT chez OKX.
    """
    name = "okx"
    BASE = "https://www.okx.com"

    @staticmethod
    def _swap(sym: str) -> str:
        return f"{sym[:-4]}-USDT-SWAP"

    @staticmethod
    def _spot(sym: str) -> str:
        return f"{sym[:-4]}-USDT"

    def probe(self) -> bool:
        try:
            d = _get(f"{self.BASE}/api/v5/public/time", retries=1, timeout=12)
            return str(d.get("code")) == "0"
        except RuntimeError:
            return False

    def fetch_market(self, symbols: list[str]) -> dict:
        spot_t = {x["instId"]: x for x in
                  _get(f"{self.BASE}/api/v5/market/tickers",
                       {"instType": "SPOT"})["data"]}
        marks = {x["instId"]: x for x in
                 _get(f"{self.BASE}/api/v5/public/mark-price",
                      {"instType": "SWAP"})["data"]}

        perp, spot_px, advs = {}, {}, {}
        for sym in symbols:
            sw, sp = self._swap(sym), self._spot(sym)
            if sw not in marks or sp not in spot_t:
                continue
            mk = float(marks[sw].get("markPx") or 0)
            px = float(spot_t[sp].get("last") or 0)
            if mk <= 0 or px <= 0:
                continue
            perp[sym], spot_px[sym] = mk, px
            # volCcy24h d'une paire SPOT est libelle en devise de cotation,
            # donc deja en dollars : c'est la liquidite de la jambe achetee.
            advs[sym] = float(spot_t[sp].get("volCcy24h") or 0)

        # Le taux courant et l'horodatage du prochain paiement sont deduits de
        # l'historique, qui est de toute facon necessaire au lissage : une
        # seule serie de requetes au lieu de deux.
        hist = self.fetch_funding_history(list(perp), limit=30)
        funding, nxt, interval = {}, {}, {}
        for sym, ser in hist.items():
            if not len(ser):
                continue
            funding[sym] = float(ser.iloc[-1])
            h = _median_interval_h(ser)
            interval[sym] = h
            nxt[sym] = int(ser.index[-1].timestamp() * 1000 + h * 3600_000)

        keep = set(funding)
        return {"spot": {k: v for k, v in spot_px.items() if k in keep},
                "perp": {k: v for k, v in perp.items() if k in keep},
                "funding": funding, "next_funding": nxt,
                "advs": {k: v for k, v in advs.items() if k in keep},
                "funding_interval_h": interval,
                "_history": hist}

    def fetch_funding_history(self, symbols, limit: int = 60):
        out = {}
        for sym in symbols:
            try:
                d = _get(f"{self.BASE}/api/v5/public/funding-rate-history",
                         {"instId": self._swap(sym), "limit": str(min(limit, 100))})
            except RuntimeError:
                continue
            rows = d.get("data") or []
            if not rows:
                continue
            idx = pd.to_datetime([int(r["fundingTime"]) for r in rows],
                                 unit="ms", utc=True)
            out[sym] = pd.Series([float(r["fundingRate"]) for r in rows],
                                 index=idx).sort_index()
            time.sleep(0.06)
        return out


VENUES = {"binance": BinanceVenue, "okx": OKXVenue,
          "bybit": BybitVenue}


def pick_venue(preferred: str = "auto", pinned: str | None = None) -> Venue:
    """Choisit la place a utiliser.

    `pinned` est la place inscrite dans l'etat sauvegarde : on ne change JAMAIS
    de place en douce tant qu'il y a des positions, sous peine de comparer des
    prix d'entree pris ailleurs.
    """
    if pinned:
        v = VENUES[pinned]()
        if v.probe():
            return v
        raise RuntimeError(
            f"la place '{pinned}' (celle des positions ouvertes) est "
            f"injoignable depuis cette machine ; ne pas basculer a l'aveugle")

    if preferred != "auto":
        v = VENUES[preferred]()
        if not v.probe():
            raise RuntimeError(f"place '{preferred}' injoignable")
        return v

    # Ordre voulu : Binance en local (reference des backtests), OKX depuis un
    # serveur americain, Bybit en dernier recours.
    for name in ("binance", "okx", "bybit"):
        v = VENUES[name]()
        if v.probe():
            return v
    raise RuntimeError("aucune place joignable depuis cette machine")
