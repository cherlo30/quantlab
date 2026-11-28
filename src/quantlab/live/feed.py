"""Flux de marche Binance temps reel (public, sans cle API).

Deux flux combines :
  - <symbol>@markPrice@1s : prix de marque chaque seconde + funding rate courant
    + horodatage du prochain paiement de funding
  - <symbol>@kline_1h     : bougies, avec un drapeau de cloture

Le flux markPrice sert a l'affichage et au PnL latent ; seules les CLOTURES de
bougie declenchent une decision de la strategie. Cette separation est
volontaire : reagir au tick transformerait une strategie horaire en strategie
haute frequence, avec des couts sans rapport avec ceux qui ont ete valides.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd
import websockets

WS_BASE = "wss://fstream.binance.com/stream?streams="
REST_BASE = "https://fapi.binance.com"
MAX_STREAMS_PER_CONN = 180
WS_PROBE_TIMEOUT = 12.0


@dataclass
class Tick:
    symbol: str
    price: float
    funding_rate: float
    next_funding_ms: int
    ts: float


@dataclass
class Bar:
    symbol: str
    ts: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    closed: bool


class MarketFeed:
    """Maintient le dernier prix et les bougies en cours pour N symboles."""

    def __init__(self, symbols: list[str], interval: str = "1h"):
        self.symbols = [s.upper() for s in symbols]
        self.interval = interval
        self.prices: dict[str, float] = {}
        self.funding: dict[str, float] = {}
        self.next_funding: dict[str, int] = {}
        self.last_update: dict[str, float] = {}
        self.connected = False
        self.messages = 0
        self.transport = "ws"
        self.errors = deque(maxlen=20)
        self._bar_handlers: list[Callable[[Bar], None]] = []
        self._tick_handlers: list[Callable[[Tick], None]] = []
        self._stop = asyncio.Event()

    def on_bar_close(self, fn: Callable[[Bar], None]) -> None:
        self._bar_handlers.append(fn)

    def on_tick(self, fn: Callable[[Tick], None]) -> None:
        self._tick_handlers.append(fn)

    def _streams(self) -> list[str]:
        out = []
        for s in self.symbols:
            low = s.lower()
            out.append(f"{low}@markPrice@1s")
            out.append(f"{low}@kline_{self.interval}")
        return out

    async def run(self) -> None:
        """Boucle de connexion avec reconnexion exponentielle."""
        streams = self._streams()
        chunks = [streams[i:i + MAX_STREAMS_PER_CONN]
                  for i in range(0, len(streams), MAX_STREAMS_PER_CONN)]
        await asyncio.gather(*(self._run_chunk(c) for c in chunks))

    async def _run_chunk(self, streams: list[str]) -> None:
        url = WS_BASE + "/".join(streams)
        backoff = 1
        while not self._stop.is_set():
            try:
                async with websockets.connect(url, ping_interval=20,
                                              ping_timeout=20,
                                              max_queue=2048) as ws:
                    self.connected = True
                    backoff = 1
                    async for raw in ws:
                        if self._stop.is_set():
                            break
                        self.messages += 1
                        try:
                            self._handle(json.loads(raw))
                        except Exception as exc:          # message malforme
                            self.errors.append(f"parse: {exc}")
            except Exception as exc:
                self.connected = False
                self.errors.append(f"{time.strftime('%H:%M:%S')} ws: {exc}")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    def _handle(self, msg: dict) -> None:
        data = msg.get("data") or msg
        ev = data.get("e")
        if ev == "markPriceUpdate":
            sym = data["s"]
            px = float(data["p"])
            self.prices[sym] = px
            self.funding[sym] = float(data.get("r") or 0.0)
            self.next_funding[sym] = int(data.get("T") or 0)
            self.last_update[sym] = time.time()
            if self._tick_handlers:
                t = Tick(sym, px, self.funding[sym], self.next_funding[sym],
                         time.time())
                for fn in self._tick_handlers:
                    fn(t)
        elif ev == "kline":
            k = data["k"]
            bar = Bar(
                symbol=data["s"],
                ts=pd.to_datetime(k["t"], unit="ms", utc=True),
                open=float(k["o"]), high=float(k["h"]), low=float(k["l"]),
                close=float(k["c"]), volume=float(k["v"]),
                quote_volume=float(k["q"]), closed=bool(k["x"]),
            )
            self.prices.setdefault(bar.symbol, bar.close)
            if bar.closed:
                for fn in self._bar_handlers:
                    fn(bar)

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        now = time.time()
        stale = [s for s in self.symbols
                 if now - self.last_update.get(s, 0) > 30]
        return {
            "connected": self.connected,
            "transport": "websocket",
            "messages": self.messages,
            "symbols": len(self.symbols),
            "live_symbols": len(self.prices),
            "stale": stale,
            "errors": list(self.errors)[-5:],
        }


class RestFeed:
    """Flux live par interrogation REST, repli quand le websocket est bloque.

    Un seul appel a /fapi/v1/premiumIndex renvoie le prix de marque, le funding
    courant et l'horodatage du prochain paiement pour TOUS les marches. A deux
    secondes d'intervalle cela reste tres en dessous des limites publiques, et
    c'est largement suffisant : les decisions sont horaires, le polling ne sert
    qu'a l'affichage et au PnL latent.

    Les reseaux d'entreprise et beaucoup de VPN bloquent les websockets sortants
    tout en laissant passer le HTTPS. Sans ce repli, l'interface reste morte
    sans dire pourquoi.
    """

    def __init__(self, symbols: list[str], interval: str = "1h",
                 poll_s: float = 2.0):
        self.symbols = [s.upper() for s in symbols]
        self.wanted = set(self.symbols)
        self.interval = interval
        self.poll_s = poll_s
        self.prices: dict[str, float] = {}
        self.funding: dict[str, float] = {}
        self.next_funding: dict[str, int] = {}
        self.last_update: dict[str, float] = {}
        self.connected = False
        self.messages = 0
        self.transport = "rest"
        self.errors = deque(maxlen=20)
        self._bar_handlers: list = []
        self._tick_handlers: list = []
        self._stop = asyncio.Event()
        self._last_hour: pd.Timestamp | None = None

    def on_bar_close(self, fn) -> None:
        self._bar_handlers.append(fn)

    def on_tick(self, fn) -> None:
        self._tick_handlers.append(fn)

    async def run(self) -> None:
        import aiohttp
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20)) as sess:
            while not self._stop.is_set():
                try:
                    await self._poll_prices(sess)
                    await self._maybe_close_bar(sess)
                    self.connected = True
                except Exception as exc:
                    self.connected = False
                    self.errors.append(f"{time.strftime('%H:%M:%S')} rest: {exc}")
                await asyncio.sleep(self.poll_s)

    async def _poll_prices(self, sess) -> None:
        async with sess.get(f"{REST_BASE}/fapi/v1/premiumIndex") as r:
            data = await r.json()
        now = time.time()
        self.messages += 1
        for row in data:
            sym = row.get("symbol")
            if sym not in self.wanted:
                continue
            px = float(row.get("markPrice") or 0.0)
            if px <= 0:
                continue
            self.prices[sym] = px
            self.funding[sym] = float(row.get("lastFundingRate") or 0.0)
            self.next_funding[sym] = int(row.get("nextFundingTime") or 0)
            self.last_update[sym] = now
            for fn in self._tick_handlers:
                fn(Tick(sym, px, self.funding[sym], self.next_funding[sym], now))

    async def _maybe_close_bar(self, sess) -> None:
        """Detecte le passage a une nouvelle heure et recupere la barre close."""
        hour = pd.Timestamp.now(tz="UTC").floor(self.interval)
        if self._last_hour is None:
            self._last_hour = hour
            return
        if hour <= self._last_hour:
            return
        closed_ts = self._last_hour
        self._last_hour = hour
        for sym in self.symbols:
            try:
                async with sess.get(f"{REST_BASE}/fapi/v1/klines", params={
                        "symbol": sym, "interval": self.interval, "limit": 2}) as r:
                    kl = await r.json()
            except Exception as exc:
                self.errors.append(f"klines {sym}: {exc}")
                continue
            for k in kl:
                ts = pd.to_datetime(k[0], unit="ms", utc=True)
                if ts != closed_ts:
                    continue
                bar = Bar(symbol=sym, ts=ts, open=float(k[1]), high=float(k[2]),
                          low=float(k[3]), close=float(k[4]), volume=float(k[5]),
                          quote_volume=float(k[7]), closed=True)
                for fn in self._bar_handlers:
                    fn(bar)
            await asyncio.sleep(0.05)

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        now = time.time()
        return {
            "connected": self.connected,
            "transport": "REST",
            "messages": self.messages,
            "symbols": len(self.symbols),
            "live_symbols": len(self.prices),
            "stale": [s for s in self.symbols
                      if now - self.last_update.get(s, 0) > 30],
            "errors": list(self.errors)[-5:],
        }


async def websocket_available(timeout: float = WS_PROBE_TIMEOUT) -> bool:
    """Teste si le websocket Binance est joignable depuis ce reseau."""
    url = WS_BASE + "btcusdt@markPrice@1s"
    try:
        async with asyncio.timeout(timeout):
            async with websockets.connect(url, ping_interval=None) as ws:
                await ws.recv()
        return True
    except Exception:
        return False


async def make_feed(symbols: list[str], interval: str = "1h",
                    transport: str = "auto"):
    """Choisit le transport : websocket si disponible, sinon REST."""
    if transport == "rest":
        return RestFeed(symbols, interval)
    if transport == "ws":
        return MarketFeed(symbols, interval)
    if await websocket_available():
        print("  flux : websocket Binance")
        return MarketFeed(symbols, interval)
    print("  flux : websocket injoignable sur ce reseau -> repli REST (2 s)")
    return RestFeed(symbols, interval)


SPOT_BASE = "https://api.binance.com"


class SpotFeed:
    """Prix spot par interrogation REST (jambe longue du carry).

    Un seul appel /api/v3/ticker/price renvoie tous les symboles. Le spot n'a
    pas de websocket combine aussi pratique que le perpetuel pour notre usage,
    et une actualisation a 2 secondes suffit largement : ce qui compte ici est
    la BASE (perp - spot), qui bouge lentement, pas le tick.
    """

    def __init__(self, symbols: list[str], poll_s: float = 2.0):
        self.symbols = [s.upper() for s in symbols]
        self.wanted = set(self.symbols)
        self.poll_s = poll_s
        self.prices: dict[str, float] = {}
        self.last_update: dict[str, float] = {}
        self.connected = False
        self.messages = 0
        self.errors = deque(maxlen=20)
        self._stop = asyncio.Event()

    async def run(self) -> None:
        import aiohttp
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20)) as sess:
            while not self._stop.is_set():
                try:
                    async with sess.get(f"{SPOT_BASE}/api/v3/ticker/price") as r:
                        data = await r.json()
                    now = time.time()
                    self.messages += 1
                    for row in data:
                        sym = row.get("symbol")
                        if sym in self.wanted:
                            px = float(row.get("price") or 0.0)
                            if px > 0:
                                self.prices[sym] = px
                                self.last_update[sym] = now
                    self.connected = True
                except Exception as exc:
                    self.connected = False
                    self.errors.append(f"{time.strftime('%H:%M:%S')} spot: {exc}")
                await asyncio.sleep(self.poll_s)

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        return {"connected": self.connected, "messages": self.messages,
                "live_symbols": len(self.prices),
                "errors": list(self.errors)[-3:]}
