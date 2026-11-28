"""Telechargement des donnees Binance USDM futures (klines, funding, open interest).

Pas de cle API necessaire : ce sont des endpoints publics.
Les donnees sont stockees en Parquet, partitionnees par symbole/intervalle.
Le telechargement est incremental et idempotent.
"""
from __future__ import annotations

import time
from typing import Iterable

import pandas as pd
import requests

from ..config import BINANCE_FAPI, DATA_RAW

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "quantlab/0.1"})

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


def _get(path: str, params: dict, retries: int = 5) -> list:
    url = f"{BINANCE_FAPI}{path}"
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, params=params, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"echec requete {url}")


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Recupere toutes les bougies entre start_ms et end_ms (pagination 1500/req)."""
    out: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _get("/fapi/v1/klines", {
            "symbol": symbol, "interval": interval,
            "startTime": cursor, "endTime": end_ms, "limit": 1500,
        })
        if not batch:
            break
        out.extend(batch)
        last_open = batch[-1][0]
        if last_open <= cursor and len(batch) < 2:
            break
        cursor = last_open + 1
        time.sleep(0.12)  # respect du rate limit
    if not out:
        return pd.DataFrame(columns=KLINE_COLS)
    df = pd.DataFrame(out, columns=KLINE_COLS)
    num = ["open", "high", "low", "close", "volume", "quote_volume",
           "taker_buy_base", "taker_buy_quote"]
    df[num] = df[num].astype("float64")
    df["trades"] = df["trades"].astype("int64")
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop(columns=["ignore"]).drop_duplicates(subset="open_time")
    return df.sort_values("ts").reset_index(drop=True)


def fetch_funding(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Historique du funding rate (paye toutes les 8h sur Binance)."""
    out: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _get("/fapi/v1/fundingRate", {
            "symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": 1000,
        })
        if not batch:
            break
        out.extend(batch)
        last = batch[-1]["fundingTime"]
        if last <= cursor:
            break
        cursor = last + 1
        time.sleep(0.12)
    if not out:
        return pd.DataFrame(columns=["ts", "funding_rate"])
    df = pd.DataFrame(out)
    df["ts"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["funding_rate"] = df["fundingRate"].astype("float64")
    return (df[["ts", "funding_rate"]]
            .drop_duplicates(subset="ts")
            .sort_values("ts")
            .reset_index(drop=True))


def _path(kind: str, symbol: str, interval: str | None = None):
    name = f"{kind}_{symbol}" + (f"_{interval}" if interval else "") + ".parquet"
    return DATA_RAW / name


def download(symbols: Iterable[str], interval: str = "1h",
             start: str = "2019-09-01", end: str | None = None,
             with_funding: bool = True) -> dict[str, pd.DataFrame]:
    """Telecharge (incrementalement) klines + funding et ecrit en Parquet."""
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int((pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")).timestamp() * 1000)

    result: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        kp = _path("klines", sym, interval)
        if kp.exists():
            old = pd.read_parquet(kp)
            resume = int(old["open_time"].max()) + 1
        else:
            old, resume = None, start_ms
        new = fetch_klines(sym, interval, resume, end_ms) if resume < end_ms else pd.DataFrame()
        df = (pd.concat([old, new], ignore_index=True)
              .drop_duplicates(subset="open_time").sort_values("ts").reset_index(drop=True)
              ) if old is not None and len(new) else (new if old is None else old)
        df.to_parquet(kp, index=False)
        result[sym] = df
        print(f"  {sym} {interval}: {len(df):>7} bougies  "
              f"{df['ts'].min():%Y-%m-%d} -> {df['ts'].max():%Y-%m-%d}")

        if with_funding:
            fp = _path("funding", sym)
            fdf = fetch_funding(sym, start_ms, end_ms)
            if len(fdf):
                fdf.to_parquet(fp, index=False)
                print(f"  {sym} funding: {len(fdf):>6} points, "
                      f"moyenne {fdf['funding_rate'].mean()*3*365*100:+.1f}%/an annualise")
    return result


def load_klines(symbol: str, interval: str = "1h") -> pd.DataFrame:
    p = _path("klines", symbol, interval)
    if not p.exists():
        raise FileNotFoundError(f"donnees absentes: {p} (lancer scripts/download_data.py)")
    df = pd.read_parquet(p)
    return df.set_index("ts").sort_index()


def load_funding(symbol: str) -> pd.DataFrame:
    p = _path("funding", symbol)
    if not p.exists():
        return pd.DataFrame(columns=["funding_rate"])
    return pd.read_parquet(p).set_index("ts").sort_index()
