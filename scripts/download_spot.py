"""Telecharge l'historique SPOT Binance pour la jambe longue du carry.

Sans ces donnees, un backtest de carry suppose implicitement que spot et perp
cotent au meme prix. C'est faux, et l'ecart (la "base") est la principale
source de variance de la strategie : c'est precisement le risque que les
premiers backtests du projet ignoraient.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.config import DATA_RAW

SPOT_BASE = "https://api.binance.com"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def fetch(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    out, cursor = [], start_ms
    sess = requests.Session()
    while cursor < end_ms:
        for attempt in range(5):
            try:
                r = sess.get(f"{SPOT_BASE}/api/v3/klines", timeout=30, params={
                    "symbol": symbol, "interval": interval,
                    "startTime": cursor, "endTime": end_ms, "limit": 1000})
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                batch = r.json()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if not batch:
            break
        out.extend(batch)
        last = batch[-1][0]
        if last <= cursor:
            break
        cursor = last + 1
        time.sleep(0.1)
    if not out:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(out, columns=COLS)
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = df[c].astype("float64")
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return (df.drop(columns=["ignore"]).drop_duplicates(subset="open_time")
            .sort_values("ts").reset_index(drop=True))


def main() -> None:
    interval = sys.argv[1] if len(sys.argv) > 1 else "1h"
    syms = json.loads((DATA_RAW / "universe.json").read_text())
    start_ms = int(pd.Timestamp("2019-09-01", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    for sym in syms:
        path = DATA_RAW / f"spot_{sym}_{interval}.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            resume = int(old["open_time"].max()) + 1
        else:
            old, resume = None, start_ms
        new = fetch(sym, interval, resume, end_ms) if resume < end_ms else pd.DataFrame()
        df = (pd.concat([old, new], ignore_index=True)
              .drop_duplicates(subset="open_time").sort_values("ts")
              .reset_index(drop=True)) if old is not None and len(new) else \
             (new if old is None else old)
        df.to_parquet(path, index=False)
        print(f"  {sym:<12} spot {len(df):>7} bougies  "
              f"{df['ts'].min():%Y-%m-%d} -> {df['ts'].max():%Y-%m-%d}")
    print("termine")


if __name__ == "__main__":
    main()
