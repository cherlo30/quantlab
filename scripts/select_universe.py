"""Selectionne l'univers de marches sur des criteres objectifs, pas sur l'intuition.

Criteres :
  - perpetuel USDT en cours de cotation (pas de contrat delivre, pas de delist)
  - volume 24h suffisant (le modele d'impact punit l'illiquidite, autant l'eviter)
  - historique assez long pour couvrir plusieurs regimes

Biais de survivance : cette selection ne retient que les marches VIVANTS
aujourd'hui. Les perps delistes (LUNA, FTT...) en sont absents, ce qui flatte
mecaniquement les resultats. C'est une limite reelle et elle est reportee dans
le rapport final, pas balayee sous le tapis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.config import BINANCE_FAPI, DATA_RAW

MIN_24H_QUOTE_VOLUME = 25_000_000    # 25 M$ / jour
MAX_SYMBOLS = 40
# Un marche liste en 2025 n'a pas vu un seul vrai bear market : inutilisable
# pour du walk-forward. On exige un historique couvrant plusieurs regimes.
MAX_ONBOARD = "2022-01-01"
EXCLUDE_SUFFIX = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")
# Stablecoins et tokens indexes : aucune tendance a capter, funding structurel nul
EXCLUDE_BASE = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "EUR"}


def main() -> None:
    info = requests.get(f"{BINANCE_FAPI}/fapi/v1/exchangeInfo", timeout=30).json()
    tickers = requests.get(f"{BINANCE_FAPI}/fapi/v1/ticker/24hr", timeout=30).json()
    vol = {t["symbol"]: float(t["quoteVolume"]) for t in tickers}

    rows = []
    for s in info["symbols"]:
        if s.get("contractType") != "PERPETUAL" or s.get("status") != "TRADING":
            continue
        if s.get("quoteAsset") != "USDT":
            continue
        sym = s["symbol"]
        if sym.endswith(EXCLUDE_SUFFIX) or s.get("baseAsset") in EXCLUDE_BASE:
            continue
        v = vol.get(sym, 0.0)
        if v < MIN_24H_QUOTE_VOLUME:
            continue
        onboard = pd.to_datetime(s.get("onboardDate", 0), unit="ms", utc=True)
        if onboard > pd.Timestamp(MAX_ONBOARD, tz="UTC"):
            continue
        rows.append({"symbol": sym, "base": s["baseAsset"],
                     "quote_volume_24h": v, "onboard": s.get("onboardDate", 0)})

    df = pd.DataFrame(rows).sort_values("quote_volume_24h", ascending=False)
    df["onboard_date"] = pd.to_datetime(df["onboard"], unit="ms", utc=True)
    df = df.head(MAX_SYMBOLS).reset_index(drop=True)

    out = DATA_RAW / "universe.json"
    out.write_text(json.dumps(df["symbol"].tolist(), indent=2), encoding="utf-8")

    print(f"{len(df)} marches retenus (volume 24h > {MIN_24H_QUOTE_VOLUME/1e6:.0f} M$)\n")
    for _, r in df.iterrows():
        print(f"  {r['symbol']:<14} {r['quote_volume_24h']/1e9:>6.2f} Md$/j   "
              f"liste {r['onboard_date']:%Y-%m}")
    print(f"\nunivers ecrit : {out}")


if __name__ == "__main__":
    main()
