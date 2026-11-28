"""Telecharge l'historique Binance USDM futures. Idempotent : relancable."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantlab.data import binance

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]

if __name__ == "__main__":
    interval = sys.argv[1] if len(sys.argv) > 1 else "1h"
    syms = sys.argv[2].split(",") if len(sys.argv) > 2 else SYMBOLS
    print(f"Telechargement {interval} : {', '.join(syms)}")
    binance.download(syms, interval=interval, start="2019-09-01")
    print("termine")
