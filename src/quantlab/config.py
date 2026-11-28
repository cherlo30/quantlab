"""Chemins et constantes globales du projet."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

for _p in (DATA_RAW, DATA_PROCESSED, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# Binance USDM futures
BINANCE_FAPI = "https://fapi.binance.com"

# Barres par an selon la granularite (crypto = 24/7)
BARS_PER_YEAR = {
    "1m": 525_600,
    "5m": 105_120,
    "15m": 35_040,
    "1h": 8_760,
    "4h": 2_190,
    "1d": 365,
}

# Frais Binance USDM futures (tier 0, sans BNB discount) - volontairement pessimistes
TAKER_FEE = 0.00045
MAKER_FEE = 0.00018
