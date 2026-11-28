"""Chargement de l'univers en panels alignes {ts x symbole}."""
from __future__ import annotations

import json

import pandas as pd

from ..backtest.engine import align_funding_to_bars
from ..config import DATA_RAW
from ..validation.wf_portfolio import Panels
from . import binance


def load_universe() -> list[str]:
    p = DATA_RAW / "universe.json"
    if not p.exists():
        raise FileNotFoundError("univers absent (lancer scripts/select_universe.py)")
    return json.loads(p.read_text(encoding="utf-8"))


def load_panels(symbols: list[str] | None = None, interval: str = "1h",
                min_bars: int = 8760 * 2) -> Panels:
    """Assemble les panels. Les marches trop courts sont ecartes.

    L'index est l'UNION des timestamps : un marche liste plus tard a des NaN
    avant sa cotation, et le moteur de portefeuille les traite comme
    non tradables plutot que comme des positions a zero. Reindexer sur
    l'intersection reviendrait a jeter l'historique des marches les plus anciens.
    """
    symbols = symbols or load_universe()
    data, fundings, skipped = {}, {}, []

    for sym in symbols:
        try:
            df = binance.load_klines(sym, interval)
        except FileNotFoundError:
            skipped.append((sym, "donnees absentes"))
            continue
        if len(df) < min_bars:
            skipped.append((sym, f"{len(df)} barres < {min_bars}"))
            continue
        data[sym] = df[~df.index.duplicated(keep="last")]
        fundings[sym] = binance.load_funding(sym)

    if not data:
        raise ValueError("aucun marche exploitable")

    index = None
    for df in data.values():
        index = df.index if index is None else index.union(df.index)
    index = index.sort_values()

    def panel(field: str) -> pd.DataFrame:
        return pd.DataFrame({s: d[field].reindex(index) for s, d in data.items()})

    fund_panel = pd.DataFrame({
        s: align_funding_to_bars(fundings[s], index) for s in data
    })

    if skipped:
        print("marches ecartes :")
        for s, why in skipped:
            print(f"  - {s}: {why}")

    return Panels(
        open=panel("open"), high=panel("high"), low=panel("low"),
        close=panel("close"), dollar_volume=panel("quote_volume").fillna(0.0),
        funding=fund_panel.fillna(0.0),
    )
