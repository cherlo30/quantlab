"""Courbes d'equity hors echantillon + drawdown, pour inspection visuelle.

Sortie : reports/equity_oos.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.backtest.costs import REALISTIC
from quantlab.backtest.engine import align_funding_to_bars
from quantlab.config import BARS_PER_YEAR, REPORTS
from quantlab.data import binance
from quantlab.strategies.carry import carry_backtest
from quantlab.strategies.meanrev import ZScoreReversion
from quantlab.strategies.momentum import DonchianBreakout, EMACross, TimeSeriesMomentum
from quantlab.validation.walkforward import walk_forward

SYMBOL, INTERVAL = "BTCUSDT", "1h"
BPY = BARS_PER_YEAR[INTERVAL]


def main() -> None:
    df = binance.load_klines(SYMBOL, INTERVAL)
    fund = align_funding_to_bars(binance.load_funding(SYMBOL), df.index)
    holdout = int(1.5 * BPY)
    dev, dev_fund = df.iloc[:-holdout], fund.iloc[:-holdout]

    curves = {}
    for cls in (EMACross, DonchianBreakout, TimeSeriesMomentum, ZScoreReversion):
        wf = walk_forward(dev, cls, funding=dev_fund, train_bars=2 * BPY,
                          test_bars=BPY // 4, embargo_bars=168,
                          cost_model=REALISTIC, bars_per_year=BPY)
        curves[cls.name] = wf.oos_equity

    cb = carry_backtest(dev.index, dev_fund, dev["quote_volume"],
                        entry_threshold_annual=0.05, bars_per_year=BPY)
    curves["carry_funding"] = cb.equity

    bh = dev["close"] / dev["close"].iloc[0] * 10_000
    curves["buy_hold"] = bh

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for name, eq in curves.items():
        style = {"lw": 2.2} if name == "carry_funding" else {"lw": 1.3}
        if name == "buy_hold":
            style = {"lw": 1.0, "color": "grey", "alpha": 0.7, "ls": "--"}
        ax1.plot(eq.index, eq.to_numpy(), label=name, **style)
        dd = eq / eq.cummax() - 1
        ax2.plot(dd.index, dd.to_numpy() * 100, **style)

    ax1.set_yscale("log")
    ax1.set_ylabel("equity (echelle log, base 10 000)")
    ax1.set_title(f"{SYMBOL} {INTERVAL} - equity hors echantillon (walk-forward), "
                  "couts realistes")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.25)
    ax2.set_ylabel("drawdown (%)")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    out = REPORTS / "equity_oos.png"
    fig.savefig(out, dpi=130)
    print(f"figure ecrite : {out}")


if __name__ == "__main__":
    main()
