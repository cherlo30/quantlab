"""Arbitrage de funding (cash-and-carry) : long spot / short perpetuel.

L'exposition au prix est neutralisee ; le PnL est le funding encaisse moins
les couts. C'est le flux le plus fiable du projet : pas de prediction,
seulement de la plomberie et de la gestion de collateral.

Risques REELS, non modelises ici et a traiter en production :
  - liquidation de la jambe short si le collateral est mal dimensionne
  - risque de contrepartie exchange (FTX)
  - decalage de base a la sortie
  - funding negatif prolonge (bear market) -> la strategie paie
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel, MAKER_ONLY
from ..backtest.engine import BacktestResult


def carry_backtest(
    bar_index: pd.DatetimeIndex,
    funding_on_bars: pd.Series,
    dollar_volume: pd.Series,
    entry_threshold_annual: float = 0.05,
    exit_threshold_annual: float = 0.0,
    lookback: int = 21,
    cost_model: CostModel = MAKER_ONLY,
    initial_equity: float = 10_000.0,
    bars_per_year: int = 8760,
    legs: int = 2,
) -> BacktestResult:
    """Entre quand le funding lisse depasse le seuil, sort quand il repasse dessous.

    legs=2 : les couts sont payes sur la jambe spot ET la jambe perp.
    """
    f = funding_on_bars.reindex(bar_index).fillna(0.0)
    # funding annualise lisse (3 paiements/jour sur Binance)
    payments_per_year = 3 * 365
    f_events = f[f != 0.0]
    smoothed = f_events.rolling(lookback).mean().reindex(bar_index).ffill().fillna(0.0)
    ann = smoothed * payments_per_year

    pos = np.zeros(len(bar_index))
    cur = 0.0
    a = ann.to_numpy()
    for i in range(len(bar_index)):
        if cur == 0.0 and a[i] > entry_threshold_annual:
            cur = 1.0
        elif cur == 1.0 and a[i] < exit_threshold_annual:
            cur = 0.0
        pos[i] = cur
    position = pd.Series(pos, index=bar_index).shift(1).fillna(0.0)

    dv = dollar_volume.reindex(bar_index).fillna(1.0).to_numpy()
    fv = f.to_numpy()
    pv = position.to_numpy()

    n = len(bar_index)
    equity = np.empty(n + 1)
    equity[0] = initial_equity
    cost_arr = np.zeros(n)
    fund_arr = np.zeros(n)
    net = np.zeros(n)
    prev = 0.0
    trades = 0
    turnover = 0.0

    for i in range(n):
        eq = equity[i]
        dw = pv[i] - prev
        if abs(dw) > 1e-9:
            trades += 1
            turnover += abs(dw) * legs
            notional = abs(dw) * eq * legs
            c = float(cost_model.total_cost(np.array([notional]), np.array([dv[i]]))[0])
        else:
            c = 0.0
        # short perp : on encaisse le funding positif
        gain = pv[i] * fv[i] * eq
        equity[i + 1] = eq + gain - c
        fund_arr[i] = gain
        cost_arr[i] = c
        net[i] = (gain - c) / eq if eq > 0 else 0.0
        prev = pv[i]

    return BacktestResult(
        equity=pd.Series(equity[1:], index=bar_index),
        returns=pd.Series(net, index=bar_index),
        gross_returns=pd.Series(fund_arr / initial_equity, index=bar_index),
        position=position,
        costs=pd.Series(cost_arr, index=bar_index),
        funding_pnl=pd.Series(fund_arr, index=bar_index),
        trades=trades,
        turnover=turnover,
        meta={"bars_per_year": bars_per_year, "initial_equity": initial_equity},
    )
