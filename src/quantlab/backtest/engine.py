"""Moteur de backtest a barres, sans look-ahead.

Convention temporelle stricte :
  - le signal de la barre t est calcule avec des donnees <= close(t)
  - il est execute a l'OPEN de la barre t+1
  - le PnL de la barre t+1 court de open(t+1) a open(t+2)
Cette convention rend impossible la fuite de donnees la plus frequente
(executer au close de la barre qui a genere le signal).

Le poids cible est exprime en multiple de l'equity (1.0 = 100% long, -0.5 =
50% short). Le funding des perpetuels est applique aux timestamps reels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel, REALISTIC


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    position: pd.Series
    costs: pd.Series
    funding_pnl: pd.Series
    gross_returns: pd.Series
    trades: int
    turnover: float
    meta: dict = field(default_factory=dict)

    @property
    def total_cost_drag(self) -> float:
        """Perte de performance annualisee due aux couts, en fraction."""
        n = len(self.returns)
        if n == 0:
            return 0.0
        bars_per_year = self.meta.get("bars_per_year", 8760)
        return float((self.gross_returns - self.returns).mean() * bars_per_year)


def run_backtest(
    ohlcv: pd.DataFrame,
    target_weight: pd.Series,
    cost_model: CostModel = REALISTIC,
    funding: pd.Series | None = None,
    initial_equity: float = 10_000.0,
    max_leverage: float = 1.0,
    bars_per_year: int = 8760,
    rebalance_band: float = 0.05,
    adv_window: int = 24,
    max_participation: float = 0.02,
) -> BacktestResult:
    """Simule l'execution d'une serie de poids cibles.

    ohlcv        : index ts UTC, colonnes open/high/low/close/quote_volume
    target_weight: poids cible calcule a la cloture de chaque barre
    funding       : serie de funding rate indexee sur les timestamps de paiement
    rebalance_band: on ne reequilibre que si |poids_cible - poids_actuel| depasse
                    cette valeur. Sans bande, un signal continu paie des frais a
                    chaque barre et detruit l'edge.
    """
    df = ohlcv.copy()
    w = target_weight.reindex(df.index).fillna(0.0).clip(-max_leverage, max_leverage)

    # Decalage d'execution : signal(t) -> position detenue a partir de open(t+1)
    w_exec = w.shift(1).fillna(0.0)

    open_ = df["open"].to_numpy(dtype=float)
    raw_dv = df.get("quote_volume", df["close"] * df["volume"]).astype(float)
    # Reference de liquidite = mediane roulante, pas le volume instantane :
    # une barre isolee a volume nul ne doit pas faire exploser l'impact modelise.
    adv = raw_dv.rolling(adv_window, min_periods=1).median()
    dollar_vol = adv.to_numpy(dtype=float)
    bar_dv = raw_dv.to_numpy(dtype=float)

    # Rendement de la position : open(t) -> open(t+1)
    px_ret = np.zeros(len(df))
    px_ret[:-1] = open_[1:] / open_[:-1] - 1.0

    weights = w_exec.to_numpy(dtype=float)

    # Funding aligne sur les barres
    if funding is not None and len(funding):
        f = funding.reindex(df.index).fillna(0.0).to_numpy(dtype=float)
    else:
        f = np.zeros(len(df))

    n = len(df)
    equity = np.empty(n + 1)
    equity[0] = initial_equity
    cost_arr = np.zeros(n)
    fund_arr = np.zeros(n)
    gross_arr = np.zeros(n)
    net_arr = np.zeros(n)
    held_arr = np.zeros(n)

    prev_w = 0.0
    n_trades = 0
    turnover_sum = 0.0

    for i in range(n):
        eq = equity[i]
        desired = weights[i]
        dw_raw = desired - prev_w
        # bande de non-rebalancement : on ne bouge que si l'ecart le justifie
        if abs(dw_raw) < rebalance_band and not (desired == 0.0 and prev_w != 0.0):
            tgt = prev_w
        else:
            tgt = desired
        # Porte de liquidite : on ne peut pas echanger plus que max_participation
        # du volume reel de la barre. Volume nul -> aucun ordre ne passe.
        cap_notional = max_participation * bar_dv[i]
        want = abs(tgt - prev_w) * eq
        if want > cap_notional:
            feasible = cap_notional / eq if eq > 0 else 0.0
            tgt = prev_w + np.sign(tgt - prev_w) * feasible
        dw = tgt - prev_w
        if abs(dw) > 1e-9:
            n_trades += 1
            turnover_sum += abs(dw)
            trade_notional = abs(dw) * eq
            c = float(cost_model.total_cost(
                np.array([trade_notional]), np.array([dollar_vol[i]]))[0])
        else:
            c = 0.0

        gross = tgt * px_ret[i]
        # funding : un long perp paie le funding positif, un short l'encaisse
        fund = -tgt * f[i]

        pnl = eq * (gross + fund) - c
        equity[i + 1] = eq + pnl

        gross_arr[i] = gross + fund
        net_arr[i] = pnl / eq if eq > 0 else 0.0
        cost_arr[i] = c
        fund_arr[i] = eq * fund
        held_arr[i] = tgt
        prev_w = tgt

        if equity[i + 1] <= 0:  # compte liquide
            equity[i + 1:] = 0.0
            net_arr[i + 1:] = 0.0
            break

    idx = df.index
    return BacktestResult(
        equity=pd.Series(equity[1:], index=idx, name="equity"),
        returns=pd.Series(net_arr, index=idx, name="ret"),
        gross_returns=pd.Series(gross_arr, index=idx, name="gross_ret"),
        position=pd.Series(held_arr, index=idx, name="position"),
        costs=pd.Series(cost_arr, index=idx, name="cost"),
        funding_pnl=pd.Series(fund_arr, index=idx, name="funding_pnl"),
        trades=n_trades,
        turnover=turnover_sum,
        meta={"bars_per_year": bars_per_year, "initial_equity": initial_equity,
              "rebalance_band": rebalance_band},
    )


def align_funding_to_bars(funding: pd.DataFrame, bar_index: pd.DatetimeIndex) -> pd.Series:
    """Projette les paiements de funding (8h) sur la grille de barres."""
    if funding is None or not len(funding):
        return pd.Series(0.0, index=bar_index)
    s = funding["funding_rate"] if "funding_rate" in funding else funding.iloc[:, 0]
    # chaque paiement est impute a la premiere barre qui le suit ou l'englobe
    out = pd.Series(0.0, index=bar_index)
    pos = bar_index.searchsorted(s.index, side="right") - 1
    for p, v in zip(pos, s.to_numpy()):
        if 0 <= p < len(out):
            out.iloc[p] += v
    return out
