"""Walk-forward au niveau PORTEFEUILLE, avec un jeu de parametres unique.

Difference capitale avec le walk-forward mono-actif : on selectionne UN SEUL
jeu de parametres, choisi sur le Sharpe du portefeuille entier, et on l'applique
a tous les marches. Optimiser marche par marche multiplierait le nombre
d'essais par N et ne prouverait plus rien.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel, REALISTIC
from ..backtest.portfolio import (equalise_risk, run_portfolio_backtest,
                                  scale_to_portfolio_vol)
from ..metrics.performance import sharpe_ratio


@dataclass
class Panels:
    """Les donnees de l'univers, sous forme de panels {ts x symbole}."""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    dollar_volume: pd.DataFrame
    funding: pd.DataFrame

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    def slice(self, a: int, b: int) -> "Panels":
        return Panels(self.open.iloc[a:b], self.high.iloc[a:b], self.low.iloc[a:b],
                      self.close.iloc[a:b], self.dollar_volume.iloc[a:b],
                      self.funding.iloc[a:b])

    def asset_frame(self, sym: str) -> pd.DataFrame:
        return pd.DataFrame({
            "open": self.open[sym], "high": self.high[sym],
            "low": self.low[sym], "close": self.close[sym],
            "quote_volume": self.dollar_volume[sym],
        })


def compute_portfolio_weights(
    panels: Panels,
    strategy,
    target_vol_asset: float = 0.20,
    target_vol_pf: float = 0.15,
    vol_window: int = 168,
    bars_per_year: int = 8760,
    max_weight: float = 0.25,
    max_gross: float = 2.0,
) -> pd.DataFrame:
    """Signal par marche -> risque egalise -> volatilite du portefeuille ciblee."""
    signals, vols = {}, {}
    for sym in panels.symbols:
        df = panels.asset_frame(sym)
        if df["close"].notna().sum() < vol_window * 2:
            continue
        signals[sym] = strategy.raw_signal(df).fillna(0.0)
        ret = np.log(df["close"]).diff()
        vols[sym] = ret.rolling(vol_window).std() * np.sqrt(bars_per_year)
    if not signals:
        return pd.DataFrame(0.0, index=panels.index, columns=panels.symbols)

    sig_df = pd.DataFrame(signals).reindex(columns=panels.symbols).fillna(0.0)
    vol_df = pd.DataFrame(vols).reindex(columns=panels.symbols)

    w = equalise_risk(sig_df, vol_df, target_vol_asset, max_weight)
    close_ret = panels.close.pct_change().fillna(0.0)
    return scale_to_portfolio_vol(w, close_ret, target_vol_pf, bars_per_year,
                                  max_gross=max_gross)


@dataclass
class WFPortfolioResult:
    oos_returns: pd.Series
    oos_equity: pd.Series
    folds: pd.DataFrame
    fold_trial_sharpes: list
    trials_per_fold: int
    n_trials: int


def walk_forward_portfolio(
    panels: Panels,
    strategy_cls,
    train_bars: int = 8760 * 2,
    test_bars: int = 8760 // 4,
    embargo_bars: int = 168,
    cost_model: CostModel = REALISTIC,
    target_vol_asset: float = 0.20,
    target_vol_pf: float = 0.15,
    max_weight: float = 0.25,
    max_gross: float = 2.0,
    rebalance_band: float = 0.40,
    bars_per_year: int = 8760,
) -> WFPortfolioResult:
    n = len(panels.index)
    folds, oos_parts, per_fold = [], [], []
    n_trials = 0
    start = 0

    while start + train_bars + embargo_bars + test_bars <= n:
        tr0, tr1 = start, start + train_bars
        te0 = tr1 + embargo_bars
        te1 = min(te0 + test_bars, n)

        train = panels.slice(tr0, tr1)
        best, best_score, trial_sharpes = None, -np.inf, []

        for strat in strategy_cls.grid():
            w = compute_portfolio_weights(train, strat, target_vol_asset,
                                          target_vol_pf, 168, bars_per_year,
                                          max_weight, max_gross)
            res = run_portfolio_backtest(train.open, train.dollar_volume, w,
                                         cost_model, train.funding,
                                         rebalance_band=rebalance_band,
                                         bars_per_year=bars_per_year)
            sc = sharpe_ratio(res.returns, bars_per_year)
            trial_sharpes.append(sc)
            n_trials += 1
            if sc > best_score:
                best_score, best = sc, strat
        per_fold.append(np.array(trial_sharpes))

        # Indicateurs recalcules sur train+test, puis SEULE la tranche test est
        # conservee : evite un warm-up biaise en debut de periode hors echantillon.
        hist = panels.slice(tr0, te1)
        w_full = compute_portfolio_weights(hist, best, target_vol_asset,
                                           target_vol_pf, 168, bars_per_year,
                                           max_weight, max_gross)
        k = te1 - te0
        w_test = w_full.iloc[-k:]
        test = panels.slice(te0, te1)
        res_oos = run_portfolio_backtest(test.open, test.dollar_volume, w_test,
                                         cost_model, test.funding,
                                         rebalance_band=rebalance_band,
                                         bars_per_year=bars_per_year)

        oos_parts.append(res_oos.returns)
        folds.append({
            "test_start": panels.index[te0], "test_end": panels.index[te1 - 1],
            "params": repr(best), "is_sharpe": best_score,
            "oos_sharpe": sharpe_ratio(res_oos.returns, bars_per_year),
            "oos_return": float(res_oos.equity.iloc[-1] / 10_000 - 1),
            "avg_gross": float(res_oos.weights.abs().sum(axis=1).mean()),
        })
        start += test_bars

    if not oos_parts:
        raise ValueError("historique trop court pour ce decoupage")

    oos = pd.concat(oos_parts).sort_index()
    return WFPortfolioResult(
        oos_returns=oos,
        oos_equity=(1 + oos).cumprod() * 10_000.0,
        folds=pd.DataFrame(folds),
        fold_trial_sharpes=per_fold,
        trials_per_fold=int(len(per_fold[0])) if per_fold else 0,
        n_trials=n_trials,
    )
