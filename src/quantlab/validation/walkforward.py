"""Walk-forward ancre : selection des parametres IN-SAMPLE, mesure OUT-OF-SAMPLE.

C'est le seul protocole qui reproduit ce qui se passe reellement en live :
on ne connait jamais les meilleurs parametres du futur.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel, REALISTIC
from ..backtest.engine import run_backtest
from ..metrics.performance import compute_stats, sharpe_ratio


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series
    oos_equity: pd.Series
    folds: pd.DataFrame
    all_is_sharpes: np.ndarray     # pour le Deflated Sharpe Ratio
    n_trials: int
    trials_per_fold: int           # essais dans UN ensemble de selection
    fold_trial_sharpes: list       # Sharpes IS, fold par fold


def walk_forward(
    df: pd.DataFrame,
    strategy_cls,
    funding: pd.Series | None = None,
    train_bars: int = 8760 * 2,
    test_bars: int = 8760 // 4,
    embargo_bars: int = 168,
    cost_model: CostModel = REALISTIC,
    target_vol: float = 0.20,
    max_leverage: float = 1.0,
    bars_per_year: int = 8760,
    selection_metric: str = "sharpe",
) -> WalkForwardResult:
    """Fenetre glissante : entraine sur train_bars, teste sur test_bars suivants.

    embargo_bars : barres neutralisees entre train et test pour couper
    l'autocorrelation des features (evite la fuite par chevauchement).
    """
    n = len(df)
    folds = []
    oos_parts = []
    all_is = []
    per_fold = []
    n_trials = 0

    start = 0
    while start + train_bars + embargo_bars + test_bars <= n:
        tr0, tr1 = start, start + train_bars
        te0 = tr1 + embargo_bars
        te1 = min(te0 + test_bars, n)

        train = df.iloc[tr0:tr1]
        test = df.iloc[te0:te1]

        best, best_score, is_sharpes = None, -np.inf, []
        for strat in strategy_cls.grid():
            w = strat.weights(train, target_vol, 168, bars_per_year, max_leverage)
            f_tr = funding.iloc[tr0:tr1] if funding is not None else None
            res = run_backtest(train, w, cost_model, f_tr,
                               max_leverage=max_leverage, bars_per_year=bars_per_year)
            sc = sharpe_ratio(res.returns, bars_per_year)
            is_sharpes.append(sc)
            n_trials += 1
            if sc > best_score:
                best_score, best = sc, strat
        all_is.extend(is_sharpes)
        per_fold.append(np.array(is_sharpes))

        # application hors echantillon : on recalcule les indicateurs sur
        # train+test puis on ne garde QUE la tranche test (pas de warm-up biaise)
        hist = df.iloc[tr0:te1]
        w_full = best.weights(hist, target_vol, 168, bars_per_year, max_leverage)
        w_test = w_full.iloc[-(te1 - te0):]
        f_te = funding.iloc[te0:te1] if funding is not None else None
        res_oos = run_backtest(test, w_test, cost_model, f_te,
                               max_leverage=max_leverage, bars_per_year=bars_per_year)

        oos_parts.append(res_oos.returns)
        folds.append({
            "train_start": df.index[tr0], "train_end": df.index[tr1 - 1],
            "test_start": df.index[te0], "test_end": df.index[te1 - 1],
            "params": repr(best), "is_sharpe": best_score,
            "oos_sharpe": sharpe_ratio(res_oos.returns, bars_per_year),
            "oos_return": float(res_oos.equity.iloc[-1] / res_oos.meta["initial_equity"] - 1),
        })
        start += test_bars

    if not oos_parts:
        raise ValueError("historique trop court pour ce decoupage walk-forward")

    oos = pd.concat(oos_parts).sort_index()
    equity = (1 + oos).cumprod() * 10_000.0
    return WalkForwardResult(
        oos_returns=oos,
        oos_equity=equity,
        folds=pd.DataFrame(folds),
        all_is_sharpes=np.array(all_is),
        n_trials=n_trials,
        trials_per_fold=int(len(per_fold[0])) if per_fold else 0,
        fold_trial_sharpes=per_fold,
    )


def degradation_ratio(folds: pd.DataFrame) -> float:
    """Sharpe OOS / Sharpe IS. < 0.4 = surapprentissage caracterise."""
    is_m = folds["is_sharpe"].mean()
    oos_m = folds["oos_sharpe"].mean()
    return float(oos_m / is_m) if is_m > 0 else 0.0
