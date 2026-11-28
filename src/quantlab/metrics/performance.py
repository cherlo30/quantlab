"""Metriques de performance et tests anti-surapprentissage.

Contient notamment le Probabilistic Sharpe Ratio et le Deflated Sharpe Ratio
(Bailey & Lopez de Prado, 2014) : sans eux, un Sharpe de backtest ne veut
rien dire des qu'on a teste plusieurs configurations.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


@dataclass
class Stats:
    n_bars: int
    years: float
    total_return: float
    cagr: float
    vol_annual: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    profit_factor: float
    skew: float
    kurtosis: float
    trades: int
    turnover_annual: float
    psr: float
    var_95_daily: float
    worst_bar: float

    def to_dict(self) -> dict:
        return asdict(self)


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    if equity.empty:
        return 0.0, None, None
    peak = equity.cummax()
    dd = equity / peak - 1.0
    trough = dd.idxmin()
    start = equity.loc[:trough].idxmax() if trough is not None else None
    return float(dd.min()), start, trough


def sharpe_ratio(returns: pd.Series, bars_per_year: int, rf: float = 0.0) -> float:
    r = returns.dropna().to_numpy()
    if r.size < 2:
        return 0.0
    excess = r - rf / bars_per_year
    sd = excess.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(bars_per_year))


def sortino_ratio(returns: pd.Series, bars_per_year: int) -> float:
    r = returns.dropna().to_numpy()
    downside = r[r < 0]
    if downside.size < 2:
        return 0.0
    dd = downside.std(ddof=1)
    if dd == 0:
        return 0.0
    return float(r.mean() / dd * np.sqrt(bars_per_year))


def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0,
                               bars_per_year: int = 8760) -> float:
    """Probabilite que le vrai Sharpe depasse sr_benchmark (annualise).

    Corrige l'asymetrie et les queues epaisses, que le Sharpe classique ignore.
    """
    r = returns.dropna().to_numpy()
    t = r.size
    if t < 10:
        return 0.0
    sr_hat = sharpe_ratio(returns, bars_per_year) / np.sqrt(bars_per_year)   # par barre
    sr_b = sr_benchmark / np.sqrt(bars_per_year)
    sk = float(stats.skew(r))
    ku = float(stats.kurtosis(r, fisher=False))
    denom = np.sqrt(max(1e-12, 1 - sk * sr_hat + (ku - 1) / 4 * sr_hat ** 2))
    z = (sr_hat - sr_b) * np.sqrt(t - 1) / denom
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Sharpe maximal attendu par pur hasard apres n_trials essais independants."""
    if n_trials < 2:
        return 0.0
    e = np.e
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * e))
    return float(np.sqrt(sr_variance) * ((1 - EULER) * z1 + EULER * z2))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int,
                          trial_sharpes: np.ndarray | None = None,
                          bars_per_year: int = 8760) -> float:
    """DSR : probabilite que l'edge soit reel compte tenu du nombre d'essais.

    Regle operationnelle : DSR > 0.95 exige avant de risquer du capital.
    """
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        # La variance doit etre celle des essais d'UN SEUL ensemble de selection.
        # Agreger les Sharpes de folds differents melange la dispersion due au
        # choix de parametres avec celle due au changement de regime, ce qui
        # gonfle la barre SR0 et rejette a tort des strategies valides.
        arr = np.asarray(trial_sharpes, dtype=object)
        if arr.ndim == 1 and not isinstance(trial_sharpes[0], (list, np.ndarray)):
            sr_var = float(np.var(np.asarray(trial_sharpes) / np.sqrt(bars_per_year), ddof=1))
        else:
            variances = [float(np.var(np.asarray(f) / np.sqrt(bars_per_year), ddof=1))
                         for f in trial_sharpes if len(f) > 1]
            sr_var = float(np.mean(variances)) if variances else 1.0 / bars_per_year
    else:
        sr_var = (1.0 / bars_per_year) * 0.5   # hypothese conservatrice
    sr0_per_bar = expected_max_sharpe(n_trials, sr_var)
    sr0_annual = sr0_per_bar * np.sqrt(bars_per_year)
    return probabilistic_sharpe_ratio(returns, sr_benchmark=sr0_annual,
                                      bars_per_year=bars_per_year)


def compute_stats(result, bars_per_year: int | None = None) -> Stats:
    """Statistiques completes a partir d'un BacktestResult."""
    bpy = bars_per_year or result.meta.get("bars_per_year", 8760)
    r = result.returns.dropna()
    eq = result.equity
    n = len(r)
    years = n / bpy if bpy else 0.0
    total = float(eq.iloc[-1] / result.meta["initial_equity"] - 1.0) if n else 0.0
    cagr = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else -1.0
    mdd, _, _ = max_drawdown(eq)
    wins = r[r > 0]
    losses = r[r < 0]
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")
    # agregation journaliere pour la VaR
    daily = (1 + r).resample("1D").prod() - 1 if isinstance(r.index, pd.DatetimeIndex) else r
    return Stats(
        n_bars=n,
        years=round(years, 2),
        total_return=total,
        cagr=cagr,
        vol_annual=float(r.std(ddof=1) * np.sqrt(bpy)) if n > 1 else 0.0,
        sharpe=sharpe_ratio(r, bpy),
        sortino=sortino_ratio(r, bpy),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd < 0 else 0.0,
        hit_rate=float((r > 0).mean()) if n else 0.0,
        profit_factor=pf,
        skew=float(stats.skew(r)) if n > 2 else 0.0,
        kurtosis=float(stats.kurtosis(r, fisher=False)) if n > 3 else 0.0,
        trades=result.trades,
        turnover_annual=float(result.turnover / years) if years > 0 else 0.0,
        psr=probabilistic_sharpe_ratio(r, 0.0, bpy),
        var_95_daily=float(np.percentile(daily.dropna(), 5)) if len(daily.dropna()) > 20 else 0.0,
        worst_bar=float(r.min()) if n else 0.0,
    )


def monte_carlo_drawdown(returns: pd.Series, n_sims: int = 2000,
                         seed: int = 42) -> dict:
    """Reechantillonne l'ordre des trades -> distribution du drawdown max.

    Le drawdown historique est UN tirage. Ce qui compte est la queue.
    """
    r = returns.dropna().to_numpy()
    if r.size < 30:
        return {}
    rng = np.random.default_rng(seed)
    dds = np.empty(n_sims)
    for i in range(n_sims):
        s = rng.permutation(r)
        eq = np.cumprod(1 + s)
        dds[i] = (eq / np.maximum.accumulate(eq) - 1).min()
    return {
        "dd_median": float(np.median(dds)),
        "dd_p95": float(np.percentile(dds, 5)),
        "dd_worst": float(dds.min()),
    }


def summary_table(rows: dict[str, Stats]) -> pd.DataFrame:
    df = pd.DataFrame({k: v.to_dict() for k, v in rows.items()}).T
    cols = ["cagr", "vol_annual", "sharpe", "sortino", "max_drawdown", "calmar",
            "hit_rate", "profit_factor", "trades", "turnover_annual", "psr"]
    return df[cols]
