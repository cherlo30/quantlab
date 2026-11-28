"""Phase 1 : strategies baseline SANS machine learning.

Regle du projet : aucun modele ML n'est autorise tant qu'une baseline simple
n'a pas ete battue proprement hors echantillon. Si une regle a 3 parametres
ne trouve rien, un reseau de neurones ne trouvera que du bruit.

Sortie : reports/baselines.md + reports/baselines.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.backtest.costs import FRICTIONLESS, REALISTIC
from quantlab.backtest.engine import align_funding_to_bars, run_backtest
from quantlab.config import BARS_PER_YEAR, REPORTS
from quantlab.data import binance
from quantlab.metrics.performance import (compute_stats, deflated_sharpe_ratio,
                                          monte_carlo_drawdown, sharpe_ratio)
from quantlab.strategies.carry import carry_backtest
from quantlab.strategies.meanrev import ZScoreReversion
from quantlab.strategies.momentum import (BuyHold, DonchianBreakout, EMACross,
                                          TimeSeriesMomentum)
from quantlab.validation.walkforward import degradation_ratio, walk_forward

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
BPY = BARS_PER_YEAR[INTERVAL]
TARGET_VOL = 0.20
MAX_LEV = 1.0
CARRY_THRESHOLDS = (0.0, 0.03, 0.05, 0.10)

STRATS = [EMACross, DonchianBreakout, TimeSeriesMomentum, ZScoreReversion]


def fmt_pct(x) -> str:
    return f"{x * 100:+.1f}%"


def main() -> None:
    df = binance.load_klines(SYMBOL, INTERVAL)
    fund_df = binance.load_funding(SYMBOL)
    fund = align_funding_to_bars(fund_df, df.index)

    print(f"{SYMBOL} {INTERVAL} : {len(df)} barres, "
          f"{df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}")

    # --- Reserve finale : les 18 derniers mois ne sont JAMAIS touches ---------
    holdout_bars = int(1.5 * BPY)
    dev = df.iloc[:-holdout_bars]
    dev_fund = fund.iloc[:-holdout_bars]
    hold = df.iloc[-holdout_bars:]
    print(f"developpement : {dev.index[0]:%Y-%m-%d} -> {dev.index[-1]:%Y-%m-%d} "
          f"({len(dev)} barres)")
    print(f"holdout final : {hold.index[0]:%Y-%m-%d} -> {hold.index[-1]:%Y-%m-%d} "
          f"({len(hold)} barres) -- intouche\n")

    rows = []
    lines = [
        "# Phase 1 - Baselines sans ML",
        "",
        f"Marche : **{SYMBOL}** {INTERVAL} | "
        f"{df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d} | "
        f"{len(df)} barres ({len(df) / BPY:.1f} ans)",
        "",
        f"Cible de volatilite {TARGET_VOL:.0%}, levier max {MAX_LEV}x, "
        "couts realistes (taker 4.5bp + demi-spread 1bp + impact racine, "
        "x2 de pessimisme sur le slippage).",
        "",
        f"Holdout final jamais touche : {hold.index[0]:%Y-%m-%d} -> "
        f"{hold.index[-1]:%Y-%m-%d}.",
        "",
    ]

    # --- Reference buy & hold -------------------------------------------------
    bh = run_backtest(dev, BuyHold().weights(dev), REALISTIC,
                      max_leverage=1.0, bars_per_year=BPY)
    bh_stats = compute_stats(bh, BPY)
    rows.append({"strategie": "buy_hold (ref)", "phase": "dev", **bh_stats.to_dict()})
    print(f"buy&hold dev   : CAGR {fmt_pct(bh_stats.cagr)}  "
          f"Sharpe {bh_stats.sharpe:.2f}  maxDD {fmt_pct(bh_stats.max_drawdown)}")
    lines += [
        "## Reference",
        "",
        f"- buy & hold {SYMBOL} sur la periode de dev : CAGR "
        f"**{fmt_pct(bh_stats.cagr)}**, Sharpe **{bh_stats.sharpe:.2f}**, "
        f"maxDD **{fmt_pct(bh_stats.max_drawdown)}**",
        "",
        "Toute strategie directionnelle doit battre ce Sharpe, pas ce CAGR : "
        "le CAGR s'achete avec du levier, le Sharpe ne s'achete pas.",
        "",
        "## Walk-forward (parametres choisis in-sample uniquement)",
        "",
    ]

    # --- Walk-forward sur chaque famille de strategies ------------------------
    for cls in STRATS:
        print(f"\n--- walk-forward {cls.name} ---")
        wf = walk_forward(dev, cls, funding=dev_fund,
                          train_bars=2 * BPY, test_bars=BPY // 4,
                          embargo_bars=168, cost_model=REALISTIC,
                          target_vol=TARGET_VOL, max_leverage=MAX_LEV,
                          bars_per_year=BPY)
        sr = sharpe_ratio(wf.oos_returns, BPY)
        # n_trials = essais d'un seul ensemble de selection (pas la somme
        # sur tous les folds) : c'est bien parmi ceux-la qu'on a choisi.
        dsr = deflated_sharpe_ratio(wf.oos_returns, wf.trials_per_fold,
                                    wf.fold_trial_sharpes, BPY)
        deg = degradation_ratio(wf.folds)
        total = float(wf.oos_equity.iloc[-1] / 10_000 - 1)
        years = len(wf.oos_returns) / BPY
        cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
        dd = float((wf.oos_equity / wf.oos_equity.cummax() - 1).min())
        mc = monte_carlo_drawdown(wf.oos_returns)

        print(f"  essais testes      : {wf.n_trials} ({wf.trials_per_fold}/fold)")
        print(f"  Sharpe OOS         : {sr:.2f}")
        print(f"  CAGR OOS           : {fmt_pct(cagr)}")
        print(f"  maxDD OOS          : {fmt_pct(dd)}")
        print(f"  DSR                : {dsr:.3f}   "
              f"{'OK' if dsr > 0.95 else 'INSUFFISANT'}")
        print(f"  degradation IS->OOS: {deg:.2f}  "
              f"{'OK' if deg > 0.4 else 'SURAPPRENTISSAGE'}")
        if mc:
            print(f"  DD Monte Carlo p95 : {fmt_pct(mc['dd_p95'])}")

        rows.append({"strategie": cls.name, "phase": "walk-forward OOS",
                     "cagr": cagr, "sharpe": sr, "max_drawdown": dd,
                     "dsr": dsr, "degradation": deg, "n_trials": wf.n_trials,
                     "dd_mc_p95": mc.get("dd_p95", np.nan) if mc else np.nan})

        verdict = "VALIDE" if (sr > 0.5 and dsr > 0.95 and deg > 0.4) else "REJETE"
        lines += [
            f"### {cls.name} - {verdict}",
            "",
            f"- essais : {wf.n_trials} | Sharpe OOS **{sr:.2f}** | "
            f"CAGR OOS {fmt_pct(cagr)} | maxDD {fmt_pct(dd)}",
            f"- DSR {dsr:.3f} ({'valide' if dsr > 0.95 else 'NON valide'}) | "
            f"degradation IS->OOS {deg:.2f}",
        ]
        if mc:
            lines.append(f"- drawdown Monte Carlo p95 {fmt_pct(mc['dd_p95'])} | "
                         f"pire {fmt_pct(mc['dd_worst'])}")
        lines += ["", wf.folds[["test_start", "test_end", "params", "is_sharpe",
                                "oos_sharpe"]].to_markdown(index=False), ""]

    # --- Impact des couts -----------------------------------------------------
    print("\n--- impact des couts (EMACross 48/336) ---")
    strat = EMACross(fast=48, slow=336)
    w = strat.weights(dev, TARGET_VOL, 168, BPY, MAX_LEV)
    r_free = run_backtest(dev, w, FRICTIONLESS, dev_fund,
                          max_leverage=MAX_LEV, bars_per_year=BPY)
    r_real = run_backtest(dev, w, REALISTIC, dev_fund,
                          max_leverage=MAX_LEV, bars_per_year=BPY)
    sf = sharpe_ratio(r_free.returns, BPY)
    srl = sharpe_ratio(r_real.returns, BPY)
    print(f"  Sharpe sans frais : {sf:.2f}")
    print(f"  Sharpe avec frais : {srl:.2f}")
    print(f"  cout annualise    : {fmt_pct(r_real.total_cost_drag)}")
    lines += [
        "## Impact des couts d'execution",
        "",
        f"- Sharpe sans frictions : **{sf:.2f}**",
        f"- Sharpe couts realistes : **{srl:.2f}**",
        f"- ponction annuelle des couts : **{fmt_pct(r_real.total_cost_drag)}**",
        "",
    ]

    # --- Carry / funding arb --------------------------------------------------
    print("\n--- arbitrage de funding (delta neutre) ---")
    lines += [
        "## Arbitrage de funding (long spot / short perp, delta neutre)",
        "",
        "| seuil d'entree | CAGR | Sharpe | maxDD | exposition | trades |",
        "|---|---|---|---|---|---|",
    ]
    for thr in CARRY_THRESHOLDS:
        cb = carry_backtest(dev.index, dev_fund, dev["quote_volume"],
                            entry_threshold_annual=thr, bars_per_year=BPY)
        st = compute_stats(cb, BPY)
        print(f"  seuil {thr:>4.0%} : CAGR {fmt_pct(st.cagr)}  "
              f"Sharpe {st.sharpe:6.2f}  maxDD {fmt_pct(st.max_drawdown)}  "
              f"exposition {cb.position.mean():.0%}")
        rows.append({"strategie": f"carry_funding(seuil={thr:.0%})",
                     "phase": "dev", **st.to_dict()})
        lines.append(f"| {thr:.0%} | {fmt_pct(st.cagr)} | {st.sharpe:.2f} | "
                     f"{fmt_pct(st.max_drawdown)} | {cb.position.mean():.0%} | "
                     f"{st.trades} |")
    lines += [
        "",
        "Note : le risque de contrepartie exchange et le risque de liquidation "
        "de la jambe short ne sont PAS dans ces chiffres.",
        "",
    ]

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "baselines.csv", index=False)
    (REPORTS / "baselines.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nrapports ecrits : {REPORTS / 'baselines.md'}")


if __name__ == "__main__":
    main()
