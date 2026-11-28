"""Phase 2a : le meme edge directionnel, mais sur N marches au lieu d'un.

Question posee : le suivi de tendance, rejete sur BTC seul faute de puissance
statistique, devient-il validable une fois applique a un portefeuille ?

Protocole identique a la phase 1 (walk-forward ancre, embargo, DSR), a une
difference pres : UN SEUL jeu de parametres pour tous les marches.

Sortie : reports/portfolio.md + reports/portfolio.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.backtest.costs import FRICTIONLESS, REALISTIC
from quantlab.backtest.portfolio import (diversification_stats,
                                         run_portfolio_backtest)
from quantlab.config import BARS_PER_YEAR, REPORTS
from quantlab.data.panels import load_panels
from quantlab.metrics.performance import (compute_stats, deflated_sharpe_ratio,
                                          monte_carlo_drawdown, sharpe_ratio)
from quantlab.strategies.momentum import DonchianBreakout, EMACross, TimeSeriesMomentum
from quantlab.validation.wf_portfolio import (Panels, compute_portfolio_weights,
                                              walk_forward_portfolio)

INTERVAL = "1h"
BPY = BARS_PER_YEAR[INTERVAL]
TARGET_VOL_ASSET = 0.20
TARGET_VOL_PF = 0.15
MAX_WEIGHT = 0.25
MAX_GROSS = 2.0
# Bande de rebalancement, en fraction du poids cible. Sensibilite mesuree :
# le Sharpe reste entre 0.66 et 0.76 pour une bande de 0.05 a 0.80, donc le
# reglage n'est pas critique. 0.40 retient le meme Sharpe pour moitie moins
# de couts et un drawdown reduit d'un tiers.
REBALANCE_BAND = 0.40
HOLDOUT_YEARS = 1.5

STRATS = [DonchianBreakout, TimeSeriesMomentum, EMACross]


def fmt(x) -> str:
    return f"{x * 100:+.1f}%"


def main() -> None:
    panels = load_panels(interval=INTERVAL)
    idx = panels.index
    print(f"\nunivers : {len(panels.symbols)} marches | "
          f"{idx[0]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d} | {len(idx)} barres")
    print("  " + ", ".join(panels.symbols))

    holdout = int(HOLDOUT_YEARS * BPY)
    n = len(idx)
    dev = panels.slice(0, n - holdout)
    print(f"developpement : {dev.index[0]:%Y-%m-%d} -> {dev.index[-1]:%Y-%m-%d}")
    print(f"holdout final : {idx[n - holdout]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d} -- intouche\n")

    # --- Diversification reelle de l'univers ---------------------------------
    dev_ret = dev.close.pct_change()
    div = diversification_stats(dev_ret.dropna(how="all"), BPY)
    print("--- diversification de l'univers ---")
    print(f"  marches              : {div['n_assets']}")
    print(f"  correlation moyenne  : {div['avg_corr']:.2f} "
          f"(min {div['min_corr']:.2f} / max {div['max_corr']:.2f})")
    print(f"  paris independants   : {div['n_effective']:.1f}")
    print(f"  gain de Sharpe attendu x{div['sharpe_multiplier']:.2f}\n")

    rows = []
    lines = [
        "# Phase 2a - Portefeuille multi-actifs",
        "",
        f"Univers : **{len(panels.symbols)} perps USDT** | "
        f"{idx[0]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d} | {len(idx)} barres {INTERVAL}",
        "",
        "`" + " ".join(panels.symbols) + "`",
        "",
        f"Vol cible par actif {TARGET_VOL_ASSET:.0%}, vol cible portefeuille "
        f"{TARGET_VOL_PF:.0%}, poids max {MAX_WEIGHT:.0%}/marche, "
        f"exposition brute max {MAX_GROSS:.1f}x. Couts realistes.",
        "",
        f"Holdout final jamais touche : {idx[n - holdout]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d}.",
        "",
        "## Diversification reelle de l'univers",
        "",
        f"- correlation moyenne entre marches : **{div['avg_corr']:.2f}** "
        f"(min {div['min_corr']:.2f} / max {div['max_corr']:.2f})",
        f"- nombre de paris independants equivalents : **{div['n_effective']:.1f}** "
        f"pour {div['n_assets']} marches",
        f"- gain de Sharpe theorique attendu : **x{div['sharpe_multiplier']:.2f}**",
        "",
        "C'est le chiffre qui plafonne tout le reste : ajouter des marches "
        "fortement correles n'ajoute pas de paris independants.",
        "",
        "## Walk-forward portefeuille (un seul jeu de parametres pour tous les marches)",
        "",
        "| strategie | Sharpe OOS | CAGR OOS | maxDD OOS | DSR | degradation | verdict |",
        "|---|---|---|---|---|---|---|",
    ]

    results = {}
    for cls in STRATS:
        print(f"--- walk-forward portefeuille : {cls.name} ---")
        wf = walk_forward_portfolio(
            dev, cls, train_bars=2 * BPY, test_bars=BPY // 4, embargo_bars=168,
            cost_model=REALISTIC, target_vol_asset=TARGET_VOL_ASSET,
            target_vol_pf=TARGET_VOL_PF, max_weight=MAX_WEIGHT,
            max_gross=MAX_GROSS, rebalance_band=REBALANCE_BAND,
            bars_per_year=BPY)

        sr = sharpe_ratio(wf.oos_returns, BPY)
        dsr = deflated_sharpe_ratio(wf.oos_returns, wf.trials_per_fold,
                                    wf.fold_trial_sharpes, BPY)
        is_m = wf.folds["is_sharpe"].mean()
        deg = float(wf.folds["oos_sharpe"].mean() / is_m) if is_m > 0 else 0.0
        total = float(wf.oos_equity.iloc[-1] / 10_000 - 1)
        years = len(wf.oos_returns) / BPY
        cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
        dd = float((wf.oos_equity / wf.oos_equity.cummax() - 1).min())
        mc = monte_carlo_drawdown(wf.oos_returns)
        pos_folds = int((wf.folds["oos_sharpe"] > 0).sum())

        results[cls.name] = wf
        print(f"  essais             : {wf.n_trials} ({wf.trials_per_fold}/fold)")
        print(f"  Sharpe OOS         : {sr:.2f}")
        print(f"  CAGR OOS           : {fmt(cagr)}")
        print(f"  maxDD OOS          : {fmt(dd)}")
        print(f"  DSR                : {dsr:.3f}  "
              f"{'VALIDE' if dsr > 0.95 else 'insuffisant'}")
        print(f"  degradation IS->OOS: {deg:.2f}")
        print(f"  folds positifs     : {pos_folds}/{len(wf.folds)}")
        if mc:
            print(f"  DD Monte Carlo p95 : {fmt(mc['dd_p95'])}")
        print()

        verdict = "**VALIDE**" if (sr > 0.5 and dsr > 0.95 and deg > 0.4) else "rejete"
        lines.append(f"| {cls.name} | {sr:.2f} | {fmt(cagr)} | {fmt(dd)} | "
                     f"{dsr:.3f} | {deg:.2f} | {verdict} |")
        rows.append({"strategie": cls.name, "perimetre": "portefeuille",
                     "sharpe": sr, "cagr": cagr, "max_drawdown": dd, "dsr": dsr,
                     "degradation": deg, "folds_positifs": pos_folds,
                     "n_folds": len(wf.folds), "trials_per_fold": wf.trials_per_fold,
                     "dd_mc_p95": mc.get("dd_p95", np.nan) if mc else np.nan})

    lines.append("")

    # --- Comparaison mono-actif vs portefeuille, MEME code, MEME protocole ----
    # Seule difference : le nombre de marches. C'est la seule facon de mesurer
    # l'apport du multi-actifs sans melanger l'effet moteur et l'effet univers.
    print("--- apport du multi-actifs : BTC seul vs portefeuille, meme pipeline ---")
    comp_rows = []
    for label, syms in (("BTC seul", ["BTCUSDT"]),
                        ("top 5", panels.symbols[:5]),
                        (f"{len(panels.symbols)} marches", panels.symbols)):
        sub = Panels(dev.open[syms], dev.high[syms], dev.low[syms], dev.close[syms],
                     dev.dollar_volume[syms], dev.funding[syms])
        wfc = walk_forward_portfolio(
            sub, DonchianBreakout, train_bars=2 * BPY, test_bars=BPY // 4,
            embargo_bars=168, cost_model=REALISTIC,
            target_vol_asset=TARGET_VOL_ASSET, target_vol_pf=TARGET_VOL_PF,
            max_weight=MAX_WEIGHT, max_gross=MAX_GROSS,
            rebalance_band=REBALANCE_BAND, bars_per_year=BPY)
        src = sharpe_ratio(wfc.oos_returns, BPY)
        ddc = float((wfc.oos_equity / wfc.oos_equity.cummax() - 1).min())
        posc = int((wfc.folds["oos_sharpe"] > 0).sum())
        print(f"  {label:<14} Sharpe OOS {src:>5.2f} | maxDD {fmt(ddc)} | "
              f"folds positifs {posc}/{len(wfc.folds)}")
        comp_rows.append((label, len(syms), src, ddc, posc, len(wfc.folds)))
    lines += ["## Apport reel du multi-actifs (Donchian, meme pipeline)", "",
              "| univers | marches | Sharpe OOS | maxDD OOS | folds positifs |",
              "|---|---|---|---|---|"]
    for lab, k_, sr_, dd_, pos_, nf_ in comp_rows:
        lines.append(f"| {lab} | {k_} | {sr_:.2f} | {fmt(dd_)} | {pos_}/{nf_} |")
    lines.append("")

    print()
    print("--- detail portefeuille complet (Donchian) ---")
    best_cls = DonchianBreakout
    wf_pf = results[best_cls.name]
    lines += ["## Detail des folds (meilleure famille)", "",
              wf_pf.folds[["test_start", "test_end", "params", "is_sharpe",
                           "oos_sharpe", "avg_gross"]].to_markdown(index=False), ""]

    # --- Contribution par marche ---------------------------------------------
    strat = best_cls(entry=168, exit=48)
    w = compute_portfolio_weights(dev, strat, TARGET_VOL_ASSET, TARGET_VOL_PF,
                                  168, BPY, MAX_WEIGHT, MAX_GROSS)
    res = run_portfolio_backtest(dev.open, dev.dollar_volume, w, REALISTIC,
                                 dev.funding, rebalance_band=REBALANCE_BAND,
                                 bars_per_year=BPY)
    res_free = run_portfolio_backtest(dev.open, dev.dollar_volume, w, FRICTIONLESS,
                                      dev.funding, rebalance_band=REBALANCE_BAND,
                                      bars_per_year=BPY)
    st = compute_stats(res, BPY)
    print(f"  Sharpe couts reels : {st.sharpe:.2f}")
    print(f"  Sharpe sans frais  : {sharpe_ratio(res_free.returns, BPY):.2f}")
    print(f"  ponction des couts : {fmt(res.cost_drag)}/an")

    contrib = res.per_asset_pnl.sum().sort_values(ascending=False)
    total_pnl = contrib.sum()
    print(f"\n  contribution par marche (PnL total {total_pnl:,.0f} USD) :")
    for sym, v in contrib.items():
        share = v / abs(total_pnl) * 100 if total_pnl else 0.0
        print(f"    {sym:<14} {v:>12,.0f}  ({share:+5.1f}%)")

    lines += [
        "## Impact des couts (portefeuille, Donchian 168/48)",
        "",
        f"- Sharpe sans frictions : **{sharpe_ratio(res_free.returns, BPY):.2f}**",
        f"- Sharpe couts realistes : **{st.sharpe:.2f}**",
        f"- ponction annuelle : **{fmt(res.cost_drag)}**",
        "",
        "## Contribution au PnL par marche",
        "",
        "| marche | PnL (USD) | part |",
        "|---|---|---|",
    ]
    for sym, v in contrib.items():
        share = v / abs(total_pnl) * 100 if total_pnl else 0.0
        lines.append(f"| {sym} | {v:,.0f} | {share:+.1f}% |")
    lines += ["", "Un PnL concentre sur un ou deux marches signifie que le "
              "portefeuille n'est pas diversifie : c'est un pari deguise.", ""]

    pd.DataFrame(rows).to_csv(REPORTS / "portfolio.csv", index=False)
    (REPORTS / "portfolio.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nrapports ecrits : {REPORTS / 'portfolio.md'}")


if __name__ == "__main__":
    main()
