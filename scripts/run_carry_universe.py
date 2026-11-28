"""Carry de funding sur tout l'univers, et non plus sur BTC seul.

Le carry est le seul edge valide de la phase 1. La question ici est de savoir
s'il se diversifie : un panier de carries sur des marches dont les cycles de
funding ne sont pas synchrones vaut mieux qu'un carry unique, meme si les prix
sous-jacents sont correles (ce sont les funding rates qui comptent, pas les prix).

Sortie : reports/carry_universe.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.config import BARS_PER_YEAR, REPORTS
from quantlab.data.panels import load_panels
from quantlab.metrics.performance import compute_stats, sharpe_ratio
from quantlab.strategies.carry import carry_backtest

INTERVAL = "1h"
BPY = BARS_PER_YEAR[INTERVAL]
PAYMENTS_PER_YEAR = 3 * 365
ENTRY_THRESHOLD = 0.10
HOLDOUT_YEARS = 1.5


def fmt(x) -> str:
    return f"{x * 100:+.1f}%"


def main() -> None:
    panels = load_panels(interval=INTERVAL)
    n = len(panels.index)
    dev = panels.slice(0, n - int(HOLDOUT_YEARS * BPY))
    print(f"univers : {len(dev.symbols)} marches | "
          f"{dev.index[0]:%Y-%m-%d} -> {dev.index[-1]:%Y-%m-%d}\n")

    per_asset, returns = {}, {}
    rows = []
    print(f"--- carry par marche (seuil d'entree {ENTRY_THRESHOLD:.0%}) ---")
    for sym in dev.symbols:
        f = dev.funding[sym]
        if (f != 0).sum() < 500:
            continue
        mean_ann = float(f[f != 0].mean() * PAYMENTS_PER_YEAR)
        cb = carry_backtest(dev.index, f, dev.dollar_volume[sym],
                            entry_threshold_annual=ENTRY_THRESHOLD,
                            bars_per_year=BPY)
        st = compute_stats(cb, BPY)
        per_asset[sym] = cb
        returns[sym] = cb.returns
        rows.append({"symbole": sym, "funding_moyen_annualise": mean_ann,
                     "cagr": st.cagr, "sharpe": st.sharpe,
                     "max_drawdown": st.max_drawdown,
                     "exposition": float(cb.position.mean())})
        print(f"  {sym:<12} funding {mean_ann*100:>+6.1f}%/an | "
              f"CAGR {fmt(st.cagr)} | Sharpe {st.sharpe:>6.2f} | "
              f"maxDD {fmt(st.max_drawdown)} | expo {cb.position.mean():.0%}")

    df = pd.DataFrame(rows).sort_values("cagr", ascending=False)
    ret_panel = pd.DataFrame(returns)

    # --- Panier equipondere ---------------------------------------------------
    viable = df[df["cagr"] > 0.02]["symbole"].tolist()
    print(f"\n--- panier equipondere sur {len(viable)} marches viables (CAGR > 2%) ---")
    basket = ret_panel[viable].mean(axis=1)
    eq = (1 + basket).cumprod() * 10_000
    years = len(basket) / BPY
    total = float(eq.iloc[-1] / 10_000 - 1)
    cagr = (1 + total) ** (1 / years) - 1
    dd = float((eq / eq.cummax() - 1).min())
    sr = sharpe_ratio(basket, BPY)
    print(f"  CAGR   {fmt(cagr)}")
    print(f"  Sharpe {sr:.2f}")
    print(f"  maxDD  {fmt(dd)}")

    # correlation des RENDEMENTS DE CARRY (pas des prix)
    daily = (1 + ret_panel[viable]).resample("1D").prod() - 1
    corr = daily.corr()
    k = corr.shape[0]
    off = corr.to_numpy()[~np.eye(k, dtype=bool)]
    rho = float(np.nanmean(off))
    n_eff = k / (1 + (k - 1) * rho) if (1 + (k - 1) * rho) > 0 else 1.0
    print(f"\n  correlation moyenne des carries : {rho:.2f}")
    print(f"  paris independants equivalents  : {n_eff:.1f} pour {k} marches")

    # --- Panier selectionne par qualite, en glissant (sans regarder le futur) ---
    print()
    print("--- panier top-N, selection glissante trimestrielle ---")
    rebal = pd.date_range(dev.index[0], dev.index[-1], freq="QE", tz="UTC")
    lookback = pd.Timedelta(days=365)
    topn_rows = []
    for top_n in (4, 6, 8, 12):
        sel_ret = pd.Series(0.0, index=ret_panel.index)
        held_log = []
        for i, t in enumerate(rebal):
            t_next = rebal[i + 1] if i + 1 < len(rebal) else dev.index[-1]
            past = ret_panel.loc[(ret_panel.index > t - lookback) & (ret_panel.index <= t)]
            if len(past) < BPY // 2:
                continue
            # classement sur le carry realise des 12 derniers mois UNIQUEMENT
            score = past.mean() / past.std().replace(0, np.nan)
            chosen = score.dropna().sort_values(ascending=False).head(top_n).index.tolist()
            if not chosen:
                continue
            window = (ret_panel.index > t) & (ret_panel.index <= t_next)
            sel_ret.loc[window] = ret_panel.loc[window, chosen].mean(axis=1)
            held_log.append((t, chosen))
        sel_ret = sel_ret.loc[sel_ret.index > rebal[0]]
        eq_s = (1 + sel_ret).cumprod() * 10_000
        yrs = len(sel_ret) / BPY
        tot = float(eq_s.iloc[-1] / 10_000 - 1)
        cg = (1 + tot) ** (1 / yrs) - 1 if yrs > 0 else 0.0
        d = float((eq_s / eq_s.cummax() - 1).min())
        print(f"  top {top_n:>2} : CAGR {fmt(cg)} | Sharpe {sharpe_ratio(sel_ret, BPY):>5.2f} | "
              f"maxDD {fmt(d)}")
        topn_rows.append((top_n, cg, sharpe_ratio(sel_ret, BPY), d,
                          held_log[-1][1] if held_log else []))

    lines = [
        "# Carry de funding sur l'univers complet",
        "",
        f"Periode de developpement : {dev.index[0]:%Y-%m-%d} -> {dev.index[-1]:%Y-%m-%d} "
        f"| seuil d'entree {ENTRY_THRESHOLD:.0%} annualise",
        "",
        "## Carry marche par marche",
        "",
        "| marche | funding moyen | CAGR | Sharpe | maxDD | exposition |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(f"| {r['symbole']} | {r['funding_moyen_annualise']*100:+.1f}%/an | "
                     f"{fmt(r['cagr'])} | {r['sharpe']:.2f} | "
                     f"{fmt(r['max_drawdown'])} | {r['exposition']:.0%} |")
    lines += [
        "",
        f"## Panier equipondere ({len(viable)} marches viables)",
        "",
        f"- CAGR **{fmt(cagr)}** | Sharpe **{sr:.2f}** | maxDD **{fmt(dd)}**",
        f"- correlation moyenne des rendements de carry : **{rho:.2f}**",
        f"- paris independants equivalents : **{n_eff:.1f}** pour {k} marches",
        "",
        "## Panier top-N, selection glissante trimestrielle",
        "",
        "Classement sur le carry realise des 12 mois precedents uniquement, "
        "reselection chaque trimestre. Aucune information future n'entre dans le choix.",
        "",
        "| taille du panier | CAGR | Sharpe | maxDD |",
        "|---|---|---|---|",
    ] + [f"| top {t} | {fmt(c)} | {sh:.2f} | {fmt(d)} |" for t, c, sh, d, _ in topn_rows] + [
        "",
        f"Dernier panier selectionne (top {topn_rows[-1][0]}) : "
        + ", ".join(topn_rows[-1][4]) if topn_rows else "",
        "",
        "Rappel : ces Sharpe sont surevalues parce que le modele ignore le risque "
        "de base a l'entree/sortie, la liquidation de la jambe short et le risque "
        "de contrepartie exchange. Diviser par 2 a 3 pour une estimation reelle.",
        "",
    ]
    (REPORTS / "carry_universe.md").write_text("\n".join(lines), encoding="utf-8")
    df.to_csv(REPORTS / "carry_universe.csv", index=False)
    print(f"\nrapport ecrit : {REPORTS / 'carry_universe.md'}")


if __name__ == "__main__":
    main()
