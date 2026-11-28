"""Jusqu'ou peut-on pousser le carry, et a quel prix ?

Deux leviers distincts, souvent confondus :

  1. la CONCENTRATION (max_weight) : quelle part du capital on met sur un seul
     marche. Avec un plafond de 1/6 et seulement 2 marches eligibles, deux
     tiers du capital dorment. Le remonter ne coute rien en interet -- mais
     concentre le risque de contrepartie.

  2. le LEVIER (target_leverage) : emprunter pour deployer plus que son
     capital. Celui-la n'est PAS gratuit : la jambe spot achetee a credit
     paie un interet de marge (~8 %/an ici), et il rapproche du seuil de
     liquidation.

Le but n'est pas de trouver le rendement maximal mais le meilleur rendement
par unite de risque, en payant honnetement le cout de l'emprunt.

Sortie : reports/leverage_sweep.md
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.config import BARS_PER_YEAR, DATA_RAW, REPORTS
from quantlab.live.carry_engine import CarryConfig, CarryEngine

BPY = BARS_PER_YEAR["1h"]
START = "2021-01-01"
CAPITAL = 10_000.0
BORROW_RATE = 0.08

CONFIGS = [
    # (levier, concentration max, libelle)
    (1.0, 1 / 6, "prudent (actuel)"),
    (1.0, 1 / 3, "capital deploye"),
    (2.0, 1 / 3, "levier 2x"),
    (3.0, 1 / 3, "levier 3x"),
    (4.0, 1 / 3, "levier 4x"),
    (3.0, 0.50, "levier 3x concentre"),
]


def run(lev: float, maxw: float, symbols: list[str]) -> dict:
    cfg = CarryConfig(
        symbols=list(symbols), mode="replay", replay_start=START,
        replay_speed=1e9, then_live=False, top_n=6, entry_threshold=0.03,
        use_ranking=False, target_leverage=lev, max_weight=maxw,
        borrow_rate=BORROW_RATE,
    )
    eng = CarryEngine(cfg)
    eng.load_history()
    asyncio.run(eng.run_replay())

    curve = pd.Series(
        [p["equity"] for p in eng.book.equity_curve],
        index=pd.to_datetime([p["ts"] for p in eng.book.equity_curve],
                             unit="s", utc=True))
    curve = curve[~curve.index.duplicated(keep="last")].sort_index()
    daily = curve.resample("1D").last().dropna()
    r = daily.pct_change().dropna()
    years = len(daily) / 365.0
    total = float(daily.iloc[-1] / daily.iloc[0] - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
    dd = float((daily / daily.cummax() - 1).min())
    sharpe = float(r.mean() / r.std() * np.sqrt(365)) if r.std() else 0.0
    yearly = pd.concat([daily.iloc[:1], daily.resample("YE").last()]).pct_change().dropna()
    st = eng.book.stats(BPY)
    return {
        "levier": lev, "concentration": maxw,
        "cagr": cagr, "mediane_annuelle": float(yearly.median()),
        "pire_annee": float(yearly.min()),
        "sharpe": sharpe, "max_drawdown": dd,
        "calmar": cagr / abs(dd) if dd < 0 else 0.0,
        "funding": st["funding_pnl"], "frais": st["fees_paid"],
        "emprunt": st.get("borrow_cost", 0.0),
        "liquidations": st["liquidations"],
    }


def main() -> None:
    symbols = json.loads((DATA_RAW / "universe.json").read_text())
    rows = []
    for lev, maxw, label in CONFIGS:
        r = run(lev, maxw, symbols)
        r["libelle"] = label
        rows.append(r)
        print(f"  {label:<22} CAGR {r['cagr']*100:>6.2f}%  "
              f"mediane {r['mediane_annuelle']*100:>6.2f}%  "
              f"maxDD {r['max_drawdown']*100:>6.2f}%  "
              f"Calmar {r['calmar']:>5.1f}  "
              f"emprunt {r['emprunt']:>6.0f}  liq {r['liquidations']}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "leverage_sweep.csv", index=False)

    lines = [
        "# Jusqu'ou pousser le carry ?",
        "",
        f"Replay {START} -> aujourd'hui, capital {CAPITAL:,.0f} $, "
        f"seuil d'entree 3 %, selection par seuil seul, "
        f"interet d'emprunt {BORROW_RATE:.0%}/an facture sur la part a credit.",
        "",
        "| configuration | levier | concentration max | CAGR | annee mediane | pire annee | maxDD | Calmar | interets payes | liquidations |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['libelle']} | {r['levier']:.0f}x | {r['concentration']*100:.0f}% | "
            f"{r['cagr']*100:+.2f}% | {r['mediane_annuelle']*100:+.2f}% | "
            f"{r['pire_annee']*100:+.2f}% | {r['max_drawdown']*100:+.2f}% | "
            f"{r['calmar']:.1f} | {r['emprunt']:,.0f} $ | {r['liquidations']} |")

    best = max(rows, key=lambda r: r["calmar"])
    lines += [
        "",
        "**Calmar = rendement / pire chute.** C'est le bon critere ici : il dit "
        "combien de rendement on achete par unite de douleur. Le maximiser, "
        "c'est choisir le levier le mieux paye, pas le plus gros.",
        "",
        f"Meilleur Calmar : **{best['libelle']}** "
        f"({best['cagr']*100:+.2f}%/an pour {best['max_drawdown']*100:.2f}% de chute max).",
        "",
        "## Ce que le tableau ne dit pas",
        "",
        "- Le levier multiplie aussi le **risque de contrepartie** : si la "
        "plateforme fait faillite, on perd le capital ET la dette reste.",
        "- Les interets d'emprunt sont supposes constants. Ils grimpent "
        "justement quand tout le monde veut emprunter, c'est-a-dire quand le "
        "funding est eleve.",
        "- Une annee comme 2021 ne se reproduira pas sur commande.",
        "",
    ]
    (REPORTS / "leverage_sweep.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nrapport : {REPORTS / 'leverage_sweep.md'}")


if __name__ == "__main__":
    main()
