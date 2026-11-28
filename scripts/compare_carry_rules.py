"""Classement sur 12 mois, ou seuil de funding seul ? On mesure.

Deux regles de selection du panier de carry :

  A. classement 12 mois + seuil  -- on privilegie la REGULARITE passee
  B. seuil seul                  -- on prend simplement ce qui paie le plus
                                    maintenant

Les deux sont defendables a l'oral. Une seule survit aux chiffres. Le test
tourne sur la periode de DEVELOPPEMENT uniquement ; le holdout reste intact.

Sortie : reports/carry_rules.md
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
START = "2021-01-01"          # periode de developpement
END_HOLDOUT = "2025-05-29"    # on s'arrete avant le holdout
THRESHOLDS = (0.03, 0.05, 0.10)
TOP_N = 6


def run(use_ranking: bool, threshold: float, symbols: list[str]) -> dict:
    cfg = CarryConfig(
        symbols=list(symbols), mode="replay", replay_start=START,
        replay_speed=1e9, then_live=False, top_n=TOP_N,
        entry_threshold=threshold, use_ranking=use_ranking,
        target_leverage=1.0,
    )
    eng = CarryEngine(cfg)
    eng.load_history()

    # on coupe l'historique de funding avant le holdout : la regle ne doit
    # rien voir de la periode reservee
    cut = pd.Timestamp(END_HOLDOUT, tz="UTC")
    eng._funding_hist = {s: v[v.index <= cut]
                         for s, v in eng._funding_hist.items()}
    asyncio.run(eng.run_replay())

    st = eng.book.stats(BPY)
    curve = [p["equity"] for p in eng.book.equity_curve]
    years = len(curve) / BPY if curve else 0.0
    total = st["total_return"]
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
    closed = [t for t in eng.book.trades if t.action == "CLOSE"]
    expo = np.mean([1.0 if p["gross"] > 0 else 0.0
                    for p in eng.book.equity_curve]) if eng.book.equity_curve else 0.0
    return {
        "regle": "classement 12 m" if use_ranking else "seuil seul",
        "seuil": threshold,
        "cagr": cagr,
        "sharpe": st["sharpe"],
        "max_drawdown": st["max_drawdown"],
        "funding": st["funding_pnl"],
        "basis_pnl": st["basis_pnl"],
        "fees": st["fees_paid"],
        "trades": len(closed),
        "liquidations": st["liquidations"],
        "exposition": float(expo),
        "annees": round(years, 2),
    }


def main() -> None:
    symbols = json.loads((DATA_RAW / "universe.json").read_text())
    rows = []
    for thr in THRESHOLDS:
        for ranking in (True, False):
            r = run(ranking, thr, symbols)
            rows.append(r)
            print(f"  {r['regle']:<16} seuil {thr:>4.0%} : "
                  f"CAGR {r['cagr']*100:>6.2f}%  Sharpe {r['sharpe']:>5.2f}  "
                  f"maxDD {r['max_drawdown']*100:>6.2f}%  "
                  f"trades {r['trades']:>3}  expo {r['exposition']:>4.0%}  "
                  f"frais {r['fees']:>7.0f}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "carry_rules.csv", index=False)

    lines = [
        "# Classement 12 mois ou seuil seul ?",
        "",
        f"Periode de developpement {START} -> {END_HOLDOUT}, holdout intact.",
        f"Panier de {TOP_N} marches max, levier 1.0x, base et marge modelisees.",
        "",
        "| regle | seuil | CAGR | Sharpe | maxDD | trades | exposition | frais | liquidations |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['regle']} | {r['seuil']:.0%} | {r['cagr']*100:+.2f}% | "
            f"{r['sharpe']:.2f} | {r['max_drawdown']*100:+.2f}% | {r['trades']} | "
            f"{r['exposition']:.0%} | {r['fees']:.0f} | {r['liquidations']} |")
    lines.append("")

    best = max(rows, key=lambda r: r["sharpe"])
    lines += [
        f"**Meilleur Sharpe : {best['regle']} au seuil {best['seuil']:.0%}** "
        f"(Sharpe {best['sharpe']:.2f}, CAGR {best['cagr']*100:+.2f}%, "
        f"maxDD {best['max_drawdown']*100:+.2f}%).",
        "",
        "Attention a ne pas sur-interpreter : 6 configurations testees, c'est "
        "peu, mais ce sont 6 essais de plus a declarer. Un ecart de Sharpe "
        "inferieur a ~0.3 entre deux regles n'est pas exploitable.",
        "",
    ]
    (REPORTS / "carry_rules.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nrapport : {REPORTS / 'carry_rules.md'}")


if __name__ == "__main__":
    main()
