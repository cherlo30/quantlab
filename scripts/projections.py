"""Que peut-on attendre sur 1 jour, 7 jours, 1 mois, 1 an ?

Une moyenne ne repond pas a la question : ce qui compte est la FOURCHETTE.
On rejoue donc le carry sur l'historique, on en tire la serie des rendements
journaliers reels (funding + base - frais), et on en deduit la distribution
des gains sur chaque horizon.

Methode : fenetres glissantes sur l'historique (pas de simulation parametrique,
pas d'hypothese de loi normale -- les rendements financiers n'en suivent pas).

Sortie : reports/projections.md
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
HORIZONS = {"1 jour": 1, "7 jours": 7, "1 mois": 30, "1 an": 365}


def rolling_window_returns(daily: pd.Series, days: int) -> np.ndarray:
    """Rendements sur toutes les fenetres glissantes de `days` jours."""
    if len(daily) < days + 1:
        return np.array([])
    growth = (1 + daily).cumprod()
    g = growth.to_numpy()
    return g[days:] / g[:-days] - 1.0


def main() -> None:
    symbols = json.loads((DATA_RAW / "universe.json").read_text())
    cfg = CarryConfig(symbols=symbols, mode="replay", replay_start=START,
                      replay_speed=1e9, then_live=False, top_n=6,
                      entry_threshold=0.03, target_leverage=1.0)
    eng = CarryEngine(cfg)
    eng.load_history()
    asyncio.run(eng.run_replay())

    curve = pd.Series(
        [p["equity"] for p in eng.book.equity_curve],
        index=pd.to_datetime([p["ts"] for p in eng.book.equity_curve],
                             unit="s", utc=True))
    curve = curve[~curve.index.duplicated(keep="last")].sort_index()
    daily_eq = curve.resample("1D").last().dropna()
    daily = daily_eq.pct_change().dropna()

    years = len(daily) / 365.0
    total = float(daily_eq.iloc[-1] / daily_eq.iloc[0] - 1)
    cagr = (1 + total) ** (1 / years) - 1
    vol = float(daily.std() * np.sqrt(365))
    sharpe = float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() else 0.0
    dd = float((daily_eq / daily_eq.cummax() - 1).min())
    expo = float(np.mean([1.0 if p["gross"] > 0 else 0.0
                          for p in eng.book.equity_curve]))

    print(f"\nbase de mesure : {daily_eq.index[0]:%Y-%m-%d} -> "
          f"{daily_eq.index[-1]:%Y-%m-%d} ({years:.1f} ans)")
    print(f"  CAGR {cagr*100:+.2f}%  |  volatilite {vol*100:.1f}%  |  "
          f"Sharpe {sharpe:.2f}  |  maxDD {dd*100:+.2f}%  |  "
          f"expose {expo*100:.0f}% du temps\n")

    lines = [
        "# Que peut-on attendre, concretement ?",
        "",
        f"Base de mesure : replay du carry sur **{daily_eq.index[0]:%Y-%m-%d} -> "
        f"{daily_eq.index[-1]:%Y-%m-%d}** ({years:.1f} ans), capital "
        f"{CAPITAL:,.0f} $, base et frais reels inclus.",
        "",
        f"- rendement annualise mesure : **{cagr*100:+.2f}%**",
        f"- volatilite : {vol*100:.1f}% | Sharpe {sharpe:.2f} | "
        f"pire chute : **{dd*100:+.2f}%**",
        f"- expose au marche {expo*100:.0f}% du temps (le reste en cash)",
        "",
        "## Fourchette de resultats par horizon",
        "",
        "Toutes les fenetres glissantes de l'historique, pas une moyenne.",
        "",
        "| horizon | pire cas | mauvais (10%) | median | bon (90%) | meilleur cas | perte possible |",
        "|---|---|---|---|---|---|---|",
    ]

    for label, days in HORIZONS.items():
        r = rolling_window_returns(daily, days)
        if r.size < 10:
            lines.append(f"| {label} | historique trop court | | | | | |")
            continue
        p = {q: float(np.percentile(r, q)) for q in (0, 10, 50, 90, 100)}
        loss = float((r < 0).mean())
        fmt = lambda v: f"{v*CAPITAL:+,.0f} $ ({v*100:+.2f}%)"
        lines.append(
            f"| **{label}** | {fmt(p[0])} | {fmt(p[10])} | **{fmt(p[50])}** | "
            f"{fmt(p[90])} | {fmt(p[100])} | {loss*100:.0f}% du temps |")
        print(f"  {label:<8} median {p[50]*CAPITAL:+8.2f} $   "
              f"fourchette [{p[10]*CAPITAL:+8.2f} ; {p[90]*CAPITAL:+8.2f}]   "
              f"perte {loss*100:.0f}% du temps")

    # --- Rendement annee par annee -------------------------------------------
    # Un CAGR peut etre porte par une seule annee exceptionnelle. L'annee
    # calendaire est le chiffre le plus parlant, et le plus difficile a
    # enjoliver.
    yearly = daily_eq.resample("YE").last()
    yearly = pd.concat([daily_eq.iloc[:1], yearly]).pct_change().dropna()
    lines += ["", "## Annee par annee", "",
              "| annee | rendement | gain sur 10 000 $ |", "|---|---|---|"]
    print("\n  rendement par annee calendaire :")
    for ts, v in yearly.items():
        lines.append(f"| {ts:%Y} | {v*100:+.2f}% | {v*CAPITAL:+,.0f} $ |")
        print(f"    {ts:%Y} : {v*100:+7.2f}%   ({v*CAPITAL:+8.0f} $)")
    med_y = float(yearly.median())
    lines += ["",
              f"Annee **mediane : {med_y*100:+.2f}%**, a comparer au CAGR de "
              f"{cagr*100:+.2f}%. L'ecart entre les deux mesure a quel point le "
              f"resultat depend d'une poignee de bonnes periodes.",
              ""]
    print(f"\n    mediane {med_y*100:+.2f}%  vs  CAGR {cagr*100:+.2f}%")

    lines += [
        "",
        "## Comment lire ce tableau",
        "",
        "- **median** : la moitie des periodes font mieux, la moitie font moins bien.",
        "- **mauvais (10%)** : une periode sur dix fait pire que cela.",
        "- **perte possible** : la proportion de periodes qui finissent dans le rouge.",
        "",
        "Sur un jour, le resultat est quasiment du bruit : le funding ne tombe "
        "que trois fois, et la base bouge davantage que lui. Il faut plusieurs "
        "semaines pour que le funding domine le bruit. C'est la raison d'etre "
        "de la colonne \"perte possible\" : elle montre a partir de quel "
        "horizon la strategie devient fiable.",
        "",
        "## Ce que ces chiffres ne contiennent pas",
        "",
        "- le risque de faillite de la plateforme (FTX) : non diversifiable, absent de tout backtest",
        "- un regime de funding durablement negatif plus severe que ceux observes",
        "- une panne technique prolongee du bot",
        "- les impots",
        "",
    ]
    (REPORTS / "projections.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nrapport : {REPORTS / 'projections.md'}")


if __name__ == "__main__":
    main()
