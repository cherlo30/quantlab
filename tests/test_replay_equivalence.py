"""Verifie que le precalcul des poids en mode replay est EXACTEMENT equivalent
au recalcul barre par barre.

Le mode replay calcule les poids de toute la fenetre d'un coup, pour des
raisons de vitesse. Cela n'est legitime que si chaque operation de
compute_portfolio_weights est causale : la valeur a la barre t ne doit dependre
que de l'information disponible a t. Si une seule operation regardait vers
l'avant, le replay afficherait des resultats impossibles a reproduire en live.

Ce test reconstruit les poids en fenetre expansive (ce que fait le live) et les
compare au calcul global (ce que fait le replay). Toute divergence revele une
fuite de donnees.

    python tests/test_replay_equivalence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.config import BARS_PER_YEAR
from quantlab.data.panels import load_panels
from quantlab.strategies.momentum import EMACross, TimeSeriesMomentum
from quantlab.validation.wf_portfolio import Panels, compute_portfolio_weights

BPY = BARS_PER_YEAR["1h"]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "XRPUSDT"]
WINDOW = 3_000
CHECK_LAST = 40
TOL = 1e-10


def slice_panels(p: Panels, a: int, b: int) -> Panels:
    return Panels(p.open.iloc[a:b], p.high.iloc[a:b], p.low.iloc[a:b],
                  p.close.iloc[a:b], p.dollar_volume.iloc[a:b],
                  p.funding.iloc[a:b])


def check(strategy) -> tuple[bool, float]:
    panels = load_panels(SYMBOLS, "1h")
    n = len(panels.index)
    win = slice_panels(panels, n - WINDOW, n)

    # ce que fait le REPLAY : un seul calcul sur toute la fenetre
    w_all = compute_portfolio_weights(win, strategy, bars_per_year=BPY)

    # ce que fait le LIVE : un calcul par barre, sur l'historique disponible
    worst = 0.0
    for k in range(CHECK_LAST, 0, -1):
        sub = slice_panels(win, 0, WINDOW - k + 1)
        w_step = compute_portfolio_weights(sub, strategy, bars_per_year=BPY)
        a = w_step.iloc[-1]
        b = w_all.iloc[WINDOW - k]
        diff = float(np.nanmax(np.abs(a.to_numpy() - b.to_numpy())))
        worst = max(worst, diff)
    return worst <= TOL, worst


def main() -> None:
    ok_all = True
    for strat in (EMACross(fast=96, slow=720, smooth=1.0),
                  TimeSeriesMomentum(lookback=720, smooth=24)):
        ok, worst = check(strat)
        ok_all &= ok
        status = "OK  " if ok else "ECHEC"
        print(f"  [{status}] {strat!r:<50} ecart max {worst:.3e}")
    if ok_all:
        print("\nequivalence replay/live verifiee : aucune fuite de donnees "
              "dans le calcul des poids.")
    else:
        print("\nDIVERGENCE : le precalcul du replay n'est pas causal.")
        sys.exit(1)


if __name__ == "__main__":
    main()
