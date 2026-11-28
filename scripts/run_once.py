"""Une passe du robot de carry. Conçu pour tourner dans GitHub Actions.

    python scripts/run_once.py

Lit l'état dans state/, décide, réécrit l'état, régénère docs/index.html
et ajoute une ligne à state/history.csv.

Aucune clé API : endpoints publics Binance, broker papier.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.live.carry_engine import CarryConfig
from quantlab.live.oneshot import run_once
from quantlab.live.report import append_history, render_static

STATE = ROOT / "state" / "carry_state.json"
HISTORY = ROOT / "state" / "history.csv"
PAGE = ROOT / "docs" / "index.html"
UNIVERSE = ROOT / "config" / "universe.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=10_000.0)
    ap.add_argument("--top-n", type=int, default=6)
    ap.add_argument("--entry", type=float, default=0.03)
    ap.add_argument("--leverage", type=float, default=1.0)
    ap.add_argument("--max-weight", type=float, default=0.0)
    ap.add_argument("--no-ranking", action="store_true", default=True)
    ap.add_argument("--venue", default="auto",
                    choices=["auto", "binance", "okx", "bybit"],
                    help="place de marche ; auto = binance, sinon okx, sinon bybit")
    args = ap.parse_args()

    symbols = json.loads(UNIVERSE.read_text(encoding="utf-8"))
    cfg = CarryConfig(
        symbols=symbols, initial_equity=args.equity, top_n=args.top_n,
        entry_threshold=args.entry, target_leverage=args.leverage,
        max_weight=args.max_weight, use_ranking=not args.no_ranking,
        mode="live",
    )

    snap = run_once(cfg, STATE, venue_pref=args.venue)
    st = snap["stats"]

    render_static(snap, PAGE)
    append_history(snap, HISTORY)

    print(f"passe terminee | equity {st['equity']:,.2f} "
          f"({st['total_return']*100:+.2f}%)")
    print(f"  carries ouverts : {st['open_positions']} | "
          f"exposition nette {st['net_exposure']:+.2f} | "
          f"levier {st['leverage']:.2f}x")
    print(f"  funding cumule {st['funding_pnl']:+.2f} | "
          f"base {st['basis_pnl']:+.2f} | frais {st['fees_paid']:.2f}")
    if snap.get("funding_paid_this_run"):
        print(f"  funding encaisse ce tour : "
              f"{', '.join(snap['funding_paid_this_run'])}")
    if snap["carry"].get("bad_basis"):
        print(f"  ecartes (base aberrante) : "
              f"{', '.join(snap['carry']['bad_basis'])}")
    for p in snap["positions"]:
        print(f"    {p['symbol']:<12} {p['notional']:>9.2f} USD  "
              f"base {p['basis']*100:+.3f}%  funding {p['funding']:+.2f}")
    print(f"  page : {PAGE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
