"""Lance le trading papier et le tableau de bord local.

  Mode replay (voir le systeme travailler tout de suite) :
      python scripts/run_live.py --mode replay --start 2024-01-01 --speed 400

  Mode live (flux Binance temps reel, decisions a chaque cloture horaire) :
      python scripts/run_live.py --mode live

Aucune cle API, aucun ordre reel. Ecoute sur 127.0.0.1 uniquement.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn

from quantlab.config import DATA_RAW
from quantlab.live.carry_engine import CarryConfig, CarryEngine
from quantlab.live.engine import STRATEGIES, EngineConfig, LiveEngine
from quantlab.live.server import create_app

DEFAULT_PARAMS = {
    "ema_cross": {"fast": 96, "slow": 720, "smooth": 1.0},
    "donchian": {"entry": 168, "exit": 48},
    "tsmom": {"lookback": 720, "smooth": 24},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live", "replay"], default="replay")
    ap.add_argument("--engine", choices=["directional", "carry"],
                    default="carry",
                    help="carry = long spot / short perp (le seul edge valide)")
    ap.add_argument("--top-n", type=int, default=6)
    ap.add_argument("--entry", type=float, default=0.10,
                    help="seuil de funding annualise a l'entree")
    ap.add_argument("--carry-leverage", type=float, default=1.0,
                    help="notionnel total / equity")
    ap.add_argument("--state", default="",
                    help="fichier d'etat ; permet de reprendre apres un arret")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore l'etat sauvegarde et repart de zero")
    ap.add_argument("--no-ranking", action="store_true",
                    help="le seuil de funding decide seul, sans classement 12 mois")
    ap.add_argument("--max-weight", type=float, default=0.0,
                    help="concentration max par marche (0 = 1/top_n)")
    ap.add_argument("--borrow-rate", type=float, default=0.08,
                    help="interet annuel sur le spot achete a credit")
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="ema_cross")
    ap.add_argument("--equity", type=float, default=10_000.0)
    ap.add_argument("--start", default="2024-01-01", help="debut du replay")
    ap.add_argument("--speed", type=float, default=400.0, help="barres/seconde")
    ap.add_argument("--vol", type=float, default=0.15, help="volatilite cible")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--symbols", default="", help="liste separee par des virgules")
    args = ap.parse_args()

    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        p = DATA_RAW / "universe.json"
        symbols = json.loads(p.read_text()) if p.exists() else ["BTCUSDT", "ETHUSDT"]

    if args.engine == "carry":
        cfg = CarryConfig(
            symbols=symbols, initial_equity=args.equity, top_n=args.top_n,
            entry_threshold=args.entry, target_leverage=args.carry_leverage,
            mode=args.mode, replay_start=args.start, replay_speed=args.speed,
            state_file=args.state, use_ranking=not args.no_ranking,
            max_weight=args.max_weight, borrow_rate=args.borrow_rate,
        )
        engine = CarryEngine(cfg)
        print(f"moteur carry | mode {args.mode} | top {args.top_n} | "
              f"seuil {args.entry:.0%} | levier {args.carry_leverage:.1f}x | "
              f"capital {args.equity:,.0f}")
        engine.load_history()
        if args.state and not args.fresh:
            engine.load_state()
    else:
        cfg = EngineConfig(
            symbols=symbols, strategy=args.strategy,
            params=DEFAULT_PARAMS[args.strategy],
            initial_equity=args.equity, target_vol_pf=args.vol,
            mode=args.mode, replay_start=args.start, replay_speed=args.speed,
        )
        engine = LiveEngine(cfg)
        print(f"moteur directionnel | mode {args.mode} | strategie "
              f"{args.strategy} {DEFAULT_PARAMS[args.strategy]} | "
              f"capital {args.equity:,.0f}")
        engine.seed_history()

    app = create_app(engine)
    print(f"\n  tableau de bord : http://127.0.0.1:{args.port}\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
