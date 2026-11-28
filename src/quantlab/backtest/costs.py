"""Modele de couts d'execution.

Construit AVANT tout modele de prediction : c'est lui qui decide si un edge
survit. Volontairement pessimiste.

cout_total = frais + demi-spread + impact de marche
impact = k * sqrt(notional_trade / volume_dollar_de_la_barre)   (racine carree,
         forme standard Almgren-Chriss / Kyle)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import MAKER_FEE, TAKER_FEE


@dataclass(frozen=True)
class CostModel:
    fee: float = TAKER_FEE          # on suppose taker meme si on vise maker
    half_spread_bps: float = 1.0    # 0.01% : realiste sur BTC/ETH perp
    impact_k: float = 0.10          # coefficient d'impact racine
    pessimism: float = 2.0          # multiplicateur de securite sur slippage
    max_slippage: float = 0.02      # plafond : au-dela, l'ordre ne passerait pas

    def slippage_frac(self, trade_notional: np.ndarray, bar_dollar_volume: np.ndarray) -> np.ndarray:
        """Cout de slippage en fraction du notionnel echange."""
        adv = np.maximum(bar_dollar_volume, 1.0)
        participation = np.abs(trade_notional) / adv
        impact = self.impact_k * np.sqrt(participation)
        slip = (self.half_spread_bps / 10_000.0 + impact) * self.pessimism
        # Sans plafond, une barre a volume nul (perp fraichement liste, halte de
        # marche) produit un slippage infini et liquide le backtest. En pratique
        # l'ordre ne serait simplement pas rempli : le moteur gere ce cas via sa
        # porte de liquidite, et ce plafond est la seconde ligne de defense.
        return np.minimum(slip, self.max_slippage)

    def total_cost(self, trade_notional: np.ndarray, bar_dollar_volume: np.ndarray) -> np.ndarray:
        """Cout en devise (absolu) pour un echange donne."""
        n = np.abs(trade_notional)
        return n * (self.fee + self.slippage_frac(trade_notional, bar_dollar_volume))


# Preset "paradis" pour mesurer combien les couts mangent l'edge
FRICTIONLESS = CostModel(fee=0.0, half_spread_bps=0.0, impact_k=0.0,
                         pessimism=0.0, max_slippage=0.0)
REALISTIC = CostModel()
MAKER_ONLY = CostModel(fee=MAKER_FEE, half_spread_bps=0.0, impact_k=0.05, pessimism=1.5)
