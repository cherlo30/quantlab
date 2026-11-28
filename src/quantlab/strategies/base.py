"""Interface commune des strategies : OHLCV -> serie de poids cibles."""
from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import product

import numpy as np
import pandas as pd


class Strategy(ABC):
    name: str = "base"
    param_grid: dict[str, list] = {}

    def __init__(self, **params):
        self.params = params

    def __repr__(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}({p})"

    @abstractmethod
    def raw_signal(self, df: pd.DataFrame) -> pd.Series:
        """Signal brut dans [-1, 1]. Doit n'utiliser que l'info <= close(t)."""

    # ---- outils communs -------------------------------------------------

    @staticmethod
    def realized_vol(df: pd.DataFrame, window: int, bars_per_year: int) -> pd.Series:
        ret = np.log(df["close"]).diff()
        return ret.rolling(window).std() * np.sqrt(bars_per_year)

    def vol_target(self, df: pd.DataFrame, signal: pd.Series, target_vol: float,
                   vol_window: int, bars_per_year: int, max_leverage: float) -> pd.Series:
        """Taille ∝ 1/volatilite : stabilise le risque a travers les regimes."""
        rv = self.realized_vol(df, vol_window, bars_per_year)
        scale = (target_vol / rv).replace([np.inf, -np.inf], np.nan)
        # plafond sur le scale lui-meme AVANT multiplication, puis sur le poids
        scale = scale.clip(upper=max_leverage).fillna(0.0)
        return (signal * scale).clip(-max_leverage, max_leverage).fillna(0.0)

    def weights(self, df: pd.DataFrame, target_vol: float = 0.20,
                vol_window: int = 168, bars_per_year: int = 8760,
                max_leverage: float = 1.0) -> pd.Series:
        sig = self.raw_signal(df).fillna(0.0)
        return self.vol_target(df, sig, target_vol, vol_window, bars_per_year, max_leverage)

    @classmethod
    def grid(cls):
        """Itere sur toutes les combinaisons du param_grid."""
        if not cls.param_grid:
            yield cls()
            return
        keys = list(cls.param_grid)
        for combo in product(*(cls.param_grid[k] for k in keys)):
            yield cls(**dict(zip(keys, combo)))
