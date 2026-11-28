"""Retour a la moyenne : marche en regime de range, se fait massacrer en tendance.
Sert de contrepoids decorrele au suivi de tendance dans un portefeuille."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy


class ZScoreReversion(Strategy):
    """Fade l'ecart a la moyenne mobile, avec filtre de tendance long terme.

    Le filtre evite de vendre un marche qui part en tendance forte : c'est ce
    qui tue les strategies de mean reversion naives.
    """
    name = "zscore_rev"
    param_grid = {"window": [24, 48, 96], "entry_z": [1.5, 2.0, 2.5],
                  "trend_filter": [0, 720]}

    def __init__(self, window: int = 48, entry_z: float = 2.0, trend_filter: int = 720):
        super().__init__(window=window, entry_z=entry_z, trend_filter=trend_filter)

    def raw_signal(self, df: pd.DataFrame) -> pd.Series:
        w = self.params["window"]
        z_entry = self.params["entry_z"]
        tf = self.params["trend_filter"]

        px = df["close"]
        ma = px.rolling(w).mean()
        sd = px.rolling(w).std()
        z = ((px - ma) / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        sig = (-z / z_entry).clip(-1.0, 1.0)
        sig = sig.where(z.abs() > z_entry * 0.5, 0.0)   # zone morte

        if tf:
            slow = px.rolling(tf).mean()
            trend_up = px > slow
            # pas de short dans une tendance haussiere, pas de long en baissiere
            sig = sig.where(~(trend_up & (sig < 0)), 0.0)
            sig = sig.where(~(~trend_up & (sig > 0)), 0.0)
        return sig.fillna(0.0)
