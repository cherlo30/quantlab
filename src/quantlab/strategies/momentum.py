"""Suivi de tendance : l'edge le plus documente (60 ans de preuves), pas le plus sexy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy


class EMACross(Strategy):
    """Croisement de moyennes exponentielles, normalise par la volatilite.

    Le signal est continu (tanh) et non binaire : moins de turnover, moins de
    sensibilite au bruit autour du croisement.
    """
    name = "ema_cross"
    param_grid = {"fast": [24, 48, 96], "slow": [168, 336, 720], "smooth": [1.0, 2.0]}

    def __init__(self, fast: int = 48, slow: int = 336, smooth: float = 1.0):
        super().__init__(fast=fast, slow=slow, smooth=smooth)

    def raw_signal(self, df: pd.DataFrame) -> pd.Series:
        f, s, k = self.params["fast"], self.params["slow"], self.params["smooth"]
        if f >= s:
            return pd.Series(0.0, index=df.index)
        px = df["close"]
        ema_f = px.ewm(span=f, adjust=False).mean()
        ema_s = px.ewm(span=s, adjust=False).mean()
        spread = (ema_f - ema_s) / px
        norm = spread.rolling(s).std()
        z = (spread / norm).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return np.tanh(z / k)


class DonchianBreakout(Strategy):
    """Cassure de canal : long au-dessus du plus haut N, short sous le plus bas N."""
    name = "donchian"
    param_grid = {"entry": [48, 96, 168, 336], "exit": [24, 48, 96]}

    def __init__(self, entry: int = 168, exit: int = 48):
        super().__init__(entry=entry, exit=exit)

    def raw_signal(self, df: pd.DataFrame) -> pd.Series:
        n_in, n_out = self.params["entry"], self.params["exit"]
        c = df["close"]
        hi = df["high"].rolling(n_in).max().shift(1)
        lo = df["low"].rolling(n_in).min().shift(1)
        exit_hi = df["high"].rolling(n_out).max().shift(1)
        exit_lo = df["low"].rolling(n_out).min().shift(1)

        pos = np.zeros(len(df))
        cur = 0.0
        c_v, hi_v, lo_v = c.to_numpy(), hi.to_numpy(), lo.to_numpy()
        xh, xl = exit_hi.to_numpy(), exit_lo.to_numpy()
        for i in range(len(df)):
            if np.isnan(hi_v[i]):
                pos[i] = 0.0
                continue
            if cur <= 0 and c_v[i] > hi_v[i]:
                cur = 1.0
            elif cur >= 0 and c_v[i] < lo_v[i]:
                cur = -1.0
            elif cur > 0 and c_v[i] < xl[i]:
                cur = 0.0
            elif cur < 0 and c_v[i] > xh[i]:
                cur = 0.0
            pos[i] = cur
        return pd.Series(pos, index=df.index)


class TimeSeriesMomentum(Strategy):
    """Signe du rendement passe sur N barres, lisse."""
    name = "tsmom"
    param_grid = {"lookback": [168, 336, 720, 1440], "smooth": [1, 24, 72]}

    def __init__(self, lookback: int = 720, smooth: int = 24):
        super().__init__(lookback=lookback, smooth=smooth)

    def raw_signal(self, df: pd.DataFrame) -> pd.Series:
        n, s = self.params["lookback"], self.params["smooth"]
        ret = df["close"].pct_change(n)
        vol = df["close"].pct_change().rolling(n).std() * np.sqrt(n)
        z = (ret / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return np.tanh(z).rolling(s).mean().fillna(0.0)


class BuyHold(Strategy):
    name = "buy_hold"
    param_grid = {}

    def raw_signal(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index)

    def weights(self, df, target_vol=0.20, vol_window=168, bars_per_year=8760,
                max_leverage=1.0) -> pd.Series:
        return pd.Series(1.0, index=df.index)   # reference non scalee
