"""Backtest de portefeuille multi-actifs.

Le passage d'un marche a N marches n'est pas un detail d'implementation : c'est
le principal levier de puissance statistique du projet. Un edge de Sharpe 0.3
par marche, applique a N marches de correlation moyenne rho, donne au niveau
portefeuille :

    Sharpe_pf = Sharpe_actif * sqrt(N / (1 + (N-1)*rho))

Avec N=21 et rho=0.70 (typique des cryptos), le facteur est ~1.19 : modeste.
Avec rho=0.30 il serait ~1.73. C'est pour cela que la correlation reelle de
l'univers doit etre MESUREE et reportee, pas supposee.

Deux regles structurantes, qui distinguent un vrai portefeuille systematique
d'un empilement de backtests :

1. **Un seul jeu de parametres pour tous les marches.** Optimiser les
   parametres marche par marche multiplie le nombre d'essais par N et detruit
   la signification statistique. Un CTA applique la meme regle partout.
2. **Risque egalise, puis volatilite du portefeuille ciblee.** Chaque marche
   contribue au meme budget de risque (taille ~ 1/sigma), puis l'ensemble est
   mis a l'echelle pour viser une volatilite cible au niveau portefeuille.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel, REALISTIC


@dataclass
class PortfolioResult:
    equity: pd.Series
    returns: pd.Series
    weights: pd.DataFrame          # poids effectivement detenus, par marche
    costs: pd.Series
    per_asset_pnl: pd.DataFrame
    gross_returns: pd.Series
    trades: int
    turnover: float
    meta: dict = field(default_factory=dict)

    @property
    def cost_drag(self) -> float:
        bpy = self.meta.get("bars_per_year", 8760)
        return float((self.gross_returns - self.returns).mean() * bpy)


def build_panel(data: dict[str, pd.DataFrame], field_name: str) -> pd.DataFrame:
    """Assemble un panel {ts x symbole} a partir des DataFrames par marche."""
    return pd.DataFrame({s: df[field_name] for s, df in data.items()}).sort_index()


def equalise_risk(signals: pd.DataFrame, vols: pd.DataFrame,
                  target_vol: float, max_weight: float) -> pd.DataFrame:
    """Taille chaque position ~ 1/sigma, a budget de risque egal."""
    scale = (target_vol / vols).replace([np.inf, -np.inf], np.nan)
    w = (signals * scale).clip(-max_weight, max_weight)
    return w.fillna(0.0)


def scale_to_portfolio_vol(weights: pd.DataFrame, returns: pd.DataFrame,
                           target_vol: float, bars_per_year: int,
                           cov_window: int = 720,
                           max_gross: float = 2.0,
                           factor_smooth: int = 72) -> pd.DataFrame:
    """Met le portefeuille a l'echelle pour viser target_vol.

    La volatilite du portefeuille est estimee sur une fenetre glissante PASSEE
    uniquement (shift(1)) : utiliser la covariance de la periode courante est
    l'une des fuites de donnees les plus discretes et les plus courantes.
    """
    pf_ret = (weights.shift(1) * returns).sum(axis=1)
    realised = pf_ret.rolling(cov_window, min_periods=cov_window // 4).std() \
        * np.sqrt(bars_per_year)
    factor = (target_vol / realised).replace([np.inf, -np.inf], np.nan)
    # Le facteur doit evoluer LENTEMENT. Non lisse, il bouge a chaque barre et
    # fait respirer toutes les positions en meme temps : mesure ici, cela
    # produisait un turnover de 34.8x/an pour une exposition brute de 0.22,
    # soit 160 rotations annuelles sur une strategie censee tenir 7 jours.
    factor = factor.ewm(span=factor_smooth, adjust=False).mean()
    factor = factor.shift(1).clip(upper=max_gross).fillna(0.0)
    scaled = weights.mul(factor, axis=0)
    gross = scaled.abs().sum(axis=1)
    over = (gross > max_gross) & (gross > 0)
    if over.any():
        scaled.loc[over] = scaled.loc[over].div(gross[over] / max_gross, axis=0)
    return scaled.fillna(0.0)


def run_portfolio_backtest(
    opens: pd.DataFrame,
    dollar_volumes: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_model: CostModel = REALISTIC,
    funding: pd.DataFrame | None = None,
    initial_equity: float = 10_000.0,
    rebalance_band: float = 0.25,
    max_participation: float = 0.02,
    min_trade_frac: float = 0.001,
    adv_window: int = 24,
    bars_per_year: int = 8760,
) -> PortfolioResult:
    """Simule le portefeuille. Meme convention que le moteur mono-actif :
    le poids calcule a la cloture de t est execute a l'open de t+1.

    rebalance_band est une FRACTION DU POIDS CIBLE, pas une valeur absolue.
    C'est une difference de fond en multi-actifs : sur 21 marches a volatilite
    ciblee, le poids par marche vaut ~0.012. Une bande absolue de 0.05 bloque
    alors la totalite des ordres et le portefeuille ne prend jamais position --
    bug observe et corrige ici, qui donnait un Sharpe de 0.00 sur deux des
    trois familles de strategies.
    """
    idx = opens.index
    cols = list(opens.columns)

    w_target = target_weights.reindex(index=idx, columns=cols).fillna(0.0).shift(1).fillna(0.0)
    px_ret = (opens.shift(-1) / opens - 1.0).fillna(0.0)
    # marche non encore liste / donnee manquante -> rendement nul et pas de position
    tradable = opens.notna() & (opens > 0)
    px_ret = px_ret.where(tradable, 0.0)
    w_target = w_target.where(tradable, 0.0)

    adv = dollar_volumes.reindex(index=idx, columns=cols).rolling(
        adv_window, min_periods=1).median().fillna(0.0)
    bar_dv = dollar_volumes.reindex(index=idx, columns=cols).fillna(0.0)

    f = (funding.reindex(index=idx, columns=cols).fillna(0.0)
         if funding is not None else pd.DataFrame(0.0, index=idx, columns=cols))

    W = w_target.to_numpy(dtype=float)
    R = px_ret.to_numpy(dtype=float)
    ADV = adv.to_numpy(dtype=float)
    DV = bar_dv.to_numpy(dtype=float)
    F = f.to_numpy(dtype=float)

    n, m = W.shape
    equity = np.empty(n + 1)
    equity[0] = initial_equity
    held = np.zeros((n, m))
    pnl_asset = np.zeros((n, m))
    cost_arr = np.zeros(n)
    gross_arr = np.zeros(n)
    net_arr = np.zeros(n)

    prev = np.zeros(m)
    trades = 0
    turnover = 0.0

    for i in range(n):
        eq = equity[i]
        if eq <= 0:
            break
        desired = W[i]
        dw = desired - prev
        # bande de non-rebalancement, par marche
        closing = (desired == 0.0) & (prev != 0.0)
        # Seuil proportionnel a la cible, avec un plancher absolu.
        thresh = np.maximum(min_trade_frac, rebalance_band * np.abs(desired))
        move = (np.abs(dw) >= thresh) | closing
        # On ne ramene PAS au centre de la cible : on ramene au bord de la bande.
        # Rebalancement partiel standard, qui reduit fortement le turnover sans
        # degrader le suivi du signal.
        edge = desired - np.sign(dw) * thresh
        tgt = np.where(closing, 0.0, np.where(move, edge, prev))

        # porte de liquidite : on ne depasse pas max_participation du volume reel
        want = np.abs(tgt - prev) * eq
        cap = max_participation * DV[i]
        clipped = want > cap
        if clipped.any():
            feasible = np.where(eq > 0, cap / eq, 0.0)
            tgt = np.where(clipped, prev + np.sign(tgt - prev) * feasible, tgt)

        # Taille minimale d'ordre : un exchange n'execute pas un ordre de 9 cents.
        # Sans ce filtre le backtest fabrique des milliers de micro-ajustements
        # qui n'existeraient jamais en production.
        tgt = np.where(np.abs(tgt - prev) < min_trade_frac, prev, tgt)
        dw_eff = tgt - prev
        traded = np.abs(dw_eff) > 1e-9
        if traded.any():
            trades += int(traded.sum())
            turnover += float(np.abs(dw_eff).sum())
            notional = np.abs(dw_eff) * eq
            c = float(cost_model.total_cost(notional[traded], ADV[i][traded]).sum())
        else:
            c = 0.0

        gross_vec = tgt * R[i] - tgt * F[i]
        gross = float(gross_vec.sum())
        pnl = eq * gross - c
        equity[i + 1] = eq + pnl

        pnl_asset[i] = gross_vec * eq
        held[i] = tgt
        cost_arr[i] = c
        gross_arr[i] = gross
        net_arr[i] = pnl / eq
        prev = tgt

        if equity[i + 1] <= 0:
            equity[i + 1:] = 0.0
            break

    return PortfolioResult(
        equity=pd.Series(equity[1:], index=idx, name="equity"),
        returns=pd.Series(net_arr, index=idx, name="ret"),
        gross_returns=pd.Series(gross_arr, index=idx, name="gross"),
        weights=pd.DataFrame(held, index=idx, columns=cols),
        costs=pd.Series(cost_arr, index=idx, name="cost"),
        per_asset_pnl=pd.DataFrame(pnl_asset, index=idx, columns=cols),
        trades=trades,
        turnover=turnover,
        meta={"bars_per_year": bars_per_year, "initial_equity": initial_equity,
              "n_assets": m},
    )


def diversification_stats(returns_panel: pd.DataFrame,
                          bars_per_year: int = 8760) -> dict:
    """Mesure la diversification REELLE de l'univers.

    n_eff = nombre de paris independants equivalents = N / (1 + (N-1)*rho).
    C'est le chiffre qui dit combien la multiplication des marches rapporte
    vraiment : sur des cryptos fortement correlees, 21 marches peuvent ne
    valoir que 2 ou 3 paris independants.
    """
    daily = (1 + returns_panel).resample("1D").prod() - 1
    corr = daily.corr()
    n = corr.shape[0]
    if n < 2:
        return {"n_assets": n, "avg_corr": 0.0, "n_effective": float(n)}
    off = corr.to_numpy()[~np.eye(n, dtype=bool)]
    rho = float(np.nanmean(off))
    n_eff = n / (1 + (n - 1) * rho) if (1 + (n - 1) * rho) > 0 else 1.0
    return {
        "n_assets": n,
        "avg_corr": rho,
        "n_effective": float(n_eff),
        "sharpe_multiplier": float(np.sqrt(n_eff)),
        "max_corr": float(np.nanmax(off)),
        "min_corr": float(np.nanmin(off)),
    }
