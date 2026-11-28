"""Labeling triple-barriere (Lopez de Prado, *Advances in Financial ML*).

Pourquoi pas "le prix monte-t-il a t+1 ?" : cette cible est presque du bruit pur
et elle ignore le fait qu'un trade reel a un stop et un take-profit. On pose donc
la vraie question tradable :

    "une position ouverte ici atteint-elle son take-profit AVANT son stop,
     dans la limite d'un horizon maximal ?"

C'est un probleme de classification bien pose, dont la probabilite predite est
directement exploitable pour dimensionner la position.

Les barrieres haute/basse sont fixees en multiples de la volatilite realisee,
pas en pourcentage fixe : sinon le label change de sens entre un marche calme et
un marche agite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_volatility(close: pd.Series, span: int = 168) -> pd.Series:
    """Volatilite exponentielle des rendements, servant d'unite aux barrieres."""
    ret = close.pct_change()
    return ret.ewm(span=span, adjust=False).std()


def triple_barrier_labels(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    events: pd.DatetimeIndex,
    vol: pd.Series,
    pt_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_bars: int = 96,
    side: pd.Series | None = None,
) -> pd.DataFrame:
    """Pour chaque evenement, determine quelle barriere est touchee en premier.

    Retourne un DataFrame indexe par evenement :
      t_end   : barre de sortie effective
      ret     : rendement realise de la position
      label   : 1 (take-profit touche), -1 (stop touche), 0 (horizon atteint)
      bars    : duree de detention en barres

    Les meches (high/low) sont utilisees, pas seulement les clotures : un stop
    teste sur close uniquement sous-estime massivement le taux de stop-out.
    side : +1 long / -1 short. Si None, on evalue en long.
    """
    idx = close.index
    pos_of = {t: i for i, t in enumerate(idx)}
    c = close.to_numpy(dtype=float)
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    v = vol.reindex(idx).to_numpy(dtype=float)

    recs = []
    for t in events:
        i = pos_of.get(t)
        if i is None or i + 1 >= len(idx):
            continue
        sigma = v[i]
        if not np.isfinite(sigma) or sigma <= 0:
            continue
        s = 1.0 if side is None else float(side.get(t, 1.0))
        if s == 0.0:
            continue

        entry = c[i]
        pt = entry * (1 + s * pt_mult * sigma)
        sl = entry * (1 - s * sl_mult * sigma)
        end = min(i + max_bars, len(idx) - 1)

        label, exit_i, exit_px = 0, end, c[end]
        for j in range(i + 1, end + 1):
            if s > 0:
                hit_pt, hit_sl = h[j] >= pt, l[j] <= sl
            else:
                hit_pt, hit_sl = l[j] <= pt, h[j] >= sl
            # Si les deux barrieres sont touchees dans la meme barre, on tranche
            # en faveur du STOP : hypothese pessimiste, car l'ordre intrabarre
            # est inconnu. L'inverse fabrique un edge fictif.
            if hit_sl:
                label, exit_i, exit_px = -1, j, sl
                break
            if hit_pt:
                label, exit_i, exit_px = 1, j, pt
                break

        recs.append({
            "t_event": t,
            "t_end": idx[exit_i],
            "bars": exit_i - i,
            "ret": s * (exit_px / entry - 1.0),
            "label": label,
            "sigma": sigma,
            "side": s,
        })

    return pd.DataFrame(recs).set_index("t_event") if recs else pd.DataFrame()


def sample_weights_by_uniqueness(events: pd.DataFrame,
                                 bar_index: pd.DatetimeIndex) -> pd.Series:
    """Poids d'echantillon inversement proportionnels au chevauchement.

    Des labels qui se chevauchent dans le temps ne sont pas des observations
    independantes. Les traiter comme telles revient a gonfler artificiellement
    la taille de l'echantillon et donc la confiance du modele : c'est l'une des
    causes les plus repandues de surapprentissage en finance.
    """
    if events.empty:
        return pd.Series(dtype=float)
    count = pd.Series(0, index=bar_index, dtype=int)
    spans = []
    for t0, t1 in zip(events.index, events["t_end"]):
        a, b = bar_index.searchsorted(t0), bar_index.searchsorted(t1)
        spans.append((a, b))
        count.iloc[a:b + 1] += 1
    cnt = count.to_numpy()
    w = np.array([(1.0 / np.maximum(cnt[a:b + 1], 1)).mean() for a, b in spans])
    w = w / w.sum() * len(w)
    return pd.Series(w, index=events.index, name="weight")


def cusum_events(close: pd.Series, threshold_mult: float = 1.0,
                 vol: pd.Series | None = None) -> pd.DatetimeIndex:
    """Filtre CUSUM symetrique : ne genere un evenement qu'apres un mouvement net.

    Echantillonner une barre sur deux produit surtout du bruit. Le CUSUM
    n'echantillonne que quand quelque chose s'est reellement passe, ce qui
    augmente le rapport signal/bruit des labels.
    """
    ret = np.log(close).diff().fillna(0.0)
    if vol is None:
        vol = ret.ewm(span=168, adjust=False).std()
    thr = (vol * threshold_mult).reindex(close.index).bfill().fillna(ret.std())

    events, s_pos, s_neg = [], 0.0, 0.0
    r = ret.to_numpy()
    th = thr.to_numpy()
    for i in range(len(r)):
        s_pos = max(0.0, s_pos + r[i])
        s_neg = min(0.0, s_neg + r[i])
        if not np.isfinite(th[i]) or th[i] <= 0:
            continue
        if s_pos > th[i]:
            s_pos = 0.0
            events.append(close.index[i])
        elif s_neg < -th[i]:
            s_neg = 0.0
            events.append(close.index[i])
    return pd.DatetimeIndex(events)
