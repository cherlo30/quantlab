"""Broker papier : comptabilite complete d'un portefeuille simule.

Aucun ordre reel n'est envoye nulle part. Le broker tient une comptabilite en
cash et en unites, exactement comme un vrai compte :

    equity = cash + somme(quantite_i * prix_i)

Acheter du notionnel retire du cash, vendre a decouvert en ajoute. Le cash peut
devenir negatif : c'est du levier, et il est mesure, pas interdit.

Le meme CostModel que les backtests est applique a chaque fill, pour que ce que
montre l'interface soit comparable aux chiffres de la recherche.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..backtest.costs import CostModel, REALISTIC


@dataclass
class Position:
    symbol: str
    qty: float = 0.0            # signe = sens ; en unites de base
    avg_entry: float = 0.0
    realized_pnl: float = 0.0
    funding_paid: float = 0.0
    fees_paid: float = 0.0
    opened_at: float | None = None

    def notional(self, price: float) -> float:
        return self.qty * price

    def unrealized(self, price: float) -> float:
        return self.qty * (price - self.avg_entry)

    def unrealized_pct(self, price: float) -> float:
        base = abs(self.qty * self.avg_entry)
        return self.unrealized(price) / base if base > 0 else 0.0


@dataclass
class Fill:
    ts: float
    symbol: str
    side: str                   # BUY / SELL
    qty: float                  # toujours positif
    price: float
    notional: float
    fee: float
    slippage: float
    reason: str                 # rebalance / close / signal
    realized_pnl: float = 0.0
    equity_after: float = 0.0


@dataclass
class RoundTrip:
    """Un aller-retour complet : de l'ouverture au retour a plat.

    C'est l'unite que lit un trader. Compter chaque ajustement partiel comme un
    "trade" fausse le taux de reussite : un rebalancement qui rogne 10 $ d'une
    position n'est pas un trade gagnant ou perdant, c'est de la maintenance.
    """
    symbol: str
    side: str
    opened_at: float
    closed_at: float
    pnl: float
    fees: float
    funding: float
    bars: float


@dataclass
class EquityPoint:
    ts: float
    equity: float
    cash: float
    gross: float
    net: float
    unrealized: float


class PaperBroker:
    def __init__(self, initial_equity: float = 10_000.0,
                 cost_model: CostModel = REALISTIC,
                 max_history: int = 20_000):
        self.initial_equity = initial_equity
        self.cash = initial_equity
        self.cost_model = cost_model
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.round_trips: list[RoundTrip] = []
        self.equity_curve: list[EquityPoint] = []
        self.peak_equity = initial_equity
        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.total_funding = 0.0
        self.max_history = max_history
        self._last_prices: dict[str, float] = {}

    # ------------------------------------------------------------------ etat

    def position(self, symbol: str) -> Position:
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol)
        return self.positions[symbol]

    def equity(self, prices: dict[str, float] | None = None) -> float:
        px = prices or self._last_prices
        total = self.cash
        for s, p in self.positions.items():
            if p.qty != 0.0 and s in px:
                total += p.qty * px[s]
        return total

    def gross_exposure(self, prices: dict[str, float] | None = None) -> float:
        px = prices or self._last_prices
        return sum(abs(p.qty * px[s]) for s, p in self.positions.items()
                   if p.qty != 0.0 and s in px)

    def net_exposure(self, prices: dict[str, float] | None = None) -> float:
        px = prices or self._last_prices
        return sum(p.qty * px[s] for s, p in self.positions.items()
                   if p.qty != 0.0 and s in px)

    def unrealized_total(self, prices: dict[str, float] | None = None) -> float:
        px = prices or self._last_prices
        return sum(p.unrealized(px[s]) for s, p in self.positions.items()
                   if p.qty != 0.0 and s in px)

    def realized_total(self) -> float:
        return sum(p.realized_pnl for p in self.positions.values())

    # --------------------------------------------------------------- marking

    def mark(self, prices: dict[str, float], ts: float | None = None,
             record: bool = True) -> None:
        """Met a jour les prix et enregistre un point de courbe d'equity."""
        self._last_prices.update({k: v for k, v in prices.items()
                                  if v and np.isfinite(v)})
        if not record:
            return
        eq = self.equity()
        self.peak_equity = max(self.peak_equity, eq)
        self.equity_curve.append(EquityPoint(
            ts=ts if ts is not None else time.time(),
            equity=eq, cash=self.cash,
            gross=self.gross_exposure(), net=self.net_exposure(),
            unrealized=self.unrealized_total(),
        ))
        if len(self.equity_curve) > self.max_history:
            # Decimation UNIFORME : on garde un point sur deux sur TOUTE la
            # serie. Melanger une tranche decimee et une tranche brute casse
            # l'ordre chronologique et fausse drawdown et volatilite.
            self.equity_curve = self.equity_curve[::2]

    # -------------------------------------------------------------- trading

    def execute(self, symbol: str, target_qty: float, price: float,
                adv: float, ts: float, reason: str = "rebalance",
                min_notional: float = 10.0) -> Fill | None:
        """Amene la position a target_qty au prix donne, couts inclus."""
        pos = self.position(symbol)
        dq = target_qty - pos.qty
        notional = abs(dq) * price
        if notional < min_notional:
            return None

        slip_frac = float(self.cost_model.slippage_frac(
            np.array([notional]), np.array([max(adv, 1.0)]))[0])
        fee = notional * self.cost_model.fee
        slippage = notional * slip_frac
        # le slippage degrade toujours le prix d'execution, dans les deux sens
        exec_price = price * (1 + slip_frac * np.sign(dq))

        realized = 0.0
        if pos.qty != 0 and np.sign(dq) != np.sign(pos.qty):
            # on reduit ou on retourne la position : une partie est realisee
            closing = min(abs(dq), abs(pos.qty))
            realized = closing * (exec_price - pos.avg_entry) * np.sign(pos.qty)
            pos.realized_pnl += realized

        new_qty = pos.qty + dq
        if pos.qty == 0 or np.sign(new_qty) != np.sign(pos.qty) or abs(new_qty) > abs(pos.qty):
            # ouverture ou renforcement : moyenne du prix d'entree
            if np.sign(new_qty) == np.sign(pos.qty) and pos.qty != 0:
                pos.avg_entry = ((abs(pos.qty) * pos.avg_entry + abs(dq) * exec_price)
                                 / max(abs(new_qty), 1e-12))
            else:
                pos.avg_entry = exec_price
        if pos.qty == 0 and new_qty != 0:
            pos.opened_at = ts

        self.cash -= dq * exec_price
        self.cash -= fee
        pos.fees_paid += fee
        self.total_fees += fee
        self.total_slippage += slippage
        prev_side = "LONG" if pos.qty > 0 else "SHORT"
        prev_open = pos.opened_at
        flipped = pos.qty != 0 and new_qty != 0 and np.sign(new_qty) != np.sign(pos.qty)
        pos.qty = new_qty
        if abs(pos.qty) < 1e-12:
            pos.qty = 0.0
            pos.avg_entry = 0.0
        # Un episode se termine quand la position revient a plat OU change de
        # sens. Avec un signal continu, elle ne repasse presque jamais
        # exactement par zero : ne compter que les retours a plat donnerait
        # zero aller-retour et des metriques vides.
        if pos.qty == 0.0 or flipped:
            self.round_trips.append(RoundTrip(
                symbol=symbol, side=prev_side,
                opened_at=prev_open or ts, closed_at=ts,
                pnl=pos.realized_pnl + pos.funding_paid - pos.fees_paid,
                fees=pos.fees_paid, funding=pos.funding_paid,
                bars=(ts - (prev_open or ts)) / 3600.0))
            self.round_trips = self.round_trips[-2000:]
            pos.realized_pnl = 0.0
            pos.funding_paid = 0.0
            pos.fees_paid = 0.0
            pos.opened_at = ts if flipped else None

        self._last_prices[symbol] = price
        fill = Fill(ts=ts, symbol=symbol, side="BUY" if dq > 0 else "SELL",
                    qty=abs(dq), price=exec_price, notional=notional,
                    fee=fee, slippage=slippage, reason=reason,
                    realized_pnl=realized, equity_after=self.equity())
        self.fills.append(fill)
        if len(self.fills) > self.max_history:
            self.fills = self.fills[-self.max_history:]
        return fill

    def rebalance_to_weights(self, weights: dict[str, float],
                             prices: dict[str, float], advs: dict[str, float],
                             ts: float, band: float = 0.40,
                             min_trade_frac: float = 0.003) -> list[Fill]:
        """Convertit des poids cibles (fraction de l'equity) en ordres.

        min_trade_frac : taille minimale d'un ordre, en fraction de l'equity.
        Le rebalancement au bord de bande produit sinon des ordres a la limite
        exacte du seuil -- mesure ici : des centaines d'ordres a 10-15 $ sur un
        compte de 10 000 $, qui n'existeraient pas chez un vrai broker.
        """
        eq = self.equity(prices)
        min_notional = max(10.0, min_trade_frac * eq)
        fills = []
        for sym, w in weights.items():
            px = prices.get(sym)
            if not px or not np.isfinite(px) or px <= 0:
                continue
            target_qty = w * eq / px
            pos = self.position(sym)
            cur_w = pos.qty * px / eq if eq > 0 else 0.0
            dw = w - cur_w
            closing = (abs(w) < 1e-9) and (pos.qty != 0.0)
            thresh = max(0.001, band * abs(w))
            if abs(dw) < thresh and not closing:
                continue
            if closing:
                final_qty = 0.0
            else:
                # rebalancement partiel : on vise le bord de la bande
                final_qty = (w - np.sign(dw) * thresh) * eq / px
            f = self.execute(sym, final_qty, px, advs.get(sym, 1e9), ts,
                             reason="close" if closing else "rebalance",
                             min_notional=min_notional)
            if f:
                fills.append(f)
        return fills

    def apply_funding(self, funding_rates: dict[str, float],
                      prices: dict[str, float], ts: float) -> float:
        """Un long perp paie le funding positif, un short l'encaisse."""
        total = 0.0
        for sym, rate in funding_rates.items():
            pos = self.positions.get(sym)
            px = prices.get(sym)
            if not pos or pos.qty == 0.0 or not px or not rate:
                continue
            amount = -pos.qty * px * rate
            self.cash += amount
            pos.funding_paid += amount
            total += amount
        self.total_funding += total
        return total

    # ------------------------------------------------------------- metriques

    def stats(self, bars_per_year: int = 8760) -> dict:
        eq = self.equity()
        curve = np.array([p.equity for p in self.equity_curve], dtype=float)
        out = {
            "equity": eq,
            "initial_equity": self.initial_equity,
            "cash": self.cash,
            "total_return": eq / self.initial_equity - 1.0,
            "realized_pnl": self.realized_total(),
            "unrealized_pnl": self.unrealized_total(),
            "fees_paid": self.total_fees,
            "slippage_paid": self.total_slippage,
            "funding_pnl": self.total_funding,
            "gross_exposure": self.gross_exposure(),
            "net_exposure": self.net_exposure(),
            "leverage": self.gross_exposure() / eq if eq > 0 else 0.0,
            "n_fills": len(self.fills),
            "open_positions": sum(1 for p in self.positions.values() if p.qty != 0),
            "peak_equity": self.peak_equity,
            "drawdown": eq / self.peak_equity - 1.0 if self.peak_equity > 0 else 0.0,
        }
        if curve.size > 2:
            running_peak = np.maximum.accumulate(curve)
            out["max_drawdown"] = float((curve / running_peak - 1).min())
            rets = np.diff(curve) / np.maximum(curve[:-1], 1e-9)
            rets = rets[np.isfinite(rets)]
            if rets.size > 2 and rets.std() > 0:
                out["sharpe"] = float(rets.mean() / rets.std() * np.sqrt(bars_per_year))
                out["volatility"] = float(rets.std() * np.sqrt(bars_per_year))
            else:
                out["sharpe"] = 0.0
                out["volatility"] = 0.0
        else:
            out["max_drawdown"] = 0.0
            out["sharpe"] = 0.0
            out["volatility"] = 0.0

        rt = self.round_trips
        out["round_trips"] = len(rt)
        if rt:
            wins = [t for t in rt if t.pnl > 0]
            out["win_rate"] = len(wins) / len(rt)
            gains = sum(t.pnl for t in wins)
            losses = abs(sum(t.pnl for t in rt if t.pnl < 0))
            out["profit_factor"] = gains / losses if losses > 0 else float("inf")
            out["avg_hold_h"] = float(np.mean([t.bars for t in rt]))
            out["best_trade"] = max(t.pnl for t in rt)
            out["worst_trade"] = min(t.pnl for t in rt)
        else:
            out["win_rate"] = 0.0
            out["profit_factor"] = 0.0
            out["avg_hold_h"] = 0.0
            out["best_trade"] = 0.0
            out["worst_trade"] = 0.0
        return out

    def positions_snapshot(self, prices: dict[str, float] | None = None) -> list[dict]:
        px = prices or self._last_prices
        eq = self.equity(px)
        rows = []
        for sym, p in self.positions.items():
            if p.qty == 0.0:
                continue
            price = px.get(sym, p.avg_entry)
            rows.append({
                "symbol": sym,
                "side": "LONG" if p.qty > 0 else "SHORT",
                "qty": p.qty,
                "avg_entry": p.avg_entry,
                "mark": price,
                "notional": p.notional(price),
                "weight": p.notional(price) / eq if eq > 0 else 0.0,
                "unrealized": p.unrealized(price),
                "unrealized_pct": p.unrealized_pct(price),
                "realized": p.realized_pnl,
                "funding": p.funding_paid,
                "fees": p.fees_paid,
                "opened_at": p.opened_at,
            })
        rows.sort(key=lambda r: abs(r["notional"]), reverse=True)
        return rows
