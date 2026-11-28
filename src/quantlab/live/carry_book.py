"""Comptabilite deux jambes du cash-and-carry : long spot / short perpetuel.

Un carry n'est pas une position, c'en est deux, et tout l'interet de les tenir
separement est de rendre visibles les risques qui n'apparaissent pas dans un
backtest a une jambe :

    PnL = funding encaisse
        + variation de base * notionnel        <- le risque principal
        - frais des DEUX jambes
        - cout de liquidation si le short saute <- le risque qui ruine

La base est l'ecart (perp - spot) / spot. A l'ouverture on la paie, a la
fermeture on l'encaisse ou on la subit. Sur crypto elle vaut typiquement
0.03 a 0.08 % mais peut s'ecarter violemment en stress -- c'est exactement
le moment ou l'on voudrait sortir.

La jambe short consomme de la marge. On suit en permanence la distance au prix
de liquidation : c'est le seul chiffre qui compte vraiment en production, car
une liquidation transforme une position neutre en position longue nue.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..backtest.costs import CostModel, MAKER_ONLY


@dataclass
class CarryLeg:
    """Un carry sur un marche : qty unites de base, longues au spot,
    shortees au perpetuel."""
    symbol: str
    qty: float = 0.0
    spot_entry: float = 0.0
    perp_entry: float = 0.0
    funding_accrued: float = 0.0
    fees_paid: float = 0.0
    opened_at: float | None = None
    n_funding_events: int = 0

    @property
    def basis_entry(self) -> float:
        if self.spot_entry <= 0:
            return 0.0
        return self.perp_entry / self.spot_entry - 1.0

    def basis_now(self, spot: float, perp: float) -> float:
        return perp / spot - 1.0 if spot > 0 else 0.0

    def notional(self, spot: float) -> float:
        return self.qty * spot

    def spot_pnl(self, spot: float) -> float:
        return self.qty * (spot - self.spot_entry)

    def perp_pnl(self, perp: float) -> float:
        # short : on gagne quand le perp baisse
        return -self.qty * (perp - self.perp_entry)

    def basis_pnl(self, spot: float, perp: float) -> float:
        """PnL total hors funding = convergence de la base."""
        return self.spot_pnl(spot) + self.perp_pnl(perp)

    def total_pnl(self, spot: float, perp: float) -> float:
        return self.basis_pnl(spot, perp) + self.funding_accrued - self.fees_paid

    def basis_drift(self, spot: float, perp: float) -> float:
        """Derive de la base depuis l'entree. C'est LE risque du carry :
        la jambe spot et la jambe perp se compensent parfaitement sauf par
        cet ecart."""
        return self.basis_now(spot, perp) - self.basis_entry


@dataclass
class CarryTrade:
    ts: float
    symbol: str
    action: str                 # OPEN / CLOSE
    qty: float
    spot_price: float
    perp_price: float
    notional: float
    basis: float
    fees: float
    funding_total: float = 0.0
    pnl: float = 0.0
    hold_h: float = 0.0
    reason: str = ""


class CarryBook:
    """Portefeuille de carries, avec marge et comptabilite de la base."""

    def __init__(self, initial_equity: float = 10_000.0,
                 cost_model: CostModel = MAKER_ONLY,
                 leverage: float = 3.0,
                 maintenance_margin: float = 0.005,
                 borrow_rate: float = 0.08):
        self.initial_equity = initial_equity
        self.cash = initial_equity
        self.cost_model = cost_model
        self.leverage = leverage
        self.mmr = maintenance_margin
        self.legs: dict[str, CarryLeg] = {}
        self.trades: list[CarryTrade] = []
        self.equity_curve: list[dict] = []
        self.peak_equity = initial_equity
        self.total_fees = 0.0
        self.total_funding = 0.0
        self.total_basis_pnl = 0.0
        self.total_borrow_cost = 0.0
        self.borrow_rate = borrow_rate
        self.liquidations = 0
        self._spot: dict[str, float] = {}
        self._perp: dict[str, float] = {}

    # ------------------------------------------------------------------ etat

    def leg(self, symbol: str) -> CarryLeg:
        if symbol not in self.legs:
            self.legs[symbol] = CarryLeg(symbol)
        return self.legs[symbol]

    def equity(self) -> float:
        total = self.cash
        for s, lg in self.legs.items():
            if lg.qty == 0:
                continue
            sp = self._spot.get(s, lg.spot_entry)
            pp = self._perp.get(s, lg.perp_entry)
            total += lg.qty * sp + lg.perp_pnl(pp)
        return total

    def gross_notional(self) -> float:
        return sum(abs(lg.qty * self._spot.get(s, lg.spot_entry))
                   for s, lg in self.legs.items() if lg.qty != 0)

    def margin_used(self) -> float:
        """Marge immobilisee par les jambes short."""
        return self.gross_notional() / self.leverage if self.leverage > 0 else 0.0

    def net_price_exposure(self) -> float:
        """Doit rester proche de zero : c'est la definition du delta neutre."""
        tot = 0.0
        for s, lg in self.legs.items():
            if lg.qty == 0:
                continue
            sp = self._spot.get(s, lg.spot_entry)
            pp = self._perp.get(s, lg.perp_entry)
            tot += lg.qty * sp - lg.qty * pp
        return tot

    # --------------------------------------------------------------- marking

    def mark(self, spot: dict[str, float], perp: dict[str, float],
             ts: float, record: bool = True) -> None:
        self._spot.update({k: v for k, v in spot.items() if v and np.isfinite(v)})
        self._perp.update({k: v for k, v in perp.items() if v and np.isfinite(v)})
        if not record:
            return
        eq = self.equity()
        self.peak_equity = max(self.peak_equity, eq)
        self.equity_curve.append({
            "ts": ts, "equity": eq, "cash": self.cash,
            "gross": self.gross_notional(),
            "net": self.net_price_exposure(),
            "unrealized": self.unrealized_total(),
            "funding": self.total_funding,
        })
        if len(self.equity_curve) > 20_000:
            # Decimation UNIFORME. L'ancienne version concatenait une tranche
            # decimee du debut avec une tranche brute du milieu : la courbe
            # se retrouvait avec des points dupliques et dans le desordre.
            # Consequence mesuree : drawdown max affiche a -1.05 % au lieu de
            # -5.03 %, et une volatilite incoherente avec le reste. Un
            # historique corrompu produit des statistiques fausses sans
            # jamais lever d'erreur -- le pire type de bug.
            self.equity_curve = self.equity_curve[::2]

    def unrealized_total(self) -> float:
        tot = 0.0
        for s, lg in self.legs.items():
            if lg.qty == 0:
                continue
            tot += lg.basis_pnl(self._spot.get(s, lg.spot_entry),
                                self._perp.get(s, lg.perp_entry))
        return tot

    # --------------------------------------------------------------- trading

    def open_carry(self, symbol: str, notional: float, spot: float,
                   perp: float, adv: float, ts: float) -> CarryTrade | None:
        """Ouvre long spot + short perp pour le notionnel demande."""
        if notional <= 0 or spot <= 0 or perp <= 0:
            return None
        qty = notional / spot
        # frais sur les DEUX jambes
        fees = float(self.cost_model.total_cost(
            np.array([notional, notional]),
            np.array([max(adv, 1.0), max(adv, 1.0)])).sum())

        lg = self.leg(symbol)
        if lg.qty > 0:   # renforcement : moyenne des entrees
            tot = lg.qty + qty
            lg.spot_entry = (lg.qty * lg.spot_entry + qty * spot) / tot
            lg.perp_entry = (lg.qty * lg.perp_entry + qty * perp) / tot
            lg.qty = tot
        else:
            lg.qty, lg.spot_entry, lg.perp_entry = qty, spot, perp
            lg.opened_at = ts
            lg.funding_accrued = 0.0
            lg.fees_paid = 0.0
            lg.n_funding_events = 0

        self.cash -= notional          # achat du spot
        self.cash -= fees
        lg.fees_paid += fees
        self.total_fees += fees
        self._spot[symbol], self._perp[symbol] = spot, perp

        t = CarryTrade(ts=ts, symbol=symbol, action="OPEN", qty=qty,
                       spot_price=spot, perp_price=perp, notional=notional,
                       basis=perp / spot - 1.0, fees=fees, reason="entree")
        self.trades.append(t)
        self.trades = self.trades[-2000:]
        return t

    def close_carry(self, symbol: str, spot: float, perp: float, adv: float,
                    ts: float, reason: str = "sortie") -> CarryTrade | None:
        lg = self.legs.get(symbol)
        if not lg or lg.qty == 0:
            return None
        notional = lg.qty * spot
        fees = float(self.cost_model.total_cost(
            np.array([notional, notional]),
            np.array([max(adv, 1.0), max(adv, 1.0)])).sum())

        basis_pnl = lg.basis_pnl(spot, perp)
        self.total_basis_pnl += basis_pnl
        self.cash += notional                      # vente du spot
        self.cash += lg.perp_pnl(perp)             # reglement du short
        self.cash -= fees
        lg.fees_paid += fees
        self.total_fees += fees

        pnl = basis_pnl + lg.funding_accrued - lg.fees_paid
        hold = (ts - (lg.opened_at or ts)) / 3600.0
        t = CarryTrade(ts=ts, symbol=symbol, action="CLOSE", qty=lg.qty,
                       spot_price=spot, perp_price=perp, notional=notional,
                       basis=perp / spot - 1.0, fees=fees,
                       funding_total=lg.funding_accrued, pnl=pnl,
                       hold_h=hold, reason=reason)
        self.trades.append(t)
        self.trades = self.trades[-2000:]
        self.legs[symbol] = CarryLeg(symbol)
        return t

    def apply_borrow_cost(self, hours: float) -> float:
        """Interet sur la partie du spot achetee a credit.

        Le levier n'est pas gratuit : au-dela de 1x, la jambe LONGUE est
        financee par un emprunt en marge, facture autour de 5 a 10 %/an sur
        les plateformes crypto. Omettre ce cout fait croire que doubler le
        levier double le rendement, ce qui est faux.
        """
        if self.borrow_rate <= 0:
            return 0.0
        # Le montant emprunte est simplement le cash negatif : on a depense
        # plus qu'on n'avait. Le calculer comme (notionnel - equity) est faux
        # pour un carry : le notionnel du spot grossit avec le prix alors que
        # la dette, elle, reste fixe en dollars. Cette erreur facturait 966 $
        # d'interets sur une position sans aucun emprunt.
        borrowed = max(0.0, -self.cash)
        if borrowed <= 0:
            return 0.0
        cost = borrowed * self.borrow_rate * (hours / (365 * 24))
        self.cash -= cost
        self.total_borrow_cost += cost
        return cost

    def apply_funding(self, rates: dict[str, float], ts: float) -> float:
        """Le short perp ENCAISSE le funding positif."""
        total = 0.0
        for sym, rate in rates.items():
            lg = self.legs.get(sym)
            if not lg or lg.qty == 0 or not rate:
                continue
            pp = self._perp.get(sym, lg.perp_entry)
            amount = lg.qty * pp * rate
            self.cash += amount
            lg.funding_accrued += amount
            lg.n_funding_events += 1
            total += amount
        self.total_funding += total
        return total

    def perp_notional(self) -> float:
        return sum(abs(lg.qty * self._perp.get(s, lg.perp_entry))
                   for s, lg in self.legs.items() if lg.qty != 0)

    def margin_health(self) -> dict:
        """Sante de la marge au niveau du COMPTE (marge croisee).

        Un carry est couvert : la perte sur le short est compensee par le gain
        sur le spot, et le spot sert de collatheral. Le traiter en marge isolee
        declenche des liquidations fictives -- mesure ici : 29 liquidations
        fantomes sur deux ans, alors que la position etait delta neutre.

        La vraie condition de liquidation est au niveau du compte :
            equity < taux_de_marge_maintenance * notionnel_perp_total
        Pour une position reellement neutre, elle ne se declenche que si la
        BASE s'ecarte violemment, ce qui est precisement le risque a suivre.
        """
        notional = self.perp_notional()
        maintenance = self.mmr * notional
        eq = self.equity()
        return {
            "perp_notional": notional,
            "maintenance": maintenance,
            "equity": eq,
            "buffer": eq - maintenance,
            "ratio": eq / maintenance if maintenance > 0 else float("inf"),
            # derive de base qui effacerait le coussin
            "basis_room": ((eq - maintenance) / notional) if notional > 0 else float("inf"),
        }

    def check_liquidations(self, ts: float) -> list[str]:
        """Liquidation du COMPTE si l'equity passe sous la marge de maintenance.

        C'est tout ou rien : l'exchange ferme les positions et le portefeuille
        se retrouve long spot nu, donc expose au prix -- l'inverse exact de ce
        que la strategie promet.
        """
        h = self.margin_health()
        if h["perp_notional"] <= 0 or h["equity"] >= h["maintenance"]:
            return []
        hit = []
        for sym, lg in list(self.legs.items()):
            if lg.qty == 0:
                continue
            sp = self._spot.get(sym, lg.spot_entry)
            pp = self._perp.get(sym, lg.perp_entry)
            self.close_carry(sym, sp, pp, 1e9, ts, reason="LIQUIDATION COMPTE")
            hit.append(sym)
        if hit:
            self.liquidations += 1
        return hit

    # ------------------------------------------------------------- metriques

    def stats(self, bars_per_year: int = 8760) -> dict:
        eq = self.equity()
        curve = np.array([p["equity"] for p in self.equity_curve], dtype=float)
        closed = [t for t in self.trades if t.action == "CLOSE"]
        out = {
            "equity": eq,
            "initial_equity": self.initial_equity,
            "cash": self.cash,
            "total_return": eq / self.initial_equity - 1.0,
            "funding_pnl": self.total_funding,
            "basis_pnl": self.total_basis_pnl + self.unrealized_total(),
            "unrealized_pnl": self.unrealized_total(),
            "fees_paid": self.total_fees,
            "borrow_cost": self.total_borrow_cost,
            "gross_exposure": self.gross_notional(),
            "net_exposure": self.net_price_exposure(),
            "margin_used": self.margin_used(),
            "margin_ratio": self.margin_used() / eq if eq > 0 else 0.0,
            "leverage": self.gross_notional() / eq if eq > 0 else 0.0,
            "open_positions": sum(1 for l in self.legs.values() if l.qty != 0),
            "liquidations": self.liquidations,
            "peak_equity": self.peak_equity,
            "drawdown": eq / self.peak_equity - 1.0 if self.peak_equity > 0 else 0.0,
            "round_trips": len(closed),
            "n_fills": len(self.trades),
        }
        if curve.size > 2:
            peak = np.maximum.accumulate(curve)
            out["max_drawdown"] = float((curve / peak - 1).min())
            r = np.diff(curve) / np.maximum(curve[:-1], 1e-9)
            r = r[np.isfinite(r)]
            if r.size > 2 and r.std() > 0:
                out["sharpe"] = float(r.mean() / r.std() * np.sqrt(bars_per_year))
                out["volatility"] = float(r.std() * np.sqrt(bars_per_year))
            else:
                out["sharpe"] = out["volatility"] = 0.0
        else:
            out["max_drawdown"] = out["sharpe"] = out["volatility"] = 0.0

        if closed:
            wins = [t for t in closed if t.pnl > 0]
            out["win_rate"] = len(wins) / len(closed)
            gains = sum(t.pnl for t in wins)
            loss = abs(sum(t.pnl for t in closed if t.pnl < 0))
            out["profit_factor"] = gains / loss if loss > 0 else float("inf")
            out["avg_hold_h"] = float(np.mean([t.hold_h for t in closed]))
            out["best_trade"] = max(t.pnl for t in closed)
            out["worst_trade"] = min(t.pnl for t in closed)
        else:
            out["win_rate"] = out["profit_factor"] = 0.0
            out["avg_hold_h"] = out["best_trade"] = out["worst_trade"] = 0.0

        h = self.margin_health()
        out["margin_ratio_health"] = h["ratio"]
        out["margin_buffer"] = h["buffer"]
        # marge de manoeuvre sur la base avant appel de marge
        out["basis_room"] = h["basis_room"]
        drifts = [abs(lg.basis_drift(self._spot.get(s, lg.spot_entry),
                                     self._perp.get(s, lg.perp_entry)))
                  for s, lg in self.legs.items() if lg.qty != 0]
        out["max_basis_drift"] = float(max(drifts)) if drifts else 0.0
        return out

    # ------------------------------------------------------- persistance

    def to_dict(self) -> dict:
        """Etat complet, serialisable. Un test papier qui perd tout au
        redemarrage ne prouve rien : il faut pouvoir le laisser tourner des
        semaines et survivre a une coupure."""
        return {
            "version": 1,
            "initial_equity": self.initial_equity,
            "cash": self.cash,
            "leverage": self.leverage,
            "mmr": self.mmr,
            "peak_equity": self.peak_equity,
            "total_fees": self.total_fees,
            "total_funding": self.total_funding,
            "total_basis_pnl": self.total_basis_pnl,
            "total_borrow_cost": self.total_borrow_cost,
            "liquidations": self.liquidations,
            "legs": {s: vars(lg) for s, lg in self.legs.items() if lg.qty != 0},
            "trades": [vars(t) for t in self.trades[-500:]],
            "equity_curve": self.equity_curve[-5000:],
            "spot": self._spot,
            "perp": self._perp,
        }

    def load_dict(self, d: dict) -> None:
        self.initial_equity = d.get("initial_equity", self.initial_equity)
        self.cash = d.get("cash", self.cash)
        self.peak_equity = d.get("peak_equity", self.peak_equity)
        self.total_fees = d.get("total_fees", 0.0)
        self.total_funding = d.get("total_funding", 0.0)
        self.total_basis_pnl = d.get("total_basis_pnl", 0.0)
        self.total_borrow_cost = d.get("total_borrow_cost", 0.0)
        self.liquidations = d.get("liquidations", 0)
        self.legs = {s: CarryLeg(**v) for s, v in (d.get("legs") or {}).items()}
        self.trades = [CarryTrade(**t) for t in (d.get("trades") or [])]
        self.equity_curve = list(d.get("equity_curve") or [])
        self._spot = dict(d.get("spot") or {})
        self._perp = dict(d.get("perp") or {})

    def positions_snapshot(self) -> list[dict]:
        rows = []
        eq = self.equity()
        for sym, lg in self.legs.items():
            if lg.qty == 0:
                continue
            sp = self._spot.get(sym, lg.spot_entry)
            pp = self._perp.get(sym, lg.perp_entry)
            rows.append({
                "symbol": sym,
                "qty": lg.qty,
                "notional": lg.notional(sp),
                "weight": lg.notional(sp) / eq if eq > 0 else 0.0,
                "spot": sp, "perp": pp,
                "spot_entry": lg.spot_entry, "perp_entry": lg.perp_entry,
                "basis": lg.basis_now(sp, pp),
                "basis_entry": lg.basis_entry,
                "basis_pnl": lg.basis_pnl(sp, pp),
                "funding": lg.funding_accrued,
                "fees": lg.fees_paid,
                "pnl": lg.total_pnl(sp, pp),
                "basis_drift": lg.basis_drift(sp, pp),
                "funding_events": lg.n_funding_events,
                "opened_at": lg.opened_at,
            })
        rows.sort(key=lambda r: -abs(r["basis_drift"]))
        return rows
