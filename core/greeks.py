"""
Surface-Aware Greeks
====================
Phase 5: Greeks that account for how IV changes with spot and time.

Standard BSM Greeks assume volatility is CONSTANT (flat surface).
That's wrong — we proved it by building the surface.

Surface-aware Greeks add correction terms using the surface shape:

    Adjusted Delta = BSM Delta + Vega * (dsigma/dS)
                     ─────────   ─────────────────
                     flat vol     correction from
                     assumption   the surface skew

These are the Greeks real trading desks use for hedging.
"""

import numpy as np
from core.bsm import BSM


class SurfaceGreeks:
    """
    Computes Greeks that incorporate the volatility surface.

    Instead of assuming sigma is constant, we use the fitted SVI surface
    to compute how sigma changes when spot or time moves. This gives
    hedge ratios that actually work in practice.
    """

    def __init__(self, svi_model, S: float, r: float = 0.07):
        """
        Args:
            svi_model: fitted SVI object (must have get_iv() available)
            S: current spot price
            r: risk-free rate
        """
        self.svi = svi_model
        self.S = S
        self.r = r

    # =========================================================================
    # Surface derivatives — how IV changes with spot and time
    # =========================================================================

    def dsigma_dS(self, K: float, T: float, dS: float = None) -> float:
        """
        Compute dsigma/dS numerically — how IV changes when spot moves.

        This captures the SKEW EFFECT:
        - In equities, dsigma/dS is typically NEGATIVE
        - When spot drops, IV goes UP (skew)
        - When spot rises, IV goes DOWN

        Uses central difference: dsigma/dS ~ [sigma(S+h) - sigma(S-h)] / (2h)

        A smaller bump (dS) gives more precision but risks numerical noise.
        We use 0.1% of spot — standard practice.
        """
        if dS is None:
            dS = self.S * 0.001  # 0.1% bump = 22 points for Nifty at 22000

        iv_up = self.svi.get_iv(K, self.S + dS, T, self.r)
        iv_down = self.svi.get_iv(K, self.S - dS, T, self.r)

        return (iv_up - iv_down) / (2 * dS)

    def dsigma_dT(self, K: float, T: float, dT: float = 1/365) -> float:
        """
        Compute dsigma/dT — how IV changes as time passes.

        This captures the TERM STRUCTURE EFFECT:
        - Near events (earnings), short-term IV is elevated
        - As time passes and events resolve, IV can drop sharply

        Uses forward difference: dsigma/dT ~ [sigma(T) - sigma(T-h)] / h
        (forward because we can't go backward in time)
        """
        if T <= dT:
            # Too close to expiry, use forward
            iv_now = self.svi.get_iv(K, self.S, T, self.r)
            iv_later = self.svi.get_iv(K, self.S, T + dT, self.r)
            return (iv_later - iv_now) / dT

        iv_now = self.svi.get_iv(K, self.S, T, self.r)
        iv_earlier = self.svi.get_iv(K, self.S, T - dT, self.r)

        return (iv_now - iv_earlier) / dT

    # =========================================================================
    # Adjusted Greeks — the real deal
    # =========================================================================

    def adjusted_delta(self, K: float, T: float,
                       option_type: str = "call") -> dict:
        """
        Surface-adjusted Delta.

        Delta_adj = Delta_BSM + Vega * (dsigma/dS)

        The correction term Vega * dsigma/dS is called the "skew delta"
        or "shadow delta". It accounts for the fact that when spot moves,
        the relevant IV also changes.

        Returns dict with BSM delta, adjustment, and total adjusted delta.
        """
        iv = self.svi.get_iv(K, self.S, T, self.r)

        # Standard BSM delta (assumes flat vol)
        delta_bsm = BSM.delta(self.S, K, T, self.r, iv, option_type)

        # Vega — sensitivity to vol
        vega = BSM.vega(self.S, K, T, self.r, iv)

        # How much does IV change when spot moves Rs.1?
        dsdS = self.dsigma_dS(K, T)

        # The correction: when spot moves Rs.1, IV changes by dsdS,
        # and that IV change moves the price by vega * dsdS
        skew_adjustment = vega * dsdS

        # Total adjusted delta
        delta_adj = delta_bsm + skew_adjustment

        return {
            "delta_bsm": delta_bsm,
            "delta_adj": delta_adj,
            "skew_adjustment": skew_adjustment,
            "vega": vega,
            "dsigma_dS": dsdS,
            "iv": iv,
        }

    def adjusted_theta(self, K: float, T: float,
                       option_type: str = "call") -> dict:
        """
        Surface-adjusted Theta.

        Theta_adj = Theta_BSM + Vega * (dsigma/dT)

        Standard theta only captures time decay at constant vol.
        The adjustment adds the effect of IV changing as time passes
        (term structure roll-down).
        """
        iv = self.svi.get_iv(K, self.S, T, self.r)

        theta_bsm = BSM.theta(self.S, K, T, self.r, iv, option_type) / 365  # per day
        vega = BSM.vega(self.S, K, T, self.r, iv)
        dsdT = self.dsigma_dT(K, T)

        term_adjustment = vega * dsdT / 365  # per day

        return {
            "theta_bsm": theta_bsm,
            "theta_adj": theta_bsm + term_adjustment,
            "term_adjustment": term_adjustment,
            "dsigma_dT": dsdT,
            "iv": iv,
        }

    def full_greeks(self, K: float, T: float,
                    option_type: str = "call") -> dict:
        """
        Compute ALL Greeks — both standard BSM and surface-adjusted.

        This is what you'd show on a risk dashboard:
        - Delta (adjusted for skew)
        - Gamma (standard — same for both)
        - Vega (standard — same for both)
        - Theta (adjusted for term structure)
        """
        iv = self.svi.get_iv(K, self.S, T, self.r)

        delta_info = self.adjusted_delta(K, T, option_type)
        theta_info = self.adjusted_theta(K, T, option_type)

        return {
            "strike": K,
            "T_days": T * 365,
            "option_type": option_type,
            "iv": iv,

            # Delta
            "delta_bsm": delta_info["delta_bsm"],
            "delta_adj": delta_info["delta_adj"],
            "delta_skew_adj": delta_info["skew_adjustment"],

            # Gamma (no surface adjustment — same either way)
            "gamma": BSM.gamma(self.S, K, T, self.r, iv),

            # Vega
            "vega": BSM.vega(self.S, K, T, self.r, iv),

            # Theta
            "theta_bsm": theta_info["theta_bsm"],
            "theta_adj": theta_info["theta_adj"],
            "theta_term_adj": theta_info["term_adjustment"],

            # Surface derivatives (for reference)
            "dsigma_dS": delta_info["dsigma_dS"],
            "dsigma_dT": theta_info["dsigma_dT"],
        }

    # =========================================================================
    # Scenario Analysis — PnL heatmap
    # =========================================================================

    def scenario_pnl(self, K: float, T: float, option_type: str = "call",
                     spot_bumps_pct: list = None,
                     vol_bumps_pct: list = None) -> dict:
        """
        PnL scenario matrix — the risk manager's morning report.

        Computes option PnL under every combination of:
        - Spot move (e.g., -5%, -2%, 0%, +2%, +5%)
        - Vol move  (e.g., -3%, -1%, 0%, +1%, +3%)

        This shows how the position behaves in different market regimes:
        - Crash scenario:     spot -5%, vol +3%
        - Rally scenario:     spot +5%, vol -1%
        - Vol spike (no move): spot 0%, vol +3%
        - Quiet decay:        spot 0%, vol -1%

        Returns:
            dict with 'spot_bumps', 'vol_bumps', 'pnl_matrix', 'current_price'
        """
        if spot_bumps_pct is None:
            spot_bumps_pct = [-5, -3, -2, -1, 0, 1, 2, 3, 5]
        if vol_bumps_pct is None:
            vol_bumps_pct = [-3, -2, -1, 0, 1, 2, 3]

        iv = self.svi.get_iv(K, self.S, T, self.r)
        current_price = BSM.price(self.S, K, T, self.r, iv, option_type)

        pnl_matrix = []
        for spot_bump in spot_bumps_pct:
            row = []
            for vol_bump in vol_bumps_pct:
                new_S = self.S * (1 + spot_bump / 100)
                new_iv = iv + vol_bump / 100

                # Guard against negative vol
                new_iv = max(new_iv, 0.01)

                new_price = BSM.price(new_S, K, T, self.r, new_iv, option_type)
                pnl = new_price - current_price
                row.append(pnl)
            pnl_matrix.append(row)

        return {
            "spot_bumps": spot_bumps_pct,
            "vol_bumps": vol_bumps_pct,
            "pnl_matrix": pnl_matrix,
            "current_price": current_price,
            "current_iv": iv,
            "strike": K,
            "option_type": option_type,
        }

    # =========================================================================
    # Portfolio Greeks — aggregate across multiple options
    # =========================================================================

    def portfolio_greeks(self, positions: list) -> dict:
        """
        Compute aggregate Greeks for a portfolio of options.

        Args:
            positions: list of dicts, each with:
                {
                    'strike': 22000,
                    'T_days': 30,
                    'option_type': 'call',
                    'quantity': 10,       # positive = long, negative = short
                    'lot_size': 50,       # Nifty lot size
                }

        Returns:
            dict with per-position and total portfolio Greeks
        """
        portfolio = []
        totals = {
            "delta_bsm": 0, "delta_adj": 0,
            "gamma": 0, "vega": 0,
            "theta_bsm": 0, "theta_adj": 0,
        }

        for pos in positions:
            K = pos["strike"]
            T = pos["T_days"] / 365.0
            opt_type = pos["option_type"]
            qty = pos["quantity"] * pos.get("lot_size", 50)

            greeks = self.full_greeks(K, T, opt_type)

            position_greeks = {
                "strike": K,
                "T_days": pos["T_days"],
                "type": opt_type,
                "qty": qty,
                "iv": greeks["iv"],
                "delta_bsm": greeks["delta_bsm"] * qty,
                "delta_adj": greeks["delta_adj"] * qty,
                "gamma": greeks["gamma"] * qty,
                "vega": greeks["vega"] * qty,
                "theta_bsm": greeks["theta_bsm"] * qty,
                "theta_adj": greeks["theta_adj"] * qty,
            }

            portfolio.append(position_greeks)

            for key in totals:
                totals[key] += position_greeks[key]

        return {
            "positions": portfolio,
            "totals": totals,
            "spot": self.S,
        }
