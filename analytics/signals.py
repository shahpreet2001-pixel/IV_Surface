"""
Phase 6 — Signals & Analytics
===============================
Extracts tradeable signals and market intelligence from the IV surface.

What this module does:
    1. Skew Metrics    — Risk Reversal, Butterfly Spread, Skew Slope
    2. IV vs RV        — Variance Risk Premium (where vol sellers make money)
    3. Term Structure  — Contango/Backwardation detection, event premium
    4. Surface Summary — One-page snapshot of the entire vol landscape

These are the numbers traders look at every morning before the market opens.
"""

import numpy as np
import pandas as pd
from core.bsm import BSM


class SurfaceSignals:
    """
    Extracts signals from a fitted SVI surface.

    All methods take the fitted SVI model and spot price,
    and return metrics that traders use to make decisions.
    """

    def __init__(self, svi, spot: float, r: float = 0.07):
        self.svi = svi
        self.spot = spot
        self.r = r

    # -----------------------------------------------------------------
    # Helper: find strike at a given delta
    # -----------------------------------------------------------------

    def _strike_at_delta(self, target_delta: float, T: float,
                         option_type: str = "call") -> float:
        """
        Find the strike that corresponds to a given BSM delta.

        Example: 25-delta put → the strike where put delta = -0.25
                 25-delta call → the strike where call delta = +0.25

        Uses bisection — simple and robust.
        """
        # Search range: 70% to 130% of spot
        K_low = self.spot * 0.70
        K_high = self.spot * 1.30

        for _ in range(100):
            K_mid = (K_low + K_high) / 2
            iv = self.svi.get_iv(K_mid, self.spot, T, self.r)
            delta = BSM.delta(self.spot, K_mid, T, self.r, iv, option_type)

            if option_type == "call":
                # Call delta decreases as K increases
                if delta > target_delta:
                    K_low = K_mid
                else:
                    K_high = K_mid
            else:
                # Put delta increases (becomes less negative) as K increases
                if delta < target_delta:
                    K_high = K_mid
                else:
                    K_low = K_mid

            if abs(K_high - K_low) < 0.5:
                break

        return K_mid

    # -----------------------------------------------------------------
    # 1. Skew Metrics
    # -----------------------------------------------------------------

    def skew_metrics(self, T_days: int = 30) -> dict:
        """
        Compute the key skew metrics that every options desk monitors.

        Returns:
            25-delta Risk Reversal (RR):
                = IV(25d call) - IV(25d put)
                Negative = market fears downside more than upside
                Typical equity: -2% to -5%

            25-delta Butterfly (BF):
                = [IV(25d call) + IV(25d put)] / 2 - IV(ATM)
                Positive = wings are expensive vs ATM (smile curvature)
                Typical: +0.5% to +2%

            Skew Slope:
                = dIV/dk at ATM (how fast IV changes per unit of log-moneyness)
                More negative = steeper skew

            ATM IV:
                = IV at spot = strike
                The baseline volatility level
        """
        T = T_days / 365.0

        # Find key strikes
        K_atm = self.spot
        K_25d_call = self._strike_at_delta(0.25, T, "call")
        K_25d_put = self._strike_at_delta(-0.25, T, "put")

        # Get IVs at these strikes
        iv_atm = self.svi.get_iv(K_atm, self.spot, T, self.r)
        iv_25d_call = self.svi.get_iv(K_25d_call, self.spot, T, self.r)
        iv_25d_put = self.svi.get_iv(K_25d_put, self.spot, T, self.r)

        # Risk Reversal = call vol - put vol
        risk_reversal = iv_25d_call - iv_25d_put

        # Butterfly = average wing vol - ATM vol
        butterfly = (iv_25d_call + iv_25d_put) / 2 - iv_atm

        # Skew slope: numerical derivative of IV w.r.t. log-moneyness at ATM
        dk = 0.001
        iv_up = self.svi.get_iv(K_atm * np.exp(dk), self.spot, T, self.r)
        iv_down = self.svi.get_iv(K_atm * np.exp(-dk), self.spot, T, self.r)
        skew_slope = (iv_up - iv_down) / (2 * dk)

        return {
            "T_days": T_days,
            "atm_iv": iv_atm,
            "K_25d_call": K_25d_call,
            "K_25d_put": K_25d_put,
            "iv_25d_call": iv_25d_call,
            "iv_25d_put": iv_25d_put,
            "risk_reversal": risk_reversal,
            "butterfly": butterfly,
            "skew_slope": skew_slope,
        }

    def skew_term_structure(self) -> pd.DataFrame:
        """
        Compute skew metrics across ALL expiries.

        This shows how skew changes with time — traders watch this
        to spot term structure anomalies and event premiums.
        """
        expiry_days = [7, 14, 30, 45, 60, 90]
        rows = []

        for days in expiry_days:
            try:
                metrics = self.skew_metrics(days)
                rows.append(metrics)
            except Exception:
                continue

        return pd.DataFrame(rows)

    # -----------------------------------------------------------------
    # 2. IV vs Realized Vol — Variance Risk Premium
    # -----------------------------------------------------------------

    def variance_risk_premium(self, iv_atm: float,
                               realized_vol: float) -> dict:
        """
        Variance Risk Premium = IV - RV

        This is the premium vol sellers collect. It's persistently positive
        because investors are willing to PAY for insurance (options).

        Args:
            iv_atm: current ATM implied vol (from our surface)
            realized_vol: historical realized vol (user provides this)

        Returns:
            Premium metrics and interpretation
        """
        premium = iv_atm - realized_vol
        premium_variance = iv_atm**2 - realized_vol**2

        return {
            "iv": iv_atm,
            "rv": realized_vol,
            "vol_premium": premium,
            "vol_premium_pct": premium / realized_vol * 100 if realized_vol > 0 else 0,
            "variance_premium": premium_variance,
            "signal": "SELL VOL" if premium > 0.02 else
                      ("BUY VOL" if premium < -0.01 else "NEUTRAL"),
            "interpretation": (
                f"IV ({iv_atm*100:.1f}%) is "
                f"{'above' if premium > 0 else 'below'} "
                f"RV ({realized_vol*100:.1f}%) by "
                f"{abs(premium)*100:.1f} vol points. "
                f"{'Options are expensive — favor selling.' if premium > 0.02 else ''}"
                f"{'Options are cheap — favor buying.' if premium < -0.01 else ''}"
                f"{'Near fair value.' if -0.01 <= premium <= 0.02 else ''}"
            ),
        }

    @staticmethod
    def compute_realized_vol(prices: np.ndarray, window: int = 30,
                              annualize: float = 252) -> float:
        """
        Compute realized (historical) volatility from price series.

        Uses close-to-close log returns.

        Args:
            prices: array of daily closing prices
            window: lookback window in days
            annualize: trading days per year (252 for equities)

        Returns:
            Annualized realized volatility
        """
        if len(prices) < window + 1:
            return np.nan

        # Use the last 'window' returns
        log_returns = np.diff(np.log(prices[-(window+1):]))
        return np.std(log_returns) * np.sqrt(annualize)

    # -----------------------------------------------------------------
    # 3. Term Structure Analysis
    # -----------------------------------------------------------------

    def term_structure_analysis(self) -> dict:
        """
        Analyze the ATM term structure.

        Normal (contango):  Near IV < Far IV  →  calm market
        Inverted (backwardation): Near IV > Far IV  →  event/stress ahead

        Returns shape classification and spread metrics.
        """
        expiry_days = [7, 14, 30, 60, 90]
        ivs = {}

        for days in expiry_days:
            T = days / 365.0
            try:
                ivs[days] = self.svi.get_iv(self.spot, self.spot, T, self.r)
            except Exception:
                continue

        if len(ivs) < 2:
            return {"shape": "INSUFFICIENT DATA", "spreads": {}}

        days_list = sorted(ivs.keys())
        iv_list = [ivs[d] for d in days_list]

        # Check if monotonically increasing (contango)
        is_contango = all(iv_list[i] <= iv_list[i+1] for i in range(len(iv_list)-1))
        # Check if monotonically decreasing (backwardation)
        is_backwardation = all(iv_list[i] >= iv_list[i+1] for i in range(len(iv_list)-1))

        if is_contango:
            shape = "CONTANGO (normal — calm market)"
        elif is_backwardation:
            shape = "BACKWARDATION (inverted — stress/event ahead)"
        else:
            shape = "MIXED (possible event between specific tenors)"

        # Compute key spreads
        spreads = {}
        if 7 in ivs and 30 in ivs:
            spreads["7d-30d"] = ivs[7] - ivs[30]
        if 30 in ivs and 90 in ivs:
            spreads["30d-90d"] = ivs[30] - ivs[90]

        # Event detection: if near-term is significantly higher, there's an event
        event_premium = None
        if 7 in ivs and 30 in ivs:
            event_premium = ivs[7] - ivs[30]

        return {
            "shape": shape,
            "ivs": ivs,
            "spreads": spreads,
            "event_premium": event_premium,
            "interpretation": (
                "Near-term vol is elevated — possible event within 7 days"
                if event_premium and event_premium > 0.01
                else "No significant event premium detected"
            ),
        }

    # -----------------------------------------------------------------
    # 4. Implied Move from Straddle
    # -----------------------------------------------------------------

    def implied_move(self, T_days: int = 30) -> dict:
        """
        Compute the market's expected move from an ATM straddle.

        Straddle price / Spot = expected % move
        This is what traders use to estimate earnings moves.

        Args:
            T_days: days to expiry

        Returns:
            Expected move in % and Rs., plus straddle pricing
        """
        T = T_days / 365.0
        K = self.spot
        iv = self.svi.get_iv(K, self.spot, T, self.r)

        call = BSM.call_price(self.spot, K, T, self.r, iv)
        put = BSM.put_price(self.spot, K, T, self.r, iv)
        straddle = call + put

        expected_move_pct = straddle / self.spot * 100
        expected_move_rs = straddle

        # Quick approximation: expected move ~ sigma * sqrt(T) * S
        approx_move = iv * np.sqrt(T) * self.spot

        return {
            "T_days": T_days,
            "atm_iv": iv,
            "call_price": call,
            "put_price": put,
            "straddle_price": straddle,
            "expected_move_pct": expected_move_pct,
            "expected_move_rs": expected_move_rs,
            "approx_move_rs": approx_move,
            "breakeven_up": K + straddle,
            "breakeven_down": K - straddle,
        }

    # -----------------------------------------------------------------
    # 5. Full Surface Summary (Morning Report)
    # -----------------------------------------------------------------

    def morning_report(self) -> None:
        """
        Print a complete surface summary — what a trader looks at
        before the market opens.
        """
        S = self.spot

        print(f"\n  {'='*65}")
        print(f"  SURFACE INTELLIGENCE REPORT")
        print(f"  {'='*65}")
        print(f"  Spot: {S:.0f}")

        # --- ATM Term Structure ---
        print(f"\n  --- ATM Term Structure ---")
        print(f"  {'Expiry':>8} {'ATM IV':>8} {'Total Var':>10} {'Shape':>10}")
        print(f"  {'-'*40}")

        prev_iv = None
        for days in [7, 14, 30, 45, 60, 90]:
            T = days / 365.0
            try:
                iv = self.svi.get_iv(S, S, T, self.r)
                total_var = iv**2 * T
                arrow = ""
                if prev_iv is not None:
                    arrow = "  ^" if iv > prev_iv else "  v"
                print(f"  {days:>6}d {iv*100:>7.2f}% {total_var:>10.6f}{arrow}")
                prev_iv = iv
            except Exception:
                print(f"  {days:>6}d {'ERR':>8}")

        # --- Term Structure Shape ---
        ts = self.term_structure_analysis()
        print(f"\n  Shape: {ts['shape']}")
        print(f"  {ts['interpretation']}")

        # --- Skew Metrics ---
        print(f"\n  --- Skew Metrics Across Expiries ---")
        print(f"  {'Days':>6} {'ATM IV':>8} {'25d RR':>8} {'25d BF':>8} "
              f"{'Skew Slope':>11} {'Put K':>8} {'Call K':>8}")
        print(f"  {'-'*62}")

        for days in [7, 14, 30, 60, 90]:
            try:
                m = self.skew_metrics(days)
                print(f"  {days:>5}d {m['atm_iv']*100:>7.2f}% "
                      f"{m['risk_reversal']*100:>+7.2f}% "
                      f"{m['butterfly']*100:>+7.2f}% "
                      f"{m['skew_slope']*100:>+10.2f}%/k "
                      f"{m['K_25d_put']:>8.0f} {m['K_25d_call']:>8.0f}")
            except Exception:
                print(f"  {days:>5}d {'ERR':>8}")

        # --- Implied Moves ---
        print(f"\n  --- Implied Moves (Straddle) ---")
        print(f"  {'Days':>6} {'Straddle':>10} {'Move %':>8} "
              f"{'Break Up':>10} {'Break Down':>11}")
        print(f"  {'-'*50}")

        for days in [7, 14, 30, 60, 90]:
            try:
                mv = self.implied_move(days)
                print(f"  {days:>5}d {mv['straddle_price']:>9.2f} "
                      f"{mv['expected_move_pct']:>7.2f}% "
                      f"{mv['breakeven_up']:>10.0f} {mv['breakeven_down']:>10.0f}")
            except Exception:
                print(f"  {days:>5}d {'ERR':>10}")

        print(f"\n  {'='*65}")
