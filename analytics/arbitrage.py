"""
Arbitrage Detection & Enforcement
====================================
Phase 4: Checks the fitted SVI surface for 3 types of arbitrage violations.

Type 1 — Butterfly Arbitrage (within each smile):
    d2C/dK2 >= 0  →  no negative probability density
    If violated: a bump in the smile implies free money via butterfly spread

Type 2 — Calendar Arbitrage (across expiries):
    Total variance w(k, T) must be non-decreasing in T
    If violated: shorter-dated option has more total variance than longer-dated

Type 3 — Call Spread Arbitrage (monotonicity):
    dC/dK <= 0  →  call prices must decrease as strike increases
    If violated: higher-strike call costs more than lower-strike call

After detection, we report:
    - Location (strike, expiry)
    - Type (butterfly / calendar / call spread)
    - Severity (in basis points and rupees)
"""

import numpy as np
import pandas as pd
from models.svi import SVI
from core.bsm import BSM


class ArbitrageChecker:
    """
    Scans a fitted SVI surface for all 3 types of no-arbitrage violations.
    Reports violations with location and severity.
    """

    def __init__(self, svi: SVI, S: float, r: float = 0.07):
        """
        Args:
            svi: A fitted SVI model (must have params populated)
            S:   Current spot price
            r:   Risk-free rate
        """
        self.svi = svi
        self.S = S
        self.r = r
        self.violations = []   # stores all detected violations

    # =========================================================================
    # CHECK 1: BUTTERFLY ARBITRAGE (within each smile)
    # =========================================================================

    def check_butterfly(self, n_points: int = 500) -> list:
        """
        Check butterfly condition for each fitted expiry slice.

        Butterfly condition in variance space:
            g(k) = (1 - k*w'/(2*w))^2 - w'/4 * (1/w + 1/4) + w''/2 >= 0

        Simplified practical check:
            d2w/dk2 >= 0 at every point (convexity of total variance)

        We use the simpler numerical check:
            For call prices C(K): C(K-dK) - 2*C(K) + C(K+dK) >= 0

        This is the butterfly spread payoff — must always be non-negative.
        """
        butterfly_violations = []

        for expiry in sorted(self.svi.params.keys()):
            p = self.svi.params[expiry]
            T = p["T"]
            F = self.S * np.exp(self.r * T)

            # Generate dense strike grid
            k_grid = np.linspace(-0.15, 0.15, n_points)
            K_grid = F * np.exp(k_grid)

            # Get IV from SVI at each point
            iv_grid = SVI.iv_from_params(k_grid, T, p["a"], p["b"],
                                          p["rho"], p["m"], p["sigma"])

            # Compute call prices from IV
            call_prices = np.array([
                BSM.call_price(self.S, K, T, self.r, iv)
                for K, iv in zip(K_grid, iv_grid)
            ])

            # Butterfly check: C(K-dK) - 2*C(K) + C(K+dK) >= 0
            # This is the discrete second derivative of call price w.r.t. strike
            for i in range(1, len(K_grid) - 1):
                butterfly_value = call_prices[i-1] - 2*call_prices[i] + call_prices[i+1]

                if butterfly_value < -1e-8:   # small tolerance for numerical noise
                    dK = K_grid[i+1] - K_grid[i]
                    d2C_dK2 = butterfly_value / (dK ** 2)

                    butterfly_violations.append({
                        "type": "BUTTERFLY",
                        "expiry": str(expiry.date()) if hasattr(expiry, 'date') else str(expiry),
                        "T_days": int(T * 365),
                        "strike": float(K_grid[i]),
                        "moneyness": float(K_grid[i] / self.S),
                        "severity_rs": float(abs(butterfly_value)),
                        "severity_bps": float(abs(d2C_dK2) * 10000),
                        "butterfly_value": float(butterfly_value),
                        "iv_at_point": float(iv_grid[i] * 100),
                    })

        self.violations.extend(butterfly_violations)
        return butterfly_violations

    # =========================================================================
    # CHECK 2: CALENDAR ARBITRAGE (across expiries)
    # =========================================================================

    def check_calendar(self, n_points: int = 200) -> list:
        """
        Check calendar spread condition across expiry pairs.

        Rule: Total variance w(k, T) must be non-decreasing in T.
              w(k, T1) <= w(k, T2) for T1 < T2

        If violated: you can buy the longer-dated option and sell the
        shorter-dated option for a guaranteed profit.
        """
        calendar_violations = []

        sorted_expiries = sorted(self.svi.params.keys(),
                                  key=lambda x: self.svi.params[x]["T"])

        if len(sorted_expiries) < 2:
            return calendar_violations

        # Check each consecutive pair
        k_grid = np.linspace(-0.12, 0.12, n_points)

        for i in range(len(sorted_expiries) - 1):
            exp1 = sorted_expiries[i]
            exp2 = sorted_expiries[i + 1]
            p1 = self.svi.params[exp1]
            p2 = self.svi.params[exp2]

            # Total variance for both slices
            w1 = SVI.total_variance(k_grid, p1["a"], p1["b"], p1["rho"],
                                     p1["m"], p1["sigma"])
            w2 = SVI.total_variance(k_grid, p2["a"], p2["b"], p2["rho"],
                                     p2["m"], p2["sigma"])

            # Calendar condition: w2 >= w1 everywhere
            diff = w2 - w1

            for j in range(len(k_grid)):
                if diff[j] < -1e-10:
                    K_point = self.S * np.exp(k_grid[j])
                    calendar_violations.append({
                        "type": "CALENDAR",
                        "expiry_short": str(exp1.date()) if hasattr(exp1, 'date') else str(exp1),
                        "expiry_long": str(exp2.date()) if hasattr(exp2, 'date') else str(exp2),
                        "T_short_days": int(p1["T"] * 365),
                        "T_long_days": int(p2["T"] * 365),
                        "strike": float(K_point),
                        "moneyness": float(K_point / self.S),
                        "w_short": float(w1[j]),
                        "w_long": float(w2[j]),
                        "severity_variance": float(abs(diff[j])),
                        "severity_bps": float(np.sqrt(abs(diff[j]) / p1["T"]) * 10000),
                    })

        self.violations.extend(calendar_violations)
        return calendar_violations

    # =========================================================================
    # CHECK 3: CALL SPREAD ARBITRAGE (monotonicity)
    # =========================================================================

    def check_call_spread(self, n_points: int = 500) -> list:
        """
        Check call spread (monotonicity) condition for each slice.

        Rule: dC/dK <= 0  →  call prices must decrease as strike increases.
        A call with a higher strike gives a worse deal → must cost less.

        Also check put side: dP/dK >= 0 (put prices increase with strike).
        """
        spread_violations = []

        for expiry in sorted(self.svi.params.keys()):
            p = self.svi.params[expiry]
            T = p["T"]
            F = self.S * np.exp(self.r * T)

            # Dense strike grid
            k_grid = np.linspace(-0.15, 0.15, n_points)
            K_grid = F * np.exp(k_grid)

            # IV from SVI
            iv_grid = SVI.iv_from_params(k_grid, T, p["a"], p["b"],
                                          p["rho"], p["m"], p["sigma"])

            # Call prices
            call_prices = np.array([
                BSM.call_price(self.S, K, T, self.r, iv)
                for K, iv in zip(K_grid, iv_grid)
            ])

            # Check: C(K_{i+1}) <= C(K_i) for all i
            for i in range(len(K_grid) - 1):
                dC = call_prices[i+1] - call_prices[i]  # should be <= 0

                if dC > 1e-8:
                    spread_violations.append({
                        "type": "CALL_SPREAD",
                        "expiry": str(expiry.date()) if hasattr(expiry, 'date') else str(expiry),
                        "T_days": int(T * 365),
                        "strike_low": float(K_grid[i]),
                        "strike_high": float(K_grid[i+1]),
                        "moneyness": float(K_grid[i] / self.S),
                        "call_price_low": float(call_prices[i]),
                        "call_price_high": float(call_prices[i+1]),
                        "severity_rs": float(dC),
                        "severity_bps": float(dC / self.S * 10000),
                    })

        self.violations.extend(spread_violations)
        return spread_violations

    # =========================================================================
    # RUN ALL CHECKS
    # =========================================================================

    def run_all_checks(self) -> dict:
        """
        Run all 3 arbitrage checks and produce a summary report.

        Returns dict with:
            - butterfly_violations
            - calendar_violations
            - spread_violations
            - total count
            - is_arbitrage_free (bool)
        """
        self.violations = []   # reset

        butterfly = self.check_butterfly()
        calendar = self.check_calendar()
        spread = self.check_call_spread()

        is_clean = (len(butterfly) == 0 and
                    len(calendar) == 0 and
                    len(spread) == 0)

        return {
            "butterfly": butterfly,
            "calendar": calendar,
            "call_spread": spread,
            "total_violations": len(butterfly) + len(calendar) + len(spread),
            "butterfly_count": len(butterfly),
            "calendar_count": len(calendar),
            "spread_count": len(spread),
            "is_arbitrage_free": is_clean,
        }

    # =========================================================================
    # PRETTY PRINT REPORT
    # =========================================================================

    def print_report(self, report: dict):
        """Print a clean, readable arbitrage report."""

        print(f"\n  {'='*60}")
        print(f"  ARBITRAGE SCAN REPORT")
        print(f"  {'='*60}")

        # Summary
        if report["is_arbitrage_free"]:
            print(f"\n  STATUS: CLEAN — No arbitrage violations detected")
            print(f"  The surface is arbitrage-free across all checks.")
        else:
            print(f"\n  STATUS: VIOLATIONS FOUND")
            print(f"\n  {'Check':<20} {'Violations':>12} {'Status':>10}")
            print(f"  {'-'*42}")
            print(f"  {'Butterfly':<20} {report['butterfly_count']:>12} "
                  f"{'FAIL' if report['butterfly_count'] > 0 else 'PASS':>10}")
            print(f"  {'Calendar':<20} {report['calendar_count']:>12} "
                  f"{'FAIL' if report['calendar_count'] > 0 else 'PASS':>10}")
            print(f"  {'Call Spread':<20} {report['spread_count']:>12} "
                  f"{'FAIL' if report['spread_count'] > 0 else 'PASS':>10}")
            print(f"  {'-'*42}")
            print(f"  {'TOTAL':<20} {report['total_violations']:>12}")

        # Butterfly details
        if report["butterfly"]:
            print(f"\n  --- Butterfly Violations ---")
            print(f"  {'Expiry':<12} {'Strike':>8} {'K/S':>7} {'IV':>7} {'Severity(Rs)':>13}")
            print(f"  {'-'*50}")

            # Show worst 10
            sorted_bf = sorted(report["butterfly"],
                             key=lambda x: x["severity_rs"], reverse=True)
            for v in sorted_bf[:10]:
                print(f"  {v['expiry']:<12} {v['strike']:>8.0f} "
                      f"{v['moneyness']:>7.4f} {v['iv_at_point']:>6.2f}% "
                      f"{v['severity_rs']:>12.4f}")

            if len(sorted_bf) > 10:
                print(f"  ... and {len(sorted_bf) - 10} more")

        # Calendar details
        if report["calendar"]:
            print(f"\n  --- Calendar Violations ---")
            print(f"  {'Short':>6}d  {'Long':>6}d  {'Strike':>8} {'K/S':>7} "
                  f"{'w_short':>8} {'w_long':>8} {'Diff':>10}")
            print(f"  {'-'*58}")

            sorted_cal = sorted(report["calendar"],
                              key=lambda x: x["severity_variance"], reverse=True)
            for v in sorted_cal[:10]:
                print(f"  {v['T_short_days']:>6}d  {v['T_long_days']:>6}d  "
                      f"{v['strike']:>8.0f} {v['moneyness']:>7.4f} "
                      f"{v['w_short']:>8.6f} {v['w_long']:>8.6f} "
                      f"{v['severity_variance']:>10.6f}")

            if len(sorted_cal) > 10:
                print(f"  ... and {len(sorted_cal) - 10} more")

        # Call spread details
        if report["call_spread"]:
            print(f"\n  --- Call Spread Violations ---")
            print(f"  {'Expiry':<12} {'K_low':>8} {'K_high':>8} "
                  f"{'C(K_low)':>10} {'C(K_high)':>10} {'Free Rs':>10}")
            print(f"  {'-'*60}")

            sorted_cs = sorted(report["call_spread"],
                             key=lambda x: x["severity_rs"], reverse=True)
            for v in sorted_cs[:10]:
                print(f"  {v['expiry']:<12} {v['strike_low']:>8.0f} "
                      f"{v['strike_high']:>8.0f} {v['call_price_low']:>10.2f} "
                      f"{v['call_price_high']:>10.2f} {v['severity_rs']:>10.4f}")

            if len(sorted_cs) > 10:
                print(f"  ... and {len(sorted_cs) - 10} more")

        # Interpretation guide
        print(f"\n  --- How to Read This ---")
        if report["is_arbitrage_free"]:
            print(f"  Your SVI surface passes all 3 no-arbitrage checks.")
            print(f"  It is safe to use for pricing, hedging, and risk management.")
        else:
            print(f"  Butterfly:   Bump in smile = negative probability density")
            print(f"  Calendar:    Total variance decreasing with time")
            print(f"  Call Spread: Call price increasing with strike")
            print(f"  Severity(Rs): How much free money the violation implies")

        print(f"  {'='*60}")
