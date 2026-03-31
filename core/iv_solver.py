"""
Implied Volatility Solver
=========================
Extracts implied volatility from observed market prices by
numerically inverting the BSM formula.

Primary:  Newton-Raphson (quadratic convergence, uses Vega)
Fallback: Bisection (guaranteed convergence, linear)
"""

import numpy as np
from .bsm import BSM


class IVSolver:
    """
    Newton-Raphson IV extraction with bisection fallback.

    The idea:
        f(sigma) = BSM_price(sigma) - market_price = 0
        f'(sigma) = Vega

        sigma_{n+1} = sigma_n - f(sigma_n) / f'(sigma_n)
    """

    @staticmethod
    def newton_raphson(market_price: float, S: float, K: float, T: float,
                       r: float, option_type: str = "call",
                       sigma_init: float = 0.3, tol: float = 1e-8,
                       max_iter: int = 100) -> dict:
        """
        Newton-Raphson IV solver.

        Args:
            market_price: observed option price
            S, K, T, r:  standard BSM inputs
            option_type:  'call' or 'put'
            sigma_init:   starting guess (0.3 = 30% vol)
            tol:          convergence tolerance
            max_iter:     iteration limit

        Returns:
            dict with keys: iv, iterations, converged, error
        """
        sigma = sigma_init

        for i in range(max_iter):
            price = BSM.price(S, K, T, r, sigma, option_type)
            diff = price - market_price

            if abs(diff) < tol:
                return {
                    "iv": sigma,
                    "iterations": i + 1,
                    "converged": True,
                    "error": abs(diff),
                    "method": "newton_raphson",
                }

            vega = BSM.vega(S, K, T, r, sigma)

            # Vega near zero → Newton step explodes. Fall back.
            if vega < 1e-12:
                return IVSolver.bisection(market_price, S, K, T, r, option_type)

            sigma = sigma - diff / vega
            sigma = max(sigma, 1e-6)
            sigma = min(sigma, 10.0)

        # Newton didn't converge — use bisection
        return IVSolver.bisection(market_price, S, K, T, r, option_type)

    @staticmethod
    def bisection(market_price: float, S: float, K: float, T: float,
                  r: float, option_type: str = "call",
                  sigma_low: float = 1e-6, sigma_high: float = 10.0,
                  tol: float = 1e-8, max_iter: int = 200) -> dict:
        """
        Bisection IV solver — guaranteed convergence fallback.

        BSM price is monotonically increasing in sigma,
        so bisection always works if the root exists within bounds.
        """
        for i in range(max_iter):
            sigma_mid = (sigma_low + sigma_high) / 2.0
            price_mid = BSM.price(S, K, T, r, sigma_mid, option_type)
            diff = price_mid - market_price

            if abs(diff) < tol:
                return {
                    "iv": sigma_mid,
                    "iterations": i + 1,
                    "converged": True,
                    "error": abs(diff),
                    "method": "bisection",
                }

            if diff > 0:
                sigma_high = sigma_mid
            else:
                sigma_low = sigma_mid

        return {
            "iv": (sigma_low + sigma_high) / 2.0,
            "iterations": max_iter,
            "converged": False,
            "error": abs(diff),
            "method": "bisection",
        }

    @staticmethod
    def extract_iv(market_price: float, S: float, K: float, T: float,
                   r: float, option_type: str = "call") -> float:
        """
        Convenience method — returns just the IV as a float.
        Returns NaN if solver fails.
        """
        # Basic sanity checks
        if market_price <= 0 or T <= 0 or S <= 0 or K <= 0:
            return np.nan

        # Intrinsic value check — price must exceed intrinsic
        if option_type.lower() == "call":
            intrinsic = max(S - K * np.exp(-r * T), 0)
        else:
            intrinsic = max(K * np.exp(-r * T) - S, 0)

        if market_price < intrinsic - 1e-6:
            return np.nan

        result = IVSolver.newton_raphson(market_price, S, K, T, r, option_type)

        if result["converged"]:
            return result["iv"]
        return np.nan
