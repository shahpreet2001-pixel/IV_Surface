"""
Black-Scholes-Merton Option Pricing Model
==========================================
Closed-form pricing and Greeks for European options.
No external pricing libraries — everything from first principles.
"""

import numpy as np
from scipy.stats import norm


class BSM:
    """
    Black-Scholes-Merton pricer.

    Provides:
        - Call/Put pricing
        - Full Greeks suite (Delta, Gamma, Vega, Theta, Rho)
        - Put-call parity validation

    All methods are static — no state needed. Pure functions of market inputs.
    """

    # -------------------------------------------------------------------------
    # Core components: d1, d2
    # -------------------------------------------------------------------------

    @staticmethod
    def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        d1 = [ln(S/K) + (r + sigma^2/2) * T] / (sigma * sqrt(T))

        Intuition: number of std devs the stock is above strike,
        adjusted for drift. N(d1) = call delta.
        """
        return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    @staticmethod
    def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        d2 = d1 - sigma * sqrt(T)

        N(d2) = risk-neutral probability of expiring in-the-money.
        """
        return BSM.d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

    # -------------------------------------------------------------------------
    # Pricing
    # -------------------------------------------------------------------------

    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """C = S * N(d1) - K * e^(-rT) * N(d2)"""
        d1 = BSM.d1(S, K, T, r, sigma)
        d2 = d1 - sigma * np.sqrt(T)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """P = K * e^(-rT) * N(-d2) - S * N(-d1)"""
        d1 = BSM.d1(S, K, T, r, sigma)
        d2 = d1 - sigma * np.sqrt(T)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def price(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "call") -> float:
        """Unified pricer — dispatches to call or put."""
        if option_type.lower() == "call":
            return BSM.call_price(S, K, T, r, sigma)
        elif option_type.lower() == "put":
            return BSM.put_price(S, K, T, r, sigma)
        else:
            raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # -------------------------------------------------------------------------
    # Greeks
    # -------------------------------------------------------------------------

    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "call") -> float:
        """
        Delta = dPrice/dS

        Call delta in [0, 1], Put delta in [-1, 0].
        ATM ~ 0.5 (roughly 50% chance of expiring ITM).
        """
        d1 = BSM.d1(S, K, T, r, sigma)
        if option_type.lower() == "call":
            return norm.cdf(d1)
        return norm.cdf(d1) - 1.0

    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Gamma = d2Price/dS2 = dDelta/dS

        Same for calls and puts. Peaks ATM near expiry.
        """
        d1 = BSM.d1(S, K, T, r, sigma)
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))

    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Vega = dPrice/dsigma (per 1 unit = 100% vol)

        Same for calls and puts. Peaks ATM, increases with T.
        Key Greek for IV extraction — used as Newton-Raphson derivative.
        """
        d1 = BSM.d1(S, K, T, r, sigma)
        return S * norm.pdf(d1) * np.sqrt(T)

    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "call") -> float:
        """
        Theta = dPrice/dT (per year — divide by 365 for daily)

        Almost always negative. "Theta is the rent you pay for holding gamma."
        """
        d1 = BSM.d1(S, K, T, r, sigma)
        d2 = d1 - sigma * np.sqrt(T)
        common = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))

        if option_type.lower() == "call":
            return common - r * K * np.exp(-r * T) * norm.cdf(d2)
        return common + r * K * np.exp(-r * T) * norm.cdf(-d2)

    @staticmethod
    def rho(S: float, K: float, T: float, r: float, sigma: float,
            option_type: str = "call") -> float:
        """
        Rho = dPrice/dr

        Least important for short-dated equity options.
        """
        d2 = BSM.d2(S, K, T, r, sigma)
        if option_type.lower() == "call":
            return K * T * np.exp(-r * T) * norm.cdf(d2)
        return -K * T * np.exp(-r * T) * norm.cdf(-d2)

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    @staticmethod
    def put_call_parity_check(S: float, K: float, T: float, r: float,
                               sigma: float, tol: float = 1e-10) -> dict:
        """
        Put-Call Parity: C - P = S - K * e^(-rT)

        Not a model — a no-arbitrage identity.
        If this fails, the pricer is broken.
        """
        C = BSM.call_price(S, K, T, r, sigma)
        P = BSM.put_price(S, K, T, r, sigma)
        lhs = C - P
        rhs = S - K * np.exp(-r * T)
        error = abs(lhs - rhs)

        return {
            "call_price": C,
            "put_price": P,
            "C_minus_P": lhs,
            "S_minus_PV_K": rhs,
            "error": error,
            "parity_holds": error < tol,
        }
