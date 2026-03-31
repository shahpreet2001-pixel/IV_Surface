"""
SVI (Stochastic Volatility Inspired) Model
============================================
Gatheral (2004) parameterization of the implied volatility smile.

The SVI formula models TOTAL VARIANCE (not IV directly):

    w(k) = a + b * [rho*(k - m) + sqrt((k - m)^2 + sigma^2)]

where:
    k     = log(K/F)     → log-moneyness (F = forward price = S * e^(rT))
    w     = IV^2 * T     → total implied variance
    a     = overall variance level
    b     = wing slope angle (controls how fast wings rise)
    rho   = skew/asymmetry (-1 < rho < 1, negative for equities)
    m     = horizontal shift of the smile minimum
    sigma = smoothness of the ATM vertex (sigma > 0)

Why SVI?
    - Only 5 parameters per smile slice
    - Closed-form (no simulation needed)
    - Captures skew + smile with minimal params
    - Wings grow like sqrt(|k|) — matches Lee's moment formula
    - Industry standard since Gatheral's 2004 paper
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class SVI:
    """
    SVI smile parameterization.

    Fits one expiry slice at a time (the smile for a given T).
    The full surface is built by fitting SVI to each expiry independently,
    then interpolating between slices.
    """

    def __init__(self):
        # Fitted parameters — one set per expiry
        # key = expiry_date, value = dict of {a, b, rho, m, sigma}
        self.params = {}

    # -------------------------------------------------------------------------
    # Core SVI formula
    # -------------------------------------------------------------------------

    @staticmethod
    def total_variance(k: np.ndarray, a: float, b: float, rho: float,
                       m: float, sigma: float) -> np.ndarray:
        """
        SVI total variance formula.

        w(k) = a + b * [rho*(k-m) + sqrt((k-m)^2 + sigma^2)]

        Args:
            k: log-moneyness array, k = log(K/F)
            a, b, rho, m, sigma: SVI parameters

        Returns:
            Total variance w = IV^2 * T
        """
        km = k - m
        return a + b * (rho * km + np.sqrt(km**2 + sigma**2))

    @staticmethod
    def iv_from_params(k: np.ndarray, T: float, a: float, b: float,
                       rho: float, m: float, sigma: float) -> np.ndarray:
        """
        Convert SVI total variance back to implied volatility.

        IV = sqrt(w / T) = sqrt(total_variance / T)
        """
        w = SVI.total_variance(k, a, b, rho, m, sigma)

        # Guard against negative variance (can happen during optimization)
        w = np.maximum(w, 1e-10)

        return np.sqrt(w / T)

    # -------------------------------------------------------------------------
    # Calibration (Fitting)
    # -------------------------------------------------------------------------

    @staticmethod
    def _objective(params: np.ndarray, k: np.ndarray, iv_market: np.ndarray,
                   T: float, weights: np.ndarray = None) -> float:
        """
        Objective function for SVI calibration.

        Minimizes: sum of weighted squared errors between
                   market IV and SVI-predicted IV.

        We fit in IV space (not variance) because:
        - Traders think in vol terms
        - Errors in vol space are more interpretable
        - ATM errors matter more than deep wing errors
        """
        a, b, rho, m, sigma = params
        iv_model = SVI.iv_from_params(k, T, a, b, rho, m, sigma)

        errors = iv_model - iv_market

        if weights is not None:
            errors = errors * weights

        return np.sum(errors**2)

    def fit_slice(self, df_slice: pd.DataFrame, T: float,
                  weight_by_vega: bool = True) -> dict:
        """
        Fit SVI to a single expiry slice.

        Args:
            df_slice: DataFrame for one expiry with columns
                      [log_moneyness, iv_computed, spot, strike, T]
            T: time to expiry in years
            weight_by_vega: if True, weight by Vega (ATM matters more)

        Returns:
            dict with fitted parameters and fit quality metrics
        """
        k = df_slice["log_moneyness"].values
        iv_market = df_slice["iv_computed"].values

        # Weights: Vega-like weighting (ATM has more weight)
        # Approximation: weight = exp(-k^2 / (2 * 0.1^2))
        # This gives highest weight to ATM (k=0) and decays into wings
        if weight_by_vega:
            weights = np.exp(-k**2 / (2 * 0.15**2))
            weights = weights / weights.sum()  # normalize
        else:
            weights = None

        # ---------------------------------------------------------------
        # Data-adaptive initial guess
        # ---------------------------------------------------------------
        # The key insight: SVI fits TOTAL VARIANCE w = IV^2 * T
        # For short-dated options, w is small; for long-dated, w is large.
        # The initial guess and bounds must scale with the data.

        w_market = iv_market**2 * T               # total variance from market
        atm_idx = np.argmin(np.abs(k))            # index closest to ATM
        w_atm = w_market[atm_idx]                 # ATM total variance

        # Initial guesses scaled to the data
        a0 = w_atm * 0.5                          # start at half of ATM variance
        b0 = max(0.01, (w_market.max() - w_market.min()) / (k.max() - k.min() + 0.01))
        rho0 = -0.3                               # typical equity skew
        m0 = 0.0                                   # minimum near ATM
        sigma0 = max(0.05, np.std(k) * 0.5)       # smoothness scaled to strike range

        x0 = np.array([a0, b0, rho0, m0, sigma0])

        # Bounds — scaled to data
        # a: must keep total variance positive everywhere
        #    a + b*sigma >= 0 guarantees w(k=m) >= 0
        #    so a >= -b*sigma; we use a conservative lower bound
        w_max = w_market.max() * 2.0
        bounds = [
            (-w_atm * 0.5, w_max),    # a: scaled to variance level
            (1e-6, w_max),             # b > 0
            (-0.999, 0.999),           # -1 < rho < 1
            (-0.5, 0.5),              # m: horizontal shift
            (1e-4, 2.0),              # sigma > 0
        ]

        # ---------------------------------------------------------------
        # Multi-start optimization for robustness
        # ---------------------------------------------------------------
        # Try several initial guesses — SVI objective can have local minima
        best_result = None
        best_cost = np.inf

        # Generate multiple starting points
        starts = [
            x0,
            np.array([w_atm * 0.3, b0 * 0.5, -0.5, 0.0, sigma0 * 1.5]),
            np.array([w_atm * 0.7, b0 * 2.0, -0.1, 0.0, sigma0 * 0.5]),
            np.array([w_atm * 0.1, b0 * 1.0, -0.7, -0.05, sigma0]),
        ]

        for x_start in starts:
            # Clip to bounds
            x_start = np.clip(x_start,
                              [b[0] for b in bounds],
                              [b[1] for b in bounds])

            for method in ["L-BFGS-B", "SLSQP"]:
                try:
                    result = minimize(
                        SVI._objective,
                        x_start,
                        args=(k, iv_market, T, weights),
                        method=method,
                        bounds=bounds,
                        options={"maxiter": 2000, "ftol": 1e-14},
                    )
                    if result.fun < best_cost:
                        best_cost = result.fun
                        best_result = result
                except Exception:
                    continue

        if best_result is None:
            return {"success": False, "error": "All optimizers failed"}

        a, b, rho, m, sigma = best_result.x

        # Compute fit quality
        iv_fitted = SVI.iv_from_params(k, T, a, b, rho, m, sigma)
        rmse = np.sqrt(np.mean((iv_fitted - iv_market)**2))
        max_error = np.max(np.abs(iv_fitted - iv_market))

        fit_result = {
            "a": a,
            "b": b,
            "rho": rho,
            "m": m,
            "sigma": sigma,
            "T": T,
            "rmse": rmse,               # root mean squared error
            "max_error": max_error,      # worst single-point error
            "rmse_bps": rmse * 10000,    # in basis points
            "success": best_result.success,
            "optimizer_msg": best_result.message,
        }

        return fit_result

    def fit_surface(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit SVI to every expiry slice in the DataFrame.

        For each expiry:
            1. Extract the smile data (k, IV) for that expiry
            2. Fit SVI 5 parameters
            3. Store params and compute fitted IV
            4. Add iv_svi column to DataFrame

        Returns:
            DataFrame with additional column 'iv_svi' (SVI-fitted IV)
        """
        result_df = df.copy()
        result_df["iv_svi"] = np.nan

        print(f"\n  {'Expiry':>12} {'T(days)':>8} {'a':>8} {'b':>8} "
              f"{'rho':>8} {'m':>8} {'sigma':>8} {'RMSE(bps)':>10} {'Status':>8}")
        print(f"  {'-'*82}")

        for expiry, group in df.groupby("expiry_date"):
            T = group["T"].iloc[0]

            if len(group) < 5:
                print(f"  {str(expiry.date()):>12} {T*365:>7.0f}d "
                      f"{'':>40} {'SKIP (<5 pts)':>18}")
                continue

            fit = self.fit_slice(group, T)

            if not fit["success"] and fit.get("rmse_bps", 999) > 50:
                print(f"  {str(expiry.date()):>12} {T*365:>7.0f}d "
                      f"{'':>40} {'FAILED':>18}")
                continue

            # Store params
            self.params[expiry] = {
                "a": fit["a"], "b": fit["b"], "rho": fit["rho"],
                "m": fit["m"], "sigma": fit["sigma"], "T": T,
            }

            # Compute fitted IV for these points
            k = group["log_moneyness"].values
            iv_fitted = SVI.iv_from_params(k, T, fit["a"], fit["b"],
                                            fit["rho"], fit["m"], fit["sigma"])

            result_df.loc[group.index, "iv_svi"] = iv_fitted

            print(f"  {str(expiry.date()):>12} {T*365:>7.0f}d "
                  f"{fit['a']:>8.4f} {fit['b']:>8.4f} {fit['rho']:>8.4f} "
                  f"{fit['m']:>8.4f} {fit['sigma']:>8.4f} "
                  f"{fit['rmse_bps']:>9.2f} {'OK':>8}")

        print(f"\n  Fitted {len(self.params)} / "
              f"{df['expiry_date'].nunique()} expiry slices")

        return result_df

    # -------------------------------------------------------------------------
    # Query the fitted surface
    # -------------------------------------------------------------------------

    def get_iv(self, K: float, S: float, T: float, r: float = 0.07) -> float:
        """
        Query the SVI surface at any (K, T) point.

        This is the SINGLE MOST IMPORTANT METHOD in the entire project.
        After fitting, this gives you smooth, interpolated, well-behaved IV
        at any strike and any time to expiry.

        Args:
            K: strike price
            S: spot price
            T: time to expiry in years
            r: risk-free rate (for forward price)

        Returns:
            Implied volatility (as decimal, e.g., 0.15 for 15%)
        """
        if not self.params:
            raise ValueError("No fitted parameters. Call fit_surface() first.")

        # Forward price
        F = S * np.exp(r * T)

        # Log-moneyness
        k = np.log(K / F)

        # Find the two nearest expiry slices for interpolation
        fitted_expiries = sorted(self.params.keys())
        fitted_T = np.array([self.params[exp]["T"] for exp in fitted_expiries])

        # If T is before the first or after the last expiry, use nearest
        if T <= fitted_T[0]:
            p = self.params[fitted_expiries[0]]
            return float(SVI.iv_from_params(np.array([k]), T,
                                             p["a"], p["b"], p["rho"],
                                             p["m"], p["sigma"])[0])

        if T >= fitted_T[-1]:
            p = self.params[fitted_expiries[-1]]
            return float(SVI.iv_from_params(np.array([k]), T,
                                             p["a"], p["b"], p["rho"],
                                             p["m"], p["sigma"])[0])

        # Find bracketing expiries
        idx = np.searchsorted(fitted_T, T) - 1
        T1 = fitted_T[idx]
        T2 = fitted_T[idx + 1]
        p1 = self.params[fitted_expiries[idx]]
        p2 = self.params[fitted_expiries[idx + 1]]

        # Interpolate in TOTAL VARIANCE space (not IV space!)
        # This prevents calendar arbitrage
        w1 = SVI.total_variance(np.array([k]), p1["a"], p1["b"], p1["rho"],
                                 p1["m"], p1["sigma"])[0]
        w2 = SVI.total_variance(np.array([k]), p2["a"], p2["b"], p2["rho"],
                                 p2["m"], p2["sigma"])[0]

        # Linear interpolation in total variance
        alpha = (T - T1) / (T2 - T1)
        w_interp = (1 - alpha) * w1 + alpha * w2

        # Convert back to IV
        w_interp = max(w_interp, 1e-10)
        return float(np.sqrt(w_interp / T))

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    def print_params(self):
        """Print all fitted parameters in a clean table."""
        if not self.params:
            print("  No parameters fitted yet.")
            return

        print(f"\n  {'Expiry':>12} {'T(days)':>8} {'a':>8} {'b':>8} "
              f"{'rho':>8} {'m':>8} {'sigma':>8}")
        print(f"  {'-'*62}")

        for expiry in sorted(self.params.keys()):
            p = self.params[expiry]
            print(f"  {str(expiry.date()):>12} {p['T']*365:>7.0f}d "
                  f"{p['a']:>8.4f} {p['b']:>8.4f} {p['rho']:>8.4f} "
                  f"{p['m']:>8.4f} {p['sigma']:>8.4f}")
