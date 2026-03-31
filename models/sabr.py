"""
Phase 7 — SABR (Stochastic Alpha Beta Rho) Model
===================================================
Hagan et al. (2002) — the standard vol model on rates and FX desks.

The SABR model assumes BOTH the underlying AND its volatility are stochastic:

    dF = alpha * F^beta * dW1          (forward price dynamics)
    dalpha = nu * alpha * dW2          (vol-of-vol dynamics)
    corr(dW1, dW2) = rho               (spot-vol correlation)

Parameters:
    alpha  → current instantaneous vol level (like ATM vol)
    beta   → backbone exponent (0 = normal, 0.5 = CIR, 1 = lognormal)
    rho    → correlation between spot and vol (-1 < rho < 1)
             negative for equities (spot down = vol up)
    nu     → vol-of-vol (how volatile is volatility itself)

Why SABR when we already have SVI?
    - SVI is a STATIC model (fits one snapshot of the smile)
    - SABR is a DYNAMIC model (tells you HOW the smile moves when spot moves)
    - SVI: "What does the smile look like now?"
    - SABR: "What does the smile look like now, AND how will it change?"
    - Rates/FX desks prefer SABR because it gives consistent smile dynamics
    - Showing both SVI and SABR tells recruiters you understand the tradeoffs

Interview edge:
    "SVI has fewer parameters and fits better statically.
     SABR has more economic meaning and better dynamics.
     I use SVI for the surface, SABR for risk management."
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from core.bsm import BSM


class SABR:
    """
    SABR model with Hagan's closed-form IV approximation.

    Fits one expiry slice at a time (like SVI).
    The key difference: SABR parameters have economic meaning
    (vol-of-vol, spot-vol correlation), while SVI parameters
    are purely mathematical.
    """

    def __init__(self):
        # Fitted parameters per expiry
        # key = expiry_date, value = dict of {alpha, beta, rho, nu}
        self.params = {}

    # -----------------------------------------------------------------
    # Hagan's Approximation — the core formula
    # -----------------------------------------------------------------

    @staticmethod
    def hagan_iv(F: float, K: float, T: float,
                 alpha: float, beta: float, rho: float, nu: float) -> float:
        """
        Hagan et al. (2002) closed-form approximation for SABR implied vol.

        This is the formula that every rates quant knows by heart.

        Args:
            F: forward price = S * e^(rT)
            K: strike price
            T: time to expiry
            alpha: instantaneous vol
            beta: backbone exponent (typically 0.5 for equities)
            rho: spot-vol correlation
            nu: vol-of-vol

        Returns:
            Implied volatility (Black vol)
        """
        # Handle ATM case separately (K = F, avoids division by zero)
        if abs(F - K) < 1e-6:
            return SABR._hagan_atm(F, T, alpha, beta, rho, nu)

        FK = F * K
        FK_beta = FK ** ((1 - beta) / 2)
        log_FK = np.log(F / K)

        # z and x(z) — the key transformation
        z = (nu / alpha) * FK_beta * log_FK
        x_z = np.log((np.sqrt(1 - 2 * rho * z + z**2) + z - rho) / (1 - rho))

        # Guard against numerical issues
        if abs(x_z) < 1e-10:
            zeta_over_xz = 1.0
        else:
            zeta_over_xz = z / x_z

        # Prefactor
        FK_pow = FK ** ((1 - beta) / 2)
        one_minus_beta = 1 - beta

        denom = (FK_pow *
                 (1 + one_minus_beta**2 / 24 * log_FK**2 +
                  one_minus_beta**4 / 1920 * log_FK**4))

        # Correction terms (second-order)
        term1 = one_minus_beta**2 / 24 * alpha**2 / (FK ** (1 - beta))
        term2 = 0.25 * rho * beta * nu * alpha / FK_pow
        term3 = (2 - 3 * rho**2) / 24 * nu**2

        sigma = (alpha / denom) * zeta_over_xz * (1 + (term1 + term2 + term3) * T)

        return max(sigma, 1e-6)  # IV can't be negative

    @staticmethod
    def _hagan_atm(F: float, T: float,
                   alpha: float, beta: float, rho: float, nu: float) -> float:
        """
        ATM special case of Hagan's formula.
        When K = F, the formula simplifies significantly.
        """
        F_beta = F ** (1 - beta)

        term1 = (1 - beta)**2 / 24 * alpha**2 / (F ** (2 * (1 - beta)))
        term2 = 0.25 * rho * beta * nu * alpha / (F ** (1 - beta))
        term3 = (2 - 3 * rho**2) / 24 * nu**2

        sigma = (alpha / (F ** (1 - beta))) * (1 + (term1 + term2 + term3) * T)

        return max(sigma, 1e-6)

    # -----------------------------------------------------------------
    # Vectorized IV computation for an array of strikes
    # -----------------------------------------------------------------

    @staticmethod
    def iv_from_params(F: float, K_array: np.ndarray, T: float,
                       alpha: float, beta: float, rho: float,
                       nu: float) -> np.ndarray:
        """Compute SABR IV for an array of strikes."""
        ivs = np.array([
            SABR.hagan_iv(F, K, T, alpha, beta, rho, nu)
            for K in K_array
        ])
        return ivs

    # -----------------------------------------------------------------
    # Calibration
    # -----------------------------------------------------------------

    @staticmethod
    def _objective(params: np.ndarray, F: float, K_array: np.ndarray,
                   iv_market: np.ndarray, T: float, beta: float,
                   weights: np.ndarray = None) -> float:
        """
        Objective function for SABR calibration.

        We fix beta (convention) and calibrate alpha, rho, nu.
        Beta is typically:
            0.5 for equities (CEV square-root process)
            0.0 for rates (normal model)
            1.0 for FX (lognormal)
        """
        alpha, rho, nu = params

        iv_model = SABR.iv_from_params(F, K_array, T, alpha, beta, rho, nu)
        errors = iv_model - iv_market

        if weights is not None:
            errors = errors * weights

        return np.sum(errors**2)

    def fit_slice(self, df_slice: pd.DataFrame, T: float, S: float,
                  r: float = 0.07, beta: float = 0.5) -> dict:
        """
        Fit SABR to a single expiry slice.

        Args:
            df_slice: DataFrame with [strike, iv_computed, spot, T]
            T: time to expiry
            S: spot price
            r: risk-free rate
            beta: backbone exponent (fixed, not calibrated)

        Returns:
            dict with fitted alpha, rho, nu and fit quality
        """
        F = S * np.exp(r * T)  # Forward price
        K_array = df_slice["strike"].values
        iv_market = df_slice["iv_computed"].values

        # Vega-like weights (ATM gets more weight)
        log_m = np.log(K_array / F)
        weights = np.exp(-log_m**2 / (2 * 0.15**2))
        weights = weights / weights.sum()

        # Initial guess
        # For SABR, alpha relates to ATM vol via: sigma_ATM ~ alpha / F^(1-beta)
        # So alpha ~ sigma_ATM * F^(1-beta)
        atm_iv = np.median(iv_market)
        alpha0 = atm_iv * F ** (1 - beta)
        rho0 = -0.3    # typical equity skew
        nu0 = 0.5      # moderate vol-of-vol

        x0 = np.array([alpha0, rho0, nu0])

        # Bounds must scale with F — alpha can be large for high-priced underlyings
        alpha_max = alpha0 * 10
        bounds = [
            (1e-6, alpha_max),   # alpha > 0, scaled to forward level
            (-0.999, 0.999),     # -1 < rho < 1
            (1e-4, 10.0),        # nu > 0
        ]

        # Multi-start optimization
        best_result = None
        best_cost = np.inf

        starts = [
            x0,
            np.array([alpha0 * 0.5, -0.5, 0.3]),
            np.array([alpha0 * 1.5, -0.1, 0.8]),
            np.array([alpha0 * 0.8, -0.7, 0.5]),
        ]

        for x_start in starts:
            x_start = np.clip(x_start,
                              [b[0] for b in bounds],
                              [b[1] for b in bounds])

            for method in ["L-BFGS-B", "SLSQP"]:
                try:
                    result = minimize(
                        SABR._objective,
                        x_start,
                        args=(F, K_array, iv_market, T, beta, weights),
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

        alpha, rho, nu = best_result.x

        # Compute fit quality
        iv_fitted = SABR.iv_from_params(F, K_array, T, alpha, beta, rho, nu)
        rmse = np.sqrt(np.mean((iv_fitted - iv_market)**2))
        max_error = np.max(np.abs(iv_fitted - iv_market))

        return {
            "alpha": alpha,
            "beta": beta,
            "rho": rho,
            "nu": nu,
            "F": F,
            "T": T,
            "rmse": rmse,
            "max_error": max_error,
            "rmse_bps": rmse * 10000,
            "success": best_result.success,
        }

    def fit_surface(self, df: pd.DataFrame, beta: float = 0.5) -> pd.DataFrame:
        """
        Fit SABR to every expiry slice.

        Returns DataFrame with additional column 'iv_sabr'.
        """
        result_df = df.copy()
        result_df["iv_sabr"] = np.nan
        S = df["spot"].iloc[0]
        r = 0.07

        print(f"\n  {'Expiry':>12} {'T(days)':>8} {'alpha':>8} {'beta':>6} "
              f"{'rho':>8} {'nu':>8} {'RMSE(bps)':>10} {'Status':>8}")
        print(f"  {'-'*72}")

        for expiry, group in df.groupby("expiry_date"):
            T = group["T"].iloc[0]

            if len(group) < 4:
                print(f"  {str(expiry.date()):>12} {T*365:>7.0f}d "
                      f"{'':>34} {'SKIP (<4 pts)':>18}")
                continue

            fit = self.fit_slice(group, T, S, r, beta)

            if not fit.get("success", False) and fit.get("rmse_bps", 999) > 100:
                print(f"  {str(expiry.date()):>12} {T*365:>7.0f}d "
                      f"{'':>34} {'FAILED':>18}")
                continue

            # Store params
            self.params[expiry] = {
                "alpha": fit["alpha"], "beta": fit["beta"],
                "rho": fit["rho"], "nu": fit["nu"],
                "F": fit["F"], "T": T,
            }

            # Compute fitted IV
            F = fit["F"]
            K_array = group["strike"].values
            iv_fitted = SABR.iv_from_params(F, K_array, T,
                                             fit["alpha"], fit["beta"],
                                             fit["rho"], fit["nu"])

            result_df.loc[group.index, "iv_sabr"] = iv_fitted

            print(f"  {str(expiry.date()):>12} {T*365:>7.0f}d "
                  f"{fit['alpha']:>8.4f} {fit['beta']:>6.2f} "
                  f"{fit['rho']:>8.4f} {fit['nu']:>8.4f} "
                  f"{fit['rmse_bps']:>9.2f} {'OK':>8}")

        print(f"\n  Fitted {len(self.params)} / "
              f"{df['expiry_date'].nunique()} expiry slices")

        return result_df

    # -----------------------------------------------------------------
    # Query
    # -----------------------------------------------------------------

    def get_iv(self, K: float, S: float, T: float, r: float = 0.07) -> float:
        """
        Query SABR surface at any (K, T).

        Same interface as SVI.get_iv() for easy comparison.
        """
        if not self.params:
            raise ValueError("No fitted parameters. Call fit_surface() first.")

        F = S * np.exp(r * T)

        # Find nearest expiry slice
        fitted_expiries = sorted(self.params.keys())
        fitted_T = np.array([self.params[exp]["T"] for exp in fitted_expiries])

        # Bracketing and interpolation (same logic as SVI)
        if T <= fitted_T[0]:
            p = self.params[fitted_expiries[0]]
            return SABR.hagan_iv(F, K, T, p["alpha"], p["beta"], p["rho"], p["nu"])

        if T >= fitted_T[-1]:
            p = self.params[fitted_expiries[-1]]
            return SABR.hagan_iv(F, K, T, p["alpha"], p["beta"], p["rho"], p["nu"])

        # Find bracketing expiries
        idx = np.searchsorted(fitted_T, T) - 1
        T1 = fitted_T[idx]
        T2 = fitted_T[idx + 1]
        p1 = self.params[fitted_expiries[idx]]
        p2 = self.params[fitted_expiries[idx + 1]]

        # Interpolate in total variance space
        iv1 = SABR.hagan_iv(F, K, T, p1["alpha"], p1["beta"], p1["rho"], p1["nu"])
        iv2 = SABR.hagan_iv(F, K, T, p2["alpha"], p2["beta"], p2["rho"], p2["nu"])

        w1 = iv1**2 * T1
        w2 = iv2**2 * T2

        alpha_interp = (T - T1) / (T2 - T1)
        w_interp = (1 - alpha_interp) * w1 + alpha_interp * w2
        w_interp = max(w_interp, 1e-10)

        return float(np.sqrt(w_interp / T))

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def print_params(self):
        """Print fitted SABR parameters."""
        if not self.params:
            print("  No SABR parameters fitted yet.")
            return

        print(f"\n  {'Expiry':>12} {'T(days)':>8} {'alpha':>8} {'beta':>6} "
              f"{'rho':>8} {'nu':>8}")
        print(f"  {'-'*52}")

        for expiry in sorted(self.params.keys()):
            p = self.params[expiry]
            print(f"  {str(expiry.date()):>12} {p['T']*365:>7.0f}d "
                  f"{p['alpha']:>8.4f} {p['beta']:>6.2f} "
                  f"{p['rho']:>8.4f} {p['nu']:>8.4f}")

    @staticmethod
    def compare_with_svi(df: pd.DataFrame) -> None:
        """
        Compare SVI vs SABR fit quality side by side.

        This is what you show in an interview:
        "I tested both models and here's how they compare."
        """
        if "iv_svi" not in df.columns or "iv_sabr" not in df.columns:
            print("  Need both iv_svi and iv_sabr columns. Run both fits first.")
            return

        # Drop rows where either is missing
        compare = df.dropna(subset=["iv_svi", "iv_sabr"]).copy()

        if compare.empty:
            print("  No overlapping data to compare.")
            return

        print(f"\n  {'='*65}")
        print(f"  SVI vs SABR COMPARISON")
        print(f"  {'='*65}")

        print(f"\n  {'Expiry':>12} {'Pts':>5} "
              f"{'SVI RMSE':>10} {'SABR RMSE':>11} {'Winner':>8}")
        print(f"  {'-'*50}")

        for expiry, group in compare.groupby("expiry_date"):
            n = len(group)
            svi_rmse = np.sqrt(np.mean((group["iv_svi"] - group["iv_computed"])**2)) * 10000
            sabr_rmse = np.sqrt(np.mean((group["iv_sabr"] - group["iv_computed"])**2)) * 10000

            winner = "SVI" if svi_rmse < sabr_rmse else "SABR"
            print(f"  {str(expiry.date()):>12} {n:>5} "
                  f"{svi_rmse:>9.2f}bp {sabr_rmse:>10.2f}bp {winner:>8}")

        # Overall
        svi_total = np.sqrt(np.mean((compare["iv_svi"] - compare["iv_computed"])**2)) * 10000
        sabr_total = np.sqrt(np.mean((compare["iv_sabr"] - compare["iv_computed"])**2)) * 10000
        overall_winner = "SVI" if svi_total < sabr_total else "SABR"

        print(f"  {'-'*50}")
        print(f"  {'OVERALL':>12} {len(compare):>5} "
              f"{svi_total:>9.2f}bp {sabr_total:>10.2f}bp {overall_winner:>8}")

        print(f"\n  INTERPRETATION:")
        print(f"  Lower RMSE = better fit to market data")
        print(f"  SVI typically wins on static fit (more flexible, 5 free params)")
        print(f"  SABR wins on dynamics (params have economic meaning)")
        print(f"  Professional approach: use SVI for surface, SABR for risk/hedging")
        print(f"  {'='*65}")
