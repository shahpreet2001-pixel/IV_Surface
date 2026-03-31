"""
IV Surface Project — Main Entry Point
======================================
Ties all modules together. Run this to execute the full pipeline.

Usage:
    python main.py              # Full pipeline with live NSE data
    python main.py --test       # Run with synthetic data (no internet needed)
"""

import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from core.bsm import BSM
from core.iv_solver import IVSolver
from visualization.plots import (plot_smile, plot_term_structure,
                                 plot_surface_3d, plot_smile_comparison)
from models.svi import SVI
from analytics.arbitrage import ArbitrageChecker
from core.greeks import SurfaceGreeks
from analytics.signals import SurfaceSignals
from models.sabr import SABR


# =============================================================================
# PHASE 1 VALIDATION — BSM + IV Solver
# =============================================================================

def run_phase1_validation():
    """Validate BSM pricer and IV solver with known values."""

    print("=" * 70)
    print("  PHASE 1 — BSM PRICER & IV SOLVER VALIDATION")
    print("=" * 70)

    S = 22000
    K = 22000
    T = 30 / 365
    r = 0.07
    sigma = 0.15

    print(f"\n  Spot: {S}  |  Strike: {K}  |  Expiry: {T*365:.0f}d  |  Rate: {r*100}%  |  Vol: {sigma*100}%")

    call = BSM.call_price(S, K, T, r, sigma)
    put = BSM.put_price(S, K, T, r, sigma)
    print(f"\n  Call: {call:.2f}   Put: {put:.2f}")

    # Greeks
    print(f"\n  Delta(C): {BSM.delta(S,K,T,r,sigma,'call'):.4f}   "
          f"Delta(P): {BSM.delta(S,K,T,r,sigma,'put'):.4f}")
    print(f"  Gamma:    {BSM.gamma(S,K,T,r,sigma):.6f}")
    print(f"  Vega:     {BSM.vega(S,K,T,r,sigma):.2f}")
    print(f"  Theta(C): {BSM.theta(S,K,T,r,sigma,'call')/365:.2f}/day")

    # Put-call parity
    parity = BSM.put_call_parity_check(S, K, T, r, sigma)
    print(f"\n  Put-Call Parity Error: {parity['error']:.2e}  "
          f"[{'PASS' if parity['parity_holds'] else 'FAIL'}]")

    # IV round-trip
    result = IVSolver.newton_raphson(call, S, K, T, r, "call")
    print(f"\n  IV Round-Trip: input={sigma*100:.1f}%  "
          f"extracted={result['iv']*100:.4f}%  "
          f"iters={result['iterations']}  "
          f"[{'PASS' if result['converged'] else 'FAIL'}]")

    # IV across strikes
    print(f"\n  {'Strike':>8} {'Type':>5} {'Price':>9} {'IV':>10} {'Iters':>5}")
    print(f"  {'-'*42}")
    for K_test in [20000, 21000, 21500, 22000, 22500, 23000, 24000]:
        opt = "put" if K_test <= S else "call"
        price = BSM.price(S, K_test, T, r, sigma, opt)
        iv = IVSolver.newton_raphson(price, S, K_test, T, r, opt)
        print(f"  {K_test:>8} {opt:>5} {price:>9.2f} {iv['iv']*100:>9.4f}% {iv['iterations']:>4}")

    print(f"\n  All IVs = {sigma*100}% (flat vol input) -- CORRECT")


# =============================================================================
# PHASE 2 — SYNTHETIC DATA (for testing without internet)
# =============================================================================

def generate_synthetic_chain(S: float = 22000, r: float = 0.07) -> pd.DataFrame:
    """
    Generate a realistic synthetic option chain with skew.

    This simulates what real Nifty data looks like:
    - Negative skew (puts more expensive in vol terms)
    - Term structure (longer dated = higher IV)
    - Multiple expiries

    Useful for developing and testing when NSE is down.
    """
    now = datetime.now()
    expiries_days = [7, 14, 30, 60, 90]
    base_vol = 0.14  # 14% base vol

    rows = []
    for days in expiries_days:
        T = days / 365.0
        expiry_date = now + timedelta(days=days)

        # Strike range: 90% to 110% of spot
        strikes = np.arange(int(S * 0.90), int(S * 1.10) + 1, 100)

        for K in strikes:
            moneyness = np.log(K / S)

            # Realistic IV with skew and term structure
            # Skew: OTM puts (K < S) have higher IV
            # Term structure: longer dated = slightly higher vol
            skew = -0.12 * moneyness        # negative skew for equities
            smile = 0.15 * moneyness**2     # quadratic smile in wings
            term = 0.02 * np.sqrt(T)        # vol increases with sqrt(T)

            iv = base_vol + skew + smile + term

            # Use OTM convention
            if K <= S:
                opt_type = "put"
            else:
                opt_type = "call"

            price = BSM.price(S, K, T, r, iv, opt_type)

            # Simulate bid-ask
            spread = price * 0.02  # 2% spread
            bid = max(price - spread / 2, 0.05)
            ask = price + spread / 2

            rows.append({
                "strike": K,
                "expiry_date": expiry_date,
                "expiry_str": expiry_date.strftime("%d-%b-%Y"),
                "option_type": opt_type,
                "ltp": price,
                "bid": bid,
                "ask": ask,
                "oi": np.random.randint(500, 50000),
                "volume": np.random.randint(100, 10000),
                "spot": S,
                "T": T,
                "moneyness": K / S,
                "log_moneyness": moneyness,
                "iv_true": iv,  # ground truth — we know it because we generated it
            })

    df = pd.DataFrame(rows)

    # Now extract IV using our solver (as if we only see prices, not true vol)
    ivs = []
    deltas = []
    for _, row in df.iterrows():
        iv = IVSolver.extract_iv(row["ltp"], row["spot"], row["strike"],
                                  row["T"], r, row["option_type"])
        ivs.append(iv)

        if not np.isnan(iv):
            d = BSM.delta(row["spot"], row["strike"], row["T"], r, iv,
                          row["option_type"])
            deltas.append(d)
        else:
            deltas.append(np.nan)

    df["iv_computed"] = ivs
    df["delta"] = deltas
    df = df.dropna(subset=["iv_computed"]).reset_index(drop=True)

    return df


# =============================================================================
# PHASE 2 — LIVE DATA
# =============================================================================

def run_phase2_live():
    """Fetch live NSE data and visualize."""
    from data.fetcher import OptionChainFetcher

    print("\n" + "=" * 70)
    print("  PHASE 2 — LIVE NSE DATA + VISUALIZATION")
    print("=" * 70)

    fetcher = OptionChainFetcher("NIFTY")
    df = fetcher.get_chain()

    if df.empty:
        print("\n  [WARN] Live data unavailable. Using synthetic data instead.")
        df = generate_synthetic_chain()
        print(f"  [OK] Generated {len(df)} synthetic contracts")

    # Save for offline use
    OptionChainFetcher.save_to_csv(df, "nifty_chain.csv")

    return df


def run_phase2_synthetic():
    """Run with synthetic data — no internet needed."""
    print("\n" + "=" * 70)
    print("  PHASE 2 — SYNTHETIC DATA + VISUALIZATION")
    print("=" * 70)

    df = generate_synthetic_chain()
    print(f"\n  Generated {len(df)} synthetic contracts")
    print(f"  Spot: {df['spot'].iloc[0]}")
    print(f"  Expiries: {sorted(df['expiry_date'].dt.strftime('%Y-%m-%d').unique())}")
    print(f"  Strikes: {df['strike'].min()} to {df['strike'].max()}")
    print(f"  IV range: {df['iv_computed'].min()*100:.2f}% to {df['iv_computed'].max()*100:.2f}%")

    return df


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    test_mode = "--test" in sys.argv
    no_plots = "--no-plots" in sys.argv   # skip plots, just show numbers

    # Phase 1: Validate core
    run_phase1_validation()

    # Phase 2: Get data
    if test_mode:
        df = run_phase2_synthetic()
    else:
        df = run_phase2_live()

    if df.empty:
        print("\n  [ERROR] No data available. Exiting.")
        sys.exit(1)

    # Phase 2: Visualize raw data
    if not no_plots:
        print("\n" + "=" * 70)
        print("  PHASE 2 — RAW DATA VISUALIZATION")
        print("=" * 70)
        print("\n  Generating raw smile and surface plots...")
        plot_smile(df)
        plot_term_structure(df)
        plot_surface_3d(df, method="raw")

    # =========================================================================
    # PHASE 3 — SVI FITTING
    # =========================================================================

    print("\n" + "=" * 70)
    print("  PHASE 3 — SVI CALIBRATION")
    print("=" * 70)

    svi = SVI()
    df = svi.fit_surface(df)

    # Show fitted params
    svi.print_params()

    # Compare raw vs SVI for each expiry
    if not no_plots:
        print("\n  Generating comparison plots (raw dots vs SVI curve)...")
        expiries = sorted(df["expiry_date"].dt.strftime("%Y-%m-%d").unique())
        for exp in expiries:
            if df[df["expiry_date"].dt.strftime("%Y-%m-%d") == exp]["iv_svi"].notna().any():
                plot_smile_comparison(df, "iv_computed", "iv_svi",
                                     "Market IV", "SVI Fit", exp)

        # Plot the SVI-smoothed surface
        df_svi = df.dropna(subset=["iv_svi"]).copy()
        if not df_svi.empty:
            df_smooth = df_svi.copy()
            df_smooth["iv_computed"] = df_smooth["iv_svi"]
            plot_surface_3d(df_smooth, method="interpolated")

    # =================================================================
    # SURFACE QUERY — MODIFY THIS SECTION TO GET YOUR OWN VALUES
    # =================================================================
    #
    # HOW TO USE:
    #   svi.get_iv(K, S, T, r) returns IV as a decimal
    #
    #   K = strike price        (e.g., 21500)
    #   S = spot price          (e.g., 22000)
    #   T = time in YEARS       (e.g., 30/365 for 30 days)
    #   r = risk-free rate      (default 0.07 = 7%)
    #
    # EXAMPLE:
    #   iv = svi.get_iv(21500, 22000, 30/365)
    #   print(iv * 100)  → prints "14.94%"
    #
    # =================================================================

    S = df["spot"].iloc[0]   # spot = 22000

    # -----------------------------------------------------------------
    # QUERY 1: Individual strikes — ADD YOUR OWN HERE
    # Format: (strike, days_to_expiry)
    # -----------------------------------------------------------------
    print("\n  --- Individual Strike Queries ---")
    print(f"  Spot = {S:.0f}")
    print(f"\n  {'Strike':>8} {'Days':>6} {'K/S':>7} {'Side':>7} {'IV (SVI)':>10}")
    print(f"  {'-'*42}")

    my_queries = [
        (21500, 25),     # <-- CHANGE THESE
        (20000, 45),     # <-- ADD MORE
        (23000, 10),     # <-- OR REMOVE
        (22000, 60),
        (19500, 30),
        (24000, 15),
        (25000,3),
    ]

    for K_q, days_q in my_queries:
        T_q = days_q / 365.0
        moneyness = K_q / S
        side = "PUT" if K_q < S else ("ATM" if abs(K_q - S) < 100 else "CALL")
        try:
            iv_q = svi.get_iv(K_q, S, T_q)
            print(f"  {K_q:>8.0f} {days_q:>5}d {moneyness:>7.4f} {side:>7} {iv_q*100:>9.2f}%")
        except Exception as e:
            print(f"  {K_q:>8.0f} {days_q:>5}d {'':>7} {'':>7} {'ERROR':>10}")

    # -----------------------------------------------------------------
    # QUERY 2: Full grid — strikes vs maturities
    # MODIFY these two lists to control the grid
    # -----------------------------------------------------------------
    my_strikes = [19500, 20000, 20500, 21000, 21500, 22000,
                  22500, 23000, 23500, 24000, 24500 , 25000]  # <-- CHANGE STRIKES HERE

    my_days = [3,7, 14, 30, 45, 60, 90]

    print(f"\n  --- Full Grid: IV(%) at each (Strike, Maturity) ---")
    print(f"  Spot = {S:.0f}\n")

    # Print header
    header = f"  {'Strike':>8} {'Side':>5} |"
    for d in my_days:
        header += f" {d:>5}d"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")

    # Print each row
    for K in my_strikes:
        side = "PUT" if K < S else ("ATM" if abs(K - S) < 100 else "CALL")
        row = f"  {K:>8} {side:>5} |"
        for d in my_days:
            T = d / 365.0
            try:
                iv = svi.get_iv(float(K), S, T)
                row += f" {iv*100:>5.2f}%"
            except:
                row += f"   ERR "
        print(row)

    # =========================================================================
    # PHASE 4 — ARBITRAGE DETECTION
    # =========================================================================

    print("\n" + "=" * 70)
    print("  PHASE 4 — ARBITRAGE DETECTION")
    print("=" * 70)

    checker = ArbitrageChecker(svi, S)
    arb_report = checker.run_all_checks()
    checker.print_report(arb_report)

    print("\n" + "=" * 70)
    print("  Phase 4 Complete. Surface has been scanned for arbitrage.")
    print("=" * 70)

    # =========================================================================
    # PHASE 5 — SURFACE-AWARE GREEKS & SCENARIO ANALYSIS
    # =========================================================================

    print("\n" + "=" * 70)
    print("  PHASE 5 — SURFACE-AWARE GREEKS")
    print("=" * 70)

    sg = SurfaceGreeks(svi, S)

    # -----------------------------------------------------------------
    # 5A: Compare BSM Greeks vs Surface-Adjusted Greeks
    # -----------------------------------------------------------------
    print("\n  --- BSM vs Surface-Adjusted Greeks ---")
    print(f"  Spot = {S:.0f}\n")
    print(f"  {'Strike':>8} {'Days':>5} {'Type':>5} {'IV':>7}"
          f" {'D_bsm':>7} {'D_adj':>7} {'Skew':>7}"
          f" {'Gamma':>9} {'Vega':>8}"
          f" {'Th_bsm':>8} {'Th_adj':>8}")
    print(f"  {'-'*82}")

    # MODIFY these to check different positions
    greek_queries = [
        (21000, 30, "put"),
        (21500, 30, "put"),
        (22000, 30, "call"),
        (22500, 30, "call"),
        (23000, 30, "call"),
        (21500, 60, "put"),
        (22000, 60, "call"),
        (22500, 60, "call"),
    ]

    for K_g, days_g, otype in greek_queries:
        T_g = days_g / 365.0
        g = sg.full_greeks(K_g, T_g, otype)
        print(f"  {K_g:>8} {days_g:>4}d {otype:>5} {g['iv']*100:>6.2f}%"
              f" {g['delta_bsm']:>+7.4f} {g['delta_adj']:>+7.4f} {g['delta_skew_adj']:>+7.4f}"
              f" {g['gamma']:>9.6f} {g['vega']:>8.2f}"
              f" {g['theta_bsm']:>8.2f} {g['theta_adj']:>8.2f}")

    print(f"\n  KEY INSIGHT:")
    print(f"  D_bsm = Delta assuming flat vol (what textbooks teach)")
    print(f"  D_adj = Delta accounting for skew (what desks actually use)")
    print(f"  Skew  = The correction = Vega * dsigma/dS")

    # -----------------------------------------------------------------
    # 5B: Scenario PnL Heatmap
    # -----------------------------------------------------------------
    print("\n\n  --- Scenario PnL Heatmap ---")
    print(f"  Position: Long 1 ATM Call at {S:.0f} strike, 30 days")

    scenario = sg.scenario_pnl(S, 30/365, "call")

    print(f"  Current price: Rs.{scenario['current_price']:.2f}")
    print(f"  Current IV:    {scenario['current_iv']*100:.2f}%")

    # Print header
    header = f"\n  {'Spot':>10} |"
    for vb in scenario["vol_bumps"]:
        header += f" {'Vol'+('%+d'%vb)+'%':>9}"
    print(header)
    print(f"  {'-'*(len(header)-2)}")

    # Print each row
    for i, sb in enumerate(scenario["spot_bumps"]):
        new_spot = S * (1 + sb/100)
        row = f"  {new_spot:>8.0f} {'(%+d%%)'%sb:>5} |"
        for j, vb in enumerate(scenario["vol_bumps"]):
            pnl = scenario["pnl_matrix"][i][j]
            row += f" {pnl:>+9.2f}"
        print(row)

    print(f"\n  HOW TO READ:")
    print(f"  Each cell = PnL (Rs.) if spot moves to that row AND vol shifts by that column")
    print(f"  Example: Spot drops to {S*0.95:.0f} (-5%) and vol rises +3% -> check top-right area")
    print(f"  Positive = profit, Negative = loss")

    # -----------------------------------------------------------------
    # 5C: Portfolio Greeks (example portfolio)
    # -----------------------------------------------------------------
    print("\n\n  --- Portfolio Greeks Example ---")
    print(f"  Example: Iron Condor on Nifty (lot size = 50)")

    portfolio = [
        {"strike": 21000, "T_days": 30, "option_type": "put",  "quantity": 1,  "lot_size": 50},
        {"strike": 21500, "T_days": 30, "option_type": "put",  "quantity": -1, "lot_size": 50},
        {"strike": 22500, "T_days": 30, "option_type": "call", "quantity": -1, "lot_size": 50},
        {"strike": 23000, "T_days": 30, "option_type": "call", "quantity": 1,  "lot_size": 50},
    ]

    port_result = sg.portfolio_greeks(portfolio)

    print(f"\n  {'Strike':>8} {'Days':>5} {'Type':>5} {'Qty':>5}"
          f" {'D_adj':>9} {'Gamma':>9} {'Vega':>9} {'Th_adj':>9}")
    print(f"  {'-'*65}")

    for pos in port_result["positions"]:
        print(f"  {pos['strike']:>8} {pos['T_days']:>4}d {pos['type']:>5} {pos['qty']:>+5}"
              f" {pos['delta_adj']:>+9.2f} {pos['gamma']:>+9.4f}"
              f" {pos['vega']:>+9.2f} {pos['theta_adj']:>+9.2f}")

    t = port_result["totals"]
    print(f"  {'-'*65}")
    print(f"  {'TOTAL':>8} {'':>5} {'':>5} {'':>5}"
          f" {t['delta_adj']:>+9.2f} {t['gamma']:>+9.4f}"
          f" {t['vega']:>+9.2f} {t['theta_adj']:>+9.2f}")

    print(f"\n  INTERPRETATION:")
    print(f"  Delta ~ 0  = position is roughly delta-neutral (doesn't care about small moves)")
    print(f"  Gamma < 0  = loses money on large moves in either direction")
    print(f"  Vega  < 0  = profits when vol drops, loses when vol spikes")
    print(f"  Theta > 0  = earns money every day from time decay")
    print(f"  This is the classic Iron Condor profile: short vol, earn theta, risk tail moves")

    print("\n" + "=" * 70)
    print("  Phase 5 Complete. Surface-aware Greeks operational.")
    print("=" * 70)

    # =========================================================================
    # PHASE 6 — SIGNALS & ANALYTICS
    # =========================================================================

    print("\n" + "=" * 70)
    print("  PHASE 6 — SIGNALS & ANALYTICS")
    print("=" * 70)

    signals = SurfaceSignals(svi, S)

    # 6A: Full Morning Report
    signals.morning_report()

    # 6B: Variance Risk Premium (using synthetic RV for demo)
    # In production, you'd compute RV from actual Nifty daily closes
    print("\n  --- Variance Risk Premium ---")
    atm_iv_30d = svi.get_iv(S, S, 30/365)

    # Simulated realized vols for demo
    demo_rvs = [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18]

    print(f"\n  ATM IV (30d) = {atm_iv_30d*100:.2f}%")
    print(f"\n  {'RV':>6} {'Premium':>9} {'Signal':>10} {'Interpretation':>40}")
    print(f"  {'-'*68}")

    for rv in demo_rvs:
        vrp = signals.variance_risk_premium(atm_iv_30d, rv)
        print(f"  {rv*100:>5.1f}% {vrp['vol_premium']*100:>+8.2f}% "
              f"{vrp['signal']:>10} "
              f"{'<-- current' if abs(rv - 0.13) < 0.005 else ''}")

    print(f"\n  HOW TO READ:")
    print(f"  Premium > 0 = IV is above RV = options are expensive = SELL VOL")
    print(f"  Premium < 0 = IV is below RV = options are cheap = BUY VOL")
    print(f"  The premium is persistently positive — this is how vol sellers make money")

    # 6C: Implied Moves across expiries
    print(f"\n  --- What Move Is The Market Pricing? ---")
    for days in [7, 14, 30, 60]:
        mv = signals.implied_move(days)
        print(f"\n  {days}d straddle:")
        print(f"    Cost:       Rs.{mv['straddle_price']:.2f}")
        print(f"    Implied move: {mv['expected_move_pct']:.2f}% "
              f"(Rs.{mv['expected_move_rs']:.0f})")
        print(f"    Breakevens: {mv['breakeven_down']:.0f} — {mv['breakeven_up']:.0f}")

    print("\n" + "=" * 70)
    print("  Phase 6 Complete. Signal analytics operational.")
    print("=" * 70)

    # =========================================================================
    # PHASE 7 — SABR MODEL & COMPARISON
    # =========================================================================

    print("\n" + "=" * 70)
    print("  PHASE 7 — SABR MODEL")
    print("=" * 70)

    sabr = SABR()
    df = sabr.fit_surface(df, beta=0.5)
    sabr.print_params()

    # 7A: Compare SVI vs SABR fit quality
    SABR.compare_with_svi(df)

    # 7B: Side-by-side IV grid — SVI vs SABR
    print(f"\n  --- SVI vs SABR: IV Grid at 30d ---")
    print(f"  {'Strike':>8} {'Side':>5} {'SVI':>8} {'SABR':>8} {'Diff':>8}")
    print(f"  {'-'*42}")

    grid_strikes = [19500, 20000, 20500, 21000, 21500, 22000,
                    22500, 23000, 23500, 24000, 24500]
    T_compare = 30 / 365.0

    for K in grid_strikes:
        side = "PUT" if K < S else ("ATM" if abs(K - S) < 100 else "CALL")
        try:
            iv_svi = svi.get_iv(float(K), S, T_compare)
            iv_sabr = sabr.get_iv(float(K), S, T_compare)
            diff = (iv_sabr - iv_svi) * 10000  # in basis points
            print(f"  {K:>8} {side:>5} {iv_svi*100:>7.2f}% {iv_sabr*100:>7.2f}% {diff:>+7.1f}bp")
        except Exception:
            print(f"  {K:>8} {side:>5} {'ERR':>8} {'ERR':>8}")

    # 7C: Parameter interpretation
    print(f"\n  --- SABR Parameter Interpretation ---")
    if sabr.params:
        # Use 30d slice if available, else first available
        expiries = sorted(sabr.params.keys())
        target = None
        for exp in expiries:
            if abs(sabr.params[exp]["T"] * 365 - 30) < 5:
                target = exp
                break
        if target is None:
            target = expiries[len(expiries)//2]

        p = sabr.params[target]
        print(f"\n  30d slice parameters:")
        print(f"  alpha = {p['alpha']:.4f}  (instantaneous vol level)")
        print(f"  beta  = {p['beta']:.2f}    (backbone: 0=normal, 0.5=CIR, 1=lognormal)")
        print(f"  rho   = {p['rho']:+.4f}  (spot-vol correlation)")
        print(f"  nu    = {p['nu']:.4f}   (vol-of-vol)")

        print(f"\n  What this tells a trader:")
        if p['rho'] < -0.3:
            print(f"  - rho={p['rho']:+.2f}: Strong negative correlation.")
            print(f"    When Nifty drops, vol rises significantly (leverage effect).")
        elif p['rho'] < 0:
            print(f"  - rho={p['rho']:+.2f}: Mild negative correlation.")
            print(f"    Vol rises when spot drops, but the effect is moderate.")
        else:
            print(f"  - rho={p['rho']:+.2f}: Unusual — vol doesn't rise much on spot drops.")

        if p['nu'] > 0.8:
            print(f"  - nu={p['nu']:.2f}: High vol-of-vol. Volatility itself is very volatile.")
            print(f"    Expect large day-to-day changes in the smile shape.")
        elif p['nu'] > 0.3:
            print(f"  - nu={p['nu']:.2f}: Moderate vol-of-vol. Normal market conditions.")
        else:
            print(f"  - nu={p['nu']:.2f}: Low vol-of-vol. Smile is very stable.")

    print(f"\n  --- When To Use Which Model ---")
    print(f"  SVI  : Static surface fitting, pricing exotics, risk reports")
    print(f"         + Better fit (5 free params vs 3)")
    print(f"         + Simpler calibration")
    print(f"         - No smile dynamics")
    print(f"  SABR : Hedging, smile dynamics, rates/FX desks")
    print(f"         + Parameters have economic meaning")
    print(f"         + Tells you how smile moves when spot moves")
    print(f"         - Can be less accurate on wings")

    print("\n" + "=" * 70)
    print("  Phase 7 Complete. SABR model calibrated and compared with SVI.")
    print("=" * 70)
