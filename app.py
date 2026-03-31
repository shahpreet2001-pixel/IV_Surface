"""
Phase 8 — IV Surface Dashboard
================================
Interactive Streamlit dashboard — the demo piece for interviews.

Run:
    cd IV_Surface
    streamlit run app.py

Features:
    Tab 1: 3D Surface + Smile Curves
    Tab 2: Greeks Calculator & Comparison (BSM vs Surface)
    Tab 3: Scenario PnL Heatmap
    Tab 4: Signals & Analytics (Morning Report)
    Tab 5: SVI vs SABR Model Comparison
"""

import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta

# Add parent to path
sys.path.insert(0, ".")

from core.bsm import BSM
from core.iv_solver import IVSolver
from core.greeks import SurfaceGreeks
from models.svi import SVI
from models.sabr import SABR
from analytics.arbitrage import ArbitrageChecker
from analytics.signals import SurfaceSignals


# =============================================================================
# DATA GENERATION (cached so it doesn't refit on every interaction)
# =============================================================================

@st.cache_data
def build_surface():
    """Build SVI and SABR surfaces from synthetic data. Cached."""
    from main import generate_synthetic_chain

    df = generate_synthetic_chain()
    S = df["spot"].iloc[0]

    # Fit SVI
    svi = SVI()
    df = svi.fit_surface(df)

    # Fit SABR
    sabr = SABR()
    df = sabr.fit_surface(df, beta=0.5)

    # Store params as serializable dicts
    svi_params = {str(k): v for k, v in svi.params.items()}
    sabr_params = {str(k): v for k, v in sabr.params.items()}

    return df, S, svi_params, sabr_params


def restore_models(svi_params, sabr_params):
    """Restore SVI and SABR model objects from cached params."""
    svi = SVI()
    for k, v in svi_params.items():
        svi.params[pd.Timestamp(k)] = v

    sabr = SABR()
    for k, v in sabr_params.items():
        sabr.params[pd.Timestamp(k)] = v

    return svi, sabr


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="IV Surface | Quant Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Implied Volatility Surface")
st.caption("Phase 1-8 | BSM + SVI + SABR + Greeks + Signals + Arbitrage")

# Build data
with st.spinner("Calibrating surface..."):
    df, SPOT, svi_params, sabr_params = build_surface()
    svi, sabr = restore_models(svi_params, sabr_params)
    sg = SurfaceGreeks(svi, SPOT)
    signals = SurfaceSignals(svi, SPOT)

# =============================================================================
# SIDEBAR — Global Controls
# =============================================================================

st.sidebar.header("Controls")
spot_override = st.sidebar.number_input("Spot Price", value=int(SPOT), step=100)
r = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 15.0, 7.0) / 100

# =============================================================================
# TABS
# =============================================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Surface & Smile",
    "Greeks Calculator",
    "Scenario PnL",
    "Signals & Analytics",
    "SVI vs SABR",
])


# =============================================================================
# TAB 1: 3D Surface + Smile
# =============================================================================

with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("3D Volatility Surface")

        # Build surface mesh
        strike_range = np.linspace(SPOT * 0.88, SPOT * 1.12, 50)
        days_range = np.array([7, 14, 21, 30, 45, 60, 75, 90])

        Z = np.zeros((len(days_range), len(strike_range)))
        for i, d in enumerate(days_range):
            T = d / 365.0
            for j, K in enumerate(strike_range):
                try:
                    Z[i, j] = svi.get_iv(K, SPOT, T, r) * 100
                except:
                    Z[i, j] = np.nan

        fig_3d = go.Figure(data=[go.Surface(
            x=strike_range,
            y=days_range,
            z=Z,
            colorscale="RdYlBu_r",
            colorbar=dict(title="IV %"),
        )])
        fig_3d.update_layout(
            scene=dict(
                xaxis_title="Strike",
                yaxis_title="Days to Expiry",
                zaxis_title="IV (%)",
            ),
            height=500,
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with col2:
        st.subheader("Smile per Expiry")
        selected_days = st.selectbox("Expiry (days)", [7, 14, 30, 60, 90], index=2)

        T_sel = selected_days / 365.0
        strikes_smile = np.linspace(SPOT * 0.88, SPOT * 1.12, 80)
        ivs_smile = [svi.get_iv(K, SPOT, T_sel, r) * 100 for K in strikes_smile]
        moneyness = strikes_smile / SPOT

        fig_smile = go.Figure()
        fig_smile.add_trace(go.Scatter(
            x=moneyness, y=ivs_smile,
            mode="lines", name="SVI",
            line=dict(color="blue", width=2),
        ))

        # Add raw data points for this expiry
        exp_dates = sorted(df["expiry_date"].unique())
        if selected_days <= 10:
            exp_idx = 0
        elif selected_days <= 20:
            exp_idx = 1
        elif selected_days <= 40:
            exp_idx = 2
        elif selected_days <= 70:
            exp_idx = 3
        else:
            exp_idx = 4

        if exp_idx < len(exp_dates):
            slice_df = df[df["expiry_date"] == exp_dates[exp_idx]]
            fig_smile.add_trace(go.Scatter(
                x=slice_df["moneyness"], y=slice_df["iv_computed"] * 100,
                mode="markers", name="Market",
                marker=dict(color="red", size=5),
            ))

        fig_smile.add_vline(x=1.0, line_dash="dash", line_color="gray",
                           annotation_text="ATM")
        fig_smile.update_layout(
            xaxis_title="Moneyness (K/S)",
            yaxis_title="IV (%)",
            height=500,
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_smile, use_container_width=True)

    # Term Structure
    st.subheader("ATM Term Structure")
    ts_days = [7, 14, 21, 30, 45, 60, 75, 90]
    ts_ivs = [svi.get_iv(SPOT, SPOT, d / 365.0, r) * 100 for d in ts_days]

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=ts_days, y=ts_ivs,
        mode="lines+markers", name="ATM IV",
        line=dict(color="green", width=2),
        marker=dict(size=8),
    ))
    fig_ts.update_layout(
        xaxis_title="Days to Expiry",
        yaxis_title="ATM IV (%)",
        height=300,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_ts, use_container_width=True)


# =============================================================================
# TAB 2: Greeks Calculator
# =============================================================================

with tab2:
    st.subheader("Greeks Calculator")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        g_strike = st.number_input("Strike", value=int(SPOT), step=100, key="g_strike")
    with col2:
        g_days = st.number_input("Days to Expiry", value=30, step=1, key="g_days")
    with col3:
        g_type = st.selectbox("Option Type", ["call", "put"], key="g_type")
    with col4:
        g_qty = st.number_input("Quantity (lots x 50)", value=50, step=50, key="g_qty")

    T_g = g_days / 365.0
    greeks = sg.full_greeks(g_strike, T_g, g_type)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Option Pricing**")
        iv_g = greeks["iv"]
        price_g = BSM.price(SPOT, g_strike, T_g, r, iv_g, g_type)
        st.metric("IV (SVI Surface)", f"{iv_g*100:.2f}%")
        st.metric("Option Price", f"Rs.{price_g:.2f}")
        st.metric("Total Premium", f"Rs.{price_g * g_qty:,.0f}")

    with col2:
        st.markdown("**Greeks (BSM vs Surface-Adjusted)**")

        gcol1, gcol2 = st.columns(2)
        with gcol1:
            st.metric("Delta (BSM)", f"{greeks['delta_bsm']:.4f}")
            st.metric("Gamma", f"{greeks['gamma']:.6f}")
            st.metric("Theta/day (BSM)", f"Rs.{greeks['theta_bsm']:.2f}")
        with gcol2:
            st.metric("Delta (Adjusted)", f"{greeks['delta_adj']:.4f}",
                      delta=f"{greeks['delta_skew_adj']:.4f} skew correction")
            st.metric("Vega", f"Rs.{greeks['vega']:.2f}")
            st.metric("Theta/day (Adj)", f"Rs.{greeks['theta_adj']:.2f}")

    # Greeks across strikes
    st.subheader("Greeks Across Strikes")
    strikes_greeks = np.arange(SPOT - 2000, SPOT + 2100, 200)
    deltas_bsm, deltas_adj, gammas, vegas = [], [], [], []

    for K in strikes_greeks:
        g = sg.full_greeks(K, T_g, g_type)
        deltas_bsm.append(g["delta_bsm"])
        deltas_adj.append(g["delta_adj"])
        gammas.append(g["gamma"])
        vegas.append(g["vega"])

    fig_greeks = make_subplots(rows=1, cols=3,
                                subplot_titles=["Delta", "Gamma", "Vega"])

    fig_greeks.add_trace(go.Scatter(x=strikes_greeks, y=deltas_bsm,
                                     name="Delta BSM", line=dict(dash="dash")), row=1, col=1)
    fig_greeks.add_trace(go.Scatter(x=strikes_greeks, y=deltas_adj,
                                     name="Delta Adj"), row=1, col=1)
    fig_greeks.add_trace(go.Scatter(x=strikes_greeks, y=gammas,
                                     name="Gamma"), row=1, col=2)
    fig_greeks.add_trace(go.Scatter(x=strikes_greeks, y=vegas,
                                     name="Vega"), row=1, col=3)

    fig_greeks.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_greeks, use_container_width=True)


# =============================================================================
# TAB 3: Scenario PnL
# =============================================================================

with tab3:
    st.subheader("Scenario PnL Heatmap")

    col1, col2, col3 = st.columns(3)
    with col1:
        sc_strike = st.number_input("Strike", value=int(SPOT), step=100, key="sc_strike")
    with col2:
        sc_days = st.number_input("Days", value=30, step=1, key="sc_days")
    with col3:
        sc_type = st.selectbox("Type", ["call", "put"], key="sc_type")

    T_sc = sc_days / 365.0
    scenario = sg.scenario_pnl(sc_strike, T_sc, sc_type)

    # Build heatmap
    spot_bumps = scenario["spot_bumps"]
    vol_bumps = scenario["vol_bumps"]
    pnl_matrix = np.array(scenario["pnl_matrix"])

    spot_labels = [f"{SPOT*(1+sb/100):.0f} ({sb:+d}%)" for sb in spot_bumps]
    vol_labels = [f"Vol {vb:+d}%" for vb in vol_bumps]

    fig_pnl = go.Figure(data=go.Heatmap(
        z=pnl_matrix,
        x=vol_labels,
        y=spot_labels,
        colorscale="RdYlGn",
        zmid=0,
        text=np.round(pnl_matrix, 1),
        texttemplate="%{text}",
        textfont={"size": 10},
        colorbar=dict(title="PnL (Rs.)"),
    ))
    fig_pnl.update_layout(
        xaxis_title="Vol Change",
        yaxis_title="Spot Level",
        height=450,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_pnl, use_container_width=True)

    st.info(f"Position: Long 1 {sc_type.upper()} at strike {sc_strike}, "
            f"{sc_days}d | Entry price: Rs.{scenario['current_price']:.2f} | "
            f"IV: {scenario['current_iv']*100:.2f}%")


# =============================================================================
# TAB 4: Signals & Analytics
# =============================================================================

with tab4:
    st.subheader("Surface Intelligence Report")

    col1, col2 = st.columns(2)

    with col1:
        # Term Structure Analysis
        st.markdown("**ATM Term Structure**")
        ts = signals.term_structure_analysis()
        st.info(f"Shape: {ts['shape']}")

        ts_df = pd.DataFrame([
            {"Days": d, "ATM IV": f"{iv*100:.2f}%", "Total Var": f"{iv**2 * d/365:.6f}"}
            for d, iv in ts["ivs"].items()
        ])
        st.dataframe(ts_df, hide_index=True)

    with col2:
        # Skew Metrics
        st.markdown("**Skew Metrics**")
        skew_df = signals.skew_term_structure()
        if not skew_df.empty:
            display_skew = skew_df[["T_days", "atm_iv", "risk_reversal", "butterfly", "skew_slope"]].copy()
            display_skew.columns = ["Days", "ATM IV", "25d RR", "25d BF", "Skew Slope"]
            display_skew["ATM IV"] = (display_skew["ATM IV"] * 100).round(2).astype(str) + "%"
            display_skew["25d RR"] = (display_skew["25d RR"] * 100).round(2).astype(str) + "%"
            display_skew["25d BF"] = (display_skew["25d BF"] * 100).round(2).astype(str) + "%"
            display_skew["Skew Slope"] = (display_skew["Skew Slope"] * 100).round(2).astype(str) + "%/k"
            st.dataframe(display_skew, hide_index=True)

    # Implied Moves
    st.markdown("**Implied Moves (Straddle Pricing)**")
    move_rows = []
    for days in [7, 14, 30, 60, 90]:
        mv = signals.implied_move(days)
        move_rows.append({
            "Days": days,
            "Straddle (Rs.)": f"{mv['straddle_price']:.2f}",
            "Expected Move": f"{mv['expected_move_pct']:.2f}%",
            "Breakeven Up": f"{mv['breakeven_up']:.0f}",
            "Breakeven Down": f"{mv['breakeven_down']:.0f}",
        })
    st.dataframe(pd.DataFrame(move_rows), hide_index=True)

    # Variance Risk Premium
    st.markdown("**Variance Risk Premium Scanner**")
    vrp_rv = st.slider("Assumed Realized Vol (%)", 8.0, 25.0, 13.0, 0.5) / 100
    atm30 = svi.get_iv(SPOT, SPOT, 30/365, r)
    vrp = signals.variance_risk_premium(atm30, vrp_rv)

    vcol1, vcol2, vcol3 = st.columns(3)
    vcol1.metric("ATM IV (30d)", f"{vrp['iv']*100:.2f}%")
    vcol2.metric("Realized Vol", f"{vrp['rv']*100:.2f}%")
    vcol3.metric("Premium", f"{vrp['vol_premium']*100:+.2f}%",
                 delta=vrp["signal"])

    # Arbitrage Check
    st.markdown("**Arbitrage Check**")
    checker = ArbitrageChecker(svi, SPOT)
    arb = checker.run_all_checks()

    acol1, acol2, acol3 = st.columns(3)
    acol1.metric("Butterfly", arb["butterfly_count"],
                 delta="PASS" if arb["butterfly_count"] == 0 else "sub-paisa severity")
    acol2.metric("Calendar", arb["calendar_count"],
                 delta="PASS" if arb["calendar_count"] == 0 else "FAIL")
    acol3.metric("Call Spread", arb["spread_count"],
                 delta="PASS" if arb["spread_count"] == 0 else "FAIL")


# =============================================================================
# TAB 5: SVI vs SABR
# =============================================================================

with tab5:
    st.subheader("SVI vs SABR Model Comparison")

    compare_days = st.selectbox("Compare at expiry (days)", [7, 14, 30, 60, 90], index=2,
                                 key="compare_days")
    T_cmp = compare_days / 365.0

    strikes_cmp = np.linspace(SPOT * 0.88, SPOT * 1.12, 80)
    iv_svi_arr = [svi.get_iv(K, SPOT, T_cmp, r) * 100 for K in strikes_cmp]
    iv_sabr_arr = [sabr.get_iv(K, SPOT, T_cmp, r) * 100 for K in strikes_cmp]

    # Raw data
    exp_dates = sorted(df["expiry_date"].unique())
    if compare_days <= 10:
        exp_idx = 0
    elif compare_days <= 20:
        exp_idx = 1
    elif compare_days <= 40:
        exp_idx = 2
    elif compare_days <= 70:
        exp_idx = 3
    else:
        exp_idx = 4

    fig_cmp = go.Figure()

    if exp_idx < len(exp_dates):
        slice_df = df[df["expiry_date"] == exp_dates[exp_idx]]
        fig_cmp.add_trace(go.Scatter(
            x=slice_df["strike"], y=slice_df["iv_computed"] * 100,
            mode="markers", name="Market Data",
            marker=dict(color="gray", size=5, opacity=0.6),
        ))

    fig_cmp.add_trace(go.Scatter(
        x=strikes_cmp, y=iv_svi_arr,
        mode="lines", name="SVI",
        line=dict(color="blue", width=2),
    ))
    fig_cmp.add_trace(go.Scatter(
        x=strikes_cmp, y=iv_sabr_arr,
        mode="lines", name="SABR",
        line=dict(color="red", width=2, dash="dash"),
    ))

    fig_cmp.add_vline(x=SPOT, line_dash="dot", line_color="gray",
                      annotation_text="ATM")
    fig_cmp.update_layout(
        xaxis_title="Strike",
        yaxis_title="IV (%)",
        height=450,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Difference plot
    diff_arr = np.array(iv_sabr_arr) - np.array(iv_svi_arr)

    fig_diff = go.Figure()
    fig_diff.add_trace(go.Bar(
        x=strikes_cmp, y=diff_arr,
        marker_color=["green" if d >= 0 else "red" for d in diff_arr],
        name="SABR - SVI (% points)",
    ))
    fig_diff.add_hline(y=0, line_color="black")
    fig_diff.update_layout(
        xaxis_title="Strike",
        yaxis_title="SABR - SVI (% points)",
        height=250,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_diff, use_container_width=True)

    # Parameter tables side by side
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**SVI Parameters**")
        svi_table = []
        for exp in sorted(svi.params.keys()):
            p = svi.params[exp]
            svi_table.append({
                "Expiry": str(exp.date()),
                "a": f"{p['a']:.4f}",
                "b": f"{p['b']:.4f}",
                "rho": f"{p['rho']:.4f}",
                "m": f"{p['m']:.4f}",
                "sigma": f"{p['sigma']:.4f}",
            })
        st.dataframe(pd.DataFrame(svi_table), hide_index=True)

    with col2:
        st.markdown("**SABR Parameters**")
        sabr_table = []
        for exp in sorted(sabr.params.keys()):
            p = sabr.params[exp]
            sabr_table.append({
                "Expiry": str(exp.date()),
                "alpha": f"{p['alpha']:.4f}",
                "beta": f"{p['beta']:.2f}",
                "rho": f"{p['rho']:.4f}",
                "nu": f"{p['nu']:.4f}",
            })
        st.dataframe(pd.DataFrame(sabr_table), hide_index=True)

    st.markdown("""
    **When to use which:**
    | | SVI | SABR |
    |---|---|---|
    | **Best for** | Static surface fitting | Smile dynamics & hedging |
    | **Parameters** | 5 (mathematical) | 3+1 fixed (economic meaning) |
    | **Wings** | Better extrapolation | Can blow up |
    | **Dynamics** | None (static snapshot) | Tells how smile moves with spot |
    | **Common on** | Equity desks | Rates & FX desks |
    """)


# =============================================================================
# FOOTER
# =============================================================================

st.sidebar.markdown("---")
st.sidebar.markdown("**Project: IV Surface**")
st.sidebar.markdown("Phase 1-8 Complete")
st.sidebar.markdown("""
- Phase 1: BSM + IV Solver
- Phase 2: Data Pipeline
- Phase 3: SVI Fitting
- Phase 4: Arbitrage Detection
- Phase 5: Surface Greeks
- Phase 6: Signals & Analytics
- Phase 7: SABR Model
- Phase 8: This Dashboard
""")
