"""
Visualization Module
====================
All plots for the IV surface project:
- Volatility smile per expiry (OTM convention, color-coded)
- Term structure (ATM IV vs time)
- 3D volatility surface
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_smile(df: pd.DataFrame, expiry: str = None, use_moneyness: bool = True):
    """
    Plot the volatility smile/skew using OTM convention.

    Key features:
        - OTM Puts (K < S) shown in RED on the left
        - OTM Calls (K > S) shown in GREEN on the right
        - ATM boundary clearly marked
        - ONE IV per strike (no duplicate call/put at same strike)

    This is how every professional desk visualizes the smile.
    """
    fig = go.Figure()

    if expiry:
        expiries = [expiry]
    else:
        expiries = sorted(df["expiry_date"].dt.strftime("%Y-%m-%d").unique())

    for exp in expiries:
        mask = df["expiry_date"].dt.strftime("%Y-%m-%d") == exp
        subset = df[mask].sort_values("strike")

        if subset.empty:
            continue

        T_days = int(subset["T"].iloc[0] * 365)
        x = subset["moneyness"] if use_moneyness else subset["strike"]

        # Split into OTM puts and OTM calls for color coding
        puts = subset[subset["option_type"] == "put"]
        calls = subset[subset["option_type"] == "call"]

        x_puts = puts["moneyness"] if use_moneyness else puts["strike"]
        x_calls = calls["moneyness"] if use_moneyness else calls["strike"]

        # OTM Puts — left side of smile
        fig.add_trace(go.Scatter(
            x=x_puts,
            y=puts["iv_computed"] * 100,
            mode="lines+markers",
            name=f"OTM Puts {exp} ({T_days}d)",
            marker=dict(size=6, color="crimson", symbol="triangle-down"),
            line=dict(color="crimson", width=2),
            legendgroup=exp,
            hovertemplate=(
                "PUT | K/S: %{x:.3f}<br>"
                "IV: %{y:.2f}%<br>"
                "<extra></extra>"
            ),
        ))

        # OTM Calls — right side of smile
        fig.add_trace(go.Scatter(
            x=x_calls,
            y=calls["iv_computed"] * 100,
            mode="lines+markers",
            name=f"OTM Calls {exp} ({T_days}d)",
            marker=dict(size=6, color="limegreen", symbol="triangle-up"),
            line=dict(color="limegreen", width=2),
            legendgroup=exp,
            hovertemplate=(
                "CALL | K/S: %{x:.3f}<br>"
                "IV: %{y:.2f}%<br>"
                "<extra></extra>"
            ),
        ))

    # ATM boundary
    if use_moneyness:
        fig.add_vline(
            x=1.0, line_dash="dash", line_color="white", line_width=1,
            annotation_text="ATM (K=S)",
            annotation_font_color="white",
            annotation_font_size=12,
        )

        # Region annotations
        fig.add_annotation(
            x=0.94, y=1.05, yref="paper",
            text="OTM PUTS (K < S)",
            showarrow=False, font=dict(color="crimson", size=13),
        )
        fig.add_annotation(
            x=1.06, y=1.05, yref="paper",
            text="OTM CALLS (K > S)",
            showarrow=False, font=dict(color="limegreen", size=13),
        )

    fig.update_layout(
        title="Implied Volatility Smile — OTM Convention (One IV per Strike)",
        xaxis_title="Moneyness (K/S)" if use_moneyness else "Strike Price",
        yaxis_title="Implied Volatility (%)",
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(x=0.01, y=0.95),
        width=1100,
        height=650,
    )

    fig.show()
    return fig


def plot_term_structure(df: pd.DataFrame):
    """
    Plot ATM implied volatility vs time to expiry.

    ATM = strike closest to spot for each expiry.
    Shows how the market prices uncertainty over different horizons.
    """
    atm_data = []

    for exp, group in df.groupby("expiry_date"):
        spot = group["spot"].iloc[0]
        atm_idx = (group["strike"] - spot).abs().idxmin()
        atm_row = group.loc[atm_idx]

        atm_data.append({
            "expiry": exp,
            "T_days": atm_row["T"] * 365,
            "atm_iv": atm_row["iv_computed"] * 100,
        })

    atm_df = pd.DataFrame(atm_data).sort_values("T_days")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=atm_df["T_days"],
        y=atm_df["atm_iv"],
        mode="lines+markers",
        marker=dict(size=10, color="cyan"),
        line=dict(width=2, color="cyan"),
        name="ATM IV",
        hovertemplate="Days: %{x:.0f}<br>ATM IV: %{y:.2f}%<extra></extra>",
    ))

    fig.update_layout(
        title="ATM IV Term Structure",
        xaxis_title="Days to Expiry",
        yaxis_title="Implied Volatility (%)",
        template="plotly_dark",
        width=1000,
        height=500,
    )

    fig.show()
    return fig


def plot_surface_3d(df: pd.DataFrame, method: str = "raw"):
    """
    Plot the full 3D implied volatility surface.

    Uses OTM convention: each point represents exactly ONE IV per strike.
    Color-coded: red = OTM puts (left), green = OTM calls (right).
    """
    fig = go.Figure()

    if method == "raw":
        # Color by option type: puts = red, calls = green
        colors = df["option_type"].map({"put": "crimson", "call": "limegreen"})

        fig.add_trace(go.Scatter3d(
            x=df["moneyness"],
            y=df["T"] * 365,
            z=df["iv_computed"] * 100,
            mode="markers",
            marker=dict(
                size=4,
                color=colors,
                opacity=0.85,
            ),
            text=df["option_type"].str.upper() + " | K=" + df["strike"].astype(str),
            hovertemplate=(
                "%{text}<br>"
                "Moneyness: %{x:.3f}<br>"
                "Days: %{y:.0f}<br>"
                "IV: %{z:.2f}%<br>"
                "<extra></extra>"
            ),
        ))

        # Add ATM reference plane at moneyness = 1.0
        y_range = [df["T"].min() * 365, df["T"].max() * 365]
        z_range = [df["iv_computed"].min() * 100, df["iv_computed"].max() * 100]
        fig.add_trace(go.Mesh3d(
            x=[1, 1, 1, 1],
            y=[y_range[0], y_range[1], y_range[1], y_range[0]],
            z=[z_range[0], z_range[0], z_range[1], z_range[1]],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color="white", opacity=0.08,
            name="ATM Plane",
            showlegend=True,
        ))

    else:
        # Smooth interpolated surface
        from scipy.interpolate import griddata

        moneyness_grid = np.linspace(
            df["moneyness"].min(), df["moneyness"].max(), 50
        )
        t_grid = np.linspace(df["T"].min(), df["T"].max(), 30)
        M, TT = np.meshgrid(moneyness_grid, t_grid)

        IV_grid = griddata(
            points=(df["moneyness"].values, df["T"].values),
            values=df["iv_computed"].values * 100,
            xi=(M, TT),
            method="cubic",
        )

        fig.add_trace(go.Surface(
            x=M,
            y=TT * 365,
            z=IV_grid,
            colorscale="Turbo",
            colorbar=dict(title="IV (%)"),
            opacity=0.9,
        ))

    fig.update_layout(
        title=f"Implied Volatility Surface ({method.upper()}) — OTM Convention",
        scene=dict(
            xaxis_title="Moneyness (K/S)",
            yaxis_title="Days to Expiry",
            zaxis_title="IV (%)",
            camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8)),
        ),
        template="plotly_dark",
        width=1100,
        height=800,
    )

    fig.show()
    return fig


def plot_smile_comparison(df: pd.DataFrame, iv_col_1: str, iv_col_2: str,
                          label_1: str, label_2: str, expiry: str):
    """
    Compare two IV curves for the same expiry (e.g., raw vs SVI fit).
    Useful for validating model calibration.
    """
    mask = df["expiry_date"].dt.strftime("%Y-%m-%d") == expiry
    subset = df[mask].sort_values("strike")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=subset["moneyness"], y=subset[iv_col_1] * 100,
        mode="markers", name=label_1,
        marker=dict(size=7, symbol="circle"),
    ))

    fig.add_trace(go.Scatter(
        x=subset["moneyness"], y=subset[iv_col_2] * 100,
        mode="lines", name=label_2,
        line=dict(width=2, color="red"),
    ))

    fig.update_layout(
        title=f"IV Comparison: {label_1} vs {label_2} ({expiry})",
        xaxis_title="Moneyness (K/S)",
        yaxis_title="IV (%)",
        template="plotly_dark",
        width=1000,
        height=600,
    )

    fig.show()
    return fig
