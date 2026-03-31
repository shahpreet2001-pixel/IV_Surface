# IV Surface — Implied Volatility Surface Builder for Nifty Options

A complete end-to-end pipeline that builds, calibrates, and analyzes an implied volatility surface from NSE Nifty option chain data. Covers everything from raw data fetching to arbitrage detection, surface-aware Greeks, and trading signals.

---

## Features

- **BSM Pricing & IV Extraction** — Black-Scholes-Merton pricer with Newton-Raphson IV solver
- **Live NSE Data Fetching** — Pulls real-time option chain from NSE India
- **SVI Calibration** — Fits a smooth, arbitrage-free parametric surface (Stochastic Volatility Inspired)
- **SABR Model** — Alternative stochastic vol model with economic parameter interpretation
- **Arbitrage Detection** — Scans for butterfly and calendar spread violations
- **Surface-Aware Greeks** — Delta, gamma, vega, theta adjusted for skew (not flat-vol BSM)
- **Trading Signals** — Morning report, variance risk premium, implied move analysis
- **Interactive Dashboard** — Streamlit app with 3D surface, Greeks calculator, and scenario PnL heatmap

---

## Project Structure

```
IV_Surface/
├── main.py                  # Main pipeline — run this for the full analysis
├── app.py                   # Streamlit dashboard (Phase 8)
├── requirements.txt         # Python dependencies
├── nifty_chain.csv          # Sample data (auto-saved after live fetch)
├── superpower_demo.py       # Quick demo script
│
├── core/                    # Core pricing engine
│   ├── bsm.py              # Black-Scholes-Merton pricer
│   ├── iv_solver.py         # Newton-Raphson IV extraction
│   └── greeks.py            # Surface-aware Greeks computation
│
├── models/                  # Volatility models
│   ├── svi.py               # SVI model (5-param smile fitting)
│   └── sabr.py              # SABR model (stochastic alpha-beta-rho)
│
├── analytics/               # Analysis & signals
│   ├── arbitrage.py         # Butterfly & calendar arbitrage detection
│   └── signals.py           # Trading signals & morning report
│
├── visualization/           # Plotting
│   └── plots.py             # Plotly-based smile, surface, and comparison plots
│
└── data/                    # Data layer
    └── fetcher.py           # NSE option chain fetcher
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/shahpreet2001-pixel/IV_Surface.git
cd IV_Surface
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For the Streamlit dashboard, also install:

```bash
pip install streamlit
```

### 4. Run the pipeline

**With live NSE data** (requires internet, works during NSE market hours):

```bash
python main.py
```

**With synthetic data** (no internet needed — great for testing):

```bash
python main.py --test
```

**Without plots** (just numbers, faster):

```bash
python main.py --test --no-plots
```

### 5. Run the Streamlit dashboard

```bash
streamlit run app.py
```

---

## Pipeline Phases

| Phase | What It Does |
|-------|-------------|
| **Phase 1** | Validates BSM pricer and IV solver with known values |
| **Phase 2** | Fetches live NSE data (or generates synthetic chain) and visualizes raw smiles |
| **Phase 3** | Fits SVI model to each expiry — produces a smooth, queryable IV surface |
| **Phase 4** | Scans the surface for butterfly and calendar arbitrage violations |
| **Phase 5** | Computes surface-aware Greeks (delta adjusted for skew, scenario PnL heatmap) |
| **Phase 6** | Generates trading signals — morning report, variance risk premium, implied moves |
| **Phase 7** | Fits SABR model and compares with SVI |
| **Phase 8** | Interactive Streamlit dashboard (`app.py`) |

---

## Requirements

- **Python**: 3.9 or higher
- **Dependencies** (installed via `pip install -r requirements.txt`):
  - `numpy` — numerical computation
  - `scipy` — optimization (SVI/SABR fitting)
  - `pandas` — data handling
  - `plotly` — interactive plots
  - `requests` — NSE data fetching
- **Optional**:
  - `streamlit` — for the dashboard (`app.py`)

---

## Usage Examples

### Query IV at any strike and maturity

After running the pipeline, the SVI model lets you query IV at arbitrary points:

```python
from models.svi import SVI

svi = SVI()
# ... after fitting ...
iv = svi.get_iv(K=21500, S=22000, T=30/365)
print(f"IV: {iv*100:.2f}%")
```

### Customize strike queries

In `main.py`, modify the `my_queries` list (line ~307):

```python
my_queries = [
    (21500, 25),   # (strike, days_to_expiry)
    (20000, 45),
    (23000, 10),
]
```

### Customize the IV grid

Modify `my_strikes` and `my_days` (line ~331):

```python
my_strikes = [20000, 21000, 22000, 23000, 24000]
my_days = [7, 14, 30, 60, 90]
```

---

## Notes

- **NSE data**: Live fetching works best during Indian market hours (9:15 AM – 3:30 PM IST). Outside hours, use `--test` for synthetic data.
- **No API keys needed**: The fetcher uses NSE's public API directly.
- **Plots**: Open in your default browser as interactive Plotly charts. Use `--no-plots` to skip them.

---

## License

This project is for educational and research purposes.
