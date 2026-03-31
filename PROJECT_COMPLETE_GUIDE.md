# IV Surface Project — Complete Guide & Session Notes

## Project Structure
```
IV_Surface/
├── core/
│   ├── bsm.py           # Phase 1: BSM pricer + Greeks
│   ├── iv_solver.py      # Phase 1: Newton-Raphson IV extraction
│   └── greeks.py         # Phase 5: Surface-aware Greeks
├── data/
│   └── fetcher.py        # Phase 2: NSE data pipeline + OTM filtering
├── models/
│   ├── svi.py            # Phase 3: SVI surface fitting
│   └── sabr.py           # Phase 7: SABR model
├── analytics/
│   ├── arbitrage.py      # Phase 4: Arbitrage detection
│   └── signals.py        # Phase 6: Trading signals
├── visualization/
│   └── plots.py          # Phase 2: Smile, surface, term structure plots
├── main.py               # Entry point — runs all phases
├── app.py                # Phase 8: Streamlit dashboard
└── requirements.txt
```

## How to Run
```
cd IV_Surface
python main.py --test --no-plots     # Numbers only, fast
python main.py --test                 # With plots
python -m streamlit run app.py        # Dashboard at http://localhost:8501
```

---

# PHASE 0 — Theory Foundations

## What is an Option?
- CALL = right to BUY at strike K. Payoff = max(S-K, 0)
- PUT = right to SELL at strike K. Payoff = max(K-S, 0)
- Options are insurance. Puts protect against crashes. Calls protect against missing rallies.

## Moneyness
- ITM (In The Money): option has intrinsic value (call: S>K, put: S<K)
- ATM (At The Money): S ≈ K
- OTM (Out The Money): no intrinsic value, only time value

## Black-Scholes Model
- Takes 5 inputs: S (spot), K (strike), T (time), r (rate), sigma (volatility)
- Returns fair option price
- EVERYTHING is observable except sigma — that's the game

## Implied Volatility
- BSM forward: sigma → price (easy)
- BSM inverse: price → sigma (hard, must solve numerically)
- IV is a QUOTATION CONVENTION, not a forecast
- IV ≠ Realized Vol (this gap = Variance Risk Premium)

## The Greeks
| Greek | Formula | Meaning |
|-------|---------|---------|
| Delta | dPrice/dS | Price change per Rs.1 spot move |
| Gamma | d²Price/dS² | How fast delta changes |
| Vega | dPrice/dsigma | Price change per 1% vol move |
| Theta | dPrice/dT | Daily time decay |
| Rho | dPrice/dr | Sensitivity to interest rates |

Key relationships:
- "Theta is the rent you pay for holding gamma"
- Long gamma = short theta (always opposite)
- Vega peaks ATM, Gamma peaks ATM near expiry

---

# PHASE 1 — BSM Pricer + IV Solver

## BSM Formula
```
Call = S * N(d1) - K * e^(-rT) * N(d2)
Put  = K * e^(-rT) * N(-d2) - S * N(-d1)

d1 = [ln(S/K) + (r + sigma²/2) * T] / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)
```

## Newton-Raphson IV Solver
```
sigma_{n+1} = sigma_n - (BSM(sigma_n) - market_price) / Vega(sigma_n)

Why Vega? Because Vega = dPrice/dsigma — exactly what Newton needs.
Converges in 4-8 iterations for ATM.
Fallback: Bisection when Vega near zero (deep OTM).
```

## Key Code
- bsm.py:52 — call_price()
- bsm.py:58 — put_price()
- iv_solver.py:47-66 — Newton-Raphson loop
- iv_solver.py:63 — Vega check (fallback trigger)

## Validation
- Put-call parity: C - P = S - K*e^(-rT), error = 0
- Round-trip: 15% vol in → price → extract → 15.0000% out

---

# PHASE 2 — Data Pipeline

## NSE API
- Hit nseindia.com for session cookies, then query option chain API
- Parse JSON into DataFrame with: strike, expiry, ltp, bid, ask, oi, volume

## Liquidity Filters
- OI >= 100, Volume >= 10, Spread < 10%, LTP > 0
- Garbage in = garbage out

## OTM Convention (Industry Standard)
- K < Spot → use PUT IV (more liquid)
- K > Spot → use CALL IV (more liquid)
- One IV per strike, not two

## Synthetic Data Generator
- base_vol = 14%
- skew = -0.12 * log(K/S) — negative for equities
- smile = 0.15 * log(K/S)² — curvature in wings
- term = 0.02 * sqrt(T) — vol increases with time
- 225 contracts: 45 strikes × 5 expiries

---

# PHASE 3 — SVI Fitting (THE CORE)

## SVI Formula
```
w(k) = a + b * [rho * (k-m) + sqrt((k-m)² + sigma²)]

k = log(K/F)    — log-moneyness (F = forward price)
w = IV² * T     — total variance
```

## 5 Parameters
| Param | Controls | Typical Equity Value |
|-------|----------|---------------------|
| a | Overall variance level | 0.001 |
| b | Wing slope angle | 0.002 |
| rho | Skew (negative = puts richer) | -0.72 |
| m | Horizontal shift of minimum | 0.10 |
| sigma | ATM smoothness | 0.14 |

## Why Total Variance (not IV)?
- Total variance is ADDITIVE in time
- Interpolating IV creates calendar arbitrage
- Interpolating variance doesn't

## Calibration
- Minimize sum of squared IV errors
- Vega-weighted (ATM matters more than wings)
- Multi-start optimization (4 starting points × 2 methods)
- RMSE: 0.78 - 1.26 basis points

## Surface Query (THE most important function)
```python
iv = svi.get_iv(K, S, T, r)
```
1. Compute forward price F = S * e^(rT)
2. Compute log-moneyness k = log(K/F)
3. Find bracketing expiry slices
4. Get total variance from both slices
5. Interpolate in VARIANCE space (not IV!)
6. Convert back: IV = sqrt(w_interp / T)

## Key Code
- svi.py:51 — total_variance() formula
- svi.py:295 — get_iv() query method
- svi.py:111 — fit_slice() calibration

---

# PHASE 4 — Arbitrage Detection

## 3 No-Arbitrage Conditions

### Butterfly (within one smile)
- d²C/dK² >= 0
- Smile must be convex (no bumps)
- Bump = negative probability density = impossible
- Violation = buy neighbors, sell bump = free money

### Calendar (across expiries)
- Total variance must increase with time: w(T2) >= w(T1) when T2 > T1
- More time = more uncertainty = always
- Violation = buy long-dated, sell short-dated = free money

### Call Spread (monotonicity)
- dC/dK <= 0
- Call prices must decrease as strike increases
- Higher strike = worse deal = must cost less

## Our Results
- Butterfly: 457 violations at Rs.0.007 severity (sub-paisa = numerical noise)
- Calendar: 0 violations (PASS)
- Call Spread: 0 violations (PASS)

## Key Code
- arbitrage.py — ArbitrageChecker.run_all_checks()

---

# PHASE 5 — Surface-Aware Greeks

## The Problem
BSM Greeks assume: dsigma/dS = 0 (vol constant when spot moves)
Reality: dsigma/dS ≠ 0 (skew means vol rises when spot drops)

## Adjusted Delta
```
Delta_adj = Delta_BSM + Vega × (dsigma/dS)
```
- dsigma/dS computed numerically: bump spot ±0.1%, re-query surface
- Correction is ~1-2 delta points per contract
- At desk scale (100 lots): Rs.12.9 lakhs of exposure difference

## Example: 21500 PUT, 30d
- BSM delta: -0.2444 → "hedge with 24 shares per lot"
- Surface delta: -0.2326 → "hedge with 23 shares per lot"
- Difference: 1 share per lot × 100 lots = Rs.12.9L unhedged

## Scenario PnL Heatmap
- Spot moves (rows) × Vol changes (columns) → PnL in each cell
- Shows how position behaves in crash, rally, vol spike, quiet decay

## Portfolio Greeks
- Aggregate Delta, Gamma, Vega, Theta across all positions
- Iron Condor example: Delta~0, Gamma<0, Vega<0, Theta>0

## Key Code
- greeks.py:47 — dsigma_dS() numerical derivative
- greeks.py:95 — adjusted_delta()
- greeks.py:209 — scenario_pnl()
- greeks.py:265 — portfolio_greeks()

---

# PHASE 6 — Signals & Analytics

## Signal 1: Skew Metrics
- 25d Risk Reversal = IV(25d call) - IV(25d put) = -0.70%
- Negative = market fears downside more
- 25d Butterfly = [IV(25d call) + IV(25d put)]/2 - IV(ATM) = wings vs ATM

## Signal 2: Term Structure
- Contango (normal): near IV < far IV → calm market
- Backwardation (inverted): near IV > far IV → event/stress ahead

## Signal 3: Implied Move
- Straddle price / Spot = expected % move
- 30d straddle Rs.742 / 22000 = 3.37% expected move

## Signal 4: Variance Risk Premium
- VRP = IV - RV
- Persistently positive (IV > RV on average)
- This is how vol sellers make money
- VRP > 2% → SELL VOL, VRP < -1% → BUY VOL

## Key Code
- signals.py — SurfaceSignals class
- signals.morning_report() — full surface intelligence

---

# PHASE 7 — SABR Model

## SABR Formula
```
dF = alpha * F^beta * dW1        (forward dynamics)
dalpha = nu * alpha * dW2        (vol dynamics)
corr(dW1, dW2) = rho
```

## Parameters
| Param | Meaning | 30d Value |
|-------|---------|-----------|
| alpha | Instantaneous vol | 21.56 |
| beta | Backbone (fixed) | 0.50 |
| rho | Spot-vol correlation | -0.40 |
| nu | Vol-of-vol | 0.42 |

## SVI vs SABR
| | SVI | SABR |
|---|---|---|
| Parameters | 5 (mathematical) | 3+1 (economic meaning) |
| Static fit | Better | Good |
| Dynamics | None | Yes (tells how smile moves) |
| Best for | Pricing, surface | Hedging, rates/FX |
| Wings | Better extrapolation | Can blow up |

## Our Comparison
- SVI RMSE: 1.12bp, SABR RMSE: 0.99bp → very close
- IV difference: 3-9 basis points → both agree

---

# PHASE 8 — Dashboard

## Streamlit at http://localhost:8501

5 tabs:
1. Surface & Smile — 3D rotatable surface, smile per expiry, term structure
2. Greeks Calculator — input any strike/expiry, get BSM vs adjusted Greeks
3. Scenario PnL — color heatmap, green=profit, red=loss
4. Signals — skew metrics, implied moves, VRP slider, arbitrage status
5. SVI vs SABR — overlaid curves, difference chart, parameter tables

---

# INTERVIEW CHEAT SHEET

## 45-Second Pitch
"I built an implied volatility surface for Nifty options from scratch. BSM pricer, Newton-Raphson IV solver, SVI and SABR parameterization, no-arbitrage validation, surface-aware Greeks, and a live Streamlit dashboard. The surface is queryable at any strike and expiry, arbitrage-checked across butterfly, calendar, and spread conditions, and produces adjusted hedge ratios that account for skew."

## One-Liner Per Phase
- P1: "BSM converts vol to price. Newton-Raphson converts price back to vol."
- P2: "Fetch real data. Each strike has a DIFFERENT IV. That's the skew."
- P3: "SVI fits a smooth curve. 5 params. Interpolate in variance to avoid calendar arb."
- P4: "Check butterfly, calendar, spread. Quantify violations in Rs. and bps."
- P5: "Adjusted delta = BSM delta + Vega × dsigma/dS. Corrects hedge by 1-2 delta."
- P6: "Read the surface: skew metrics, implied moves, VRP, event detection."
- P7: "SABR confirms SVI. Parameters have economic meaning. Use both."
- P8: "Interactive dashboard. 5 tabs. Everything visual."

## Mental Math Rules
- Rule of 16: Daily vol = Annual vol / 16
- Straddle scales with sqrt(T)
- ATM delta ≈ 0.50
- Total variance = IV² × T (use T in YEARS)
- Implied move = Straddle / Spot

## Key Formulas to Know by Heart
```
BSM:        C = S*N(d1) - K*e^(-rT)*N(d2)
SVI:        w(k) = a + b*[rho*(k-m) + sqrt((k-m)² + sigma²)]
Adj Delta:  D = D_bsm + Vega × dsigma/dS
VRP:        IV - RV (positive = sell vol)
Fwd Var:    w(T2) - w(T1)
```

## Top Interview Questions & Answers
1. "Why SVI not linear interpolation?" → "Linear creates kinks = negative probability = butterfly arb"
2. "Is your surface arb-free?" → "Checked butterfly/calendar/spread. Sub-paisa noise only."
3. "SVI vs SABR?" → "SVI fits better statically. SABR has economic meaning + dynamics."
4. "Why total variance not IV?" → "Variance is additive in time. IV interpolation breaks calendar arb."
5. "Why adjusted delta?" → "BSM ignores dsigma/dS. Surface proves vol changes with spot."
6. "What if BSM is wrong?" → "BSM is wrong as reality but perfect as quotation convention."
7. "How do you handle deep OTM?" → "Newton fallback to bisection when Vega near zero."

---

# 12 SUPERPOWERS OF THE MODEL

1. Price non-existent options (any strike/expiry)
2. Find rich/cheap options (scan IV vs ATM)
3. Predict PnL in any scenario (spot × vol matrix)
4. Compare any two options (theta/price ratio)
5. Detect market stress (term structure + skew signals)
6. Volatility scanner (cheapest/expensive expiry)
7. Max pain calculation (where spot gravitates)
8. Portfolio risk in 1 second (aggregate Greeks)
9. Optimal hedge ratio (exact shares to neutralize)
10. Implied probability distribution (Breeden-Litzenberger)
11. Gamma scalping break-even (is scalping profitable?)
12. Early warning system (daily surface monitoring)

---

# EXERCISES & ANSWERS

## Exercise 1: Mispricing Detection
Broker offers 21500 PUT 30d at Rs.155. Surface fair price = Rs.139.39 (IV 14.94%).
Broker implies 15.72% IV. Overpriced by Rs.15.61. SELL it.

## Exercise 2: Straddle
22000 straddle 30d = Rs.741.87. Implied move = 3.37%.
Breakevens: 21258 to 22742. Sell if you expect <3.37% move.

## Exercise 5: Risk Reversal
Sell 21000 put (Rs.53.08), Buy 23000 call (Rs.82.20). Net cost Rs.29.11.
Nifty 23500 → profit Rs.471. Nifty 20500 → loss Rs.529. Trading the skew.

## Exercise 8: Iron Condor
Premium per lot: Rs.10,646. Max loss per lot: Rs.14,354.
Capital Rs.5L → 34 lots. Max profit Rs.3.6L. Reward:Risk = 0.74.

## Exercise 9: Vol Crush
Sell 7d straddle at Rs.348.05. IV drops 14.29%→12%. New value Rs.270.66.
Profit: Rs.77.38/option. Return: 22.2% in one day.

---

# STUDY PLAN

## Must-Read Resources
- "Option Volatility and Pricing" — Natenberg (Ch 4, 6, 7, 8)
- "Heard on the Street" — Timothy Crack (mental math section)
- Gatheral SVI paper 2004 (first 5 pages)
- Derman Columbia lecture notes (lectures 1-2)
- tastylive YouTube: gamma risk, theta decay, volatility skew

## Practice Method: Run, Break, Fix
1. Run the model normally → see it work
2. Break it on purpose (extreme inputs) → see it fail
3. Ask WHY it failed → understand the edges
4. Explain out loud → own the knowledge

## 4 Things to Say From Memory
1. Newton-Raphson: "Guess vol, compute price, adjust by error/Vega, 4 iterations"
2. SVI: "5 params, total variance, interpolate in variance space"
3. Arbitrage: "Butterfly, calendar, spread — sub-paisa noise only"
4. Adjusted delta: "Vega × dsigma/dS correction, 1-2 delta points, lakhs at desk scale"
