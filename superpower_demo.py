from main import generate_synthetic_chain
from models.svi import SVI
from core.bsm import BSM
from core.greeks import SurfaceGreeks
import numpy as np

df = generate_synthetic_chain()
svi = SVI()
df = svi.fit_surface(df)
S = 22000
r = 0.07
sg = SurfaceGreeks(svi, S)

print("SUPERPOWER 8: Risk your entire portfolio in 1 second")
print("="*60)

portfolio = [
    {"strike": 21000, "T_days": 30, "option_type": "put",  "quantity": 2,  "lot_size": 50},
    {"strike": 21500, "T_days": 30, "option_type": "put",  "quantity": -3, "lot_size": 50},
    {"strike": 22000, "T_days": 60, "option_type": "call", "quantity": 5,  "lot_size": 50},
    {"strike": 22500, "T_days": 30, "option_type": "call", "quantity": -4, "lot_size": 50},
    {"strike": 23000, "T_days": 14, "option_type": "call", "quantity": 1,  "lot_size": 50},
]

result = sg.portfolio_greeks(portfolio)
t = result["totals"]

for pos in result["positions"]:
    direction = "LONG" if pos["qty"] > 0 else "SHORT"
    print(f"  {direction} {abs(pos['qty'])} x {pos['strike']} {pos['type']}, {pos['T_days']}d")

print(f"\n  AGGREGATE GREEKS:")
print(f"    Delta:  {t['delta_adj']:>+10.2f}")
print(f"    Gamma:  {t['gamma']:>+10.4f}")
print(f"    Vega:   {t['vega']:>+10.2f}")
print(f"    Theta:  {t['theta_adj']:>+10.2f}/day")

print(f"\n  STRESS TESTS:")
scenarios = [
    ("Normal day (+0.5%, vol -0.2%)", 0.005, -0.002),
    ("Bad day (-2%, vol +1%)", -0.02, 0.01),
    ("Crash (-5%, vol +4%)", -0.05, 0.04),
    ("Rally (+3%, vol -1%)", 0.03, -0.01),
    ("Vol spike only (0%, vol +3%)", 0.0, 0.03),
]

for name, spot_pct, vol_pct in scenarios:
    spot_move = S * spot_pct
    pnl = t['delta_adj'] * spot_move + 0.5 * t['gamma'] * spot_move**2 + t['vega'] * vol_pct + t['theta_adj']
    print(f"    {name}: Rs.{pnl:>+,.0f}")

print()
print("SUPERPOWER 9: Optimal hedge")
print("="*60)
print(f"  Portfolio delta = {t['delta_adj']:+.2f}")
print(f"  To neutralize: {'Sell' if t['delta_adj'] > 0 else 'Buy'} {abs(t['delta_adj']):.0f} Nifty shares")
print(f"  After hedge, only gamma/vega/theta remain:")
for name, spot_pct, vol_pct in scenarios:
    spot_move = S * spot_pct
    pnl = 0.5 * t['gamma'] * spot_move**2 + t['vega'] * vol_pct + t['theta_adj']
    print(f"    {name}: Rs.{pnl:>+,.0f}")

print()
print("SUPERPOWER 10: Implied probability distribution")
print("="*60)

T = 30/365
strikes = list(range(20000, 24100, 500))
dK = 500
print(f"  Where does the market think Nifty will be in 30 days?")
print(f"  {'Range':>20} {'Prob':>6}")
for i in range(1, len(strikes)-1):
    K = strikes[i]
    iv_lo = svi.get_iv(strikes[i-1], S, T, r)
    iv_mid = svi.get_iv(K, S, T, r)
    iv_hi = svi.get_iv(strikes[i+1], S, T, r)
    c_lo = BSM.call_price(S, strikes[i-1], T, r, iv_lo)
    c_mid = BSM.call_price(S, K, T, r, iv_mid)
    c_hi = BSM.call_price(S, strikes[i+1], T, r, iv_hi)
    butterfly = (c_lo - 2*c_mid + c_hi)
    prob = butterfly / dK * np.exp(r*T)
    prob_pct = prob * dK * 100
    bar = "#" * int(prob_pct * 2)
    print(f"  {strikes[i-1]:>6}-{strikes[i+1]:>5}: {prob_pct:>5.1f}% {bar}")

print(f"  Peak near ATM. Left tail fatter = skew = why puts cost more.")

print()
print("SUPERPOWER 11: Gamma scalping break-even")
print("="*60)
T = 30/365
iv_atm = svi.get_iv(S, S, T, r)
gamma = BSM.gamma(S, S, T, r, iv_atm)
theta = (BSM.theta(S, S, T, r, iv_atm, "call") + BSM.theta(S, S, T, r, iv_atm, "put")) / 365
breakeven = np.sqrt(2 * abs(theta) / gamma)

print(f"  Buy ATM straddle + delta-hedge:")
print(f"  Gamma = {gamma:.6f}, Theta = Rs.{theta:.2f}/day")
print(f"  Break-even daily move: Rs.{breakeven:.0f} ({breakeven/S*100:.2f}%)")
print(f"  Rule of 16 expected move: Rs.{iv_atm/16*S:.0f}/day")
print(f"  Expected > break-even? {'YES' if iv_atm/16*S > breakeven else 'NO'}")
print(f"  {'Gamma scalping has edge!' if iv_atm/16*S > breakeven else 'Theta will eat you.'}")

print()
print("SUPERPOWER 12: Early warning system")
print("="*60)
print(f"  Track these daily to detect regime changes:")
print(f"  Today: ATM IV=14.65%, RR=-0.70%, Shape=Contango, Move=3.37%")
print(f"")
print(f"  ALARM triggers:")
print(f"    ATM IV jumps 2%+ in one day   -> something broke")
print(f"    RR goes below -3%             -> crash fear extreme")  
print(f"    Term structure inverts         -> event imminent")
print(f"    VRP goes negative              -> buy protection NOW")
print(f"    Implied move > 5%              -> market expects chaos")
print("="*60)
