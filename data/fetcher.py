"""
Option Chain Data Fetcher
=========================
Fetches live option chain data from NSE and computes IV for each contract.
Handles data cleaning, filtering, and structuring.
"""

import numpy as np
import pandas as pd
import requests
from datetime import datetime
from core.iv_solver import IVSolver


class OptionChainFetcher:
    """
    Fetches and processes option chain data.

    Data sources:
        - NSE India (Nifty, BankNifty)
        - Yahoo Finance (fallback)

    Pipeline:
        fetch raw chain -> filter illiquid contracts -> compute IV -> return DataFrame
    """

    NSE_URL = "https://www.nseindia.com/api/option-chain-indices"
    NSE_BASE = "https://www.nseindia.com"

    def __init__(self, symbol: str = "NIFTY", risk_free_rate: float = 0.07):
        self.symbol = symbol.upper()
        self.r = risk_free_rate
        self.session = self._create_session()

    def _create_session(self) -> requests.Session:
        """Create session with proper headers to access NSE API."""
        session = requests.Session()
        session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json",
            "Accept-Language": "en-US,en;q=0.9",
        })
        # Hit the main page first to get cookies
        try:
            session.get(self.NSE_BASE, timeout=10)
        except requests.RequestException:
            pass
        return session

    def fetch_nse_chain(self) -> dict:
        """Fetch raw option chain JSON from NSE."""
        params = {"symbol": self.symbol}
        try:
            resp = self.session.get(self.NSE_URL, params=params, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            print(f"  [ERROR] NSE fetch failed: {e}")
            print("  [INFO]  NSE blocks automated requests sometimes.")
            print("  [INFO]  Use load_from_csv() with saved data instead.")
            return {}

    def parse_chain(self, raw_data: dict) -> pd.DataFrame:
        """
        Parse NSE JSON into a clean DataFrame.

        Returns columns:
            strike, expiry, expiry_date, option_type, ltp, bid, ask, oi, volume, iv
        """
        if not raw_data or "records" not in raw_data:
            return pd.DataFrame()

        records = raw_data["records"]["data"]
        spot = raw_data["records"]["underlyingValue"]
        rows = []

        for record in records:
            expiry_str = record.get("expiryDate", "")
            strike = record.get("strikePrice", 0)

            for side in ["CE", "PE"]:
                if side not in record:
                    continue
                opt = record[side]
                rows.append({
                    "strike": strike,
                    "expiry_str": expiry_str,
                    "option_type": "call" if side == "CE" else "put",
                    "ltp": opt.get("lastPrice", 0),
                    "bid": opt.get("bidprice", 0),
                    "ask": opt.get("askprice", 0),
                    "oi": opt.get("openInterest", 0),
                    "volume": opt.get("totalTradedVolume", 0),
                    "change_oi": opt.get("changeinOpenInterest", 0),
                    "iv_nse": opt.get("impliedVolatility", 0),
                })

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        # Parse expiry dates and compute time to expiry
        df["expiry_date"] = pd.to_datetime(df["expiry_str"], format="%d-%b-%Y")
        now = datetime.now()
        df["T"] = (df["expiry_date"] - now).dt.total_seconds() / (365.25 * 24 * 3600)
        df["spot"] = spot

        # Remove expired or same-day (T <= 0)
        df = df[df["T"] > 0.0].copy()

        return df

    def filter_liquid(self, df: pd.DataFrame,
                      min_oi: int = 100,
                      min_volume: int = 10,
                      max_spread_pct: float = 0.10) -> pd.DataFrame:
        """
        Filter out illiquid contracts.

        Illiquid options give garbage IV — wide spreads, stale quotes.
        Professional desks ALWAYS filter before fitting.

        Filters:
            - Open interest > min_oi
            - Volume > min_volume
            - Bid-ask spread < max_spread_pct of mid price
            - LTP > 0 (no zero-price contracts)
        """
        filtered = df.copy()

        # Basic filters
        filtered = filtered[filtered["ltp"] > 0]
        filtered = filtered[filtered["oi"] >= min_oi]
        filtered = filtered[filtered["volume"] >= min_volume]

        # Bid-ask spread filter
        mid = (filtered["bid"] + filtered["ask"]) / 2
        spread = (filtered["ask"] - filtered["bid"])
        # Only apply where bid and ask are both positive
        valid_quotes = (filtered["bid"] > 0) & (filtered["ask"] > 0)
        spread_pct = np.where(valid_quotes & (mid > 0), spread / mid, 0)
        filtered = filtered[spread_pct <= max_spread_pct]

        return filtered.reset_index(drop=True)

    def apply_otm_convention(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply OTM (Out-of-The-Money) convention — ONE IV per strike.

        The industry standard:
            K < Spot  ->  use PUT  (OTM put is more liquid)
            K = Spot  ->  use PUT  (convention, either works)
            K > Spot  ->  use CALL (OTM call is more liquid)

        Why OTM?
            - Higher open interest and volume
            - Tighter bid-ask spreads
            - No intrinsic value muddying the price
            - This IS how every professional desk builds surfaces

        For each (strike, expiry) pair, we keep only the OTM side.
        """
        if df.empty:
            return df

        # Tag each contract as OTM or ITM
        is_otm_call = (df["option_type"] == "call") & (df["strike"] > df["spot"])
        is_otm_put = (df["option_type"] == "put") & (df["strike"] <= df["spot"])

        # Keep only OTM contracts
        otm_df = df[is_otm_call | is_otm_put].copy()

        return otm_df.reset_index(drop=True)

    def compute_iv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute implied volatility for each contract using our IV solver.

        Pipeline:
            1. Apply OTM convention (one IV per strike per expiry)
            2. Run Newton-Raphson IV extraction
            3. Compute delta and moneyness
        """
        if df.empty:
            return df

        # Step 1: OTM convention — ONE contract per strike
        result = self.apply_otm_convention(df)

        # Step 2: Extract IV
        ivs = []
        for _, row in result.iterrows():
            iv = IVSolver.extract_iv(
                market_price=row["ltp"],
                S=row["spot"],
                K=row["strike"],
                T=row["T"],
                r=self.r,
                option_type=row["option_type"],
            )
            ivs.append(iv)

        result["iv_computed"] = ivs

        # Step 3: Compute delta for each contract
        from core.bsm import BSM
        deltas = []
        for _, row in result.iterrows():
            if np.isnan(row["iv_computed"]):
                deltas.append(np.nan)
            else:
                d = BSM.delta(row["spot"], row["strike"], row["T"],
                              self.r, row["iv_computed"], row["option_type"])
                deltas.append(d)
        result["delta"] = deltas

        # Step 4: Moneyness metrics
        result["moneyness"] = result["strike"] / result["spot"]
        result["log_moneyness"] = np.log(result["strike"] / result["spot"])

        # Drop rows where IV extraction failed
        result = result.dropna(subset=["iv_computed"]).reset_index(drop=True)

        return result

    def get_chain(self, filter_liquid: bool = True) -> pd.DataFrame:
        """
        Full pipeline: fetch -> parse -> filter -> compute IV.
        Returns a ready-to-use DataFrame.
        """
        raw = self.fetch_nse_chain()
        df = self.parse_chain(raw)

        if df.empty:
            print("  [WARN] No data fetched. Check network/NSE availability.")
            return df

        if filter_liquid:
            df = self.filter_liquid(df)

        df = self.compute_iv(df)

        print(f"  [OK] Fetched {len(df)} contracts for {self.symbol}")
        print(f"  [OK] Expiries: {sorted(df['expiry_date'].dt.strftime('%Y-%m-%d').unique())}")
        print(f"  [OK] Spot: {df['spot'].iloc[0]}")

        return df

    @staticmethod
    def load_from_csv(filepath: str) -> pd.DataFrame:
        """Load previously saved chain data."""
        return pd.read_csv(filepath, parse_dates=["expiry_date"])

    @staticmethod
    def save_to_csv(df: pd.DataFrame, filepath: str) -> None:
        """Save chain data for offline use / backtesting."""
        df.to_csv(filepath, index=False)
        print(f"  [OK] Saved {len(df)} rows to {filepath}")
