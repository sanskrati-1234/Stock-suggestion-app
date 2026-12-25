"""Market data: yfinance loader (NSE/BSE), parallel loader, quality checks, synthetic demo data."""
import time as _t
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

COLS = ["Open", "High", "Low", "Close", "Volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[COLS].copy().dropna(subset=["Open", "High", "Low", "Close"])
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["Volume"] = df["Volume"].fillna(0)
    return df


def load(symbol: str, period="5y", interval="1d", retries=2) -> pd.DataFrame:
    import yfinance as yf
    err = None
    for k in range(retries + 1):
        try:
            df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
            if df is not None and not df.empty:
                return _clean(df)
        except Exception as e:  # network / rate limit
            err = e
        _t.sleep(0.8 * (k + 1))
    raise ValueError(f"No data for '{symbol}' ({err or 'empty response'}). Check the symbol or try again.")


def load_many(symbols, period="2y", interval="1d", workers=8, demo=False, loader=None) -> dict:
    """loader(symbol, period, interval) lets callers plug in another source (e.g. Zerodha Kite)."""
    def one(s):
        try:
            if demo: return demo_frame(s, interval)
            return loader(s, period, interval) if loader else load(s, period, interval)
        except Exception as e:
            return e
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(symbols, ex.map(one, symbols)))


def snapshot(symbol: str) -> dict:
    try:
        import yfinance as yf
        i = yf.Ticker(symbol).info or {}
        return {"name": i.get("longName") or i.get("shortName"), "sector": i.get("sector"),
                "industry": i.get("industry"), "mcap": i.get("marketCap"),
                "pe": i.get("trailingPE"), "pb": i.get("priceToBook")}
    except Exception:
        return {}


def quality_report(df: pd.DataFrame, interval="1d", is_index=False, unadjusted=False):
    """Returns (ok, [messages]) - transparency about data problems that could mislead signals."""
    msgs = []
    if len(df) < (250 if interval == "1d" else 120):
        msgs.append("Short history: 200-period averages and S/R zones are less reliable.")
    if df.index.tz is not None and interval in ("1d", "1wk"):
        age = (pd.Timestamp.now(tz=df.index.tz) - df.index[-1]).days
        if age > (5 if interval == "1d" else 12):
            msgs.append(f"Latest bar is {age} days old - data may be stale or the stock suspended.")
    if interval == "1d":
        big = int((df["Close"].pct_change().abs() > 0.20).sum())
        if big:
            msgs.append(f"{big} daily move(s) above 20% - possible split/bonus/corporate action artefact or circuit moves."
                        + (" Kite prices are NOT split/bonus-adjusted, so history before such events can mislead." if unadjusted else ""))
    if not is_index and (df["Volume"] == 0).mean() > 0.05:
        msgs.append("Many zero-volume bars - illiquid stock; signals are less trustworthy.")
    return (len(msgs) == 0), msgs


# ---------------- synthetic data (demo / tests) ----------------
def synthetic(n=1000, seed=7, start_price=1000.0, freq="B", index=None, drift_sd=0.0012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(index) if index is not None else n
    drift = np.repeat(rng.normal(0.0004, drift_sd, n // 100 + 1), 100)[:n]
    ret = drift + rng.normal(0, 0.014, n)
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.lognormal(14, 0.4, n) * (1 + 3 * np.abs(ret) / 0.014)
    idx = index if index is not None else pd.date_range("2020-01-01", periods=n, freq=freq)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def intraday_index(days=120, bars=7, minutes=60):
    out = []
    for d in pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days):
        out += [d + pd.Timedelta(hours=9, minutes=15 + minutes * k) for k in range(bars)]
    return pd.DatetimeIndex(out)


def demo_frame(symbol: str, interval="1d") -> pd.DataFrame:
    seed = zlib.crc32(symbol.encode()) % 10_000
    if interval == "1wk": return synthetic(520, seed, freq="W-FRI")
    if interval == "1h": return synthetic(seed=seed, index=intraday_index(150, 7, 60))
    if interval == "15m": return synthetic(seed=seed, index=intraday_index(40, 25, 15))
    return synthetic(1000, seed)
