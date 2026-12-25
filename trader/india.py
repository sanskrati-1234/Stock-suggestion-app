"""India-specific helpers: symbols, universes, market hours (IST), ₹ formatting, tick size."""
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
BENCH = "^NSEI"   # Nifty 50 - used for relative strength and the market-regime filter
INDICES = {"Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK", "Sensex": "^BSESN", "India VIX": "^INDIAVIX"}

# Approximate constituents - indices are reshuffled twice a year. Edit freely.
UNIVERSES = {
    "Nifty 50": """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL
        BRITANNIA CIPLA COALINDIA DRREDDY EICHERMOT GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO HINDUNILVR
        ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC POWERGRID RELIANCE
        SBILIFE SBIN SHRIRAMFIN SUNPHARMA TATACONSUM TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO""".split(),
    "Bank Nifty": """HDFCBANK ICICIBANK SBIN KOTAKBANK AXISBANK INDUSINDBK BANKBARODA PNB FEDERALBNK IDFCFIRSTB
        AUBANK BANDHANBNK""".split(),
    "Nifty IT": "TCS INFY HCLTECH WIPRO TECHM LTIM PERSISTENT COFORGE MPHASIS OFSS".split(),
    "Nifty Auto": "MARUTI M&M BAJAJ-AUTO EICHERMOT HEROMOTOCO TVSMOTOR ASHOKLEY BOSCHLTD MOTHERSON BHARATFORG".split(),
    "Nifty Pharma": "SUNPHARMA CIPLA DRREDDY DIVISLAB LUPIN AUROPHARMA TORNTPHARM ZYDUSLIFE ALKEM".split(),
}


def normalize_symbol(text: str) -> str:
    s = text.strip().upper().replace(" ", "")
    if s.startswith("NSE:"): return s[4:] + ".NS"
    if s.startswith("BSE:"): return s[4:] + ".BO"
    if s.startswith("^") or s.endswith((".NS", ".BO")): return s
    if s.isdigit(): return s + ".BO"          # BSE scrip code e.g. 500325
    return s + ".NS"


def short(sym: str) -> str:
    return sym.replace(".NS", "").replace(".BO", "").lstrip("^")


def market_status(now=None):
    """(label, is_open). Does not know exchange holidays."""
    now = now or datetime.now(IST)
    t, wd = now.time(), now.weekday()
    if wd >= 5: return "Closed · weekend", False
    if time(9, 0) <= t < time(9, 15): return "Pre-open", False
    if time(9, 15) <= t <= time(15, 30): return "Market open", True
    return "Closed", False


def drop_incomplete(df, interval):
    """Remove the still-forming candle so signals don't flicker during market hours."""
    if df.empty or df.index.tz is None:
        return df
    now = datetime.now(IST)
    _, is_open = market_status(now)
    last = df.index[-1]
    if interval == "1d":
        return df.iloc[:-1] if (is_open and last.date() == now.date()) else df
    if interval == "1wk":
        week_start = now.date() - timedelta(days=now.weekday())
        done = now.weekday() >= 5 or (now.weekday() == 4 and now.time() > time(15, 30))
        return df.iloc[:-1] if (last.date() >= week_start and not done) else df
    mins = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}.get(interval)
    if mins and last + timedelta(minutes=mins) > now:
        return df.iloc[:-1]
    return df


def fmt_inr(x, d=2):
    """1234567.5 -> ₹12,34,567.50 (lakh/crore grouping)."""
    if x is None or x != x or x in (float("inf"), float("-inf")): return "—"
    neg, x = x < 0, abs(float(x))
    ip, _, fp = f"{x:.{d}f}".partition(".")
    if len(ip) > 3:
        head, tail, groups = ip[:-3], ip[-3:], []
        while len(head) > 2:
            groups.insert(0, head[-2:]); head = head[:-2]
        if head: groups.insert(0, head)
        ip = ",".join(groups + [tail])
    out = "₹" + ip + ("." + fp if fp else "")
    return "-" + out if neg else out


def fmt_cr(x):
    return "—" if x is None or x != x else f"₹{x / 1e7:,.0f} Cr"


def tick(x, size=0.05):
    """Round to NSE tick size (₹0.05 for most equities)."""
    return round(round(x / size) * size, 2)
