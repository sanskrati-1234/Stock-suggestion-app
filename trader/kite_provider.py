"""Zerodha Kite Connect - READ-ONLY. Real-time quotes, market depth, circuit limits and exchange-grade candles.
No order placement code exists in this project. Needs the paid Kite Connect plan for historical + quote APIs.
Note: Kite candles are NOT adjusted for splits/bonus (Yahoo's are) - the app flags suspicious jumps."""
import re
import threading
import time
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from .india import IST


class KiteAuthError(RuntimeError):
    """Access token missing/expired. Kite tokens expire every morning (~6 AM IST) - log in again."""


INDEX_MAP = {"^NSEI": ("NSE", "NIFTY 50"), "^NSEBANK": ("NSE", "NIFTY BANK"),
             "^BSESN": ("BSE", "SENSEX"), "^INDIAVIX": ("NSE", "INDIA VIX")}
INTERVALS = {"1d": "day", "1wk": "day", "1h": "60minute", "30m": "30minute", "15m": "15minute", "5m": "5minute"}
MAX_DAYS = {"day": 2000, "60minute": 400, "30minute": 200, "15minute": 200, "5minute": 100}


class Throttle:
    """Kite allows ~3 historical requests/second; this keeps all threads under that."""
    def __init__(self, interval): self.i, self.t, self.lock = interval, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            delay = self.t + self.i - time.monotonic()
            if delay > 0: time.sleep(delay)
            self.t = time.monotonic()


_THROTTLE = Throttle(0.36)
_state = {"api_key": None, "token": None, "client": None, "inst": {}, "auth_error": False}


# ---------------- session ----------------
def configure(api_key: str, access_token: str):
    if (api_key, access_token) != (_state["api_key"], _state["token"]):
        _state.update(api_key=api_key, token=access_token, client=None, auth_error=False)


def is_configured() -> bool:
    return bool(_state["api_key"] and _state["token"]) or _state["client"] is not None


def auth_failed() -> bool: return _state["auth_error"]


def client():
    if _state["client"] is None:
        if not (_state["api_key"] and _state["token"]):
            raise KiteAuthError("Not connected to Kite.")
        from kiteconnect import KiteConnect
        k = KiteConnect(api_key=_state["api_key"])
        k.set_access_token(_state["token"])
        _state["client"] = k
    return _state["client"]


def login_url(api_key: str) -> str:
    return f"https://kite.zerodha.com/connect/login?v=3&api_key={api_key}"


def parse_request_token(text: str) -> str:
    """Accepts the full redirected URL or the bare token."""
    text = (text or "").strip()
    if "request_token=" in text:
        return parse_qs(urlparse(text).query).get("request_token", [""])[0]
    return text


def exchange_token(api_key: str, api_secret: str, request_token: str):
    from kiteconnect import KiteConnect
    data = KiteConnect(api_key=api_key).generate_session(parse_request_token(request_token), api_secret=api_secret)
    return data["access_token"], data.get("user_name", "")


def _call(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:
        if type(e).__name__ == "TokenException" or "access_token" in str(e).lower():
            _state["auth_error"] = True
            raise KiteAuthError("Kite session expired or invalid - reconnect from the sidebar.") from e
        raise


def verify() -> str:
    return _call(client().profile).get("user_name", "connected")


# ---------------- symbol mapping ----------------
def to_kite(symbol: str):
    if symbol in INDEX_MAP: return INDEX_MAP[symbol]
    if symbol.endswith(".NS"): return ("NSE", symbol[:-3])
    if symbol.endswith(".BO") and not symbol[:-3].isdigit(): return ("BSE", symbol[:-3])
    return None


def _tokens(exchange: str) -> dict:
    today = datetime.now(IST).date()
    hit = _state["inst"].get(exchange)
    if hit and hit[0] == today: return hit[1]
    rows = _call(client().instruments, exchange)
    m = {r["tradingsymbol"]: r["instrument_token"] for r in rows
         if r.get("segment") == "INDICES" or r.get("instrument_type") == "EQ"}
    _state["inst"][exchange] = (today, m)
    return m


# ---------------- history ----------------
def _period_days(period: str) -> int:
    if period == "max": return 7300
    m = re.fullmatch(r"(\d+)(d|mo|y)", period)
    if not m: raise ValueError(f"Unsupported period '{period}'")
    return int(m.group(1)) * {"d": 1, "mo": 30, "y": 365}[m.group(2)]


def _weekly(df):
    wk = df.index.tz_localize(None).to_period("W").start_time        # Monday, like Yahoo's weekly bars
    out = df.groupby(wk).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    out.index = out.index.tz_localize(IST)
    return out


def load(symbol: str, period="5y", interval="1d") -> pd.DataFrame:
    from .data import _clean
    m = to_kite(symbol)
    if not m: raise ValueError(f"{symbol} can't be mapped to a Kite instrument")
    token = _tokens(m[0]).get(m[1])
    if token is None: raise ValueError(f"{symbol} not found in Kite instruments")
    if interval not in INTERVALS: raise ValueError(f"Interval {interval} not supported on Kite")
    kiv = INTERVALS[interval]
    end = datetime.now(IST).replace(tzinfo=None)
    start = end - timedelta(days=_period_days(period))
    frames, cur_end = [], end
    while cur_end > start:                                    # Kite caps the window per request
        cur_start = max(start, cur_end - timedelta(days=MAX_DAYS[kiv]))
        _THROTTLE.wait()
        rows = _call(client().historical_data, token, cur_start, cur_end, kiv)
        if rows: frames.append(pd.DataFrame(rows))
        cur_end = cur_start - timedelta(seconds=1)
    if not frames: raise ValueError(f"Kite returned no candles for {symbol}")
    raw = pd.concat(frames)
    idx = pd.DatetimeIndex(pd.to_datetime(list(raw["date"])))
    idx = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    df = pd.DataFrame({"Open": raw["open"].values, "High": raw["high"].values, "Low": raw["low"].values,
                       "Close": raw["close"].values, "Volume": raw["volume"].values}, index=idx)
    df = _clean(df)
    return _weekly(df) if interval == "1wk" else df


def loader_with_fallback(symbol, period, interval):
    """Kite first; Yahoo if Kite can't serve it (BSE codes, expired token, plan limits)."""
    from . import data as D
    try:
        df = load(symbol, period, interval)
        df.attrs["source"] = "Zerodha Kite"
        return df
    except Exception:
        df = D.load(symbol, period, interval)
        df.attrs["source"] = "Yahoo Finance (Kite fallback)"
        return df


# ---------------- live quotes ----------------
def _parse_quote(q: dict) -> dict:
    ltp = float(q.get("last_price") or 0)
    ohlc = q.get("ohlc") or {}
    prev = ohlc.get("close")
    depth = q.get("depth") or {}
    buy, sell = depth.get("buy") or [], depth.get("sell") or []
    bid = buy[0]["price"] if buy and buy[0].get("price") else np.nan
    ask = sell[0]["price"] if sell and sell[0].get("price") else np.nan
    bq, sq = float(q.get("buy_quantity") or 0), float(q.get("sell_quantity") or 0)
    return {"ltp": ltp, "prev_close": prev, "change_pct": (ltp / prev - 1) * 100 if prev else np.nan,
            "open": ohlc.get("open"), "high": ohlc.get("high"), "low": ohlc.get("low"), "volume": q.get("volume"),
            "bid": bid, "ask": ask, "spread_pct": (ask - bid) / ltp * 100 if ltp and bid == bid and ask == ask else np.nan,
            "imbalance": (bq - sq) / (bq + sq) if bq + sq > 0 else 0.0,
            "lower_circuit": q.get("lower_circuit_limit"), "upper_circuit": q.get("upper_circuit_limit"),
            "time": q.get("last_trade_time") or q.get("timestamp")}


def quotes(symbols) -> dict:
    keys = {}
    for s in symbols:
        m = to_kite(s)
        if m: keys[f"{m[0]}:{m[1]}"] = s
    out, ks = {}, list(keys)
    for i in range(0, len(ks), 400):
        for k, q in (_call(client().quote, ks[i:i + 400]) or {}).items():
            if k in keys: out[keys[k]] = _parse_quote(q)
    return out


def index_quotes() -> dict:
    names = {"^NSEI": "Nifty 50", "^NSEBANK": "Bank Nifty", "^BSESN": "Sensex", "^INDIAVIX": "India VIX"}
    q = quotes(list(names))
    return {names[s]: ((v["ltp"], v["change_pct"]) if v.get("ltp") else None) for s, v in q.items()} | \
           {n: None for s, n in names.items() if s not in q}


# =====================================================================================
# F&O (read-only): instruments, option chain with OI, futures, previous-day OI
# =====================================================================================
SPOT_KEYS = {"NIFTY": "NSE:NIFTY 50", "BANKNIFTY": "NSE:NIFTY BANK", "FINNIFTY": "NSE:NIFTY FIN SERVICE",
             "MIDCPNIFTY": "NSE:NIFTY MID SELECT", "NIFTYNXT50": "NSE:NIFTY NEXT 50"}
INDEX_UNDERLYINGS = list(SPOT_KEYS)


def nfo_instruments() -> pd.DataFrame:
    today = datetime.now(IST).date()
    hit = _state["inst"].get("NFO-df")
    if hit and hit[0] == today: return hit[1]
    df = pd.DataFrame(_call(client().instruments, "NFO"))
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    _state["inst"]["NFO-df"] = (today, df)
    return df


def fno_underlyings() -> list:
    df = nfo_instruments()
    names = sorted(set(df.loc[df["instrument_type"] == "FUT", "name"].dropna()))
    return [n for n in INDEX_UNDERLYINGS if n in names] + [n for n in names if n not in INDEX_UNDERLYINGS]


def expiries(name: str) -> list:
    df, today = nfo_instruments(), datetime.now(IST).date()
    e = df[(df["name"] == name) & df["instrument_type"].isin(["CE", "PE"]) & (df["expiry"] >= today)]["expiry"]
    return sorted(set(e))


def spot_key(name: str) -> str:
    return SPOT_KEYS.get(name, f"NSE:{name}")


def prev_oi(token) -> float:
    """Open interest at the previous trading day's close (from daily candles with oi=True)."""
    today = datetime.now(IST).date()
    _THROTTLE.wait()
    rows = _call(client().historical_data, token, datetime.combine(today - timedelta(days=10), datetime.min.time()),
                 datetime.combine(today, datetime.max.time()).replace(microsecond=0), "day", False, True)
    old = [r for r in rows or [] if pd.Timestamp(r["date"]).date() < today and r.get("oi") is not None]
    return float(old[-1]["oi"]) if old else np.nan


def _nearest_future(name):
    df, today = nfo_instruments(), datetime.now(IST).date()
    f = df[(df["name"] == name) & (df["instrument_type"] == "FUT") & (df["expiry"] >= today)].sort_values("expiry")
    return None if f.empty else f.iloc[0]


def fetch_future(name: str, with_prev_oi=True):
    f = _nearest_future(name)
    if f is None: return None
    q = _call(client().quote, [f"NFO:{f['tradingsymbol']}"]).get(f"NFO:{f['tradingsymbol']}")
    if not q: return None
    out = {"symbol": f["tradingsymbol"], "expiry": f["expiry"], "lot": int(f["lot_size"]), "ltp": float(q["last_price"]),
           "prev_close": (q.get("ohlc") or {}).get("close"), "oi": float(q.get("oi") or 0), "volume": q.get("volume")}
    out["prev_oi"] = prev_oi(int(f["instrument_token"])) if with_prev_oi else np.nan
    return out


def fetch_chain(name: str, expiry, n_strikes=20, with_prev_oi=True, top_prev=8):
    """Live option chain around ATM. Kite gives no IV/greeks, so they are computed locally (Black-Scholes)."""
    from . import fno
    df = nfo_instruments()
    sub = df[(df["name"] == name) & (df["expiry"] == expiry) & df["instrument_type"].isin(["CE", "PE"])]
    if sub.empty: raise ValueError(f"No {name} options for {expiry}")
    spot = float(_call(client().quote, [spot_key(name)])[spot_key(name)]["last_price"])
    strikes = np.array(sorted(sub["strike"].unique()), float)
    i = int(np.abs(strikes - spot).argmin())
    sel = set(strikes[max(0, i - n_strikes): i + n_strikes + 1])
    sub = sub[sub["strike"].isin(sel)]
    keys = {f"NFO:{r.tradingsymbol}": (float(r.strike), r.instrument_type, int(r.instrument_token)) for r in sub.itertuples()}
    data = {}
    ks = list(keys)
    for j in range(0, len(ks), 400): data.update(_call(client().quote, ks[j:j + 400]) or {})
    rows, tokens = {}, {}
    for key, (k, typ, tok) in keys.items():
        q = data.get(key)
        if not q: continue
        d, p = q.get("depth") or {}, typ.lower()
        bid = (d.get("buy") or [{}])[0].get("price") or np.nan
        ask = (d.get("sell") or [{}])[0].get("price") or np.nan
        rows.setdefault(k, {}).update({f"{p}_ltp": float(q.get("last_price") or 0), f"{p}_bid": bid, f"{p}_ask": ask,
                                       f"{p}_oi": float(q.get("oi") or 0), f"{p}_vol": float(q.get("volume") or 0)})
        tokens[(k, p)] = tok
    ch = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    ch.index.name = "strike"
    for c in ("ce_ltp", "ce_bid", "ce_ask", "ce_oi", "ce_vol", "pe_ltp", "pe_bid", "pe_ask", "pe_oi", "pe_vol"):
        if c not in ch: ch[c] = np.nan
    ch["ce_prev_oi"], ch["pe_prev_oi"] = np.nan, np.nan
    if with_prev_oi:                                          # only the biggest-OI strikes (API-call budget)
        for p in ("ce", "pe"):
            for k in ch[p + "_oi"].sort_values(ascending=False).head(top_prev).index:
                try: ch.at[k, p + "_prev_oi"] = prev_oi(tokens[(k, p)])
                except KiteAuthError: raise
                except Exception: pass
    exp_dt = datetime.combine(expiry, datetime.min.time()).replace(hour=15, minute=30, tzinfo=IST)
    days = max((exp_dt - datetime.now(IST)).total_seconds() / 86400, 0.01)
    ch = fno.compute_greeks(ch, spot, days / 365)
    step = float(np.median(np.diff(strikes))) if len(strikes) > 1 else 1.0
    meta = {"underlying": name, "expiry": expiry, "days": days, "spot": spot, "step": step,
            "lot": int(sub["lot_size"].iloc[0]), "source": "Zerodha Kite"}
    return ch, meta


def futures_buildup_scan(names, with_prev_oi=True):
    """Near-month futures price/OI change for many underlyings (1 quote call + 1 history call per name)."""
    from . import fno
    futs = {n: _nearest_future(n) for n in names}
    futs = {n: f for n, f in futs.items() if f is not None}
    keys = {f"NFO:{f['tradingsymbol']}": n for n, f in futs.items()}
    data = {}
    ks = list(keys)
    for j in range(0, len(ks), 400): data.update(_call(client().quote, ks[j:j + 400]) or {})
    spots = quotes([f"{n}.NS" for n in futs])
    rows = []
    for key, n in keys.items():
        q, f = data.get(key), futs[n]
        if not q: continue
        po = prev_oi(int(f["instrument_token"])) if with_prev_oi else np.nan
        days = max((f["expiry"] - datetime.now(IST).date()).days, 1)
        sp = (spots.get(f"{n}.NS") or {}).get("ltp") or q["last_price"]
        v = fno.futures_view(float(q["last_price"]), (q.get("ohlc") or {}).get("close"), float(q.get("oi") or 0), po, sp, days)
        rows.append({"name": n, "ltp": float(q["last_price"]), "lot": int(f["lot_size"]), "oi": float(q.get("oi") or 0), **v})
    return rows
