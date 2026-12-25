import os, sys
from datetime import datetime
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from trader import kite_provider as KP, india as IN, data as D
from trader.signals import SignalConfig, build_signals

IST = IN.IST


class TokenException(Exception): pass


class FakeKite:
    def __init__(self, fail=False): self.calls, self.fail = [], fail
    def instruments(self, ex):
        return [{"tradingsymbol": "RELIANCE", "instrument_token": 11, "segment": "NSE", "instrument_type": "EQ"},
                {"tradingsymbol": "NIFTY 50", "instrument_token": 22, "segment": "INDICES", "instrument_type": ""},
                {"tradingsymbol": "RELIANCE24DECFUT", "instrument_token": 33, "segment": "NFO-FUT", "instrument_type": "FUT"}]
    def historical_data(self, token, start, end, interval):
        if self.fail: raise TokenException("Incorrect `api_key` or `access_token`.")
        self.calls.append((token, start, end, interval))
        idx = pd.bdate_range(start.date(), end.date())
        rng = np.random.default_rng(len(self.calls))
        px = 1000 + np.cumsum(rng.normal(0, 5, len(idx)))
        return [{"date": pd.Timestamp(d).tz_localize("Asia/Kolkata").to_pydatetime(), "open": p, "high": p + 3,
                 "low": p - 3, "close": p + 1, "volume": 1000} for d, p in zip(idx, px)]
    def quote(self, keys):
        out = {}
        for k in keys:
            if "SENSEX" in k: continue            # simulate an instrument Kite doesn't return
            out[k] = {"last_price": 101.0, "ohlc": {"open": 99, "high": 102, "low": 98, "close": 100},
                      "volume": 5000, "buy_quantity": 8000, "sell_quantity": 2000,
                      "lower_circuit_limit": 90, "upper_circuit_limit": 110,
                      "depth": {"buy": [{"price": 100.95, "quantity": 10, "orders": 1}],
                                "sell": [{"price": 101.05, "quantity": 10, "orders": 1}]}}
            if "NIFTY" in k: out[k].pop("depth"); out[k]["buy_quantity"] = out[k]["sell_quantity"] = 0
        return out
    def profile(self): return {"user_name": "Test User"}


def setup(fail=False):
    KP._THROTTLE = KP.Throttle(0)
    KP._state.update(client=FakeKite(fail), inst={}, auth_error=False)


def test_mapping():
    assert KP.to_kite("RELIANCE.NS") == ("NSE", "RELIANCE") and KP.to_kite("^NSEI") == ("NSE", "NIFTY 50")
    assert KP.to_kite("M&M.NS") == ("NSE", "M&M") and KP.to_kite("500325.BO") is None


def test_token_parsing():
    assert KP.parse_request_token("http://localhost:8501/?request_token=abc123&action=login&status=success") == "abc123"
    assert KP.parse_request_token("  xyz ") == "xyz"


def test_history_chunks_and_cleans():
    setup()
    df = KP.load("RELIANCE.NS", "10y", "1d")
    assert len(KP._state["client"].calls) >= 2                      # 10y > 2000-day window -> chunked
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates and str(df.index.tz) == "Asia/Kolkata"
    assert list(df.columns) == D.COLS
    b = build_signals(df, SignalConfig())                           # engine accepts Kite-shaped data
    assert b.score.between(-1, 1).all()
    # instrument list fetched once per day, F&O contract ignored
    assert 33 not in KP._tokens("NSE").values()


def test_weekly_resample():
    setup()
    d = KP.load("RELIANCE.NS", "1y", "1wk")
    assert (d.index.dayofweek == 0).all() and (d.High >= d.Low).all() and len(d) < 60


def test_quotes_and_depth():
    setup()
    q = KP.quotes(["RELIANCE.NS", "^NSEI"])
    r = q["RELIANCE.NS"]
    assert abs(r["change_pct"] - 1.0) < 1e-9 and abs(r["imbalance"] - 0.6) < 1e-9 and r["spread_pct"] < 0.2
    assert q["^NSEI"]["spread_pct"] != q["^NSEI"]["spread_pct"]        # indices have no depth -> NaN, no crash
    iq = KP.index_quotes()
    assert iq["Nifty 50"] and iq["Sensex"] is None


def test_auth_error_and_fallback_flag():
    setup(fail=True)
    try:
        KP.load("RELIANCE.NS", "1y", "1d"); assert False
    except KP.KiteAuthError:
        assert KP.auth_failed()


def test_throttle_spaces_calls():
    import time
    t = KP.Throttle(0.05); t0 = time.monotonic()
    for _ in range(4): t.wait()
    assert time.monotonic() - t0 >= 0.14


def test_quality_hint():
    df = D.synthetic(300); df.iloc[150:, :4] *= 0.4                  # fake un-adjusted 2.5:1 split
    ok, msgs = D.quality_report(df, "1d", unadjusted=True)
    assert not ok and any("NOT split" in m for m in msgs)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("pass", k)
