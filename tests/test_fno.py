import os, sys, math
from datetime import datetime, timedelta
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from trader import fno, kite_provider as KP, india as IN, store

IST = IN.IST


def test_black_scholes_roundtrip_and_parity():
    S, K, T, sig = 24000, 24200, 7 / 365, 0.17
    for opt in ("CE", "PE"):
        p = fno.bs_price(S, K, T, sig, opt)
        assert abs(fno.implied_vol(p, S, K, T, opt) - sig) < 1e-4
    c, p = fno.bs_price(S, K, T, sig, "CE"), fno.bs_price(S, K, T, sig, "PE")
    assert abs((c - p) - (S - K * math.exp(-fno.R * T))) < 1e-6                  # put-call parity
    assert fno.implied_vol(0.5, S, 20000, T, "CE") != fno.implied_vol(0.5, S, 20000, T, "CE")   # below intrinsic -> NaN


def test_greeks_sane():
    g = fno.greeks(100, 100, 30 / 365, 0.2, "CE"); gp = fno.greeks(100, 100, 30 / 365, 0.2, "PE")
    assert 0.45 < g["delta"] < 0.6 and -0.55 < gp["delta"] < -0.4 and g["theta"] < 0 and g["vega"] > 0 and g["gamma"] > 0
    assert abs(g["gamma"] - gp["gamma"]) < 1e-12


def test_max_pain_known_answer():
    ch = pd.DataFrame({"ce_oi": [100, 100, 500, 100, 100], "pe_oi": [100, 500, 100, 100, 100]},
                      index=[90, 95, 100, 105, 110.0])
    # hand-computed minimiser of total payout is the strike with fewest "in the money" contracts around the heavy strikes
    k = fno.max_pain(ch)
    ks = ch.index.values
    pain = [(np.maximum(x - ks, 0) * ch.ce_oi.values).sum() + (np.maximum(ks - x, 0) * ch.pe_oi.values).sum() for x in ks]
    assert k == ks[int(np.argmin(pain))] and k in (95.0, 100.0)


def test_chain_stats_and_view():
    ch, meta, fut = fno.demo_chain()
    st = fno.chain_stats(ch, meta)
    assert 0.3 < st["pcr_oi"] < 3 and abs(st["atm_iv"] - 0.14) < 0.01 and st["support"] and st["resistance"]
    assert "pe_oi_chg" in st
    fv = fno.futures_view(fut["ltp"], fut["prev_close"], fut["oi"], fut["prev_oi"], meta["spot"], meta["days"])
    assert fv["buildup"] == "Long build-up"
    v = fno.derivatives_view(st, meta, fv, {"rank": 70})
    assert v["label"] in ("Bullish", "Bearish", "Neutral", "Range-bound") and -1 <= v["score"] <= 1 and v["reasons"]


def test_futures_buildup_table():
    f = lambda p, o: fno.futures_view(100 * (1 + p / 100), 100, 1000 * (1 + o / 100), 1000, 100, 10)["buildup"]
    assert f(1, 5) == "Long build-up" and f(-1, 5) == "Short build-up"
    assert f(1, -5) == "Short covering" and f(-1, -5) == "Long unwinding" and f(0.05, 5) == "Flat / mixed"


def test_all_strategies_payoff_math():
    ch, meta, _ = fno.demo_chain()
    for name in fno.STRATEGIES:
        s = fno.build_strategy(name, ch, meta, lots=2)
        assert 0 <= s["pop"] <= 1 and s["qty"] == meta["lot"] * 2 and s["charges"] > 0
        assert abs(s["pnl"][0]) < 1e12
    bcs = fno.build_strategy("Bull call spread", ch, meta)
    w = (bcs["legs"].strike.max() - bcs["legs"].strike.min()) * bcs["qty"]
    assert abs(bcs["max_profit"] - (w + bcs["cash"])) < 1e-6 and abs(bcs["max_loss"] - bcs["cash"]) < 1e-6   # width - debit / -debit
    ic = fno.build_strategy("Iron condor (credit)", ch, meta)
    assert ic["cash"] > 0 and ic["max_profit"] == ic["cash"] and ic["max_loss"] < 0 and len(ic["breakevens"]) == 2
    lc = fno.build_strategy("Long call", ch, meta)
    assert lc["max_profit"] == np.inf and abs(lc["max_loss"] - lc["cash"]) < 1e-6
    # payoff series crosses zero at the reported breakeven
    be = lc["breakevens"][0]
    assert abs(np.interp(be, lc["S"], lc["pnl"])) < 50


def test_narrow_chain_raises_clear_error():
    ch, meta, _ = fno.demo_chain(n=4)
    try: fno.build_strategy("Iron condor (credit)", ch, meta); assert False
    except ValueError as e: assert "widen" in str(e)


def test_iv_rank():
    h = np.linspace(10, 30, 100)
    assert abs(fno.iv_rank(20, h)["rank"] - 50) < 1 and np.isnan(fno.iv_rank(20, h[:5])["rank"])


# ---------- Kite F&O layer with a fake client ----------
class FakeKite:
    def __init__(self):
        self.spot = 24010.0; self.exp = (datetime.now(IST) + timedelta(days=6)).date()
        self.next = (datetime.now(IST) + timedelta(days=13)).date(); self.hist_calls = 0
        rows = []
        for e in (self.exp, self.next):
            for k in np.arange(22000, 26001, 50.0):
                for t in ("CE", "PE"):
                    rows.append({"instrument_token": int(k) * 10 + (t == "CE") + (e == self.next) * 7, "tradingsymbol": f"NIFTY{e:%y%b}{int(k)}{t}".upper(),
                                 "name": "NIFTY", "expiry": e, "strike": k, "lot_size": 75, "instrument_type": t, "segment": "NFO-OPT"})
        for e in (self.exp, self.next):
            rows.append({"instrument_token": 999 + (e == self.next), "tradingsymbol": f"NIFTY{e:%y%b}FUT".upper(), "name": "NIFTY",
                         "expiry": e, "strike": 0.0, "lot_size": 75, "instrument_type": "FUT", "segment": "NFO-FUT"})
        rows.append({"instrument_token": 5000, "tradingsymbol": "RELIANCE25JANFUT", "name": "RELIANCE", "expiry": self.exp,
                     "strike": 0.0, "lot_size": 500, "instrument_type": "FUT", "segment": "NFO-FUT"})
        self.rows = rows
    def instruments(self, ex): return self.rows
    def quote(self, keys):
        out, T = {}, 6 / 365
        for k in keys:
            if k == "NSE:NIFTY 50": out[k] = {"last_price": self.spot}; continue
            if k.startswith("NSE:"): out[k] = {"last_price": 1500.0}; continue
            ts = k[4:]
            if ts.endswith("FUT"):
                out[k] = {"last_price": 24100.0 if "NIFTY" in ts else 1510, "oi": 1.2e7, "ohlc": {"close": 24000.0 if "NIFTY" in ts else 1500}, "volume": 5}; continue
            r = next(x for x in self.rows if x["tradingsymbol"] == ts)
            px = fno.bs_price(self.spot, r["strike"], T, 0.15, r["instrument_type"])
            out[k] = {"last_price": round(px, 2), "oi": 1e5 + 1000 * abs(r["strike"] - 24000) / 50, "volume": 100,
                      "depth": {"buy": [{"price": round(px * 0.998, 2)}], "sell": [{"price": round(px * 1.002, 2)}]}}
        return out
    def historical_data(self, token, start, end, interval, continuous=False, oi=False):
        self.hist_calls += 1
        y = (datetime.now(IST) - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return [{"date": y, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1, "oi": 1.0e7}]
    def profile(self): return {"user_name": "T"}


def _setup():
    KP._THROTTLE = KP.Throttle(0); fk = FakeKite()
    KP._state.update(client=fk, inst={}, auth_error=False)
    return fk


def test_kite_fno_discovery():
    fk = _setup()
    assert KP.fno_underlyings()[0] == "NIFTY" and "RELIANCE" in KP.fno_underlyings()
    assert KP.expiries("NIFTY") == sorted([fk.exp, fk.next])
    assert KP.spot_key("RELIANCE") == "NSE:RELIANCE" and KP.spot_key("BANKNIFTY") == "NSE:NIFTY BANK"


def test_kite_chain_fetch_and_iv_recovery():
    fk = _setup()
    ch, meta = KP.fetch_chain("NIFTY", fk.exp, n_strikes=20)
    assert len(ch) == 41 and meta["lot"] == 75 and 5 < meta["days"] < 7
    row = ch.loc[24000.0]
    assert abs(row["ce_iv"] - 0.15) < 0.02 and abs(row["pe_iv"] - 0.15) < 0.02          # fake prices built at 15% vol
    assert ch["ce_prev_oi"].notna().sum() == 8 and fk.hist_calls == 16                    # only top-OI strikes get history calls
    st = fno.chain_stats(ch, meta)
    assert st["atm"] == 24000.0
    s = fno.build_strategy("Bull call spread", ch, meta)
    assert s["max_loss"] < 0 < s["max_profit"]


def test_kite_future_and_scan():
    fk = _setup()
    f = KP.fetch_future("NIFTY")
    assert f["lot"] == 75 and f["expiry"] == fk.exp and f["prev_oi"] == 1.0e7
    rows = KP.futures_buildup_scan(["NIFTY", "RELIANCE"])
    assert {r["name"] for r in rows} == {"NIFTY", "RELIANCE"} and all(r["buildup"] for r in rows)


def test_snapshot_store(tmp_path=None):
    store.DB = "/tmp/fno_test.db"
    if os.path.exists(store.DB): os.remove(store.DB)
    store.log_fno("NIFTY", "2026-12-29", 24000, 0.14, 1.0, 24000)
    assert len(store.iv_history("NIFTY")) == 1


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("pass", k)
