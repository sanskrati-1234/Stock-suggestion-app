import os, sys
from datetime import datetime
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from trader import data as D, india as IN, styles as ST
from trader.signals import SignalConfig, build_signals

CFG = SignalConfig(max_missing=1)


def frame(**k):
    """Real engine output with the last bar overridden, so each decision path can be checked on its own."""
    s = D.synthetic(400, 3, drift_sd=0.003)
    df = build_signals(s, CFG)
    base = dict(state=0, score=0.0, age=20.0, miss_buy=5)
    for c, v in {**base, **k}.items():
        df[c] = df[c].astype(float) if c in ("score", "age") else df[c]
        df.iloc[-1, df.columns.get_loc(c)] = v
    return df


def test_fresh_and_faded_signals_are_separate():
    assert ST.decide(frame(state=1, score=.4, miss_buy=0, age=1), "swing", CFG)["action"] == "BUY"
    assert ST.decide(frame(state=1, score=.12, miss_buy=0, age=30), "swing", CFG)["action"] == "HOLD"
    assert ST.decide(frame(state=1, score=.4, miss_buy=4), "swing", CFG)["action"] == "HOLD"
    assert ST.decide(frame(state=0, score=.4), "swing", CFG)["action"] == "WAIT"
    assert ST.decide(frame(), "swing", CFG)["action"] == "WAIT"


def test_sell_only_opens_a_trade_where_shorting_is_possible():
    df = frame(state=-1, score=-.5, age=1)
    for key in ("swing", "long"):
        d = ST.decide(df, key, CFG)
        assert d["action"] == "SELL" and d["stop"] != d["stop"] and "short" in d["why"]
    d = ST.decide(df, "fno", CFG)
    assert d["action"] == "SELL" and d["target"] < d["price"] < d["stop"]
    b = ST.decide(frame(state=1, score=.5, miss_buy=0, age=1), "fno", CFG)
    assert b["stop"] < b["price"] < b["target"]


def test_option_chain_can_veto_but_not_create():
    buy = frame(state=1, score=.5, miss_buy=0, age=1)
    assert ST.decide(buy, "fno", CFG, chain_view={"label": "Bearish"})["action"] == "WAIT"
    assert ST.decide(buy, "fno", CFG, chain_view={"label": "Bullish"})["action"] == "BUY"
    assert ST.decide(frame(), "fno", CFG, chain_view={"label": "Bullish"})["action"] == "WAIT"


def _intraday():
    idx = D.intraday_index(40, 25, 15).tz_localize(IN.IST)
    return build_signals(D.synthetic(index=idx, seed=5, drift_sd=0.003), CFG, interval="15m")


def test_intraday_signal_expires_overnight():
    df = _intraday()
    for c, v in dict(state=1, score=.5, miss_buy=0).items(): df.iloc[-1, df.columns.get_loc(c)] = v
    df["age"] = df["age"].astype(float)
    day = df.index[-1]
    noon = datetime(day.year, day.month, day.day, 12, tzinfo=IN.IST)
    df.iloc[-1, df.columns.get_loc("age")] = 2.0
    assert ST.decide(df, "intraday", CFG, now=noon)["action"] == "BUY"
    df.iloc[-1, df.columns.get_loc("age")] = 30.0            # 25 bars a day, so this came yesterday
    assert ST.decide(df, "intraday", CFG, now=noon)["action"] == "WAIT"
    assert "closed" in ST.decide(df, "intraday", CFG, now=noon.replace(hour=20))["note"]


def test_evidence_counts_entries_only_and_stays_inside_the_day():
    df = _intraday()
    for side in (1, -1):
        e = ST.evidence(df, "intraday", side)
        assert e["n"] <= int(((df.signal == side) & (df.state == side)).sum())
    df["signal"], df["state"] = 0, 0
    i = 23                                                    # second-to-last bar of day one
    df.iloc[i, df.columns.get_loc("signal")] = df.iloc[i, df.columns.get_loc("state")] = 1
    e = ST.evidence(df, "intraday", 1)
    assert e["n"] == 1 and abs(e["rets"][0] - (df.Close.iloc[24] / df.Open.iloc[24] - 1) * 100) < 1e-9


def test_scan_every_style_on_demo_data():
    for key in ST.STYLES:
        rows = ST.scan(["TCS", "NIFTY"], key, CFG, demo=True)
        assert [r["name"] for r in rows] == ["TCS", "NIFTY"]
        assert all(r["action"] in ("BUY", "SELL", "EXIT", "HOLD", "WAIT") for r in rows)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"): fn(); print("pass", name)
