import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from trader import data as D, india as IN
from trader.signals import SignalConfig, build_signals, explain, final_verdict, plain_summary
from trader.backtest import BTConfig, IndiaCosts, run_backtest
from trader.evidence import signal_evidence, fold_backtests, monte_carlo, reliability_report
from trader.news import score_text, news_sentiment

CFG = SignalConfig()


def _pair(n=900, seed=7):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return D.synthetic(index=idx, seed=seed), D.synthetic(index=idx, seed=seed + 1, start_price=15000)


def test_pipeline_with_benchmark():
    s, b = _pair()
    df = build_signals(s, CFG, bench=b["Close"], interval="1d")
    assert df.score.between(-1, 1).all() and set(df.signal.unique()) <= {-1, 0, 1}
    assert "relstr" in df.attrs["active"] and "mtf" in df.attrs["active"]
    e = explain(df, CFG)
    assert e["confidence"] in ("High", "Medium", "Low")
    assert isinstance(plain_summary("TEST", final_verdict(df.score.iloc[-1], CFG), e), str)


def test_no_lookahead_everything():
    s, b = _pair(700)
    full = build_signals(s, CFG, bench=b["Close"])
    for t in (320, 450, 600):
        part = build_signals(s.iloc[: t + 1], CFG, bench=b["Close"].iloc[: t + 1])
        assert abs(part.score.iloc[-1] - full.score.iloc[t]) < 1e-9, t


def test_index_without_volume_or_bench():
    s, _ = _pair()
    s["Volume"] = 0
    df = build_signals(s, CFG)
    assert "volume" not in df.attrs["active"] and "relstr" not in df.attrs["active"]


def test_backtest_costs_and_integers():
    s, b = _pair()
    df = build_signals(s, CFG, bench=b["Close"])
    eq, bh, tr, m = run_backtest(df, BTConfig())
    assert eq.notna().all() and (tr.shares % 1 == 0).all() and m["total_charges"] > 0
    free = BTConfig(costs=IndiaCosts(txn_pct=0, sebi_pct=0, stt_delivery=0, stamp_delivery_buy=0, dp_charge_sell=0, slippage_bps=0))
    _, _, _, m0 = run_backtest(df, free)
    assert m0["final_equity"] >= m["final_equity"]          # costs can only hurt


def test_intraday_square_off():
    idx = D.intraday_index(120, 7, 60)
    s = D.synthetic(index=idx, seed=5)
    df = build_signals(s, CFG, interval="1h")
    _, _, tr, _ = run_backtest(df, BTConfig(intraday=True, allow_short=True, periods_per_year=1764,
                                              costs=IndiaCosts(segment="intraday", brokerage_per_order=20)))
    assert len(tr) > 0
    assert (tr.entry_date.dt.date == tr.exit_date.dt.date).all()    # never held overnight


def test_proof_layer():
    s, b = _pair(1200, 11)
    df = build_signals(s, CFG, bench=b["Close"])
    cfg = BTConfig()
    _, _, tr, m = run_backtest(df, cfg)
    ev, folds, mc = signal_evidence(df), fold_backtests(df, cfg), monte_carlo(tr)
    rows, verdict, passes = reliability_report(m, ev, folds, mc)
    assert rows and isinstance(verdict, str) and len(folds) >= 3


def test_india_helpers():
    assert IN.fmt_inr(1234567.5) == "₹12,34,567.50" and IN.fmt_inr(999) == "₹999.00"
    assert IN.normalize_symbol("reliance") == "RELIANCE.NS" and IN.normalize_symbol("500325") == "500325.BO"
    assert IN.normalize_symbol("^nsei") == "^NSEI" and IN.tick(101.43) == 101.45
    assert IN.market_status(pd.Timestamp("2026-12-21 11:00", tz=IN.IST))[1] is True    # Monday 11:00
    assert IN.market_status(pd.Timestamp("2026-12-20 11:00", tz=IN.IST))[1] is False   # Sunday


def test_news_scoring():
    assert score_text("Stock hits upper circuit after big order win") > 0
    assert score_text("SEBI order: promoter selling, target cut") < 0
    assert -1 <= news_sentiment([]) <= 1


def test_demo_frames():
    for itv in ("1d", "1wk", "1h", "15m"):
        assert len(D.demo_frame("TCS.NS", itv)) > 100


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("pass", k)
