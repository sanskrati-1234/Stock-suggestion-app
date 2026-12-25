import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from trader import data as D, india as IN
from trader.signals import SignalConfig, build_signals, explain, final_verdict, plain_summary, verdict_row, gate_report
from trader.backtest import BTConfig, IndiaCosts, run_backtest
from trader.evidence import signal_evidence, fold_backtests, monte_carlo, reliability_report
from trader.news import score_text, news_sentiment

CFG = SignalConfig()
LOOSE = SignalConfig(buy_th=.2, sell_th=-.2, max_missing=2, confirm_bars=1)   # produces trades even on noisy synthetic data


def _pair(n=900, seed=7, trending=True):
    idx = pd.bdate_range("2020-01-01", periods=n)
    sd = 0.003 if trending else 0.0012
    return D.synthetic(index=idx, seed=seed, drift_sd=sd), D.synthetic(index=idx, seed=seed + 1, start_price=15000, drift_sd=sd)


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
    df = build_signals(s, LOOSE, bench=b["Close"])
    eq, bh, tr, m = run_backtest(df, BTConfig())
    assert eq.notna().all() and (tr.shares % 1 == 0).all() and m["total_charges"] > 0
    free = BTConfig(costs=IndiaCosts(txn_pct=0, sebi_pct=0, stt_delivery=0, stamp_delivery_buy=0, dp_charge_sell=0, slippage_bps=0))
    _, _, _, m0 = run_backtest(df, free)
    assert m0["final_equity"] >= m["final_equity"]          # costs can only hurt


def test_intraday_square_off():
    idx = D.intraday_index(120, 7, 60)
    s = D.synthetic(index=idx, seed=5, drift_sd=0.003)
    df = build_signals(s, LOOSE, interval="1h")
    _, _, tr, _ = run_backtest(df, BTConfig(intraday=True, allow_short=True, periods_per_year=1764,
                                              costs=IndiaCosts(segment="intraday", brokerage_per_order=20)))
    assert len(tr) > 0
    assert (tr.entry_date.dt.date == tr.exit_date.dt.date).all()    # never held overnight


def test_proof_layer():
    s, b = _pair(1200, 11)
    df = build_signals(s, LOOSE, bench=b["Close"])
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


def test_signals_are_sparse_events_with_cooldown():
    for seed in range(4):
        s, b = _pair(1500, seed)
        loose = build_signals(s, LOOSE, bench=b["Close"])
        strict = build_signals(s, CFG, bench=b["Close"])
        assert (strict.signal == 1).sum() <= (loose.signal == 1).sum()               # stricter => never more signals
        assert (strict.state == 1).mean() <= (loose.state == 1).mean()
        for df, cfg in ((loose, LOOSE), (strict, CFG)):
            entries = np.flatnonzero(df.signal.values == 1)
            assert all(b_ - a_ > cfg.cooldown_bars for a_, b_ in zip(entries, entries[1:]))      # cooldown respected
            # an entry can only happen from a flat state, and the state is long right after it
            assert all(df.state.values[i] == 1 and df.state.values[i - 1] == 0 for i in entries if i > 0)
        assert strict.signal.abs().sum() < len(strict) * 0.05                         # nothing like "a signal on every candle"


def test_no_reentry_churn_after_stop():
    s, b = _pair(1500, 2)
    df = build_signals(s, LOOSE, bench=b["Close"])
    _, _, tr, _ = run_backtest(df, BTConfig(sl_atr=0.5))                             # tiny stops get hit constantly
    assert len(tr) <= int((df.signal == 1).sum())                                    # one trade per signal event, never more


def test_long_exit_never_opens_a_short():
    shorts = 0
    for seed in range(4):
        s, b = _pair(1500, seed)
        df = build_signals(s, LOOSE, bench=b["Close"])
        _, _, tr, _ = run_backtest(df, BTConfig(allow_short=True))
        for t in tr[tr.side == "SHORT"].entry_date:
            shorts += 1
            assert df.state.iloc[df.index.get_loc(t) - 1] == -1                      # confirmed weakness, not a long exit
    assert shorts > 0


def test_state_machine_is_causal():
    s, b = _pair(800)
    full = build_signals(s, LOOSE, bench=b["Close"])
    for t in (350, 500, 700):
        part = build_signals(s.iloc[: t + 1], LOOSE, bench=b["Close"].iloc[: t + 1])
        assert part.state.iloc[-1] == full.state.iloc[t] and part.signal.iloc[-1] == full.signal.iloc[t], t


def test_gate_report_and_verdicts():
    s, b = _pair()
    df = build_signals(s, CFG, bench=b["Close"])
    g = gate_report(df)
    assert g and all(x["status"] in ("pass", "fail") and x["detail"] for x in g)
    R = lambda **k: pd.Series({"state": 0, "score": 0.5, "mkt_ok": True, "miss_buy": 2, **k})
    assert verdict_row(R(), CFG) == "WATCH · setup forming"
    assert verdict_row(R(state=1), CFG) == "BUY" or verdict_row(R(state=1), CFG) == "STRONG BUY"
    assert verdict_row(R(state=1), CFG, news=-0.6) == "WATCH · negative news"
    assert verdict_row(R(miss_buy=1, mkt_ok=False), CFG) == "WAIT · market weak"
    assert verdict_row(R(state=-1, score=-0.4), CFG) == "AVOID / EXIT" and verdict_row(R(score=0.0), CFG) == "HOLD / NEUTRAL"
    assert "watchlist" in plain_summary("X", "WATCH · setup forming", {"contrib": {}, "fails": ["Beating the Nifty"]})


def test_evidence_marks_proven_only_with_enough_signals():
    s, b = _pair(2500, 4)
    df = build_signals(s, LOOSE, bench=b["Close"])
    ev = signal_evidence(df, 10)
    assert "proven" in ev["buy"] and (not ev["buy"]["proven"] or ev["buy"]["n"] >= 10)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("pass", k)
