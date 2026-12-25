"""Universe scanner shared by the app and the daily automation script."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from . import data as D, india as IN
from .news import fetch_news, news_sentiment
from .signals import SignalConfig, build_signals, combine_with_news, explain, verdict_row


def scan(symbols, cfg: SignalConfig, interval="1d", period="2y", demo=False, complete_only=True,
         include_news=False, bars=450, long_only=True, loader=None):
    frames = D.load_many(list(symbols) + [IN.BENCH], period, interval, demo=demo, loader=loader)
    b = frames.get(IN.BENCH)
    bench = None
    if not isinstance(b, Exception):
        bench = (IN.drop_incomplete(b, interval) if (complete_only and not demo) else b)["Close"]
    news = {}
    if include_news and not demo:
        with ThreadPoolExecutor(8) as ex:
            for s, it in zip(symbols, ex.map(lambda s: fetch_news(s), symbols)):
                news[s] = (it, news_sentiment(it))
    rows = []
    for s in symbols:
        df = frames[s]
        if isinstance(df, Exception):
            rows.append({"symbol": s, "verdict": "no data", "score": np.nan, "error": str(df)}); continue
        if complete_only and not demo: df = IN.drop_incomplete(df, interval)
        if len(df) < 120:
            rows.append({"symbol": s, "verdict": "too little data", "score": np.nan}); continue
        res = build_signals(df.tail(bars), cfg, bench=bench, interval=interval)
        r, tech = res.iloc[-1], float(res["score"].iloc[-1])
        score = tech
        its, ns = news.get(s, ([], 0.0))
        if its: score = combine_with_news(tech, ns, cfg, res.attrs["wsum"])
        ex_ = explain(res, cfg)
        prev = res["Close"].iloc[-2] if len(res) > 1 else r.Close
        rows.append({"symbol": s, "verdict": verdict_row(r, cfg, long_only, ns if its else 0.0), "score": round(score, 3),
                     "watch_why": "; ".join(ex_["fails"][:2]), "age": float(r.age) if r.age == r.age else np.nan,
                     "confidence": ex_["confidence"], "price": float(r.Close), "day_pct": float((r.Close / prev - 1) * 100),
                     "rsi": float(r.rsi), "vs_nifty_pct": float(r.rs_diff) if r.rs_diff == r.rs_diff else np.nan,
                     "vol_x": float(r.vol_ratio) if r.vol_ratio == r.vol_ratio else np.nan,
                     "support": float(r.sup_level) if r.sup_level == r.sup_level else np.nan,
                     "resistance": float(r.res_level) if r.res_level == r.res_level else np.nan,
                     "news": round(ns, 2) if its else np.nan, "atr": float(r.atr)})
    return rows
