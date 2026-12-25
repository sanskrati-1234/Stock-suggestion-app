"""Composite scoring: trend + higher-timeframe + momentum + volume + price action + S/R zones + strength vs Nifty (+ live news)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .indicators import add_indicators, ema
from .patterns import add_patterns
from .zones import find_pivots, zones_at, label_zones

HUMAN = {"trend": "Trend", "mtf": "Higher-timeframe trend", "momentum": "Momentum", "volume": "Volume",
         "price_action": "Candlesticks", "zones": "Support / resistance", "relstr": "Strength vs Nifty", "news": "News"}


@dataclass
class SignalConfig:
    w_trend: float = 0.22
    w_mtf: float = 0.13
    w_momentum: float = 0.15
    w_volume: float = 0.12
    w_price_action: float = 0.13
    w_zones: float = 0.13
    w_relstr: float = 0.12
    w_news: float = 0.15            # live decision only - history of headlines isn't available to backtest
    buy_th: float = 0.30
    sell_th: float = -0.30
    market_filter: bool = True      # suppress BUYs while Nifty is below its 200-EMA
    pivot_n: int = 5
    zone_lookback: int = 300
    zone_tol_atr: float = 0.6
    zone_min_touches: int = 2
    zone_refresh: int = 5
    near_atr: float = 0.75

    def tech_weights(self):
        return {"trend": self.w_trend, "mtf": self.w_mtf, "momentum": self.w_momentum, "volume": self.w_volume,
                "price_action": self.w_price_action, "zones": self.w_zones, "relstr": self.w_relstr}


def _sign(s): return np.sign(s).fillna(0)


def _htf_trend(df, interval):
    """Trend of the next-higher timeframe, using only COMPLETED higher-timeframe bars (no look-ahead)."""
    if interval == "1d": rule, lag = "W", 0
    elif interval in ("1h", "30m", "15m", "5m"): rule, lag = "D", 1
    else: return None
    c = df["Close"].resample(rule).last().dropna()
    if len(c) < 35: return None
    e1, e2 = ema(c, 10), ema(c, 30)
    t = 0.5 * np.sign(e1 - e2) + 0.5 * np.sign(c - e2)
    t.iloc[:30] = np.nan
    if lag: t = t.shift(lag)
    return t.reindex(df.index, method="ffill")


def build_signals(raw: pd.DataFrame, cfg: SignalConfig = SignalConfig(), bench: pd.Series | None = None,
                  interval: str = "1d") -> pd.DataFrame:
    df = add_patterns(add_indicators(raw.copy()))
    n = len(df)
    close, atr = df["Close"].values, df["atr"].values
    piv = find_pivots(df, cfg.pivot_n)

    zscore = np.zeros(n)
    sup_lvl, res_lvl = np.full(n, np.nan), np.full(n, np.nan)
    sup_d, res_d = np.full(n, 99.0), np.full(n, 99.0)
    zones = []
    for t in range(1, n):
        if t % cfg.zone_refresh == 0 or t == 1:   # zones known as of bar t-1
            zones = zones_at(piv, t - 1, atr[t - 1], cfg.zone_lookback, cfg.zone_tol_atr, cfg.zone_min_touches)
        a = atr[t]
        if not zones or not np.isfinite(a) or a <= 0:
            continue
        c, pc = close[t], close[t - 1]
        sups = [z for z in zones if z.level <= c]
        ress = [z for z in zones if z.level > c]
        s = 0.0
        if sups:
            z = max(sups, key=lambda z: z.level)
            sup_lvl[t], sup_d[t] = z.level, max(0.0, c - z.high) / a
            if sup_d[t] <= cfg.near_atr: s += 0.6 + 0.1 * min(z.touches, 4)
        if ress:
            z = min(ress, key=lambda z: z.level)
            res_lvl[t], res_d[t] = z.level, max(0.0, z.low - c) / a
            if res_d[t] <= cfg.near_atr: s -= 0.6 + 0.1 * min(z.touches, 4)
        vr = df["vol_ratio"].iat[t]
        vr = 1.0 if not np.isfinite(vr) else vr
        for z in zones:
            if z.level >= pc and pc <= z.high and c > z.high: s += 1.0 if vr >= 1.2 else 0.4    # breakout
            if z.level <= pc and pc >= z.low and c < z.low: s -= 1.0 if vr >= 1.2 else 0.4      # breakdown
        zscore[t] = np.clip(s, -1, 1)
    df["zone_score"], df["sup_level"], df["res_level"] = zscore, sup_lvl, res_lvl
    df["sup_dist"], df["res_dist"] = sup_d, res_d

    # ---- components in [-1, 1] ----
    trend = (0.30 * _sign(df["Close"] - df["ema50"]) + 0.20 * _sign(df["ema20"] - df["ema50"])
             + 0.25 * _sign(df["macd_hist"]) + 0.25 * _sign(df["Close"] - df["ema200"]))
    mom_trend = ((df["rsi"] - 50) / 20).clip(-1, 1)
    mom_range = 0.5 * ((0.5 - df["bb_pctb"]) * 2).clip(-1, 1) + 0.5 * ((50 - df["rsi"]) / 20).clip(-1, 1)
    momentum = mom_trend.where(df["adx"] >= 20, mom_range).fillna(0)
    has_vol = bool(df["Volume"].tail(60).sum() > 0)
    strength = (df["vol_ratio"] - 1).clip(0, 1).fillna(0)
    volume = 0.7 * _sign(df["Close"] - df["Open"]) * strength + 0.3 * _sign(df["obv"] - df["obv_ema"])
    at_rel = ((df["pa"] > 0) & (df["sup_dist"] <= cfg.near_atr)) | ((df["pa"] < 0) & (df["res_dist"] <= cfg.near_atr))
    price_action = df["pa"] * np.where(at_rel, 1.0, 0.6)

    htf = _htf_trend(df, interval)
    has_mtf = htf is not None and bool(htf.notna().any())
    df["htf"] = htf.fillna(0) if has_mtf else 0.0

    has_bench = bench is not None and len(bench) > 50
    mkt_ok = np.ones(n, dtype=bool)
    if has_bench:
        b = bench.reindex(df.index, method="ffill")
        rs = df["Close"] / b
        diff = df["Close"].pct_change(60) - b.pct_change(60)
        relstr = (0.5 * _sign(rs - ema(rs, 50)) + 0.5 * (diff / 0.15).clip(-1, 1)).fillna(0)
        mkt_ok = (~(b < ema(b, 200))).values
        df["rs_diff"] = diff * 100
    else:
        relstr, df["rs_diff"] = 0.0, np.nan

    df["c_trend"], df["c_mtf"], df["c_momentum"], df["c_volume"] = trend, df["htf"], momentum, volume
    df["c_price_action"], df["c_zones"], df["c_relstr"] = price_action, df["zone_score"], relstr

    active = {"trend": True, "mtf": has_mtf, "momentum": True, "volume": has_vol,
              "price_action": True, "zones": True, "relstr": has_bench}
    wa = {k: v for k, v in cfg.tech_weights().items() if active[k] and v > 0}
    wsum = sum(wa.values()) or 1.0
    df["score"] = sum(wa[k] * df[f"c_{k}"] for k in wa) / wsum
    df["score"] = df["score"].where(df["atr"].notna() & df["ema50"].notna(), 0.0)
    sig = np.where(df["score"] >= cfg.buy_th, 1, np.where(df["score"] <= cfg.sell_th, -1, 0))
    if cfg.market_filter and has_bench:
        sig = np.where((sig == 1) & ~mkt_ok, 0, sig)
    df["signal"], df["mkt_ok"] = sig, mkt_ok
    df.attrs.update(zones=label_zones(zones_at(piv, n - 1, atr[-1], cfg.zone_lookback, cfg.zone_tol_atr,
                                                cfg.zone_min_touches), close[-1]),
                    active=list(wa), wsum=wsum, has_bench=has_bench)
    return df


def combine_with_news(tech: float, news: float, cfg: SignalConfig, wsum: float) -> float:
    return (tech * wsum + news * cfg.w_news) / (wsum + cfg.w_news)


def label(score: float, cfg: SignalConfig, long_only: bool = True) -> str:
    if score >= max(cfg.buy_th + 0.25, 0.55): return "STRONG BUY"
    if score >= cfg.buy_th: return "BUY"
    if score <= min(cfg.sell_th - 0.25, -0.55): return "STRONG AVOID" if long_only else "STRONG SELL"
    if score <= cfg.sell_th: return "AVOID / EXIT" if long_only else "SELL"
    return "HOLD / NEUTRAL"


def final_verdict(score, cfg, mkt_ok=True, long_only=True) -> str:
    v = label(score, cfg, long_only)
    return "WAIT · market weak" if (cfg.market_filter and not mkt_ok and "BUY" in v) else v


def verdict_class(v: str) -> str:
    return "buy" if "BUY" in v else "sell" if ("AVOID" in v or "SELL" in v) else "hold"


def explain(df: pd.DataFrame, cfg: SignalConfig) -> dict:
    r, active, wsum = df.iloc[-1], df.attrs["active"], df.attrs["wsum"]
    w = cfg.tech_weights()
    comps = {k: float(r[f"c_{k}"]) for k in active}
    contrib = {k: w[k] * comps[k] / wsum for k in active}
    notes = [f"Daily trend: price is {'above' if r.Close > r.ema50 else 'below'} its 50-EMA and "
             f"{'above' if r.Close > r.ema200 else 'below'} its 200-EMA; MACD {'positive' if r.macd_hist > 0 else 'negative'}",
             f"Momentum: RSI {r.rsi:.0f}; ADX {r.adx:.0f} → {'trending' if r.adx >= 20 else 'sideways'} market"]
    if "mtf" in active:
        notes.append(f"Higher timeframe: {'up' if r.htf > 0 else 'down' if r.htf < 0 else 'mixed'} trend")
    if r.vol_ratio == r.vol_ratio and "volume" in active:
        notes.append(f"Volume: {r.vol_ratio:.1f}× the 20-bar average")
    if r.pa_name: notes.append(f"Candle: {r.pa_name}")
    if "relstr" in active and r.rs_diff == r.rs_diff:
        notes.append(f"vs Nifty 50: {'outperforming' if r.rs_diff > 0 else 'lagging'} by {abs(r.rs_diff):.1f}% over 60 bars")
        notes.append(f"Nifty regime: {'above' if r.mkt_ok else 'BELOW'} its 200-EMA")
    s = np.sign(r.score)
    agree = [k for k, v in comps.items() if s and np.sign(v) == s and abs(v) >= 0.1]
    against = [k for k, v in comps.items() if s and np.sign(v) == -s and abs(v) >= 0.1]
    ratio = len(agree) / max(len(comps), 1)
    conf = "High" if ratio >= 0.7 and abs(r.score) >= 0.3 else "Medium" if ratio >= 0.5 else "Low"
    return {"contrib": contrib, "notes": notes, "confidence": conf, "agree": len(agree),
            "total": len(comps), "against": against}


_UP = {"trend": "the trend is up", "mtf": "the bigger-picture trend agrees", "momentum": "momentum is healthy",
       "volume": "volume supports buyers", "price_action": "candles show buying pressure",
       "zones": "price sits near support or is breaking out", "relstr": "it is beating the Nifty", "news": "news flow is positive"}
_DN = {"trend": "the trend is down", "mtf": "the bigger-picture trend is down", "momentum": "momentum is weak",
       "volume": "volume favours sellers", "price_action": "candles show selling pressure",
       "zones": "price is under resistance or breaking down", "relstr": "it is lagging the Nifty", "news": "news flow is negative"}


def plain_summary(name, verdict, exp, price_txt="", res_txt="") -> str:
    c = exp["contrib"]
    pos = [k for k, v in sorted(c.items(), key=lambda x: -x[1]) if v > 0.01][:3]
    neg = [k for k, v in sorted(c.items(), key=lambda x: x[1]) if v < -0.01][:2]
    mood = "bullish" if "BUY" in verdict else "weak" if ("AVOID" in verdict or "SELL" in verdict) else "undecided"
    if verdict.startswith("WAIT"):
        mood = "positive, but the overall market is weak"
    out = f"{name} looks {mood}. "
    if "BUY" in verdict or verdict.startswith("WAIT"):
        if pos: out += "Why: " + ", ".join(_UP[k] for k in pos) + ". "
        if neg: out += "Watch out: " + ", ".join(_DN[k] for k in neg) + ". "
    elif "AVOID" in verdict or "SELL" in verdict:
        if neg: out += "Why: " + ", ".join(_DN[k] for k in neg) + ". "
        if pos: out += "Only positive: " + _UP[pos[0]] + ". "
    else:
        out += "Signals conflict, so there is no clear edge right now. "
    return out + res_txt
