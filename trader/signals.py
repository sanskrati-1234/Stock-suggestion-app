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
    max_missing: int = 0            # quality gates allowed to fail (0 = every check must pass = "high-probability")
    confirm_bars: int = 2           # conditions must hold this many completed bars in a row
    cooldown_bars: int = 5          # bars to wait after an exit before a new entry
    exit_th: float = 0.05           # hysteresis: enter at buy_th, leave only when the score fades to this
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

    # ---- quality gates: what separates a high-probability setup from noise ----
    c_ = df["Close"]
    comps = [df[f"c_{k}"] for k in wa]
    agree_b = sum((x >= 0.1).astype(float) for x in comps) / len(comps)
    agree_s = sum((x <= -0.1).astype(float) for x in comps) / len(comps)
    e200_na = df["ema200"].isna()
    G = {"trend": (c_ > df["ema50"]) & ((df["ema50"] > df["ema200"]) | e200_na),
         "adx": df["adx"] >= 20,
         "not_extended": ((c_ - df["ema20"]) / df["atr"] <= 2.5) & (df["rsi"] <= 75),
         "room": df["res_dist"] >= 1.5,
         "agreement": agree_b >= 0.6}
    GS = {"trend": (c_ < df["ema50"]) & ((df["ema50"] < df["ema200"]) | e200_na), "adx": df["adx"] >= 20,
          "agreement": agree_s >= 0.6}
    if has_mtf: G["htf"], GS["htf"] = df["htf"] >= 0, df["htf"] <= 0
    if has_bench:
        G["rel_strength"], GS["rel_strength"] = df["rs_diff"] > 0, df["rs_diff"] < 0
        if cfg.market_filter: G["market"] = pd.Series(mkt_ok, index=df.index)
    if has_vol: G["volume"] = df["vol_ratio"].rolling(3).mean() >= 0.9      # 3-bar average: one quiet candle must not veto a setup
    for k, g in G.items(): df[f"g_{k}"] = g.astype(bool)
    miss_b = sum((~g).astype(int) for g in G.values())
    miss_s = sum((~g).astype(int) for g in GS.values())
    buy_ok = (df["score"] >= cfg.buy_th) & (miss_b <= cfg.max_missing)
    sell_ok = (df["score"] <= cfg.sell_th) & (miss_s <= cfg.max_missing)

    def _run(x):
        x = x.astype(bool)
        return (x.groupby((~x).cumsum()).cumsum() >= cfg.confirm_bars).values
    buy_conf, sell_conf = _run(buy_ok), _run(sell_ok)

    # ---- state machine: hysteresis + confirmation + cooldown => a handful of signals, not one per candle ----
    sc = df["score"].values
    state_a, sig, exit_short = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    state, last_exit = 0, -10 ** 9
    for t in range(n):
        if state == 0:
            if t - last_exit >= cfg.cooldown_bars:
                if buy_conf[t]: state, sig[t] = 1, 1
                elif sell_conf[t]: state, sig[t] = -1, -1
        elif state == 1:
            if sc[t] <= cfg.exit_th or sell_conf[t]: state, sig[t], last_exit = 0, -1, t
        elif sc[t] >= -cfg.exit_th or buy_conf[t]:
            state, exit_short[t], last_exit = 0, True, t
        state_a[t] = state
    ev_idx = np.maximum.accumulate(np.where((sig != 0) | exit_short, np.arange(n), -1))
    df["state"], df["signal"], df["exit_short"] = state_a, sig, exit_short      # signal = EVENTS: +1 enter long, -1 exit/avoid
    df["age"] = np.where(ev_idx >= 0, np.arange(n) - ev_idx, np.nan)
    df["miss_buy"], df["buy_ok"], df["mkt_ok"] = miss_b, buy_ok, mkt_ok
    df.attrs.update(zones=label_zones(zones_at(piv, n - 1, atr[-1], cfg.zone_lookback, cfg.zone_tol_atr,
                                                cfg.zone_min_touches), close[-1]),
                    active=list(wa), wsum=wsum, has_bench=has_bench, gates=list(G))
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
    fails = [g["check"] for g in gate_report(df) if g["status"] == "fail"]
    return {"contrib": contrib, "notes": notes, "confidence": conf, "agree": len(agree),
            "total": len(comps), "against": against, "fails": fails}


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
    if verdict.startswith("WATCH"):
        why = ", ".join(exp.get("fails", [])[:3]) or "confirmation"
        return (f"{name} is on the watchlist, not a buy yet — a high-probability setup needs every check to pass. "
                f"Still missing: {why}. " + res_txt)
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


_GATE_LABELS = {"trend": "Trend is up", "adx": "Trend has strength", "not_extended": "Not overextended (no chasing)",
                "room": "Room to run before resistance", "agreement": "Most factors agree", "htf": "Bigger-picture trend not down",
                "rel_strength": "Beating the Nifty", "market": "Nifty in an uptrend", "volume": "Volume not dried up"}


def gate_report(df: pd.DataFrame) -> list:
    """Pass/fail checklist for the latest bar - the exact reasons a setup is (not yet) high-probability."""
    r = df.iloc[-1]
    detail = {
        "trend": f"price {'above' if r.Close > r.ema50 else 'below'} 50-EMA; 50-EMA {'above' if r.ema50 > r.ema200 else 'below'} 200-EMA",
        "adx": f"ADX {r.adx:.0f} (needs 20+; below that the market is sideways)",
        "not_extended": f"{(r.Close - r.ema20) / r.atr:.1f} ATR above 20-EMA, RSI {r.rsi:.0f} (limits: 2.5 ATR, RSI 75)",
        "room": ("no resistance nearby" if r.res_dist >= 99 else f"resistance {r.res_dist:.1f} ATR away (needs 1.5+)"),
        "agreement": f"{int(round(sum(float(r[f'c_{k}']) >= 0.1 for k in df.attrs['active'])))} of {len(df.attrs['active'])} factors positive (needs 60%)",
        "htf": f"higher-timeframe trend {'up' if r.htf > 0 else 'down' if r.htf < 0 else 'flat'}",
        "rel_strength": f"{r.rs_diff:+.1f}% vs Nifty over 60 bars", "market": f"Nifty {'above' if r.mkt_ok else 'below'} its 200-EMA",
        "volume": f"3-bar volume {df['vol_ratio'].tail(3).mean():.1f}× its 20-bar average (needs 0.9×+)"}
    return [{"key": k, "check": _GATE_LABELS[k], "status": "pass" if bool(r[f"g_{k}"]) else "fail", "detail": detail[k]}
            for k in df.attrs["gates"]]


def verdict_row(r, cfg: SignalConfig, long_only: bool = True, news: float = 0.0) -> str:
    """BUY only when the state machine says a confirmed, all-gates-passed setup is active. Everything else is WATCH/HOLD."""
    s = float(r.score)
    if r.state == 1:
        v = "STRONG BUY" if s >= max(cfg.buy_th + 0.25, 0.55) else "BUY"
        return "WATCH · negative news" if news <= -0.4 else v
    if r.state == -1:
        return ("STRONG AVOID" if s <= min(cfg.sell_th - 0.25, -0.55) else "AVOID / EXIT") if long_only else \
               ("STRONG SELL" if s <= min(cfg.sell_th - 0.25, -0.55) else "SELL")
    if s >= cfg.buy_th:
        return "WAIT · market weak" if (cfg.market_filter and not r.mkt_ok and r.miss_buy == 1) else "WATCH · setup forming"
    return "HOLD / NEUTRAL"
