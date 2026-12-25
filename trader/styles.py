"""Separate BUY / SELL decisions for intraday, swing, long-term and F&O trading.

Every style uses the same scoring engine on its own candles. BUY / SELL means "a new trade is valid now";
an older signal that has faded becomes HOLD or WAIT, so a stale signal is never shown as a fresh one."""
from dataclasses import dataclass, replace
from datetime import datetime, time

import numpy as np
import pandas as pd

from . import data as D, india as IN
from .signals import SignalConfig, build_signals, gate_report

FRESH_BARS = 2                      # an EXIT alert is shown for this many bars after it happens
LAST_INTRADAY_ENTRY = time(15, 0)   # too close to square-off after this


@dataclass(frozen=True)
class Style:
    label: str
    interval: str
    period: str
    candle: str
    horizon: int            # bars used to measure past signals
    horizon_txt: str
    can_short: bool         # SELL may open a new trade (otherwise SELL = exit / avoid)
    hold_txt: str
    sl_atr: float = 2.0
    tp_atr: float = 4.0


STYLES = {
    "intraday": Style("Intraday", "15m", "60d", "15-minute", 8, "2 hours", True, "same day, square off by 3:15 PM"),
    "swing": Style("Swing", "1d", "5y", "daily", 10, "10 days", False, "a few days to a few weeks"),
    "long": Style("Long term", "1wk", "10y", "weekly", 13, "3 months", False, "several months or more"),
    "fno": Style("F&O", "1d", "5y", "daily", 5, "5 days", True, "a few days, close before expiry"),
}
ICONS = {"intraday": "⚡", "swing": "📈", "long": "🌳", "fno": "🧮"}
INDEX_SYMBOLS = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}


def symbol(name: str) -> str:
    return INDEX_SYMBOLS.get(name.strip().upper()) or IN.normalize_symbol(name)


def config_for(style: Style, cfg: SignalConfig) -> SignalConfig:
    return replace(cfg, confirm_bars=1) if style.interval == "1wk" else cfg


def decide(df: pd.DataFrame, key: str, cfg: SignalConfig, now=None, chain_view: dict | None = None) -> dict:
    """action: BUY | SELL | EXIT | HOLD | WAIT for the latest completed candle of this style."""
    stl, r, n = STYLES[key], df.iloc[-1], len(df)
    now = now or datetime.now(IN.IST)
    score, state = float(r.score), int(r.state)
    age = int(r.age) if r.age == r.age else None
    event = n - 1 - age if age is not None else None
    expired = key == "intraday" and event is not None and df.index[event].date() != df.index[-1].date()
    buying = state == 1 and score >= cfg.buy_th and int(r.miss_buy) <= cfg.max_missing
    selling = state == -1 and score <= cfg.sell_th
    fails = [g["check"].lower() for g in gate_report(df) if g["status"] == "fail"]

    if expired:
        action, why = "WAIT", "The last signal came on an earlier day. Intraday trades are closed the same day, so wait for a new one."
    elif buying:
        action, why = "BUY", "The score is high and the quality checks pass."
    elif selling:
        action, why = "SELL", ("The score is low and the weakness is confirmed." if stl.can_short else
                               "Weakness is confirmed. Sell if you hold it, and don't buy. Delivery shares can't be short-sold.")
    elif state == 1:
        action, why = "HOLD", "An earlier BUY is still open but has faded. Hold if you already own it; don't start a new trade."
    elif state == 0 and event is not None and age <= FRESH_BARS and int(df["signal"].iloc[event]) == -1:
        action, why = "EXIT", "The earlier BUY has ended. Close it if you are still in."
    elif score >= cfg.buy_th:
        action, why = "WAIT", "Close to a BUY. Still missing: " + (", ".join(fails[:3]) or "confirmation on the next candle") + "."
    elif score <= cfg.sell_th:
        action, why = "WAIT", "Weak, but the SELL isn't confirmed yet."
    else:
        action, why = "WAIT", "No clear direction right now."

    if chain_view and action in ("BUY", "SELL"):        # option-chain data may veto a trade, never create one
        against = {"BUY": "Bearish", "SELL": "Bullish"}[action]
        if chain_view["label"] == against:
            why = f"The chart says {action}, but option and futures data look {against.lower()}. Wait until they agree."
            action = "WAIT"
        else:
            why += f" Option-chain view: {chain_view['label'].lower()}."

    note = ""
    if key == "intraday":
        if df.index[-1].date() != now.date() or not IN.market_status(now.astimezone(IN.IST))[1]:
            note = f"Market closed: this is from {df.index[-1]:%d %b, %H:%M}. Check again when the market is open."
        elif now.time() >= LAST_INTRADAY_ENTRY:
            note = "Too late for a new intraday trade today."
    out = {"key": key, "action": action, "why": why, "note": note, "score": score, "age": age, "price": float(r.Close),
           "side": {"BUY": 1, "SELL": -1}.get(action, 0), "as_of": df.index[-1], "stop": np.nan, "target": np.nan}
    if action == "BUY" or (action == "SELL" and stl.can_short):
        d = out["side"]
        out["stop"], out["target"] = IN.tick(r.Close - d * stl.sl_atr * r.atr), IN.tick(r.Close + d * stl.tp_atr * r.atr)
    return out


def evidence(df: pd.DataFrame, key: str, side: int) -> dict:
    """How past entries of this kind did: next-open entry, held for the style's horizon (intraday: never past the close)."""
    stl, n = STYLES[key], len(df)
    i = np.arange(n)
    end = i + stl.horizon
    if key == "intraday":
        day = pd.Series(df.index.date)
        last = pd.Series(i).groupby(day.values).transform("max").values
        end = np.minimum(end, last)
    ok = (i + 1 < n) & (end < n) & (end > i)
    o, c = df["Open"].values, df["Close"].values
    ret = np.full(n, np.nan)
    ret[ok] = (c[end[ok]] / o[i[ok] + 1] - 1) * 100 * side
    ev = (df["signal"].values == side) & (df["state"].values == side)      # real entries only, not exits of the other side
    f = ret[ev & ok]
    return {"n": len(f), "hit": float((f > 0).mean() * 100) if len(f) else np.nan,
            "avg": float(f.mean()) if len(f) else np.nan, "base": float(np.nanmean(ret)) if ok.any() else np.nan, "rets": f}


def scan(names, key: str, cfg: SignalConfig, demo=False, complete_only=True, loader=None) -> list:
    """One style across many stocks. Uses the same history as the single-stock card, so the two always agree."""
    stl, c = STYLES[key], config_for(STYLES[key], cfg)
    syms = {symbol(x): x for x in names}
    frames = D.load_many(list(dict.fromkeys([*syms, IN.BENCH])), stl.period, stl.interval,
                          demo=demo, loader=loader)
    prep = lambda f: IN.drop_incomplete(f, stl.interval) if (complete_only and not demo) else f
    b = frames.get(IN.BENCH)
    bench = None if isinstance(b, Exception) or b is None else prep(b)["Close"]
    rows = []
    for s, name in syms.items():
        f = frames[s]
        if isinstance(f, Exception) or len(prep(f)) < 120:
            rows.append({"name": name, "action": "NO DATA", "score": np.nan}); continue
        res = build_signals(prep(f), c, bench=None if s == IN.BENCH else bench, interval=stl.interval)
        rows.append({"name": name, **decide(res, key, c)})
    return rows
