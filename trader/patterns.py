"""Candlestick price-action patterns. pa in [-1, 1]; pa_name describes it."""
import numpy as np
import pandas as pd


def add_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body, rng = (c - o).abs(), (h - l).replace(0, np.nan)
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    po, pc = o.shift(), c.shift()
    down_ctx, up_ctx = c.shift(3) > c, c.shift(3) < c

    bull_engulf = (pc < po) & (c > o) & (o <= pc) & (c >= po)
    bear_engulf = (pc > po) & (c < o) & (o >= pc) & (c <= po)
    hammer = (lower >= 2 * body) & (upper <= 0.3 * rng) & (body > 0) & down_ctx
    star = (upper >= 2 * body) & (lower <= 0.3 * rng) & (body > 0) & up_ctx
    # rejection wicks (long tail, close in the opposite end of the bar)
    bull_rej = (lower / rng > 0.6) & (c > o)
    bear_rej = (upper / rng > 0.6) & (c < o)

    pa = (bull_engulf * 1.0 + hammer * 0.8 + bull_rej * 0.5
          - bear_engulf * 1.0 - star * 0.8 - bear_rej * 0.5).clip(-1, 1)
    name = pd.Series("", index=df.index)
    for cond, label in [(bull_rej, "bullish rejection wick"), (bear_rej, "bearish rejection wick"),
                        (hammer, "hammer"), (star, "shooting star"),
                        (bull_engulf, "bullish engulfing"), (bear_engulf, "bearish engulfing")]:
        name = name.where(~cond, label)
    df["pa"], df["pa_name"] = pa.fillna(0), name
    return df
