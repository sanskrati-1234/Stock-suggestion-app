"""Support / resistance zones from confirmed swing pivots, clustered by ATR distance."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Zone:
    low: float
    high: float
    level: float
    touches: int
    last_idx: int
    kind: str = ""  # support | resistance (relative to a price)


def find_pivots(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Swing highs/lows. A pivot at bar i is only *known* at bar i+n (confirm)."""
    w = 2 * n + 1
    ph = df["High"] == df["High"].rolling(w, center=True).max()
    pl = df["Low"] == df["Low"].rolling(w, center=True).min()
    rows = [(i, df["High"].iat[i], "H") for i in np.flatnonzero(ph.values)]
    rows += [(i, df["Low"].iat[i], "L") for i in np.flatnonzero(pl.values)]
    out = pd.DataFrame(rows, columns=["idx", "price", "kind"])
    out["confirm"] = out["idx"] + n
    return out.sort_values("idx").reset_index(drop=True)


def zones_at(piv: pd.DataFrame, t: int, atr_t: float, lookback=300, tol_atr=0.6, min_touches=2):
    """Zones using only pivots confirmed on or before bar t."""
    if piv.empty or not np.isfinite(atr_t) or atr_t <= 0:
        return []
    p = piv[(piv["confirm"] <= t) & (piv["idx"] >= t - lookback)].sort_values("price")
    if p.empty:
        return []
    tol = tol_atr * atr_t
    groups, cur = [], [p.iloc[0]]
    for _, r in p.iloc[1:].iterrows():
        if r["price"] - np.mean([x["price"] for x in cur]) <= tol:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    zones = []
    for g in groups:
        if len(g) < min_touches:
            continue
        prices = [x["price"] for x in g]
        pad = 0.1 * tol
        zones.append(Zone(min(prices) - pad, max(prices) + pad, float(np.mean(prices)), len(g),
                          int(max(x["idx"] for x in g))))
    return zones


def label_zones(zones, price):
    for z in zones:
        z.kind = "support" if z.level <= price else "resistance"
    return zones
