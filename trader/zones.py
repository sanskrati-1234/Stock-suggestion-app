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
    idx, price = piv["idx"].values, piv["price"].values
    keep = np.flatnonzero((piv["confirm"].values <= t) & (idx >= t - lookback))
    if not len(keep):
        return []
    keep = keep[np.argsort(price[keep], kind="stable")]
    pts = list(zip(price[keep].tolist(), idx[keep].tolist()))
    tol = tol_atr * atr_t
    groups, cur, total = [], [pts[0]], pts[0][0]
    for q in pts[1:]:
        if q[0] - total / len(cur) <= tol:              # close to this group's average price
            cur.append(q); total += q[0]
        else:
            groups.append(cur)
            cur, total = [q], q[0]
    groups.append(cur)
    zones, pad = [], 0.1 * tol
    for g in groups:
        if len(g) < min_touches:
            continue
        prices = [x[0] for x in g]
        zones.append(Zone(prices[0] - pad, prices[-1] + pad, sum(prices) / len(prices), len(g), max(x[1] for x in g)))
    return zones


def label_zones(zones, price):
    for z in zones:
        z.kind = "support" if z.level <= price else "resistance"
    return zones
