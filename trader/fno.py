"""F&O analytics (pure functions, no network): Black-Scholes IV/greeks, option-chain statistics, futures build-up,
defined-risk strategy builder with payoff / probability of profit / Indian charges, and an offline demo chain.
Models are estimates: Black-Scholes, European exercise, no dividends, flat risk-free rate."""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

R = 0.067                      # approx. risk-free rate; edit if you prefer
_ncdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
_npdf = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
_vcdf = np.vectorize(_ncdf)


# ---------------- pricing ----------------
def bs_price(S, K, T, sig, opt, r=R):
    if T <= 0 or sig <= 0:
        return max(0.0, S - K) if opt == "CE" else max(0.0, K - S)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / sq
    d2 = d1 - sq
    if opt == "CE": return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def implied_vol(price, S, K, T, opt, r=R):
    if not (price and price > 0) or T <= 0 or S <= 0 or K <= 0: return np.nan
    floor = max(0.0, S - K * math.exp(-r * T)) if opt == "CE" else max(0.0, K * math.exp(-r * T) - S)
    if price <= floor + 1e-9: return np.nan
    lo, hi = 0.005, 5.0
    if bs_price(S, K, T, hi, opt, r) < price: return np.nan
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, mid, opt, r) > price: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def greeks(S, K, T, sig, opt, r=R):
    if not (sig and sig == sig) or T <= 0: return dict(delta=np.nan, gamma=np.nan, theta=np.nan, vega=np.nan)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / sq
    d2 = d1 - sq
    pdf, disc = _npdf(d1), K * math.exp(-r * T)
    delta = _ncdf(d1) if opt == "CE" else _ncdf(d1) - 1
    theta = -(S * pdf * sig) / (2 * math.sqrt(T)) - (r * disc * _ncdf(d2) if opt == "CE" else -r * disc * _ncdf(-d2))
    return dict(delta=delta, gamma=pdf / (S * sq), theta=theta / 365, vega=S * pdf * math.sqrt(T) / 100)


def _px(ltp, bid, ask):
    if bid == bid and ask == ask and bid and ask and ask >= bid and (ask - bid) <= 0.3 * max(ltp or 0, bid):
        return (bid + ask) / 2
    return ltp


def compute_greeks(ch: pd.DataFrame, spot: float, T: float, r=R) -> pd.DataFrame:
    """Fills ce_/pe_ iv + greeks, and `iv` = smile built from OTM options (the liquid side)."""
    for p, opt in (("ce", "CE"), ("pe", "PE")):
        ivs, gr = [], []
        for k, row in ch.iterrows():
            iv = implied_vol(_px(row[p + "_ltp"], row[p + "_bid"], row[p + "_ask"]), spot, k, T, opt, r)
            ivs.append(iv); gr.append(greeks(spot, k, T, iv, opt, r))
        ch[p + "_iv"] = ivs
        for g in ("delta", "gamma", "theta", "vega"): ch[f"{p}_{g}"] = [x[g] for x in gr]
    smile = pd.Series(np.where(ch.index.values >= spot, ch["ce_iv"], ch["pe_iv"]), index=ch.index)
    ch["iv"] = smile.interpolate(limit_direction="both")
    return ch


# ---------------- chain statistics ----------------
def max_pain(ch: pd.DataFrame) -> float:
    k = ch.index.values.astype(float)
    ce, pe = ch["ce_oi"].fillna(0).values, ch["pe_oi"].fillna(0).values
    pain = [(np.maximum(x - k, 0) * ce).sum() + (np.maximum(k - x, 0) * pe).sum() for x in k]
    return float(k[int(np.argmin(pain))])


def iv_rank(current: float, history) -> dict:
    h = pd.Series(history).dropna()
    if len(h) < 20 or not current == current: return {"rank": np.nan, "pct": np.nan, "n": len(h)}
    lo, hi = h.min(), h.max()
    return {"rank": float((current - lo) / (hi - lo) * 100) if hi > lo else 50.0,
            "pct": float((h < current).mean() * 100), "n": len(h)}


def chain_stats(ch: pd.DataFrame, meta: dict) -> dict:
    spot, days = meta["spot"], meta["days"]
    ce, pe = ch["ce_oi"].fillna(0), ch["pe_oi"].fillna(0)
    atm = float(ch.index[np.abs(ch.index.values - spot).argmin()])
    row = ch.loc[atm]
    atm_iv = float(np.nanmean([row["ce_iv"], row["pe_iv"]]))
    straddle = float((row["ce_ltp"] or 0) + (row["pe_ltp"] or 0))
    T = max(days, 0.01) / 365
    out = {"atm": atm, "pcr_oi": float(pe.sum() / ce.sum()) if ce.sum() else np.nan,
           "pcr_vol": float(ch["pe_vol"].fillna(0).sum() / max(ch["ce_vol"].fillna(0).sum(), 1)),
           "max_pain": max_pain(ch), "atm_iv": atm_iv, "straddle": straddle,
           "straddle_move_pct": straddle / spot * 100, "sigma_move_pct": atm_iv * math.sqrt(T) * 100,
           "resistance": [(float(k), float(v)) for k, v in ce.sort_values(ascending=False).head(3).items()],
           "support": [(float(k), float(v)) for k, v in pe.sort_values(ascending=False).head(3).items()]}
    lo_k, hi_k = spot * 0.97, spot * 1.03
    out["skew"] = float(np.interp(lo_k, ch.index.values, ch["iv"].values) - np.interp(hi_k, ch.index.values, ch["iv"].values))
    if ch["ce_prev_oi"].notna().any() or ch["pe_prev_oi"].notna().any():
        cc, pc = (ch["ce_oi"] - ch["ce_prev_oi"]).fillna(0), (ch["pe_oi"] - ch["pe_prev_oi"]).fillna(0)
        out.update(ce_oi_chg=float(cc.sum()), pe_oi_chg=float(pc.sum()),
                   ce_write=[(float(k), float(v)) for k, v in cc.sort_values(ascending=False).head(2).items() if v > 0],
                   pe_write=[(float(k), float(v)) for k, v in pc.sort_values(ascending=False).head(2).items() if v > 0])
    return out


def futures_view(ltp, prev_close, oi, prev_oi, spot, days):
    pc = (ltp / prev_close - 1) * 100 if prev_close else np.nan
    oc = (oi / prev_oi - 1) * 100 if prev_oi and prev_oi == prev_oi else np.nan
    if pc != pc or oc != oc: b = "n/a"
    elif abs(pc) < 0.15 or abs(oc) < 1: b = "Flat / mixed"
    elif pc > 0 and oc > 0: b = "Long build-up"
    elif pc < 0 and oc > 0: b = "Short build-up"
    elif pc > 0: b = "Short covering"
    else: b = "Long unwinding"
    basis = (ltp / spot - 1) * 100 if spot else np.nan
    return {"price_chg": pc, "oi_chg": oc, "buildup": b, "basis_pct": basis,
            "annual_basis_pct": basis * 365 / max(days, 1) if basis == basis else np.nan}


_BUILDUP = {"Long build-up": 0.6, "Short covering": 0.3, "Long unwinding": -0.3, "Short build-up": -0.6}


def derivatives_view(st: dict, meta: dict, fut: dict | None = None, ivr: dict | None = None) -> dict:
    """Plain-English bias from OI/PCR/walls/futures. A heuristic - always cross-check with the price chart."""
    spot, days = meta["spot"], meta["days"]
    parts, reasons = {}, []
    pcr = st["pcr_oi"]
    if pcr == pcr:
        parts["pcr"] = (0.25, float(np.clip((pcr - 1) / 0.4, -1, 1)) if pcr <= 1.5 else 0.2)
        reasons.append(f"PCR {pcr:.2f}: " + ("put writers dominate (supportive)" if pcr >= 1.1 else
                                            "call writers dominate (capping)" if pcr <= 0.8 else "balanced") +
                       (" — but above 1.5 is often a stretched/overbought reading" if pcr > 1.5 else ""))
    sup = max(st["support"], key=lambda x: x[1])[0] if st["support"] else None
    res = max(st["resistance"], key=lambda x: x[1])[0] if st["resistance"] else None
    if sup is not None and res is not None and res > sup:
        pos = (spot - sup) / (res - sup)
        parts["walls"] = (0.25, float(np.clip((0.5 - pos) * 2 * 0.6, -1, 1)))
        reasons.append(f"Biggest put wall {sup:,.0f} (support), biggest call wall {res:,.0f} (resistance); spot is "
                       f"{'near support' if pos < 0.25 else 'near resistance' if pos > 0.75 else 'mid-range'}")
    scale = 1.0 if days <= 3 else 0.5 if days <= 7 else 0.2
    dist = (st["max_pain"] - spot) / spot * 100
    parts["pain"] = (0.1 * scale, float(np.clip(dist / 3, -1, 1)) * 0.5)
    reasons.append(f"Max pain {st['max_pain']:,.0f} ({dist:+.1f}% from spot) — a weak magnet that matters mostly in expiry week")
    if fut and fut.get("buildup") in _BUILDUP:
        parts["fut"] = (0.3, _BUILDUP[fut["buildup"]])
        reasons.append(f"Futures: {fut['buildup']} (price {fut['price_chg']:+.1f}%, OI {fut['oi_chg']:+.1f}%)")
    if "pe_oi_chg" in st:
        a, b = st["pe_oi_chg"], st["ce_oi_chg"]
        if abs(a) + abs(b) > 0:
            parts["writing"] = (0.2, float(np.clip((a - b) / (abs(a) + abs(b)), -1, 1)) * 0.6)
            reasons.append("Fresh OI: more " + ("put writing (bullish)" if a > b else "call writing (bearish)") + " since yesterday")
    wsum = sum(w for w, _ in parts.values()) or 1
    score = sum(w * v for w, v in parts.values()) / wsum
    rich = ivr and ivr.get("rank") == ivr.get("rank") and ivr["rank"] >= 60
    label = "Bullish" if score >= 0.25 else "Bearish" if score <= -0.25 else ("Range-bound" if rich or abs(score) < 0.12 else "Neutral")
    return {"score": float(score), "label": label, "reasons": reasons}


# ---------------- strategies ----------------
@dataclass
class FnoCosts:
    """Approximate NSE F&O charges - tax/fee rates change; verify with your broker's calculator."""
    brokerage: float = 20.0
    stt_opt_sell: float = 0.001
    stt_fut_sell: float = 0.0002
    txn_opt: float = 0.0003503
    txn_fut: float = 0.0000183
    sebi: float = 0.000001
    gst: float = 0.18
    stamp_opt_buy: float = 0.00003
    stamp_fut_buy: float = 0.00002

    def order(self, value, is_buy, kind="opt"):
        txn = value * (self.txn_opt if kind == "opt" else self.txn_fut)
        stt = 0.0 if is_buy else value * (self.stt_opt_sell if kind == "opt" else self.stt_fut_sell)
        stamp = value * (self.stamp_opt_buy if kind == "opt" else self.stamp_fut_buy) if is_buy else 0.0
        return stt + stamp + self.brokerage + txn + value * self.sebi + (self.brokerage + txn + value * self.sebi) * self.gst


STRATEGIES = ["Long call", "Long put", "Bull call spread", "Bear put spread", "Bull put spread (credit)",
              "Bear call spread (credit)", "Long straddle", "Iron condor (credit)"]
EXPLAIN = {"Long call": "Pay a premium; profit if the price rises enough. Loss limited to the premium; time decay works against you.",
           "Long put": "Pay a premium; profit if the price falls enough. Loss limited to the premium.",
           "Bull call spread": "Buy a call, sell a higher call. Cheaper than a long call; profit and loss both capped.",
           "Bear put spread": "Buy a put, sell a lower put. Cheaper than a long put; profit and loss both capped.",
           "Bull put spread (credit)": "Sell a put, buy a lower put for protection. Collect premium; profit if price stays above the short strike.",
           "Bear call spread (credit)": "Sell a call, buy a higher call for protection. Collect premium; profit if price stays below the short strike.",
           "Long straddle": "Buy a call and a put at the same strike. Profit from a big move either way; loses if price stalls.",
           "Iron condor (credit)": "Sell an out-of-the-money put and call, buy further-out wings for protection. Profit if price stays in a range."}


def suggest(view_label: str, ivr: dict | None, days: float):
    rich = ivr and ivr.get("rank") == ivr.get("rank") and ivr["rank"] >= 60
    cheap = ivr and ivr.get("rank") == ivr.get("rank") and ivr["rank"] <= 30
    tag = "IV is rich → prefer selling premium with defined risk" if rich else "IV is cheap → prefer buying premium" if cheap else "IV is moderate"
    if view_label == "Bullish": names = ["Bull put spread (credit)", "Bull call spread"] if rich else ["Bull call spread", "Long call"]
    elif view_label == "Bearish": names = ["Bear call spread (credit)", "Bear put spread"] if rich else ["Bear put spread", "Long put"]
    else: names = ["Long straddle", "Iron condor (credit)"] if cheap else ["Iron condor (credit)"]
    notes = [tag]
    if days <= 1: notes.append("Expiry is today/tomorrow: time decay is brutal for buyers and gamma risk is extreme for sellers — avoid unless you know exactly why.")
    return names, notes


def _pick(ch, col, target, mask=None):
    s = ch[col].abs() if mask is None else ch.loc[mask, col].abs()
    s = s.dropna()
    return None if s.empty else float((s - target).abs().idxmin())


def _legs_for(name, ch, spot):
    idx = list(ch.index)
    step = float(np.median(np.diff(idx)))
    wing = max(2, round(0.012 * spot / step))
    atm = float(ch.index[np.abs(ch.index.values - spot).argmin()])

    def shift(k, n):
        i = idx.index(k) + n
        return float(idx[i]) if k is not None and 0 <= i < len(idx) else None
    up, dn = ch.index > atm, ch.index < atm
    spec = {"Long call": lambda: [("CE", atm, 1)], "Long put": lambda: [("PE", atm, 1)],
            "Long straddle": lambda: [("CE", atm, 1), ("PE", atm, 1)],
            "Bull call spread": lambda: [("CE", atm, 1), ("CE", _pick(ch, "ce_delta", 0.30, up), -1)],
            "Bear put spread": lambda: [("PE", atm, 1), ("PE", _pick(ch, "pe_delta", 0.30, dn), -1)]}
    if name in spec: return spec[name]()
    if name == "Bull put spread (credit)":
        s = _pick(ch, "pe_delta", 0.25); return [("PE", s, -1), ("PE", shift(s, -wing), 1)]
    if name == "Bear call spread (credit)":
        s = _pick(ch, "ce_delta", 0.25); return [("CE", s, -1), ("CE", shift(s, wing), 1)]
    if name == "Iron condor (credit)":
        ps, cs = _pick(ch, "pe_delta", 0.20), _pick(ch, "ce_delta", 0.20)
        return [("PE", ps, -1), ("PE", shift(ps, -wing), 1), ("CE", cs, -1), ("CE", shift(cs, wing), 1)]
    raise ValueError(f"Unknown strategy {name}")


def _fill(ch, k, opt, side):
    p = "ce" if opt == "CE" else "pe"
    bid, ask, ltp = ch.at[k, p + "_bid"], ch.at[k, p + "_ask"], ch.at[k, p + "_ltp"]
    if side > 0: return float(ask) if ask == ask and ask > 0 else float(ltp) * 1.005
    return float(bid) if bid == bid and bid > 0 else float(ltp) * 0.995


def build_strategy(name, ch, meta, lots=1, r=R, costs: FnoCosts | None = None):
    costs = costs or FnoCosts()
    spot, lot, T = meta["spot"], meta["lot"], max(meta["days"], 0.01) / 365
    legs = _legs_for(name, ch, spot)
    if any(k is None or (isinstance(k, float) and k != k) for _, k, _ in legs):
        raise ValueError("Not enough strikes in view for this strategy — widen the strike range.")
    if len({(o, k) for o, k, _ in legs}) < len(legs): raise ValueError("Strikes overlap — widen the strike range.")
    qty = lot * lots
    rows = []
    for opt, k, side in legs:
        p = "ce" if opt == "CE" else "pe"
        prem = _fill(ch, k, opt, side)
        bid, ask = ch.at[k, p + "_bid"], ch.at[k, p + "_ask"]
        rows.append({"opt": opt, "strike": k, "side": side, "premium": prem, "iv": ch.at[k, p + "_iv"],
                     "delta": ch.at[k, p + "_delta"], "theta": ch.at[k, p + "_theta"], "vega": ch.at[k, p + "_vega"],
                     "spread_pct": (ask - bid) / ((ask + bid) / 2) * 100 if bid == bid and ask == ask and ask > 0 and bid > 0 else np.nan})
    legs_df = pd.DataFrame(rows)

    def pnl(S):
        S = np.asarray(S, float)
        tot = np.zeros_like(S)
        for _, l in legs_df.iterrows():
            intr = np.maximum(S - l.strike, 0) if l.opt == "CE" else np.maximum(l.strike - S, 0)
            tot += l.side * (intr - l.premium)
        return tot * qty
    crit = np.array([0.0] + list(legs_df.strike) + [spot * 5])
    vals = pnl(crit)
    slope_up = sum(l.side for _, l in legs_df.iterrows() if l.opt == "CE")
    max_profit = np.inf if slope_up > 0 else float(vals.max())
    max_loss = -np.inf if slope_up < 0 else float(vals.min())
    S = np.linspace(spot * 0.8, spot * 1.2, 1601)
    P = pnl(S)
    be = [float(S[i] - P[i] * (S[i + 1] - S[i]) / (P[i + 1] - P[i])) for i in range(len(S) - 1) if P[i] * P[i + 1] < 0]
    iv = float(np.nanmean(legs_df["iv"])) if legs_df["iv"].notna().any() else meta.get("atm_iv", 0.2)
    iv = meta.get("atm_iv", iv)
    Sg = np.linspace(spot * 0.2, spot * 3, 6001)
    sd, mu = iv * math.sqrt(T), math.log(spot) + (r - 0.5 * iv * iv) * T
    cdf = _vcdf((np.log(Sg) - mu) / sd)
    pop = float((np.diff(cdf, prepend=0.0)[pnl(Sg) > 0]).sum())
    charges = sum(costs.order(l.premium * qty, l.side > 0) + costs.order(l.premium * qty, l.side < 0) for _, l in legs_df.iterrows())
    warn = []
    if legs_df["spread_pct"].max() > 5: warn.append("One or more legs have a wide bid-ask spread (>5%) — fills will cost you.")
    if meta["days"] <= 1: warn.append("Expiry within a day: extreme time-decay/gamma risk.")
    return {"name": name, "legs": legs_df, "lots": lots, "qty": qty, "cash": float(-(legs_df.side * legs_df.premium).sum() * qty),
            "max_profit": max_profit, "max_loss": max_loss, "breakevens": be, "pop": pop,
            "delta": float((legs_df.side * legs_df.delta).sum() * qty), "theta": float((legs_df.side * legs_df.theta).sum() * qty),
            "vega": float((legs_df.side * legs_df.vega).sum() * qty), "charges": float(charges),
            "S": S, "pnl": P, "warnings": warn}


# ---------------- offline demo ----------------
def demo_chain(underlying="NIFTY", spot=24000.0, days=6.0, step=50.0, n=22, lot=75, seed=3):
    rng = np.random.default_rng(seed)
    T = days / 365
    atm = round(spot / step) * step
    ks = atm + step * np.arange(-n, n + 1)
    rows = {}
    for k in ks:
        m = math.log(k / spot)
        iv = 0.14 + 0.9 * m * m - 0.25 * m                        # smile with put skew
        c, p = bs_price(spot, k, T, iv, "CE"), bs_price(spot, k, T, iv, "PE")
        w_c, w_p = math.exp(-((k - spot * 1.02) / (spot * 0.02)) ** 2), math.exp(-((k - spot * 0.98) / (spot * 0.02)) ** 2)
        base = 2e5 + 1.5e6
        r = {}
        for tag, px, w in (("ce", c, w_c), ("pe", p, w_p)):
            oi = base * (0.15 + w) * rng.uniform(0.85, 1.15)
            r.update({f"{tag}_ltp": round(px, 2), f"{tag}_bid": round(px * 0.997, 2), f"{tag}_ask": round(px * 1.003, 2),
                      f"{tag}_oi": float(round(oi, -2)), f"{tag}_prev_oi": float(round(oi * rng.uniform(0.9, 1.08), -2)),
                      f"{tag}_vol": float(round(oi * rng.uniform(0.1, 0.5), -2))})
        rows[float(k)] = r
    ch = pd.DataFrame.from_dict(rows, orient="index")
    ch.index.name = "strike"
    ch = compute_greeks(ch, spot, T)
    meta = {"underlying": underlying, "expiry": (pd.Timestamp.today() + pd.Timedelta(days=days)).date(), "days": days,
            "spot": spot, "lot": lot, "step": step, "source": "demo"}
    fut = {"ltp": spot * 1.004, "prev_close": spot * 0.99, "oi": 1.2e7, "prev_oi": 1.1e7}
    return ch, meta, fut
