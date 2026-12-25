"""Proof layer: does the signal actually work on THIS stock? Evidence, stability across time, and Monte-Carlo stress."""
import numpy as np
import pandas as pd
from .backtest import run_backtest


def signal_evidence(df: pd.DataFrame, horizon: int = 10) -> dict:
    """Forward return after each *new* BUY/SELL signal, entered at the next open, vs. the average bar."""
    fwd = df["Close"].shift(-horizon) / df["Open"].shift(-1) - 1
    base = float(fwd.mean())
    out = {"horizon": horizon, "baseline_pct": base * 100}
    for name, s in (("buy", 1), ("sell", -1)):
        ev = df["signal"] == s            # signals are already one-per-event
        f = fwd[ev].dropna()
        hit = (f > 0).mean() if s == 1 else (f < 0).mean()
        out[name] = {"n": int(len(f)), "hit_pct": float(hit * 100) if len(f) else 0.0,
                     "avg_pct": float(f.mean() * 100) if len(f) else 0.0,
                     "edge_pct": float((f.mean() - base) * 100 * s) if len(f) else 0.0}
        out[name]["proven"] = bool(out[name]["n"] >= 10 and out[name]["hit_pct"] >= 55 and out[name]["edge_pct"] > 0)
    return out


def fold_backtests(df: pd.DataFrame, cfg, k: int = 4) -> pd.DataFrame:
    """Same rules on k consecutive time slices - a real edge should not live in only one period."""
    edges = np.linspace(0, len(df), k + 1, dtype=int)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sl = df.iloc[a:b]
        if len(sl) < 60: continue
        _, _, tr, m = run_backtest(sl, cfg)
        rows.append({"period": f"{sl.index[0].date()} → {sl.index[-1].date()}", "return_%": m["total_return_pct"],
                     "buy&hold_%": m["buyhold_return_pct"], "max_dd_%": m["max_drawdown_pct"], "trades": m["trades"]})
    return pd.DataFrame(rows)


def monte_carlo(trades: pd.DataFrame, n_paths: int = 3000, seed: int = 1):
    """Bootstrap the trade sequence to see how lucky/unlucky ordering could have been."""
    if trades is None or len(trades) < 10: return None
    fr = (trades["pnl"] / trades["equity_before"]).values
    rng = np.random.default_rng(seed)
    paths = np.cumprod(1 + rng.choice(fr, size=(n_paths, len(fr))), axis=1)
    dd = (paths / np.maximum.accumulate(paths, axis=1) - 1).min(axis=1)
    fin = paths[:, -1] - 1
    return {"median_return_pct": float(np.median(fin) * 100), "p5_return_pct": float(np.percentile(fin, 5) * 100),
            "p95_return_pct": float(np.percentile(fin, 95) * 100), "prob_loss_pct": float((fin < 0).mean() * 100),
            "bad_case_dd_pct": float(np.percentile(dd, 5) * 100)}


def reliability_report(m, ev, folds, mc):
    """Traffic-light checklist. Returns (rows, verdict_text, passes)."""
    rows = []

    def add(name, ok, warn, detail):
        rows.append({"check": name, "status": "pass" if ok else "warn" if warn else "fail", "detail": detail})
    t = m["trades"]
    add("Enough trades to judge", t >= 30, t >= 15, f"{t} trades (30+ is solid)")
    pf = m["profit_factor"]
    add("Profits beat losses after all costs", pf >= 1.3, pf >= 1.05, f"profit factor {pf:.2f} (1.3+ is good)")
    add("Better risk-adjusted than just holding", m["calmar"] > m["buyhold_calmar"] and m["trades"] > 0,
        m["max_drawdown_pct"] > m["buyhold_max_dd_pct"],
        f"return/drawdown {m['calmar']:.2f} vs {m['buyhold_calmar']:.2f} for buy & hold")
    if folds is not None and len(folds):
        pos = int((folds["return_%"] > 0).sum())
        add("Works in most time periods", pos >= max(3, len(folds) - 1) if len(folds) >= 4 else pos == len(folds),
            pos >= len(folds) / 2, f"{pos} of {len(folds)} periods were profitable")
    b = ev["buy"]
    add("Past BUY signals beat a random day", b["n"] >= 10 and b["hit_pct"] >= 52 and b["edge_pct"] > 0,
        b["n"] >= 10 and b["edge_pct"] > 0,
        f"{b['n']} signals, {b['hit_pct']:.0f}% profitable after {ev['horizon']} bars, edge {b['edge_pct']:+.1f}%")
    if mc:
        add("Survives bad luck (Monte Carlo)", mc["prob_loss_pct"] <= 25, mc["prob_loss_pct"] <= 40,
            f"{mc['prob_loss_pct']:.0f}% chance of ending in loss; bad-case drawdown {mc['bad_case_dd_pct']:.0f}%")
    passes = sum(r["status"] == "pass" for r in rows)
    fails = sum(r["status"] == "fail" for r in rows)
    if passes >= len(rows) - 1 and fails == 0:
        v = "Strong evidence: this approach has held up on this stock. Still paper-trade first."
    elif passes >= len(rows) / 2 and fails <= 1:
        v = "Mixed evidence: use as one input, with smaller position sizes."
    else:
        v = "Weak evidence: don't rely on signals for this stock/timeframe."
    return rows, v, passes
