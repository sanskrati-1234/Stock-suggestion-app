"""Backtester with Indian costs (STT, stamp duty, exchange/SEBI fees, GST, DP charges), integer shares,
next-open fills, ATR stop/target/trailing stop, optional intraday square-off. Signals at close -> fill at next open."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class IndiaCosts:
    """Approximate NSE equity rates - verify against your broker's charge calculator and edit if needed."""
    segment: str = "delivery"             # delivery | intraday
    brokerage_per_order: float = 0.0      # flat ₹ per order (most discount brokers: 0 delivery, ₹20 intraday)
    brokerage_pct_cap: float = 0.0003     # intraday brokerage is min(flat, 0.03% of value)
    txn_pct: float = 0.0000297            # NSE transaction charge
    sebi_pct: float = 0.000001
    gst: float = 0.18                     # on brokerage + txn + SEBI
    stt_delivery: float = 0.001           # both sides
    stt_intraday_sell: float = 0.00025    # sell side only
    stamp_delivery_buy: float = 0.00015
    stamp_intraday_buy: float = 0.00003
    dp_charge_sell: float = 15.93         # per scrip on delivery sells
    slippage_bps: float = 5.0

    def charges(self, value: float, is_buy: bool) -> float:
        if self.segment == "delivery":
            stt, stamp = value * self.stt_delivery, (value * self.stamp_delivery_buy if is_buy else 0.0)
            brk, dp = self.brokerage_per_order, (0.0 if is_buy else self.dp_charge_sell)
        else:
            stt, stamp = (0.0 if is_buy else value * self.stt_intraday_sell), (value * self.stamp_intraday_buy if is_buy else 0.0)
            brk, dp = min(self.brokerage_per_order, value * self.brokerage_pct_cap), 0.0
        txn, sebi = value * self.txn_pct, value * self.sebi_pct
        return stt + stamp + brk + txn + sebi + (brk + txn + sebi) * self.gst + dp


@dataclass
class BTConfig:
    capital: float = 500_000
    risk_pct: float = 0.01
    sl_atr: float = 2.0
    tp_atr: float = 4.0
    trail_atr: float = 0.0               # 0 = off
    allow_short: bool = False            # in India only sensible for intraday / F&O
    max_alloc: float = 1.0
    exit_on_opposite: bool = True
    intraday: bool = False               # square off at the last bar of each session
    periods_per_year: int = 252
    costs: IndiaCosts = field(default_factory=IndiaCosts)


def run_backtest(df: pd.DataFrame, cfg: BTConfig = BTConfig()):
    o, h, l, c = (df[k].values for k in ("Open", "High", "Low", "Close"))
    sig, atr = df["signal"].values, df["atr"].values
    exit_short = df["exit_short"].values if "exit_short" in df else np.zeros(len(df), bool)
    # signal -1 also marks "exit long"; only a confirmed weak state (-1) may open a short
    can_short = (df["state"].values == -1) if "state" in df else np.ones(len(df), bool)
    can_short = can_short & cfg.allow_short
    n, slip = len(df), cfg.costs.slippage_bps / 1e4
    is_last = np.r_[df.index.date[1:] != df.index.date[:-1], True] if cfg.intraday else np.zeros(n, bool)
    equity, pos, trades = cfg.capital, None, []
    curve = np.full(n, np.nan)
    pending, pending_atr, exit_next = 0, np.nan, False

    def close_pos(i, price, reason):
        nonlocal equity, pos
        d = pos["dir"]
        px = price * (1 - d * slip)
        ch = cfg.costs.charges(px * pos["shares"], is_buy=(d == -1))
        gross = d * (px - pos["entry"]) * pos["shares"]
        equity += gross - ch
        pnl = gross - ch - pos["entry_ch"]
        trades.append({"entry_date": df.index[pos["i"]], "exit_date": df.index[i], "side": "LONG" if d == 1 else "SHORT",
                       "entry": pos["entry"], "exit": px, "shares": pos["shares"], "pnl": pnl,
                       "charges": ch + pos["entry_ch"], "ret_pct": d * (px / pos["entry"] - 1) * 100,
                       "net_ret_pct": pnl / (pos["entry"] * pos["shares"]) * 100,
                       "bars": i - pos["i"], "reason": reason, "equity_before": pos["eq0"]})
        pos = None

    for i in range(n):
        if pos and exit_next:
            close_pos(i, o[i], "signal")
        exit_next = False
        if pos is None and pending != 0 and np.isfinite(pending_atr) and pending_atr > 0:
            d = pending
            entry = o[i] * (1 + d * slip)
            sd = cfg.sl_atr * pending_atr
            shares = int(min(equity * cfg.risk_pct / sd, equity * cfg.max_alloc / entry))
            if shares >= 1:
                ch = cfg.costs.charges(entry * shares, is_buy=(d == 1))
                pos = {"dir": d, "entry": entry, "shares": shares, "i": i, "stop": entry - d * sd,
                       "tp": entry + d * cfg.tp_atr * pending_atr, "atr": pending_atr, "entry_ch": ch, "eq0": equity}
                equity -= ch
        pending = 0
        if pos:
            d = pos["dir"]
            if d == 1:
                if l[i] <= pos["stop"]: close_pos(i, min(o[i], pos["stop"]), "stop")
                elif h[i] >= pos["tp"]: close_pos(i, max(o[i], pos["tp"]), "target")
            else:
                if h[i] >= pos["stop"]: close_pos(i, max(o[i], pos["stop"]), "stop")
                elif l[i] <= pos["tp"]: close_pos(i, min(o[i], pos["tp"]), "target")
        if pos and cfg.trail_atr > 0:
            pos["stop"] = max(pos["stop"], h[i] - cfg.trail_atr * pos["atr"]) if pos["dir"] == 1 \
                else min(pos["stop"], l[i] + cfg.trail_atr * pos["atr"])
        if pos and is_last[i]:
            close_pos(i, c[i], "square-off")
        curve[i] = equity + (pos["dir"] * (c[i] - pos["entry"]) * pos["shares"] if pos else 0.0)
        s = sig[i]
        if is_last[i]:
            continue
        if pos:
            if pos["dir"] == -1 and exit_short[i]:            # state machine says the weakness is over -> cover
                exit_next = True
            elif cfg.exit_on_opposite and s == -pos["dir"]:
                exit_next = True
                if s == 1 or can_short[i]: pending, pending_atr = s, atr[i]
        elif s == 1 or (s == -1 and can_short[i]):
            pending, pending_atr = s, atr[i]
    if pos:
        close_pos(n - 1, c[-1], "end")
        curve[-1] = equity
    eq = pd.Series(curve, index=df.index, name="equity")
    bh = pd.Series(cfg.capital * c / c[0], index=df.index, name="buy_hold")
    tr = pd.DataFrame(trades)
    return eq, bh, tr, metrics(eq, bh, tr, cfg, n)


def _stats(curve, ppy):
    r = curve.pct_change().dropna()
    yrs = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-9)
    total = curve.iloc[-1] / curve.iloc[0] - 1
    dd = (curve / curve.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(ppy) if r.std() > 0 else 0.0
    dn = r[r < 0].std()
    cagr = ((1 + total) ** (1 / yrs) - 1) * 100 if total > -1 else -100.0
    return {"total_return_pct": total * 100, "cagr_pct": cagr, "max_drawdown_pct": dd * 100, "sharpe": sharpe,
            "sortino": r.mean() / dn * np.sqrt(ppy) if dn and dn > 0 else 0.0,
            "calmar": cagr / abs(dd * 100) if dd < 0 else 0.0}


def metrics(eq, bh, tr, cfg, n):
    m, b = _stats(eq, cfg.periods_per_year), _stats(bh, cfg.periods_per_year)
    m.update({"buyhold_return_pct": b["total_return_pct"], "buyhold_cagr_pct": b["cagr_pct"],
              "buyhold_max_dd_pct": b["max_drawdown_pct"], "buyhold_calmar": b["calmar"],
              "buyhold_sharpe": b["sharpe"], "trades": len(tr), "final_equity": float(eq.iloc[-1])})
    if len(tr):
        w, lo = tr[tr.pnl > 0], tr[tr.pnl <= 0]
        m.update({"win_rate_pct": len(w) / len(tr) * 100, "avg_trade_pct": tr.net_ret_pct.mean(),
                  "avg_win_pct": w.net_ret_pct.mean() if len(w) else 0.0,
                  "avg_loss_pct": lo.net_ret_pct.mean() if len(lo) else 0.0,
                  "profit_factor": w.pnl.sum() / abs(lo.pnl.sum()) if lo.pnl.sum() != 0 else float("inf"),
                  "exposure_pct": tr.bars.sum() / n * 100, "total_charges": tr.charges.sum()})
    else:
        m.update({k: 0 for k in ("win_rate_pct", "avg_trade_pct", "avg_win_pct", "avg_loss_pct",
                                 "profit_factor", "exposure_pct", "total_charges")})
    return m
