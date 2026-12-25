import hmac
import inspect
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


def _reload_changed_modules():
    """Hosts such as Streamlit Cloud update files without restarting Python, which leaves old trader modules in memory."""
    version = max(p.stat().st_mtime_ns for p in (Path(__file__).parent / "trader").glob("*.py"))
    if getattr(sys, "_stocksense_version", None) != version:
        for name in [m for m in list(sys.modules) if m == "trader" or m.startswith("trader.")]:
            sys.modules.pop(name, None)
        st.cache_data.clear()
        sys._stocksense_version = version


_reload_changed_modules()

from trader import alerts, data as D, fno, fno_view, india as IN, kite_provider as KP, scan as SC, store, styles as ST
from trader.backtest import BTConfig, IndiaCosts, run_backtest
from trader.evidence import fold_backtests, monte_carlo, reliability_report, signal_evidence
from trader.news import event_flags, fetch_news, news_sentiment
from trader.signals import (HUMAN, SignalConfig, build_signals, combine_with_news, explain, gate_report,
                            plain_summary, verdict_class, verdict_row)
from trader.ui import CSS, checklist, chip, hero_html, range_bar

st.set_page_config(page_title="StockSense India", page_icon="🇮🇳", layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def _stretch(fn):
    return {"use_container_width": True} if "use_container_width" in inspect.signature(fn).parameters else {"width": "stretch"}


def show_fig(fig, **kw): st.plotly_chart(fig, **_stretch(st.plotly_chart), **kw)
def show_df(df, **kw): st.dataframe(df, hide_index=True, **_stretch(st.dataframe), **kw)


PRESETS = {
    "Swing trading · daily": dict(interval="1d", period="5y", scan_period="2y", ppy=252, intraday=False, hz=10),
    "Positional · weekly": dict(interval="1wk", period="10y", scan_period="10y", ppy=52, intraday=False, hz=4),
    "Intraday · 1 hour": dict(interval="1h", period="1y", scan_period="1y", ppy=252 * 7, intraday=True, hz=8),
    "Intraday · 15 minutes": dict(interval="15m", period="60d", scan_period="60d", ppy=252 * 25, intraday=True, hz=16),
}
# (score threshold, quality checks allowed to fail, confirmation bars)
STRICT = {"Aggressive (more signals)": (0.20, 2, 1), "Balanced": (0.30, 1, 2), "High-probability (fewest signals)": (0.30, 0, 2)}

def _secret(name):
    try:
        return st.secrets.get(name) or os.getenv(name, "")
    except Exception:
        return os.getenv(name, "")


def _private_input(label, name):
    """Input for a credential. A value saved on the server is used but never sent to the browser."""
    saved = _secret(name)
    typed = st.text_input(label, type="password", placeholder="Saved on server" if saved else "")
    return typed.strip() or saved


def require_password():
    """Optional login: set APP_PASSWORD (secret or environment variable) to lock the whole app."""
    expected = str(_secret("APP_PASSWORD") or "")
    if not expected or st.session_state.get("authed"): return
    st.title("StockSense India")
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Open")
    if submitted:
        if hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state["authed"] = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


require_password()


def kite_connect_ui():
    """Zerodha login inside the sidebar. Returns True when a verified session exists. Read-only: no orders are ever placed."""
    api_key = _private_input("Kite API key", "KITE_API_KEY")
    api_secret = _private_input("Kite API secret", "KITE_API_SECRET")
    token = st.session_state.get("kite_token") or _secret("KITE_ACCESS_TOKEN")
    rt = None
    try:
        rt = st.query_params.get("request_token")      # auto-capture when the app URL is your Kite redirect URL
    except Exception:
        pass

    def connect(request_token):
        try:
            tok, name = KP.exchange_token(api_key, api_secret, request_token)
            st.session_state["kite_token"], st.session_state["kite_name"] = tok, name
            try: st.query_params.clear()
            except Exception: pass
        except Exception as e:
            st.error(f"Could not connect: {e}"); return
        st.rerun()

    if not token and api_key:
        if rt and api_secret: connect(rt)
        st.markdown(f"**1.** [Log in to Zerodha]({KP.login_url(api_key)})")
        pasted = st.text_input("**2.** Paste the redirected URL (or the request_token)")
        if st.button("Connect to Kite") and pasted and api_secret: connect(pasted)
    if api_key and token:
        KP.configure(api_key, token)
        if st.session_state.get("kite_verified") != token:
            try:
                st.session_state["kite_name"] = KP.verify()
                st.session_state["kite_verified"] = token
            except Exception as e:
                st.error(f"{e}"); st.session_state.pop("kite_token", None); return False
        st.success(f"Connected: {st.session_state.get('kite_name', '')}")
        st.caption("Tokens expire every morning (~6 AM IST) — just reconnect.")
        return True
    return False


# ============================== sidebar ==============================
with st.sidebar:
    st.markdown('<div class="brand">StockSense India</div><div class="sub">NSE · BSE · signals you can verify</div>',
                unsafe_allow_html=True)
    universe = st.selectbox("Stock list", list(IN.UNIVERSES) + ["My own list"])
    if universe == "My own list":
        own = st.text_area("Symbols (comma separated)", "RELIANCE, TCS, HDFCBANK, IRCTC, ZOMATO")
        names = [s.strip().upper() for s in own.replace("\n", ",").split(",") if s.strip()]
    else:
        names = IN.UNIVERSES[universe]
    preset_name = st.selectbox("Trading style", list(PRESETS))
    P = PRESETS[preset_name]
    strict = st.radio("Signal strictness", list(STRICT), index=1,
                      help="High-probability = a BUY needs EVERY quality check to pass, confirmed on 2 completed candles. Far fewer signals, each better filtered.")
    capital = st.number_input("My trading capital (₹)", 10_000, 100_000_000, 500_000, 10_000)
    risk = st.slider("Risk per trade (% of capital)", 0.25, 3.0, 1.0, 0.25) / 100
    pro = st.toggle("Pro view (all controls)", False)
    complete_only = st.checkbox("Use completed candles only", True,
                                help="Ignores the half-formed candle while the market is open, so signals don't flip-flop.")
    demo = st.checkbox("Demo data (offline, synthetic)", False)
    compact = st.checkbox("📱 Compact chart", False)
    src_choice = st.radio("Price data", ["Yahoo (free, ~15 min delay)", "Zerodha Kite (real-time)"], index=0)
    kite_ok = False
    if src_choice.startswith("Zerodha") and not demo:
        with st.expander("🔌 Zerodha Kite connection", expanded=True):
            kite_ok = kite_connect_ui()

    W = SignalConfig()
    sl, tp, trail, shorts, brokerage = 2.0, 4.0, 0.0, False, (20.0 if P["intraday"] else 0.0)
    pivot_n, tol, touches, mkt_filter, slip = W.pivot_n, W.zone_tol_atr, W.zone_min_touches, True, 5.0
    if pro:
        with st.expander("Signal weights"):
            W.w_trend = st.slider("Trend", 0.0, 1.0, W.w_trend, 0.01)
            W.w_mtf = st.slider("Higher timeframe", 0.0, 1.0, W.w_mtf, 0.01)
            W.w_momentum = st.slider("Momentum", 0.0, 1.0, W.w_momentum, 0.01)
            W.w_volume = st.slider("Volume", 0.0, 1.0, W.w_volume, 0.01)
            W.w_price_action = st.slider("Candlesticks", 0.0, 1.0, W.w_price_action, 0.01)
            W.w_zones = st.slider("Support/resistance", 0.0, 1.0, W.w_zones, 0.01)
            W.w_relstr = st.slider("Strength vs Nifty", 0.0, 1.0, W.w_relstr, 0.01)
            W.w_news = st.slider("News (live only)", 0.0, 1.0, W.w_news, 0.01)
            mkt_filter = st.checkbox("Block BUYs when Nifty < 200-EMA", True)
        with st.expander("Zones"):
            pivot_n = st.slider("Swing window (bars)", 2, 15, pivot_n)
            tol = st.slider("Zone width (× ATR)", 0.2, 1.5, tol, 0.1)
            touches = st.slider("Min touches", 2, 5, touches)
        with st.expander("Trade rules & costs"):
            sl = st.slider("Stop-loss (× ATR)", 0.5, 6.0, sl, 0.5)
            tp = st.slider("Target (× ATR)", 0.5, 12.0, tp, 0.5)
            trail = st.slider("Trailing stop (× ATR, 0 = off)", 0.0, 6.0, 0.0, 0.5)
            if P["intraday"]: shorts = st.checkbox("Allow intraday short selling", False)
            brokerage = st.number_input("Brokerage per order (₹)", 0.0, 100.0, brokerage)
            slip = st.number_input("Slippage (bps per side)", 0.0, 50.0, slip)
    with st.expander("🔔 Telegram alerts"):
        tg_token = _private_input("Bot token", "TELEGRAM_TOKEN")
        tg_chat = _private_input("Chat ID", "TELEGRAM_CHAT_ID")
    log_news_on = st.checkbox("Save headlines to my journal", False)
    log_fno_on = st.checkbox("Record F&O snapshots (builds IV-rank history)", True)

th, miss_ok, confirm = STRICT[strict]
if P["interval"] == "1wk": confirm = 1
cfg = SignalConfig(**{**asdict(W), "buy_th": th, "sell_th": -th, "market_filter": mkt_filter,
                      "max_missing": miss_ok, "confirm_bars": confirm,
                      "pivot_n": pivot_n, "zone_tol_atr": tol, "zone_min_touches": touches})
CFG_KEY = tuple(sorted(asdict(cfg).items()))
bt_cfg = BTConfig(capital=capital, risk_pct=risk, sl_atr=sl, tp_atr=tp, trail_atr=trail, allow_short=shorts,
                  intraday=P["intraday"], periods_per_year=P["ppy"],
                  costs=IndiaCosts(segment="intraday" if P["intraday"] else "delivery",
                                   brokerage_per_order=brokerage, slippage_bps=slip))
long_only = not shorts
SRC = ("kite", str(st.session_state.get("kite_verified", ""))[-6:]) if kite_ok else ("yahoo",)


# ============================== cached data ==============================
@st.cache_data(ttl=300, show_spinner=False)
def get_df(sym, interval, period, demo, complete_only, src):
    if demo:
        df = D.demo_frame(sym, interval); df.attrs["source"] = "Demo"
    elif src[0] == "kite":
        df = KP.loader_with_fallback(sym, period, interval)
    else:
        df = D.load(sym, period, interval); df.attrs["source"] = "Yahoo Finance"
    source = df.attrs.get("source", "")
    if complete_only and not demo: df = IN.drop_incomplete(df, interval)
    df.attrs["source"] = source
    return df


@st.cache_data(ttl=300, show_spinner="Crunching signals…")
def analyze(sym, interval, period, demo, complete_only, cfg_key, src):
    raw = get_df(sym, interval, period, demo, complete_only, src)
    bench = None if sym == IN.BENCH else get_df(IN.BENCH, interval, period, demo, complete_only, src)["Close"]
    res = build_signals(raw, SignalConfig(**dict(cfg_key)), bench=bench, interval=interval)
    res.attrs["source"] = raw.attrs.get("source", "")
    return res


@st.cache_data(ttl=600, show_spinner=False)
def get_news(sym, name):
    items = fetch_news(sym, name)
    return items, news_sentiment(items), event_flags(items)


@st.cache_data(ttl=86400, show_spinner=False)
def get_info(sym): return D.snapshot(sym)


@st.cache_data(ttl=120, show_spinner=False)
def get_quotes(demo):
    out = {}
    for n, sy in IN.INDICES.items():
        try:
            df = D.demo_frame(sy) if demo else D.load(sy, "5d", "1d", retries=0)
            out[n] = (float(df.Close.iloc[-1]), float((df.Close.iloc[-1] / df.Close.iloc[-2] - 1) * 100))
        except Exception:
            out[n] = None
    return out


@st.cache_data(ttl=5, show_spinner=False)
def kite_index_quotes(src):
    return KP.index_quotes()


def index_strip():
    if kite_ok:
        try: return kite_index_quotes(SRC)
        except Exception: pass
    return get_quotes(demo)


@st.cache_data(ttl=600, show_spinner="Scanning the market…")
def run_scan(symbols, interval, period, demo, complete_only, news, cfg_key, long_only, src, _loader=None):
    return SC.scan(list(symbols), SignalConfig(**dict(cfg_key)), interval, period, demo, complete_only, news,
                   long_only=long_only, loader=_loader)


# ============================== chart ==============================
def make_chart(df, trades=None, n_bars=260, n_zones=6, compact=False):
    d = df.iloc[-n_bars:]
    rows = 2 if compact else 4
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.75, 0.25] if compact else [0.55, 0.15, 0.15, 0.15])
    fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price",
                                 increasing_line_color="#00d09c", decreasing_line_color="#ff5252"), 1, 1)
    for col, color in (("ema20", "#ffb020"), ("ema50", "#5b8cff"), ("ema200", "#b074ff")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col.upper(), line=dict(width=1.2, color=color)), 1, 1)
    last = d.Close.iloc[-1]
    for z in sorted(df.attrs.get("zones", []), key=lambda z: abs(z.level - last))[:n_zones]:
        fig.add_hrect(y0=z.low, y1=z.high, line_width=0, row=1, col=1,
                      fillcolor="rgba(0,208,156,.16)" if z.kind == "support" else "rgba(255,82,82,.16)")
    if trades is None or len(trades) == 0:
        b, s = d[d.signal == 1], d[d.signal == -1]            # one marker per real signal event
        fig.add_trace(go.Scatter(x=b.index, y=b.Low * 0.99, mode="markers", name="Buy",
                                 marker=dict(symbol="triangle-up", size=11, color="#00d09c")), 1, 1)
        fig.add_trace(go.Scatter(x=s.index, y=s.High * 1.01, mode="markers", name="Avoid/Exit",
                                 marker=dict(symbol="triangle-down", size=11, color="#ff5252")), 1, 1)
    else:
        t = trades[trades.entry_date >= d.index[0]]
        fig.add_trace(go.Scatter(x=t.entry_date, y=t.entry, mode="markers", name="Entry",
                                 marker=dict(symbol="triangle-up", size=11, color="#00d09c")), 1, 1)
        fig.add_trace(go.Scatter(x=t.exit_date, y=t.exit, mode="markers", name="Exit",
                                 marker=dict(symbol="x", size=9, color="#ffb020")), 1, 1)
    fig.add_trace(go.Bar(x=d.index, y=d.Volume, name="Volume",
                         marker_color=np.where(d.Close >= d.Open, "#00d09c55", "#ff525255")), 2, 1)
    if not compact:
        fig.add_trace(go.Scatter(x=d.index, y=d.rsi, name="RSI", line=dict(color="#5b8cff")), 3, 1)
        fig.add_hline(y=70, line_dash="dot", line_color="#555", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#555", row=3, col=1)
        fig.add_trace(go.Bar(x=d.index, y=d.macd_hist, name="MACD hist", marker_color="#8b98a5"), 4, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d.macd, name="MACD", line=dict(color="#5b8cff", width=1)), 4, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d.macd_sig, name="Signal", line=dict(color="#ffb020", width=1)), 4, 1)
    # skip non-trading time so intraday / holiday gaps don't show as blanks
    if d.index.tz is not None or P["intraday"]:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] + (
            [dict(bounds=[15.5, 9.25], pattern="hour")] if P["intraday"] else []))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=460 if compact else 780, xaxis_rangeslider_visible=False,
                      margin=dict(l=6, r=6, t=8, b=6), legend=dict(orientation="h", y=1.03, font=dict(size=10)))
    return fig


# ============================== header ==============================
status, is_open = IN.market_status()
h1, h2 = st.columns([3, 2])
h1.markdown('<div class="brand">🇮🇳 StockSense India</div><div class="sub">Signals built from trend, price action, '
            'volume, support/resistance, Nifty strength and news — with proof you can check.</div>', unsafe_allow_html=True)
h2.markdown(chip(("🟢 " if is_open else "🔴 ") + status, "green" if is_open else "red") +
            chip(datetime.now(IN.IST).strftime("%d %b %Y, %H:%M IST")) + (chip("DEMO DATA", "amber") if demo else ""),
            unsafe_allow_html=True)
q = index_strip()
for col, (n, v) in zip(st.columns(4), q.items()):
    if v: col.metric(n, f"{v[0]:,.2f}", f"{v[1]:+.2f}%", delta_color="inverse" if n == "India VIX" else "normal")
    else: col.metric(n, "—")

tab_sig, tab_a, tab_s, tab_f, tab_b, tab_j, tab_g = st.tabs(["🎯 Buy / Sell", "📊 Analyse", "🔎 Market scanner", "🧮 F&O", "🧪 Backtest & proof", "📒 Journal", "ℹ️ Guide"])


# ---------------- F&O data wrappers (Kite live, or synthetic demo) ----------------
DEMO_FNO = {"NIFTY": (24000.0, 50.0, 75), "BANKNIFTY": (52000.0, 100.0, 30), "FINNIFTY": (23500.0, 50.0, 65),
            "RELIANCE": (1500.0, 10.0, 500), "TCS": (3900.0, 20.0, 175), "HDFCBANK": (1700.0, 10.0, 550), "INFY": (1850.0, 10.0, 400)}


@st.cache_data(ttl=3600, show_spinner=False)
def fno_names(src, demo):
    return list(DEMO_FNO) if demo else KP.fno_underlyings()


@st.cache_data(ttl=3600, show_spinner=False)
def fno_expiries(name, src, demo):
    if demo:
        from datetime import date, timedelta
        return [date.today() + timedelta(days=d) for d in (2, 6, 13)]
    return KP.expiries(name)


@st.cache_data(ttl=8, show_spinner="Loading option chain…")
def fno_chain(name, expiry, n, src, demo):
    if demo:
        from datetime import date
        spot, step, lot = DEMO_FNO.get(name, (1500.0, 10.0, 500))
        days = max((expiry - date.today()).days, 0.5)
        ch, meta, fut = fno.demo_chain(name, spot, days, step, n=n, lot=lot)
        meta["expiry"] = expiry
        return ch, meta, fut
    ch, meta = KP.fetch_chain(name, expiry, n_strikes=n)
    try: fut = KP.fetch_future(name)
    except Exception: fut = None
    return ch, meta, fut


@st.cache_data(ttl=3600, show_spinner=False)
def fno_vix(src, demo):
    try:
        return get_df("^INDIAVIX", "1d", "1y", demo, False, src)["Close"]
    except Exception:
        return None


def fno_tech(name):
    sym = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}.get(name)
    if sym is None and name not in ("FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"): sym = f"{name}.NS"
    if not sym: return None
    try:
        df = analyze(sym, "1d", "5y", demo, complete_only, CFG_KEY, SRC)
        sc = float(df.score.iloc[-1])
        return {"verdict": verdict_row(df.iloc[-1], cfg, True), "conf": explain(df, cfg)["confidence"], "score": sc}
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner="Scanning futures…")
def fno_buildup(names, src, demo):
    if demo:
        rng = np.random.default_rng(len(names))
        out = []
        for n in names:
            pc, oc = rng.normal(0, 1.5), rng.normal(0, 6)
            out.append({"name": n, "ltp": 1000 * (1 + rng.random()), "lot": 500, "oi": 1e6,
                        **fno.futures_view(100 * (1 + pc / 100), 100, 1000 * (1 + oc / 100), 1000, 100, 10)})
        return out
    return KP.futures_buildup_scan(list(names))


def render_fno():
    universe_names = list(names)
    avail = set(fno_names(SRC, demo)) if (kite_ok or demo) else set()   # no chain data without Kite/demo
    ctx = dict(kite_ok=kite_ok, demo=demo, capital=capital, risk=risk, show_fig=show_fig, show_df=show_df,
               names=lambda: fno_names(SRC, demo), expiries=lambda n: fno_expiries(n, SRC, demo),
               chain=lambda n, e, k: fno_chain(n, e, k, SRC, demo), vix=lambda: fno_vix(SRC, demo), tech=fno_tech,
               log_snap=log_fno_on,
               scan_names=lambda: [n for n in universe_names if n in avail][:60],
               buildup=lambda ns: fno_buildup(ns, SRC, demo))
    fno_view.render(st, ctx)


def live_panel(sym, signal_close, atr, vclass):
    """Real-time overlay (refreshes every 5s while the market is open). Signals still use COMPLETED candles."""
    try:
        qd = KP.quotes([sym]).get(sym)
    except Exception as e:
        st.caption(f"Live quote unavailable: {e}"); return
    if not qd or not qd["ltp"]:
        st.caption("Live quote not available for this symbol."); return
    c = st.columns(4)
    c[0].metric("Live price", IN.fmt_inr(qd["ltp"]), f"{qd['change_pct']:+.2f}%" if qd["change_pct"] == qd["change_pct"] else None)
    c[1].metric("Today's range", f"{IN.fmt_inr(qd['low'], 1)} – {IN.fmt_inr(qd['high'], 1)}" if qd["low"] else "—")
    c[2].metric("Bid-ask spread", f"{qd['spread_pct']:.2f}%" if qd["spread_pct"] == qd["spread_pct"] else "—",
                help="Wider spreads = costlier entries/exits. Above ~0.3% means illiquid.")
    c[3].metric("Order-book pressure", f"{qd['imbalance']:+.0%}", help="Pending buy vs sell quantity. Noisy; use as a tie-breaker only.")
    ch = []
    up, lo = qd.get("upper_circuit"), qd.get("lower_circuit")
    if up and qd["ltp"] >= up * 0.995: ch.append(chip("⚠ At/near UPPER circuit — may be hard to buy", "amber"))
    if lo and qd["ltp"] <= lo * 1.005: ch.append(chip("⚠ At/near LOWER circuit — may be hard to sell", "red"))
    if up and lo: ch.append(chip(f"Circuit band {IN.fmt_inr(lo, 1)} – {IN.fmt_inr(up, 1)}"))
    moved = (qd["ltp"] - signal_close) / atr if atr else 0
    ch.append(chip(f"{moved:+.1f} ATR since signal candle"))
    st.markdown("".join(ch) + chip("updated " + datetime.now(IN.IST).strftime("%H:%M:%S")), unsafe_allow_html=True)
    if vclass == "buy" and moved > 0.5:
        st.warning(f"Price has already run {moved:.1f} ATR above the signal candle. Chasing worsens your reward:risk — "
                   f"consider waiting for a pullback toward {IN.fmt_inr(IN.tick(signal_close))}.")


# ============================== BUY / SELL BY TRADING STYLE ==============================
ACTION_LOOK = {"BUY": ("buy", "green"), "SELL": ("sell", "red"), "EXIT": ("sell", "red"), "HOLD": ("hold", "amber")}


@st.cache_data(ttl=300, show_spinner=False)
def style_chain_view(name, src, demo):
    """Bias and strategy ideas from the option chain nearest to expiry (skips an expiry due today or tomorrow)."""
    if name not in fno_names(src, demo): return None
    exps = fno_expiries(name, src, demo)
    if not exps: return None
    exp = next((e for e in exps if (e - datetime.now(IN.IST).date()).days >= 2), exps[-1])
    ch, meta, fut = fno_chain(name, exp, 20, src, demo)
    fv = fno.futures_view(fut["ltp"], fut["prev_close"], fut["oi"], fut.get("prev_oi", np.nan), meta["spot"], meta["days"]) if fut else None
    return {**fno.derivatives_view(fno.chain_stats(ch, meta), meta, fv), "expiry": exp}


@st.cache_data(ttl=300, show_spinner=False)
def style_signal(name, key, demo, complete_only, cfg_key, src, use_chain):
    stl = ST.STYLES[key]
    c = ST.config_for(stl, SignalConfig(**dict(cfg_key)))
    df = analyze(ST.symbol(name), stl.interval, stl.period, demo, complete_only, tuple(sorted(asdict(c).items())), src)
    view = None
    if use_chain:
        try: view = style_chain_view(name, src, demo)
        except Exception: view = None
    d = ST.decide(df, key, c, chain_view=view)
    return d, {s: {k: v for k, v in ST.evidence(df, key, s).items() if k != "rets"} for s in (1, -1)}, view


@st.cache_data(ttl=600, show_spinner="Checking every stock…")
def style_scan(names_, key, demo, complete_only, cfg_key, src, _loader=None):
    return ST.scan(names_, key, SignalConfig(**dict(cfg_key)), demo, complete_only, loader=_loader)


def style_card(name, key):
    stl = ST.STYLES[key]
    title = f"{ST.ICONS[key]} {stl.label}"
    use_chain = key == "fno" and (kite_ok or demo)
    try:
        d, ev, view = style_signal(name, key, demo, complete_only, CFG_KEY, SRC, use_chain)
    except Exception as e:
        st.markdown(f'<div class="hero"><div class="left"><div class="sym">{title}</div></div></div>', unsafe_allow_html=True)
        st.caption(f"Could not load this signal: {e}"); return
    look, tone = ACTION_LOOK.get(d["action"], ("", ""))
    lines = [d["why"]]
    if d["note"]: lines.append(f"<b>{d['note']}</b>")
    if d["stop"] == d["stop"]:
        verb = "Buy" if d["side"] == 1 else "Sell"
        lines.append(f"{verb} near <b>{IN.fmt_inr(IN.tick(d['price']))}</b> · stop-loss <b>{IN.fmt_inr(d['stop'])}</b> · target <b>{IN.fmt_inr(d['target'])}</b>")
        if key == "fno":
            idea = fno.suggest("Bullish" if d["side"] == 1 else "Bearish", None, 7)[0][0]
            lines.append(f"Levels are for the stock or index price, not the option premium. Limited-loss idea: <b>{idea}</b> (build it in the F&O tab).")
    st.markdown(f'<div class="hero {look}"><div class="left"><div class="sym">{title}</div><div class="verdict">{d["action"]}</div>'
                f'<div class="sub">{stl.candle} candles · hold {stl.hold_txt}</div></div>'
                f'<div class="right">{"<br>".join(lines)}</div></div>', unsafe_allow_html=True)
    chips = [chip(f"score {d['score']:+.2f}", tone)]
    if d["age"] is not None: chips.append(chip(f"last change {d['age']} candle(s) ago"))
    side = d["side"] or 1
    e = ev[side]
    word = "BUYs" if side == 1 else "SELLs"
    chips.append(chip(f"{e['n']} past {word}: {e['hit']:.0f}% right after {stl.horizon_txt}, average {e['avg']:+.2f}%",
                      "green" if e["n"] >= 10 and e["hit"] >= 55 and e["avg"] > max(e["base"], 0) else "amber")
                 if e["n"] else chip(f"No past {word} on this stock to judge by", "amber"))
    if key == "fno" and not use_chain: chips.append(chip("Price chart only: connect Kite for option data", "amber"))
    st.markdown("".join(chips), unsafe_allow_html=True)


def render_styles():
    st.caption("One stock, four separate answers. BUY or SELL appears only when a new trade is valid now. "
               "Fewer or more signals: change *Signal strictness* in the sidebar.")
    pick = st.selectbox("Stock or index", list(names) + [n for n in ST.INDEX_SYMBOLS if n not in names], key="style_pick")
    left, right = st.columns(2)
    for i, key in enumerate(ST.STYLES):
        with (left if i % 2 == 0 else right): style_card(pick, key)
    st.warning("**Use SELL signals with care.** Tested on 49 Nifty stocks (data to Dec 2026, Balanced setting): after a daily SELL, prices "
               "were *higher* more often than lower, so short trades lost money on average. Intraday trades in both directions lost money after charges. "
               "BUY signals did about as well as buying on any ordinary day. Paper-trade first and always use the stop-loss.")
    st.caption("The past results on each card are for this stock and before charges.")

    st.markdown("#### Find BUY and SELL signals across your list")
    c1, c2 = st.columns([2, 1])
    labels = {f"{ST.ICONS[k]} {v.label}": k for k, v in ST.STYLES.items()}
    key = labels[c1.radio("Trading style", list(labels), horizontal=True, key="style_scan_pick")]
    if c2.button(f"Check {len(names)} stocks", type="primary"):
        st.session_state["style_scan"] = (key, style_scan(tuple(names), key, demo, complete_only, CFG_KEY, SRC,
                                                          _loader=KP.loader_with_fallback if kite_ok else None))
    skey, rows = st.session_state.get("style_scan", (None, None))
    if skey != key: st.caption("Press the button to check every stock for this style."); return
    ok = [r for r in rows if r["action"] != "NO DATA"]
    counts = {a: sum(r["action"] == a for r in ok) for a in ("BUY", "SELL", "EXIT", "HOLD", "WAIT")}
    st.markdown("".join(chip(f"{a}: {n}", ACTION_LOOK.get(a, ("", ""))[1]) for a, n in counts.items()), unsafe_allow_html=True)
    note = next((r["note"] for r in ok if r["note"]), "")
    if note: st.warning(note)
    live = [r for r in ok if r["action"] in ("BUY", "SELL", "EXIT")]
    if not live: st.info("No new BUY or SELL for this style right now. That is normal; waiting is also a position.")
    else:
        live.sort(key=lambda r: (["BUY", "SELL", "EXIT"].index(r["action"]), -abs(r["score"])))
        blank = lambda x: round(x, 2) if x == x else None
        show_df(pd.DataFrame([{"Stock": r["name"], "Signal": r["action"], "Price ₹": round(r["price"], 2), "Stop-loss ₹": blank(r["stop"]),
                               "Target ₹": blank(r["target"]), "Score": round(r["score"], 2), "Started (candles ago)": r["age"]} for r in live]))
    if skey == "fno": st.caption("This list uses the price chart only. Not every stock has F&O contracts, so check in your broker's app first.")
    bad = [r["name"] for r in rows if r["action"] == "NO DATA"]
    if bad: st.caption("Skipped (no data): " + ", ".join(bad))


# ============================== ANALYSE ==============================
def render_analyse():
    c1, c2 = st.columns([2, 1])
    pick = c1.selectbox("Choose a stock", names)
    typed = c2.text_input("…or type any NSE/BSE symbol", placeholder="IRCTC · NSE:ZOMATO · 500325")
    sym = IN.normalize_symbol(typed or pick)
    try:
        df = analyze(sym, P["interval"], P["period"], demo, complete_only, CFG_KEY, SRC)
    except Exception as e:
        st.error(f"{e}"); return
    r = df.iloc[-1]
    info = {} if demo else get_info(sym)
    items, ns, flags = ([], 0.0, []) if demo else get_news(sym, info.get("name"))
    if items and log_news_on: store.log_news(sym, items)
    tech = float(df.score.iloc[-1])
    final = combine_with_news(tech, ns, cfg, df.attrs["wsum"]) if items else tech
    verdict = verdict_row(r, cfg, long_only, ns if items else 0.0)
    vclass = verdict_class(verdict)
    ex = explain(df, cfg)
    if items: ex["contrib"]["news"] = cfg.w_news * ns / (df.attrs["wsum"] + cfg.w_news)
    sup, res = r.sup_level, r.res_level
    res_txt = (f"Nearest resistance: {IN.fmt_inr(res)}. " if res == res else "") + \
              (f"Nearest support: {IN.fmt_inr(sup)}." if sup == sup else "")
    summary = plain_summary(IN.short(sym), verdict, ex, res_txt=res_txt)
    gates = gate_report(df)
    age = int(r.age) if r.age == r.age else None
    prev = df.Close.iloc[-2]
    st.markdown(hero_html(IN.short(sym), info.get("name") or "", IN.fmt_inr(r.Close), (r.Close / prev - 1) * 100,
                          verdict, vclass, f"Confidence: <b>{ex['confidence']}</b> · {ex['agree']} of {ex['total']} factors agree · "
                          f"score {final:+.2f}", summary), unsafe_allow_html=True)

    src_name = df.attrs.get("source", "")
    ok, msgs = D.quality_report(df, P["interval"], sym.startswith("^"), unadjusted=src_name == "Zerodha Kite")
    st.markdown(chip("✓ Data health OK", "green") if ok else "".join(chip("⚠ " + m, "amber") for m in msgs), unsafe_allow_html=True)
    live_chip = chip("● LIVE · Zerodha Kite", "green") if src_name == "Zerodha Kite" else chip(src_name or "Yahoo Finance")
    if kite_ok and src_name != "Zerodha Kite": live_chip += chip("Kite unavailable for this symbol → Yahoo", "amber")
    if kite_ok and KP.auth_failed(): live_chip += chip("Kite session expired — reconnect in sidebar", "red")
    chips = [live_chip] + ([chip(f"Nifty {'above' if r.mkt_ok else 'BELOW'} 200-EMA", "green" if r.mkt_ok else "red")] if df.attrs["has_bench"] else [])
    if q.get("India VIX"): chips.append(chip(f"India VIX {q['India VIX'][0]:.1f}", "amber" if q["India VIX"][0] > 18 else ""))
    if info.get("sector"): chips.append(chip(info["sector"]))
    if info.get("mcap"): chips.append(chip("Mkt cap " + IN.fmt_cr(info["mcap"])))
    if info.get("pe"): chips.append(chip(f"P/E {info['pe']:.1f}"))
    chips += [chip("📰 " + f, "amber") for f in flags]
    if vclass == "buy" and age is not None:
        chips.append(chip(f"Signal {age} bar(s) old — fresh" if age <= 2 else f"Signal {age} bars old — late, prefer a pullback", "green" if age <= 2 else "amber"))
    st.markdown("".join(chips), unsafe_allow_html=True)
    if kite_ok and not sym.startswith("^"):
        runner = st.fragment(run_every=5 if is_open else None)(live_panel) if hasattr(st, "fragment") else live_panel
        runner(sym, float(r.Close), float(r.atr), vclass)

    left, right = st.columns([5, 3])
    with left:
        show_fig(make_chart(df, compact=compact))
    with right:
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=final * 100, number=dict(font=dict(size=34)),
                                       gauge=dict(axis=dict(range=[-100, 100]), bar=dict(color="#e6edf3", thickness=.22),
                                                  steps=[dict(range=[-100, -th * 100], color="rgba(255,82,82,.45)"),
                                                         dict(range=[-th * 100, th * 100], color="rgba(255,176,32,.25)"),
                                                         dict(range=[th * 100, 100], color="rgba(0,208,156,.45)")])))
        gauge.update_layout(height=190, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf3"))
        show_fig(gauge)
        hi, lo = (df.High.tail(252).max(), df.Low.tail(252).min()) if P["interval"] == "1d" else (df.High.max(), df.Low.min())
        st.markdown(range_bar(lo, hi, r.Close, IN.fmt_inr(lo), IN.fmt_inr(hi),
                              "52-week range" if P["interval"] == "1d" else "Range in view"), unsafe_allow_html=True)
        st.caption(f"Typical daily-bar swing (ATR): {IN.fmt_inr(r.atr)} · {r.atr / r.Close * 100:.1f}% of price")
        cs = pd.Series({HUMAN[k]: v for k, v in ex["contrib"].items()}).sort_values()
        bar = go.Figure(go.Bar(x=cs.values, y=cs.index, orientation="h",
                               marker_color=np.where(cs.values >= 0, "#00d09c", "#ff5252")))
        bar.update_layout(height=270, margin=dict(l=0, r=10, t=24, b=0), title=dict(text="What is driving the score", font=dict(size=13)),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", template="plotly_dark")
        show_fig(bar)

    st.markdown("#### 🎯 Trade plan")
    if vclass == "buy":
        entry, stop, tgt = IN.tick(r.Close), IN.tick(r.Close - sl * r.atr), IN.tick(r.Close + tp * r.atr)
        rps = entry - stop
        qty = int(min(capital * risk / rps, capital / entry)) if rps > 0 else 0
        cost = IndiaCosts().charges(qty * entry, True) + IndiaCosts().charges(qty * tgt, False)
        a = st.columns(4)
        a[0].metric("Buy near", IN.fmt_inr(entry)); a[1].metric("Stop-loss", IN.fmt_inr(stop), f"-{rps / entry * 100:.1f}%", delta_color="inverse")
        a[2].metric("Target", IN.fmt_inr(tgt), f"+{(tgt / entry - 1) * 100:.1f}%"); a[3].metric("Reward : Risk", f"{(tgt - entry) / rps:.1f} : 1")
        b = st.columns(4)
        b[0].metric("Quantity", f"{qty:,} shares"); b[1].metric("Money used", IN.fmt_inr(qty * entry, 0))
        b[2].metric("Max loss if stopped", IN.fmt_inr(qty * rps, 0)); b[3].metric("Est. charges (round trip)", IN.fmt_inr(cost, 0))
        if age is not None and age > 3:
            st.warning(f"This signal is {age} bars old, so the best entry has passed. Consider waiting for a pullback toward the "
                       f"20-EMA ({IN.fmt_inr(IN.tick(r.ema20))}) instead of buying now.")
        if res == res and res < tgt:
            st.warning(f"Resistance near {IN.fmt_inr(res)} sits before your target — consider booking part profits there.")
        st.caption("Quantity is sized so that hitting the stop loses only your chosen risk % of capital. Place the stop-loss order with your buy.")
    elif vclass == "sell":
        st.info(f"No fresh entry. If you already hold it, a close below {IN.fmt_inr(IN.tick(r.Close - sl * r.atr))} "
                f"{'or the support at ' + IN.fmt_inr(sup) if sup == sup else ''} would confirm weakness.")
    else:
        st.info("No clear edge right now — waiting is also a position. Check the scanner for stronger setups.")

    ev = signal_evidence(df, P["hz"])
    st.markdown("#### 🧾 Does this signal actually work on this stock?")
    e = st.columns(4)
    e[0].metric("Past BUY signals", ev["buy"]["n"])
    e[1].metric(f"Profitable after {P['hz']} bars", f"{ev['buy']['hit_pct']:.0f}%")
    e[2].metric("Average move after BUY", f"{ev['buy']['avg_pct']:+.1f}%")
    e[3].metric("Edge vs a random day", f"{ev['buy']['edge_pct']:+.1f}%")
    b_ = ev["buy"]
    st.markdown(chip("✅ Proven on this stock (10+ signals, 55%+ hit-rate, positive edge)", "green") if b_["proven"] else
                chip(f"⚠ Not proven on this stock yet ({b_['n']} signals so far) — treat BUYs here with extra caution", "amber"),
                unsafe_allow_html=True)
    st.caption("Measured on this stock's own history using only information available at the time. "
               "No setup wins every time — the hit-rate above is the honest number, not a promise.")
    with st.expander(f"✔ High-probability checklist — {sum(g['status'] == 'pass' for g in gates)} of {len(gates)} checks pass",
                     expanded=vclass != "sell"):
        st.markdown(checklist(gates), unsafe_allow_html=True)
        st.caption("A BUY appears only when the score is high AND every check passes AND this holds on "
                   f"{cfg.confirm_bars} completed candles in a row. It then stays active until the score fades, so you see a handful "
                   "of signals per year, not one per candle." if cfg.max_missing == 0 else
                   f"Current mode allows {cfg.max_missing} failed check(s) — switch to *High-probability* in the sidebar for the strictest filter.")

    with st.expander("Why this verdict (details)", expanded=pro):
        for n_ in ex["notes"]: st.write("• " + n_)
        if ex["against"]: st.write("• Factors pulling the other way: " + ", ".join(HUMAN[k] for k in ex["against"]))
    zt = pd.DataFrame([{"Type": z.kind.title(), "From": IN.fmt_inr(z.low), "To": IN.fmt_inr(z.high), "Touches": z.touches,
                        "Away": f"{(z.level / r.Close - 1) * 100:+.1f}%"} for z in sorted(df.attrs["zones"], key=lambda z: -z.level)])
    with st.expander("Support & resistance zones"):
        show_df(zt) if len(zt) else st.write("No strong zones found in this window.")
    with st.expander(f"News ({len(items)}) · sentiment {ns:+.2f}" if items else "News"):
        if demo: st.info("News is switched off in demo mode.")
        elif not items: st.write("No recent headlines found.")
        for it in items[:12]:
            ico = "🟢" if it["sentiment"] > 0 else "🔴" if it["sentiment"] < 0 else "⚪"
            st.markdown(f"{ico} [{it['title']}]({it['url']}) — {it.get('source', '')}")


with tab_sig: render_styles()
with tab_a: render_analyse()


# ============================== SCANNER ==============================
def render_scanner():
    syms = tuple(IN.normalize_symbol(n) for n in names)
    c1, c2 = st.columns([1, 2])
    news_on = c2.checkbox("Include news sentiment (slower)", False, disabled=demo)
    if c1.button(f"Scan {len(syms)} stocks", type="primary"):
        st.session_state["scan"] = run_scan(syms, P["interval"], P["scan_period"], demo, complete_only, news_on, CFG_KEY, long_only, SRC,
                                            _loader=KP.loader_with_fallback if kite_ok else None)
    rows = st.session_state.get("scan")
    if not rows: st.caption("Ranks your list by signal strength. Takes ~30–60 seconds for the Nifty 50."); return
    good = [r for r in rows if r.get("score") == r.get("score")]
    bad = [r for r in rows if r.get("score") != r.get("score")]
    good.sort(key=lambda r: -r["score"])
    view = [dict(r) for r in good]                         # display copy; `good` keeps signal-candle prices for the journal
    if kite_ok:
        try:
            lq = KP.quotes([r["symbol"] for r in view])
            for r in view:
                qd = lq.get(r["symbol"])
                if qd and qd["ltp"]:
                    r["since"] = (qd["ltp"] / r["price"] - 1) * 100
                    r["price"] = qd["ltp"]
                    if qd["change_pct"] == qd["change_pct"]: r["day_pct"] = qd["change_pct"]
        except Exception as e:
            st.caption(f"Live prices unavailable: {e}")
    watch = [r for r in view if r["verdict"].startswith("WATCH") or r["verdict"].startswith("WAIT")][:6]
    buys = [r for r in view if verdict_class(r["verdict"]) == "buy"][:5]
    avoid = [r for r in view if verdict_class(r["verdict"]) == "sell"][-5:][::-1]
    a, b = st.columns(2)
    with a:
        st.markdown("##### 🟢 Strongest setups")
        for r in buys:
            st.markdown(f'<div class="card"><b>{IN.short(r["symbol"])}</b> · {IN.fmt_inr(r["price"])} '
                        f'<span class="{"up" if r["day_pct"] >= 0 else "dn"}">{r["day_pct"]:+.1f}%</span><br>'
                        f'{chip(r["verdict"], "green")}{chip("score %+.2f" % r["score"])}{chip(r["confidence"] + " confidence")}</div>',
                        unsafe_allow_html=True)
        if not buys: st.info("No BUY setups right now.")
    with b:
        st.markdown("##### 🔴 Weakest (avoid / exit)")
        for r in avoid:
            st.markdown(f'<div class="card"><b>{IN.short(r["symbol"])}</b> · {IN.fmt_inr(r["price"])} '
                        f'<span class="{"up" if r["day_pct"] >= 0 else "dn"}">{r["day_pct"]:+.1f}%</span><br>'
                        f'{chip(r["verdict"], "red")}{chip("score %+.2f" % r["score"])}{chip(r["confidence"] + " confidence")}</div>',
                        unsafe_allow_html=True)
        if not avoid: st.info("Nothing flagged as weak.")
    if watch:
        st.markdown("##### 👀 Watchlist — close, but not high-probability yet")
        for r in watch:
            st.markdown(f'<div class="card"><b>{IN.short(r["symbol"])}</b> · {IN.fmt_inr(r["price"])} {chip(r["verdict"], "amber")}'
                        f'<div class="sub">Missing: {r.get("watch_why") or "confirmation"}</div></div>', unsafe_allow_html=True)
    tbl = pd.DataFrame([{"Stock": IN.short(r["symbol"]), "Verdict": r["verdict"], "Score": r["score"], "Confidence": r["confidence"],
                         ("Live ₹" if kite_ok else "Price ₹"): round(r["price"], 2), "Day %": round(r["day_pct"], 2), "RSI": round(r["rsi"]),
                         "vs Nifty % (60 bars)": round(r["vs_nifty_pct"], 1) if r["vs_nifty_pct"] == r["vs_nifty_pct"] else None,
                         "Volume ×": round(r["vol_x"], 1) if r["vol_x"] == r["vol_x"] else None,
                         "Support": round(r["support"], 2) if r["support"] == r["support"] else None,
                         "Resistance": round(r["resistance"], 2) if r["resistance"] == r["resistance"] else None,
                         **({"Since signal %": round(r["since"], 2)} if "since" in r else {})} for r in view])
    sty = tbl.style
    sty = (getattr(sty, "map", None) or sty.applymap)(
        lambda v: "color:#00d09c;font-weight:700" if "BUY" in str(v) else "color:#ff5252;font-weight:700" if ("AVOID" in str(v)) else "", subset=["Verdict"])
    show_df(sty)
    if bad: st.caption("Skipped: " + ", ".join(IN.short(r["symbol"]) for r in bad))
    d1, d2, d3 = st.columns(3)
    if d1.button("💾 Save to journal"):
        st.success(f"Saved {store.log_signals(good, P['interval'])} signals — track them in the Journal tab.")
    if d2.button("📨 Send top picks to Telegram"):
        txt = f"StockSense India · {datetime.now(IN.IST):%d %b %H:%M} IST\n\nTop setups:\n" + "\n".join(
            f"• {IN.short(r['symbol'])} {IN.fmt_inr(r['price'])} · {r['verdict']} ({r['score']:+.2f}, {r['confidence']})" for r in buys) + \
              "\n\nWeak:\n" + "\n".join(f"• {IN.short(r['symbol'])} {r['verdict']}" for r in avoid) + "\n\nNot investment advice."
        st.success("Sent ✅") if alerts.send_telegram(txt, tg_token or None, tg_chat or None) else st.error("Could not send — check token / chat ID in the sidebar.")
    d3.download_button("⬇️ Download CSV", tbl.to_csv(index=False), "scan.csv")


with tab_s: render_scanner()
with tab_f: render_fno()


# ============================== BACKTEST ==============================
def render_backtest():
    st.write("Rules: signal at the **close**, buy at the **next open**, ATR stop-loss & target, **Indian charges** "
             "(STT, stamp duty, exchange/SEBI fees, GST, DP) and slippage. Whole shares only. News is excluded because "
             "historical headlines aren't available.")
    sel = st.multiselect("Stocks to test", names, default=names[:1])
    if st.button("Run backtest & reliability check", type="primary") and sel:
        res = {}
        for n in sel:
            sym = IN.normalize_symbol(n)
            try:
                d_ = analyze(sym, P["interval"], P["period"], demo, complete_only, CFG_KEY, SRC)
                eq, bh, tr, m = run_backtest(d_, bt_cfg)
                ev, folds, mc = signal_evidence(d_, P["hz"]), fold_backtests(d_, bt_cfg), monte_carlo(tr)
                res[n] = dict(df=d_, eq=eq, bh=bh, tr=tr, m=m, ev=ev, folds=folds, mc=mc,
                              rel=reliability_report(m, ev, folds, mc))
            except Exception as e:
                st.warning(f"{n}: {e}")
        st.session_state["bt"] = res
    res = st.session_state.get("bt")
    if not res: return
    show_df(pd.DataFrame([{"Stock": k, "Strategy %": round(v["m"]["total_return_pct"], 1), "Buy&hold %": round(v["m"]["buyhold_return_pct"], 1),
                           "Max drawdown %": round(v["m"]["max_drawdown_pct"], 1), "Win %": round(v["m"]["win_rate_pct"]),
                           "Profit factor": round(min(v["m"]["profit_factor"], 99), 2), "Trades": v["m"]["trades"],
                           "Evidence checks passed": f"{v['rel'][2]}/{len(v['rel'][0])}"} for k, v in res.items()]))
    for k, v in res.items():
        m = v["m"]
        with st.expander(f"{k} — full report", expanded=len(res) == 1):
            rows, verdict_txt, passes = v["rel"]
            st.markdown(f"**{verdict_txt}**")
            st.markdown(checklist(rows), unsafe_allow_html=True)
            a = st.columns(4)
            a[0].metric("Final capital", IN.fmt_inr(m["final_equity"], 0), f"{m['total_return_pct']:+.1f}%")
            a[1].metric("Max drawdown", f"{m['max_drawdown_pct']:.1f}%"); a[2].metric("Sharpe", f"{m['sharpe']:.2f}")
            a[3].metric("Charges paid", IN.fmt_inr(m["total_charges"], 0))
            f = go.Figure()
            f.add_trace(go.Scatter(x=v["eq"].index, y=v["eq"], name="Strategy", line=dict(color="#00d09c")))
            f.add_trace(go.Scatter(x=v["bh"].index, y=v["bh"], name="Buy & hold", line=dict(color="#8b98a5", dash="dot")))
            f.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
                            margin=dict(l=6, r=6, t=8, b=6))
            show_fig(f, key=f"bt_equity_{k}")
            show_fig(make_chart(v["df"], v["tr"], compact=compact), key=f"bt_chart_{k}")
            if len(v["folds"]):
                st.markdown("**Same rules across different periods**"); show_df(v["folds"].round(1))
            if v["mc"]:
                mc = v["mc"]
                st.caption(f"Monte-Carlo (3,000 reshuffles of your trades): typical outcome {mc['median_return_pct']:+.0f}%, "
                           f"unlucky 1-in-20 case {mc['p5_return_pct']:+.0f}%, bad-case drawdown {mc['bad_case_dd_pct']:.0f}%.")
            if len(v["tr"]):
                t = v["tr"].copy()
                t["entry_date"], t["exit_date"] = t.entry_date.dt.strftime("%d %b %Y %H:%M"), t.exit_date.dt.strftime("%d %b %Y %H:%M")
                show_df(t.drop(columns=["equity_before"]).round(2))
                st.download_button("⬇️ Trades CSV", t.to_csv(index=False), f"{k}_trades.csv", key=f"dl{k}")


with tab_b: render_backtest()


# ============================== JOURNAL ==============================
def render_journal():
    sg = store.load_signals()
    st.write("Every signal you save (scanner → *Save to journal*, or the daily automation) is recorded here. "
             "After a few weeks this becomes **your own real-world track record** — the most honest proof there is.")
    st.caption(f"Headlines stored for future news-backtests: {store.news_count()}")
    if sg.empty: st.info("Nothing saved yet."); return
    fr = D.load_many(sorted(sg.symbol.unique()), "1mo", "1d", demo=demo)
    px = {s: float(f.Close.iloc[-1]) for s, f in fr.items() if not isinstance(f, Exception)}
    sg["now"] = sg.symbol.map(px)
    sg["move_%"] = (sg.now / sg.price - 1) * 100
    sg["Stock"] = sg.symbol.map(IN.short)
    buys = sg[sg.decision.str.contains("BUY") & sg["move_%"].notna() & (sg.date < datetime.now().strftime("%Y-%m-%d"))]
    if len(buys):
        a = st.columns(3)
        a[0].metric("Past BUY calls", len(buys)); a[1].metric("In profit now", f"{(buys['move_%'] > 0).mean() * 100:.0f}%")
        a[2].metric("Average move since call", f"{buys['move_%'].mean():+.1f}%")
    show_df(sg[["date", "Stock", "decision", "score", "confidence", "price", "now", "move_%"]].round(2))


with tab_j: render_journal()

with tab_g:
    st.markdown("""
### How to read StockSense (in plain words)
**Buy / Sell tab** — a separate answer for each kind of trading, because the same stock can be a BUY for the long term and a SELL for today:
- **Intraday** uses 15-minute candles and expires the same day. **Swing** uses daily candles. **Long term** uses weekly candles.
- **F&O** uses daily candles, and with Kite connected the option chain must not disagree.
- **BUY / SELL**: a new trade is valid now. **EXIT**: an earlier BUY just ended. **HOLD**: keep it if you own it, don't buy now. **WAIT**: do nothing.
- For Swing and Long term, SELL means *sell what you own*. Delivery shares can't be short-sold in India.

**Verdict** — BUY / HOLD / AVOID comes from one score between −100 and +100 that blends seven things: the stock's own trend,
the bigger-picture (weekly) trend, momentum (RSI/ADX), volume, candlestick patterns, support/resistance zones, and how it is
performing against the **Nifty 50**. Fresh news can nudge the score.

**Confidence** — how many of those factors agree. *High* = most point the same way; *Low* = mixed signals.

**Why you see so few signals (on purpose)** — a BUY needs (1) a high score, (2) *every* quality check to pass — uptrend, trend strength,
not overextended, room before resistance, bigger-picture trend, beating the Nifty, healthy volume, Nifty itself in an uptrend — and
(3) the same on two completed candles in a row. Once given, it stays on until the score clearly fades (no flip-flopping), and there is a
cooldown after exits. Stocks that are *close* appear on the **Watchlist** with what is still missing. The *High-probability* setting is the
strictest; no setting can promise wins, so always read the stock's own measured hit-rate.

**Support / resistance zones** — price areas where the stock repeatedly turned. Green = support (floor), red = resistance (ceiling).
A breakout on heavy volume through a zone is treated as a stronger signal.

**Market filter** — when the Nifty is below its 200-day average, BUY signals are put on **WAIT**. Most stocks fall with a weak market.

**Trade plan** — stop-loss and target come from the stock's own volatility (ATR). Quantity is sized so a stop-out costs only your chosen % of capital.

**Backtest & proof** — before trusting a signal, check the traffic-light report: enough trades? profitable after Indian costs?
better than just holding? works across different years? survives bad luck? Green ticks matter more than a big return number.

**F&O tab** — shows where option writers have built their positions (OI walls), put-call ratio, max pain, implied volatility and what
the market is pricing in, plus futures build-up. Strategies are *defined-risk only* (spreads, condors, long options) with exact max loss,
breakevens, a model-based chance of profit and a lot-size check against your risk budget. It never places orders.

### What this tool will *not* do
It cannot predict the future, and no software can guarantee profits. Delivery-based short-selling isn't possible in India
(short only in intraday / F&O), so SELL means *avoid or exit*. Yahoo data for NSE can be ~15 minutes delayed (connect Zerodha Kite for real-time — read-only, orders are never placed;
Kite candles aren't split/bonus-adjusted) and neither source here has FII/DII or delivery % data. Results, costs and index membership change — verify before trading.

*Educational analytics, not investment advice. If you plan to share paid tips, SEBI registration rules for research analysts / advisers apply.*
""")
