"""F&O tab: option chain intelligence, futures build-up, defined-risk strategy builder with payoff."""
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import fno, india as IN, store
from .ui import chip, hero_html


def _lakh(x): return "—" if x != x else f"{x / 1e5:,.1f} L"
def _money(x, d=0): return "Unlimited" if x in (np.inf, -np.inf) else IN.fmt_inr(x, d)


def render(st, ctx):
    show_fig, show_df = ctx["show_fig"], ctx["show_df"]
    if not (ctx["kite_ok"] or ctx["demo"]):
        st.info("F&O analytics need live open-interest data. Connect **Zerodha Kite** (sidebar → Price data) "
                "or tick **Demo data** to explore with a synthetic chain.")
        st.caption("Free sources (Yahoo) have no NSE option chains, and NSE's website blocks automated access, so Kite is the reliable route.")
        return
    st.warning("F&O is high-risk. SEBI's own studies found roughly 9 in 10 individual F&O traders lost money. "
               "This tab shows analysis and risk-defined structures only — it never places orders, and undefined-risk selling is deliberately not offered.")
    today = date.today()
    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    name = c1.selectbox("Underlying", ctx["names"]())
    exps = ctx["expiries"](name)
    if not exps: st.error("No expiries found for this underlying."); return
    exp = c2.selectbox("Expiry", exps, format_func=lambda d: f"{d:%d %b %Y} · {(d - today).days}d")
    nst = c3.slider("Strikes each side", 10, 30, 20)
    try:
        ch, meta, fut = ctx["chain"](name, exp, nst)
    except Exception as e:
        st.error(f"Could not load the chain: {e}"); return

    stt = fno.chain_stats(ch, meta)
    futv = fno.futures_view(fut["ltp"], fut["prev_close"], fut["oi"], fut.get("prev_oi", np.nan), meta["spot"], meta["days"]) if fut else None
    # IV rank: India VIX history for index options; our own recorded ATM-IV history for stocks
    ivr, ivr_txt = None, "IV rank n/a"
    if name in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"):
        vx = ctx["vix"]()
        if vx is not None and len(vx) > 60:
            ivr = fno.iv_rank(float(vx.iloc[-1]), vx.values); ivr_txt = "IV rank (VIX proxy)"
    else:
        h = store.iv_history(name)
        ivr = fno.iv_rank(stt["atm_iv"] * 100, (h["atm_iv"] * 100).values) if len(h) else {"rank": np.nan, "n": 0}
        ivr_txt = "IV rank (own history)"
    if ctx["log_snap"]:
        store.log_fno(name, exp, meta["spot"], stt["atm_iv"], stt["pcr_oi"], stt["max_pain"])
    view = fno.derivatives_view(stt, meta, futv, ivr)
    meta["atm_iv"] = stt["atm_iv"]
    cls = {"Bullish": "buy", "Bearish": "sell"}.get(view["label"], "hold")
    tech = ctx["tech"](name)
    align = ""
    if tech:
        t_dir = "bull" if "BUY" in tech["verdict"] else "bear" if ("AVOID" in tech["verdict"] or "SELL" in tech["verdict"]) else "flat"
        d_dir = {"Bullish": "bull", "Bearish": "bear"}.get(view["label"], "flat")
        align = (" Cash-market chart says <b>" + tech["verdict"] + "</b> (" + tech["conf"] + " confidence) → " +
                 ("✅ aligned." if t_dir == d_dir and t_dir != "flat" else "⚠️ not aligned — be extra careful." if "flat" not in (t_dir, d_dir) and t_dir != d_dir
                  else "no strong agreement either way."))
    st.markdown(hero_html(name, f"expiry {exp:%d %b} · lot {meta['lot']}", IN.fmt_inr(meta["spot"]),
                          futv["price_chg"] if futv and futv["price_chg"] == futv["price_chg"] else 0.0, view["label"].upper(), cls,
                          f"Derivatives score {view['score']:+.2f} · heuristic, confirm with price",
                          "<br>".join("• " + r for r in view["reasons"]) + ("<br>" + align if align else "")), unsafe_allow_html=True)
    sig = stt["sigma_move_pct"]
    chips = [chip(f"PCR {stt['pcr_oi']:.2f}"), chip(f"Max pain {stt['max_pain']:,.0f}"), chip(f"ATM IV {stt['atm_iv'] * 100:.1f}%"),
             chip(f"{ivr_txt}: {ivr['rank']:.0f}" if ivr and ivr.get("rank") == ivr.get("rank") else
                  f"{ivr_txt}: recording ({(ivr or {}).get('n', 0)}/20 days)", "amber"),
             chip(f"1σ move to expiry ±{sig:.1f}% (₹{meta['spot'] * (1 - sig / 100):,.0f}–{meta['spot'] * (1 + sig / 100):,.0f})"),
             chip(f"Straddle prices ±{stt['straddle_move_pct']:.1f}%"), chip(f"{meta['days']:.1f} days left", "red" if meta["days"] < 1.5 else "")]
    if meta.get("source") == "demo": chips.append(chip("DEMO chain", "amber"))
    st.markdown("".join(chips), unsafe_allow_html=True)

    # ---- charts ----
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.68, 0.32],
                        subplot_titles=("Open interest by strike", "Implied volatility smile (%)"))
    fig.add_trace(go.Bar(x=ch.index, y=ch["pe_oi"], name="Put OI (support)", marker_color="#00d09c"), 1, 1)
    fig.add_trace(go.Bar(x=ch.index, y=ch["ce_oi"], name="Call OI (resistance)", marker_color="#ff5252"), 1, 1)
    fig.add_trace(go.Scatter(x=ch.index, y=ch["iv"] * 100, name="IV", line=dict(color="#5b8cff")), 2, 1)
    for x, col, lab in ((meta["spot"], "#ffffff", "Spot"), (stt["max_pain"], "#ffb020", "Max pain")):
        fig.add_vline(x=x, line_dash="dot", line_color=col, annotation_text=lab, annotation_position="top")
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", barmode="group",
                      height=520, margin=dict(l=6, r=6, t=40, b=6), legend=dict(orientation="h", y=1.1, font=dict(size=10)))
    show_fig(fig)

    a, b = st.columns(2)
    with a:
        st.markdown("##### OI walls (where the big writers sit)")
        walls = pd.DataFrame([{"Type": "Resistance (call OI)", "Strike": f"{k:,.0f}", "OI": _lakh(v)} for k, v in stt["resistance"]] +
                             [{"Type": "Support (put OI)", "Strike": f"{k:,.0f}", "OI": _lakh(v)} for k, v in stt["support"]])
        show_df(walls)
        if stt.get("ce_write") or stt.get("pe_write"):
            st.caption("Fresh writing since yesterday (top-OI strikes only): " + " · ".join(
                [f"CE {k:,.0f} +{_lakh(v)}" for k, v in stt.get("ce_write", [])] + [f"PE {k:,.0f} +{_lakh(v)}" for k, v in stt.get("pe_write", [])]))
    with b:
        st.markdown("##### Futures")
        if futv and fut:
            m = st.columns(3)
            m[0].metric("Future", IN.fmt_inr(fut["ltp"]), f"{futv['price_chg']:+.2f}%" if futv["price_chg"] == futv["price_chg"] else None)
            m[1].metric("Build-up", futv["buildup"], f"OI {futv['oi_chg']:+.1f}%" if futv["oi_chg"] == futv["oi_chg"] else None)
            m[2].metric("Basis (annualised)", f"{futv['annual_basis_pct']:.1f}%" if futv["annual_basis_pct"] == futv["annual_basis_pct"] else "—")
            st.caption({"Long build-up": "Price ↑ with OI ↑: new buyers entering — trend-confirming.",
                        "Short build-up": "Price ↓ with OI ↑: new sellers entering — trend-confirming (bearish).",
                        "Short covering": "Price ↑ with OI ↓: shorts exiting — often a weaker, short-lived rise.",
                        "Long unwinding": "Price ↓ with OI ↓: longs exiting — often a weaker, short-lived fall."}.get(futv["buildup"], "No clear build-up signal."))
        else:
            st.caption("Futures data unavailable.")

    with st.expander("Option chain (around ATM)"):
        near = ch.iloc[max(0, int(np.abs(ch.index.values - meta["spot"]).argmin()) - 8):][:17]
        tb = pd.DataFrame({"CE OI": (near["ce_oi"] / 1e5).round(1), "CE ΔOI": ((near["ce_oi"] - near["ce_prev_oi"]) / 1e5).round(1),
                           "CE IV%": (near["ce_iv"] * 100).round(1), "CE LTP": near["ce_ltp"].round(2), "Strike": near.index,
                           "PE LTP": near["pe_ltp"].round(2), "PE IV%": (near["pe_iv"] * 100).round(1),
                           "PE ΔOI": ((near["pe_oi"] - near["pe_prev_oi"]) / 1e5).round(1), "PE OI": (near["pe_oi"] / 1e5).round(1)})
        show_df(tb)
        st.caption("OI in lakh contracts. ΔOI vs previous close is shown only for the highest-OI strikes (API-call budget). IV/greeks are computed locally with Black-Scholes.")

    # ---- strategy builder ----
    st.markdown("#### 🧩 Defined-risk strategy builder")
    names, notes = fno.suggest(view["label"], ivr, meta["days"])
    st.markdown("".join(chip(n, "green") for n in names) + "".join(chip(x, "amber") for x in notes), unsafe_allow_html=True)
    s1, s2 = st.columns([2, 1])
    pick = s1.selectbox("Strategy", fno.STRATEGIES, index=fno.STRATEGIES.index(names[0]))
    lots = s2.number_input("Lots", 1, 100, 1)
    st.caption(fno.EXPLAIN[pick])
    try:
        sres = fno.build_strategy(pick, ch, meta, int(lots))
    except ValueError as e:
        st.warning(str(e)); sres = None
    if sres:
        lg = sres["legs"].copy()
        show_df(pd.DataFrame({"Action": np.where(lg.side > 0, "BUY", "SELL"), "Option": lg.opt, "Strike": lg.strike.map(lambda x: f"{x:,.0f}"),
                              "Premium ₹": lg.premium.round(2), "Delta": lg.delta.round(2), "IV %": (lg.iv * 100).round(1)}))
        m = st.columns(4)
        m[0].metric("Debit paid" if sres["cash"] < 0 else "Credit received", IN.fmt_inr(abs(sres["cash"]), 0))
        m[1].metric("Max profit", _money(sres["max_profit"])); m[2].metric("Max loss", _money(sres["max_loss"]))
        m[3].metric("Chance of profit*", f"{sres['pop'] * 100:.0f}%")
        n = st.columns(4)
        n[0].metric("Breakeven(s)", " / ".join(f"{b:,.0f}" for b in sres["breakevens"]) or "—")
        n[1].metric("Net delta", f"{sres['delta']:+.0f}"); n[2].metric("Time decay / day", IN.fmt_inr(sres["theta"], 0))
        n[3].metric("Est. charges", IN.fmt_inr(sres["charges"], 0))
        if np.isfinite(sres["max_loss"]) and sres["max_loss"] < 0:
            budget = ctx["capital"] * ctx["risk"]
            per_lot = abs(sres["max_loss"]) / sres["lots"]
            ok_lots = int(budget // per_lot)
            (st.success if sres["lots"] <= ok_lots else st.error)(
                f"Your risk budget ({IN.fmt_inr(budget, 0)} = {ctx['risk'] * 100:.2g}% of capital) allows about {ok_lots} lot(s) of this trade; "
                f"worst case at {sres['lots']} lot(s) is {IN.fmt_inr(abs(sres['max_loss']), 0)}.")
        for w in sres["warnings"]: st.warning(w)
        S, P = sres["S"], sres["pnl"]
        pf = go.Figure()
        pf.add_trace(go.Scatter(x=S, y=np.where(P >= 0, P, 0), fill="tozeroy", name="Profit", line=dict(color="#00d09c"), fillcolor="rgba(0,208,156,.25)"))
        pf.add_trace(go.Scatter(x=S, y=np.where(P < 0, P, 0), fill="tozeroy", name="Loss", line=dict(color="#ff5252"), fillcolor="rgba(255,82,82,.25)"))
        pf.add_vline(x=meta["spot"], line_dash="dot", line_color="#fff", annotation_text="Spot")
        pf.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
                         margin=dict(l=6, r=6, t=10, b=6), title=dict(text="Profit/loss at expiry (₹)", font=dict(size=13)), showlegend=False)
        show_fig(pf)
        st.caption("*Model estimate (Black-Scholes, risk-neutral, ATM IV) — not a real-world forecast. Fills assume buying at the ask / selling at the bid. "
                   "Charges are approximate. Margin for credit spreads / condors isn't calculated here — check it in Kite before trading. "
                   "Close positions before expiry; in-the-money options held to expiry attract extra STT.")

    # ---- build-up scanner ----
    with st.expander("🔥 F&O build-up scanner (long / short build-up, covering, unwinding)"):
        names_scan = ctx["scan_names"]()
        st.caption(f"Scans near-month futures of {len(names_scan)} stocks from your selected list. Takes ~{max(len(names_scan) // 3, 1)}s on Kite (API throttle).")
        if st.button("Run build-up scan"):
            st.session_state["bu"] = ctx["buildup"](tuple(names_scan))
        rows = st.session_state.get("bu")
        if rows:
            d = pd.DataFrame(rows)
            d = d[d["buildup"] != "n/a"]
            cols = st.columns(4)
            for col, kind, ico in zip(cols, ["Long build-up", "Short build-up", "Short covering", "Long unwinding"], "🟢🔴🟡🟠"):
                col.markdown(f"**{ico} {kind}**")
                sub = d[d["buildup"] == kind].sort_values("oi_chg", ascending=(kind in ("Short covering", "Long unwinding"))).head(6)
                col.write(", ".join(f"{r['name']} ({r['price_chg']:+.1f}%/{r['oi_chg']:+.0f}% OI)" for _, r in sub.iterrows()) or "—")
            show_df(d.assign(ltp=d.ltp.round(2), price_chg=d.price_chg.round(2), oi_chg=d.oi_chg.round(1), basis_pct=d.basis_pct.round(2))
                    [["name", "buildup", "ltp", "price_chg", "oi_chg", "basis_pct", "lot"]]
                    .rename(columns={"price_chg": "Price %", "oi_chg": "OI %", "basis_pct": "Basis %"}))
