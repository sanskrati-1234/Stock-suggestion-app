# 🇮🇳 StockSense India

Premium Streamlit app for NSE/BSE: signals, support/resistance, Nifty-relative strength, India news, and a proof layer
that tells you whether the signals have actually worked on each stock.

## Run
    pip install -r requirements.txt
    streamlit run app.py           # tick "Demo data" to explore offline
    python tests/test_engine.py    # 15 engine tests incl. no-look-ahead, sparse-signal & cooldown checks, intraday square-off
    python tests/test_styles.py    # 6 tests for the separate intraday / swing / long-term / F&O signals
    python tests/test_kite.py      # 8 Zerodha-layer tests (fake Kite client, no network needed)
    python tests/test_fno.py       # 12 F&O tests (pricing maths, chain stats, strategies, fake-Kite chain fetch)

## Use on your phone
Deploy once (below) and open the link in any mobile browser. Tick **📱 Compact chart** in the sidebar.

## Deploy
- **Streamlit Community Cloud (free):** push to GitHub → New app → `app.py`. Choose Python 3.12 and keep the app private. Journal storage is temporary there.
- **Docker (keeps the journal):** `docker build -t stocksense . && docker run -p 8501:8501 -v $PWD/data:/app/data stocksense`
- **Render / Railway / Fly.io:** use the Dockerfile, port 8501, mount a disk at `/app/data`, and set `APP_PASSWORD` to lock the app.
- The app is meant for one person or a trusted group: the journal and the active Kite connection are shared by all visitors.

## Real-time data with Zerodha Kite (read-only)
1. Create an app at https://developers.kite.trade (you need the paid **Kite Connect** plan for live quotes + historical candles;
   check Zerodha's current pricing). Set the **Redirect URL** to your app's address (e.g. `http://localhost:8501` or your deployed URL).
2. Put `KITE_API_KEY` / `KITE_API_SECRET` in `.streamlit/secrets.toml` (see `secrets.toml.example`) or type them in the sidebar.
3. Sidebar → *Price data* → **Zerodha Kite** → click *Log in to Zerodha*. With the redirect URL set to the app, it connects automatically;
   otherwise paste the redirected URL. Tokens expire daily (~6 AM IST) — reconnect each morning (Zerodha requires a manual 2FA login).

What you get: live price every 5 s during market hours, bid-ask spread, order-book pressure, **circuit-limit warnings**,
a "price already ran N ATR since the signal — don't chase" guard, live index strip, live overlay in the scanner
("Since signal %"), and exchange-grade candles. Symbols Kite can't serve (or an expired token) fall back to Yahoo automatically
and the chip on the stock page tells you which source you're looking at.

Good to know: signals still use **completed** candles (live ticks never repaint a signal). Kite candles are **not** split/bonus-adjusted,
so the data-health check warns about suspicious jumps. The code is read-only; there is no order-placement code in this project.
Kite history calls are throttled to ~3/second; a first Nifty-50 scan takes about a minute.

## Options & F&O tab (needs Zerodha Kite, or Demo data to explore)
- **Option chain intelligence:** OI by strike with spot and max-pain markers, put/call OI walls (where writers sit), PCR, fresh OI writing
  vs. yesterday (top-OI strikes), IV smile, ATM IV, the 1σ move the market is pricing to expiry, and the straddle-implied move.
- **IV rank:** India VIX history for index options; for stocks it uses your own recorded ATM-IV history (the app records one snapshot per
  underlying per day while you use it, so ranks appear after ~20 days).
- **Futures:** long/short build-up, short covering, long unwinding, basis (annualised), plus a **build-up scanner** across your stock list.
- **Derivatives view:** Bullish / Bearish / Range-bound with plain-English reasons, cross-checked against the cash-market chart signal
  (✅ aligned / ⚠️ not aligned).
- **Strategy builder (defined-risk only):** long call/put, bull/bear spreads (debit and credit), long straddle, iron condor. Shows legs with
  realistic fills (buy at ask, sell at bid), max profit/loss, breakevens, model chance of profit, net delta/theta, approximate charges,
  a payoff chart, and checks the lot count against *your* risk budget. Naked option selling is deliberately not offered. No orders are placed.
- IV and greeks are computed locally (Black-Scholes, European, no dividends, r = 6.7%) because Kite doesn't provide them — treat as estimates.
  Lot sizes, expiries and strikes come live from Kite's instrument list, so exchange rule changes are picked up automatically.
- F&O charge rates (STT, exchange fees, stamp duty) are approximate and change with Budgets/SEBI circulars — verify in your broker's calculator.
- Previous-day OI costs one API call per strike, so ΔOI is fetched only for the 8 biggest-OI strikes per side (and the futures).

## Daily automation (optional)
`scripts/daily_scan.py` scans the Nifty 50 after the close and sends a Telegram digest (Yahoo by default; `--source kite` if you supply a fresh
`KITE_ACCESS_TOKEN` via `scripts/kite_login.py` — Kite tokens can't be refreshed unattended).
GitHub Actions file included (`.github/workflows/daily_scan.yml`); uncomment its `schedule` line to run at 16:15 IST Mon–Fri. Add repo secrets
`TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` (create a bot with @BotFather).

## Buy / Sell tab: one answer per trading style
| Style | Candles | SELL means |
|---|---|---|
| Intraday | 15-minute, expires the same day | short trade, squared off by 3:15 PM |
| Swing | daily | exit what you own |
| Long term | weekly | exit what you own |
| F&O | daily, and the option chain must not disagree (Kite) | bearish trade, e.g. a bear put spread |

BUY / SELL = a new trade is valid now, EXIT = an earlier BUY just ended, HOLD = keep but don't add, WAIT = do nothing.
Measured on 49 Nifty stocks to Dec 2026 (Balanced): BUYs did about as well as an ordinary day, daily SELLs were wrong more often than right,
and intraday trades lost money after charges. Treat these as decision aids, not as a proven edge.

## Why you get a handful of signals, not one per candle
Earlier versions could flip on every candle when the score hovered near a threshold. Now a BUY is a rare, confirmed **event**:
1. **Score** at/above the threshold, **and**
2. **Every quality check passes** (High-probability mode): uptrend (price > 50-EMA > 200-EMA), trend strength (ADX ≥ 20), not overextended
   (≤ 2.5 ATR above the 20-EMA, RSI ≤ 75), room before resistance (≥ 1.5 ATR), most factors agree (≥ 60%), higher-timeframe trend not down,
   beating the Nifty, 3-bar volume ≥ 0.9× average, and the Nifty itself above its 200-EMA, **and**
3. the above holds on **2 completed candles in a row**.

It then **stays on until the score fades** (hysteresis: enter at 0.30, exit at 0.05), with a **5-bar cooldown** after exits, so it cannot flip-flop,
and the backtester can no longer re-enter right after a stop-out. Near-misses go to a **Watchlist** that tells you exactly which check is missing.
Strictness presets: *Aggressive* (2 checks may fail, 1-candle confirm), *Balanced* (1 may fail; default), *High-probability* (none may fail).

**What this does and doesn't mean.** On trending synthetic test data, tightening the filters raised the share of profitable signals
(≈57% → ≈65%) while cutting time spent in a BUY state from ~35% to ~8% of days — fewer, better-filtered trades. That is a test on simulated data,
not a promise on real markets: no setting can guarantee wins. The app therefore shows each stock's **own measured hit-rate** and a
"Proven / Not proven on this stock" badge — trust that number, not the label.

## What makes the signals more trustworthy
| Safeguard | Why it matters |
|---|---|
| Completed candles only | Half-formed live candles flip signals; they are ignored during market hours |
| No look-ahead (unit-tested) | Zones, weekly trend and indicators use only data available at that moment |
| Next-open fills + real Indian costs | STT, stamp duty, exchange/SEBI fees, GST, DP charges, slippage, whole shares |
| Nifty 50 relative strength + regime filter | BUYs pause when Nifty < 200-EMA; stock must also be beating the index |
| Higher-timeframe confirmation | Daily signals check the weekly trend; intraday checks the daily trend |
| Per-stock evidence | Hit-rate and edge of past BUYs on that very stock |
| Reliability report | Trades count, profit factor, vs buy&hold, 4-period stability, Monte-Carlo |
| Data-health check | Stale data, suspected split/bonus artefacts, illiquid stocks flagged |
| Journal | Your own forward track record + headline history for future news backtests |

## Score
−100…+100 = weighted blend of Trend 22%, Higher-timeframe 13%, Momentum 15%, Volume 12%, Candlesticks 13%,
S/R zones 13%, Strength vs Nifty 12% (+ live news 15%). Weights are adjustable in Pro view.

## Honest limits
- No tool can guarantee returns. Treat the verdict as a decision aid, and paper-trade for 2–3 months first.
- Yahoo NSE/BSE data is free but unofficial and can be ~15 min delayed — use the Zerodha Kite option above for real-time.
  Other brokers (Upstox, Angel One, Dhan) would need a similar provider module (see `trader/kite_provider.py` as the template).
- Not included (no reliable free API): FII/DII flows, delivery %, exchange holiday calendar. Option chains need Kite.
- F&O is where most retail traders lose money (SEBI studies: ~9 in 10). Treat the F&O tab as a risk-measuring tool, not a signal factory.
- Index lists in `trader/india.py` are approximate — edit when NSE reconstitutes indices.
- Charge rates are approximate — check your broker's calculator and edit `IndiaCosts`.
- India has no delivery short-selling; SELL is shown as "AVOID / EXIT" unless you enable intraday shorts.
- Educational analytics, not investment advice. SEBI research-analyst / investment-adviser rules apply if you publish paid tips.
