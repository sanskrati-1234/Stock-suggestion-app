"""Run after market close (cron / GitHub Actions): scan -> log to journal -> Telegram digest."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime
from trader import alerts, india as IN, kite_provider as KP, scan as SC, store
from trader.signals import SignalConfig, verdict_class

p = argparse.ArgumentParser()
p.add_argument("--universe", default="Nifty 50", choices=list(IN.UNIVERSES))
p.add_argument("--top", type=int, default=5)
p.add_argument("--news", action="store_true")
p.add_argument("--source", default="yahoo", choices=["yahoo", "kite"], help="kite needs KITE_API_KEY + a fresh KITE_ACCESS_TOKEN")
a = p.parse_args()

syms = [IN.normalize_symbol(s) for s in IN.UNIVERSES[a.universe]]
loader = None
if a.source == "kite":
    KP.configure(os.environ["KITE_API_KEY"], os.environ["KITE_ACCESS_TOKEN"])
    loader = KP.loader_with_fallback
rows = [r for r in SC.scan(syms, SignalConfig(), "1d", "2y", include_news=a.news, loader=loader) if r.get("score") == r.get("score")]
rows.sort(key=lambda r: -r["score"])
store.log_signals(rows, "1d")
buys = [r for r in rows if verdict_class(r["verdict"]) == "buy"][: a.top]
weak = [r for r in rows if verdict_class(r["verdict"]) == "sell"][-a.top:]
lines = lambda L: "\n".join(f"• {IN.short(r['symbol'])} {IN.fmt_inr(r['price'])} · {r['verdict']} ({r['score']:+.2f}, {r['confidence']})" for r in L) or "• none"
text = (f"StockSense India · {a.universe} · {datetime.now(IN.IST):%d %b %Y}\n\n🟢 Top setups\n{lines(buys)}\n\n"
        f"🔴 Weak\n{lines(weak)}\n\nNot investment advice.")
print(text)
print("Telegram:", "sent" if alerts.send_telegram(text) else "skipped (no credentials)")
