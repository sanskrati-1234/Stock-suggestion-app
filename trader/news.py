"""News for Indian stocks: Google News (India edition) + Yahoo. Sentiment: lexicon (default) or FinBERT (USE_FINBERT=1)."""
import os, re, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

POS = set("""beat beats surge surges soar soars jump jumps rally rallies gain gains rise rises record growth profit profits
upgrade upgraded outperform buy bullish strong stronger raises raised boost boosts approval approved wins win expands
expansion partnership breakthrough dividend bonus buyback optimistic upside exceeds bags secures""".split())
NEG = set("""miss misses plunge plunges fall falls drop drops slump slumps tumbles loss losses downgrade downgraded
underperform sell bearish weak weaker cut cuts lawsuit probe investigation recall fraud bankruptcy layoffs warning
warns decline declines fear fears risk risks default delay delays halts halted fine fined penalty shortfall slashes
concern concerns resigns resignation pledge""".split())
POS_PH = ["upper circuit", "order win", "order book", "record high", "target raised", "profit jumps", "all-time high", "block deal buy"]
NEG_PH = ["lower circuit", "target cut", "profit falls", "promoter selling", "sebi order", "show cause", "ed raid", "gst notice", "rating cut"]
NEGATORS = {"not", "no", "never", "without", "fails", "failed"}
EVENT_WORDS = {"Results / earnings": ["results", "earnings", "q1", "q2", "q3", "q4", "quarterly"],
               "Regulatory (SEBI/ED/tax)": ["sebi", "ed raid", "penalty", "show cause", "gst notice", "probe"],
               "Block / bulk deal": ["block deal", "bulk deal", "stake sale"],
               "Corporate action": ["dividend", "bonus", "split", "buyback", "rights issue", "demerger"]}
_fb = None


def _finbert():
    global _fb
    if _fb is None:
        _fb = False
        if os.getenv("USE_FINBERT") == "1":
            try:
                from transformers import pipeline
                _fb = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
            except Exception:
                _fb = False
    return _fb


def score_text(text: str) -> float:
    fb = _finbert()
    if fb:
        try:
            d = {x["label"].lower(): x["score"] for x in fb(text[:400])[0]}
            return d.get("positive", 0) - d.get("negative", 0)
        except Exception:
            pass
    low = text.lower()
    toks = re.findall(r"[a-z']+", low)
    s = sum(p in low for p in POS_PH) - sum(p in low for p in NEG_PH)
    for i, t in enumerate(toks):
        v = 1 if t in POS else -1 if t in NEG else 0
        if v and i and toks[i - 1] in NEGATORS: v = -v
        s += v
    return max(-1.0, min(1.0, s / 3))


def _dt(x):
    try:
        if isinstance(x, (int, float)): return datetime.fromtimestamp(x, timezone.utc)
        if isinstance(x, str) and x:
            return parsedate_to_datetime(x) if "," in x[:5] else datetime.fromisoformat(x.replace("Z", "+00:00"))
    except Exception:
        pass
    return None


def _google(query, limit):
    q = urllib.parse.quote(query + " when:7d")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    root = ET.fromstring(urllib.request.urlopen(req, timeout=8).read())
    out = []
    for it in list(root.iter("item"))[:limit]:
        out.append({"title": (it.findtext("title") or "").strip(), "url": it.findtext("link") or "",
                    "published": it.findtext("pubDate") or "", "source": it.findtext("source") or "Google News"})
    return out


def _yahoo(symbol, limit):
    import yfinance as yf
    out = []
    for it in (yf.Ticker(symbol).news or [])[:limit]:
        c = it.get("content") or it
        prov = c.get("provider")
        out.append({"title": c.get("title") or "", "url": ((c.get("canonicalUrl") or {}).get("url")) or it.get("link") or "",
                    "published": c.get("pubDate") or it.get("providerPublishTime") or "",
                    "source": prov.get("displayName") if isinstance(prov, dict) else it.get("publisher", "Yahoo")})
    return out


def fetch_news(symbol: str, name: str | None = None, limit: int = 20):
    base = symbol.replace(".NS", "").replace(".BO", "")
    raw = []
    for fn, arg in ((_google, f"{name or base} share NSE"), (_yahoo, symbol)):
        try: raw += fn(arg, limit)
        except Exception: pass
    seen, items = set(), []
    for r in raw:
        key = re.sub(r"\W+", "", r["title"].lower())[:60]
        if not r["title"] or key in seen: continue
        seen.add(key)
        r["dt"] = _dt(r["published"])
        r["sentiment"] = round(score_text(r["title"]), 2)
        items.append(r)
    items.sort(key=lambda x: x["dt"] or datetime(1970, 1, 1, tzinfo=timezone.utc), reverse=True)
    return items[:limit]


def news_sentiment(items) -> float:
    """Recency-weighted (3-day half-life) mean sentiment in [-1, 1]."""
    if not items: return 0.0
    now, num, den = datetime.now(timezone.utc), 0.0, 0.0
    for i, it in enumerate(items):
        age = (now - it["dt"]).total_seconds() / 86400 if it.get("dt") else i * 0.5
        w = 0.5 ** (max(age, 0) / 3)
        num += w * it["sentiment"]; den += w
    return num / den if den else 0.0


def event_flags(items, days=4):
    now, flags = datetime.now(timezone.utc), set()
    for it in items:
        if it.get("dt") and (now - it["dt"]).days > days: continue
        low = it["title"].lower()
        for label, words in EVENT_WORDS.items():
            if any(w in low for w in words): flags.add(label)
    return sorted(flags)
