"""SQLite journal: logs signals and headlines so you build a real, verifiable track record (and news history)."""
import os, sqlite3
from datetime import datetime
import pandas as pd

DB = os.getenv("STOCKSENSE_DB", "data/journal.db")


def _conn():
    os.makedirs(os.path.dirname(DB) or ".", exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS signals(date TEXT, symbol TEXT, interval TEXT, decision TEXT,
                 score REAL, confidence TEXT, price REAL, PRIMARY KEY(date, symbol, interval))""")
    c.execute("""CREATE TABLE IF NOT EXISTS fno_snap(date TEXT, underlying TEXT, expiry TEXT, spot REAL,
                 atm_iv REAL, pcr REAL, max_pain REAL, PRIMARY KEY(date, underlying))""")
    c.execute("""CREATE TABLE IF NOT EXISTS news(date TEXT, symbol TEXT, title TEXT, source TEXT,
                 sentiment REAL, url TEXT, PRIMARY KEY(symbol, title))""")
    return c


def log_signals(rows, interval="1d"):
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as c:
        c.executemany("INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?)",
                      [(today, r["symbol"], interval, r["verdict"], r["score"], r["confidence"], r["price"])
                       for r in rows if r.get("price")])
    return len(rows)


def load_signals() -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql("SELECT * FROM signals ORDER BY date DESC, symbol", c)


def log_news(symbol, items):
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as c:
        c.executemany("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?)",
                      [(today, symbol, i["title"], i.get("source", ""), i["sentiment"], i.get("url", "")) for i in items])


def news_count() -> int:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) FROM news").fetchone()[0]


def log_fno(underlying, expiry, spot, atm_iv, pcr, max_pain):
    """One row per underlying per day - this is what builds a real IV-rank history for stocks."""
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO fno_snap VALUES (?,?,?,?,?,?,?)",
                  (datetime.now().strftime("%Y-%m-%d"), underlying, str(expiry), spot, atm_iv, pcr, max_pain))


def iv_history(underlying):
    with _conn() as c:
        return pd.read_sql("SELECT date, atm_iv FROM fno_snap WHERE underlying=? ORDER BY date", c, params=(underlying,))
