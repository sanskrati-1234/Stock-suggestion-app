"""Look & feel: dark premium theme + small HTML components."""
CSS = """
.block-container{padding-top:1.2rem;max-width:1250px}
h1,h2,h3{letter-spacing:-.01em}
.brand{font-size:1.55rem;font-weight:800;background:linear-gradient(90deg,#00d09c,#5b8cff);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.sub{color:#8b98a5;font-size:.85rem;margin-top:-6px}
.chip{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.74rem;font-weight:600;margin:2px 6px 2px 0;border:1px solid #243242;background:#142030;color:#c9d4df}
.chip.green{background:rgba(0,208,156,.12);border-color:rgba(0,208,156,.45);color:#00d09c}
.chip.red{background:rgba(255,82,82,.12);border-color:rgba(255,82,82,.45);color:#ff6b6b}
.chip.amber{background:rgba(255,176,32,.12);border-color:rgba(255,176,32,.45);color:#ffb020}
.hero{border:1px solid #1f2a36;border-left:6px solid #5b6b7b;border-radius:16px;padding:20px 24px;margin:8px 0 14px;
 background:linear-gradient(135deg,#121a23 0%,#0f1620 100%);display:flex;gap:28px;flex-wrap:wrap;justify-content:space-between}
.hero.buy{border-left-color:#00d09c;box-shadow:0 0 40px rgba(0,208,156,.07)}
.hero.sell{border-left-color:#ff5252;box-shadow:0 0 40px rgba(255,82,82,.07)}
.hero.hold{border-left-color:#ffb020}
.hero .sym{font-size:1.5rem;font-weight:800}.hero .nm{color:#8b98a5;font-size:.9rem;font-weight:400;margin-left:8px}
.hero .px{font-size:1.9rem;font-weight:700;margin-top:4px}
.up{color:#00d09c;font-size:1rem;font-weight:600}.dn{color:#ff5252;font-size:1rem;font-weight:600}
.verdict{font-size:1.15rem;font-weight:800;margin-top:10px;letter-spacing:.04em}
.hero.buy .verdict{color:#00d09c}.hero.sell .verdict{color:#ff5252}.hero.hold .verdict{color:#ffb020}
.hero .left{min-width:250px}.hero .right{flex:1;min-width:260px;color:#c9d4df;line-height:1.55;font-size:.97rem;align-self:center}
.card{border:1px solid #1f2a36;border-radius:14px;padding:14px 18px;background:#121a23;margin-bottom:12px}
.card h4{margin:0 0 8px;font-size:.95rem;color:#9fb0c0;font-weight:600}
.rng{height:8px;border-radius:6px;background:#1c2733;position:relative;margin:8px 0 4px}
.rng .dot{position:absolute;top:-4px;width:16px;height:16px;border-radius:50%;background:#00d09c;border:3px solid #0b0f14;transform:translateX(-8px)}
.rngl{display:flex;justify-content:space-between;color:#8b98a5;font-size:.78rem}
.check{display:flex;gap:10px;padding:7px 0;border-bottom:1px solid #1c2733;font-size:.93rem}.check:last-child{border:0}
.check .d{color:#8b98a5;font-size:.82rem}
[data-testid="stMetricValue"]{font-size:1.35rem}
@media (max-width:700px){.hero{padding:14px 16px}.hero .px{font-size:1.5rem}.block-container{padding:1rem .7rem}}
"""


def chip(text, kind=""):
    return f'<span class="chip {kind}">{text}</span>'


def hero_html(sym, name, price, chg_pct, verdict, vclass, conf_line, summary):
    chg = f'<span class="{"up" if chg_pct >= 0 else "dn"}">{"▲" if chg_pct >= 0 else "▼"} {abs(chg_pct):.2f}%</span>'
    return (f'<div class="hero {vclass}"><div class="left"><div class="sym">{sym}<span class="nm">{name or ""}</span></div>'
            f'<div class="px">{price} {chg}</div><div class="verdict">{verdict}</div>'
            f'<div class="sub">{conf_line}</div></div><div class="right">{summary}</div></div>')


def range_bar(lo, hi, px, lo_txt, hi_txt, label):
    pct = 0 if hi <= lo else max(0, min(100, (px - lo) / (hi - lo) * 100))
    return (f'<div class="card"><h4>{label}</h4><div class="rng"><div class="dot" style="left:{pct:.0f}%"></div></div>'
            f'<div class="rngl"><span>{lo_txt}</span><span>{pct:.0f}% of range</span><span>{hi_txt}</span></div></div>')


def checklist(rows):
    icon = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
    return '<div class="card">' + "".join(
        f'<div class="check"><div>{icon[r["status"]]}</div><div><b>{r["check"]}</b><div class="d">{r["detail"]}</div></div></div>'
        for r in rows) + "</div>"
