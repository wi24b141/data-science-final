"""Front-Desk Checkout Assistant built with Streamlit.

Start with: streamlit run app.py
The app only reads the anonymized files in artifacts/ (created by notebooks 01-03).
"""
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from salon.icons import TABLER_PATHS, icon
from salon.talking_points import talking_point

ART = ROOT / "artifacts"
UNKNOWN = "Unknown / walk-in"

FAVICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#6b4f3a"/><stop offset="1" stop-color="#4a3528"/></linearGradient></defs>'
    '<circle cx="32" cy="32" r="32" fill="url(#g)"/>'
    '<g transform="translate(12 12) scale(1.6667)" fill="none" stroke="#f8f7f4" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round">'
    + "".join(f'<path d="{d}"/>' for d in TABLER_PATHS["massage"])
    + "</g></svg>"
)
st.set_page_config(page_title="Front-Desk Checkout Assistant", page_icon=FAVICON, layout="wide")


STYLE = """
<style>
:root {
  --bg: #f3f0ea; --surface: #fdfcf9; --surface-elevated: #ffffff; --surface-sunken: #ebe8e2;
  --border: rgba(55, 48, 40, 0.08); --border-strong: rgba(55, 48, 40, 0.14);
  --text: #1f1d1a; --text-secondary: #5a554c; --text-tertiary: #8f897e;
  --accent: #6b4f3a; --accent-deep: #4a3528; --accent-soft: rgba(107, 79, 58, 0.08); --accent-border: rgba(107, 79, 58, 0.22);
  --on-color: #f8f7f4;
  --good: #3f5e49; --good-soft: rgba(63, 94, 73, 0.10);
  --watch: #b07d2a; --watch-soft: rgba(176, 125, 42, 0.10); --watch-text: #85591a;
  --critical: #9b3535; --critical-soft: rgba(155, 53, 53, 0.09);
  --stale: #8f897e; --stale-soft: rgba(143, 137, 126, 0.10);
  --kind-item: #4e6478; --kind-category: #4d6d6b; --kind-popular: #7d5d6a; --kind-booking: #5a5684;
  --shadow-sm: 0 1px 2px rgba(40, 35, 28, 0.04);
  --shadow: 0 3px 12px rgba(40, 35, 28, 0.05), 0 1px 3px rgba(40, 35, 28, 0.03);
  --shadow-lg: 0 10px 32px rgba(40, 35, 28, 0.06), 0 3px 10px rgba(40, 35, 28, 0.04);
  --radius: 14px; --radius-sm: 10px; --radius-xs: 6px;
  --mono: "SF Mono", "Cascadia Code", "Fira Code", ui-monospace, monospace;
}

[data-testid="stApp"] {
  background:
    radial-gradient(ellipse 90% 55% at 50% -15%, rgba(63, 94, 73, 0.035), transparent 55%),
    radial-gradient(ellipse 50% 40% at 100% 5%, rgba(107, 79, 58, 0.025), transparent 50%),
    var(--bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1480px; padding-top: 2.4rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--border); box-shadow: var(--shadow); }
.tabler-icon { display: inline-block; vertical-align: middle; flex-shrink: 0; }

[class*="st-key-card_"], .card {
  background: var(--surface); border: 1px solid var(--border) !important;
  border-radius: var(--radius); box-shadow: var(--shadow);
}
[class*="st-key-card_"] { padding: 4px 15px 15px; }
.card { padding: 0 15px 14px; margin-bottom: 14px; }
.card-header { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 13px 0 9px; }
.card-title { display: inline-flex; align-items: center; gap: 7px; font-size: 0.9rem; font-weight: 650; color: var(--text-secondary); }
.card-meta { font-size: 10.5px; color: var(--text-tertiary); font-variant-numeric: tabular-nums; }

.app-head { display: flex; align-items: center; gap: 13px; margin: 0 0 18px; }
.brand-chip {
  width: 46px; height: 46px; min-width: 46px; border-radius: 50%; display: grid; place-items: center;
  background: linear-gradient(145deg, var(--accent), var(--accent-deep)); color: var(--on-color);
  box-shadow: 0 2px 10px rgba(107, 79, 58, 0.22);
}
.app-title { font-size: 1.35rem; font-weight: 680; letter-spacing: -0.02em; color: var(--text); line-height: 1.2; }
.app-sub { font-size: 12.5px; color: var(--text-secondary); line-height: 1.45; margin-top: 2px; max-width: 760px; }

.section-label {
  display: flex; align-items: center; gap: 6px; font-size: 10.5px; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--text-tertiary); margin: 6px 0 2px;
}
[data-testid="stWidgetLabel"] p { font-size: 10.5px !important; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-tertiary); }
[data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p { font-size: 12.5px !important; font-weight: 520; text-transform: none; letter-spacing: 0; color: var(--text); }

.pill {
  display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; border-radius: 999px;
  font-size: 9.5px; font-weight: 620; text-transform: uppercase; letter-spacing: 0.05em; white-space: nowrap;
  background: var(--stale-soft); color: var(--stale);
}
.status-good { background: var(--good-soft); color: var(--good); }
.status-watch { background: var(--watch-soft); color: var(--watch-text); }
.status-critical { background: var(--critical-soft); color: var(--critical); }
.status-accent { background: var(--accent-soft); color: var(--accent); }
.flag-chip {
  display: inline-flex; align-items: center; gap: 5px; padding: 5px 9px; border-radius: var(--radius-xs);
  font-size: 11.5px; font-weight: 520; background: var(--watch-soft); color: var(--watch-text); margin-top: 8px;
}

.note {
  display: flex; align-items: flex-start; gap: 9px; padding: 10px 13px; font-size: 12.5px; line-height: 1.45;
  border-radius: var(--radius-sm); border: 1px solid transparent; margin: 4px 0 10px;
}
.note .tabler-icon { margin-top: 1px; }
.note-info { background: var(--accent-soft); color: var(--text); border-color: var(--accent-border); }
.note-watch { background: var(--watch-soft); color: var(--watch-text); border-color: rgba(176, 125, 42, 0.22); }
.note-empty {
  background: var(--surface); color: var(--text-tertiary); border: 1px dashed var(--border-strong);
  justify-content: center; padding: 26px 13px; box-shadow: var(--shadow-sm);
}

.rec-head { display: flex; align-items: center; gap: 10px; padding: 14px 0 10px; }
.rank-badge {
  width: 22px; height: 22px; min-width: 22px; border-radius: 50%; display: grid; place-items: center;
  font-size: 10.5px; font-weight: 620; font-variant-numeric: tabular-nums; color: var(--on-color); background: var(--stale);
}
.rank-badge.status-good { background: var(--good); color: var(--on-color); }
.rank-badge.status-watch { background: var(--watch); color: var(--on-color); }
.kind-chip { width: 34px; height: 34px; min-width: 34px; border-radius: 50%; display: grid; place-items: center; color: var(--on-color); }
.kind-item { background: var(--kind-item); }
.kind-category { background: var(--kind-category); }
.kind-popular { background: var(--kind-popular); }
.kind-booking { background: var(--kind-booking); }
.rec-info { flex: 1; min-width: 0; }
.rec-name { font-size: 14px; font-weight: 620; letter-spacing: -0.01em; color: var(--text); }
.rec-sub { font-size: 11.5px; color: var(--text-tertiary); margin-top: 1px; }
.rec-price { font-family: var(--mono); font-size: 15px; font-weight: 600; color: var(--text); white-space: nowrap; }
.rec-pills { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }
.metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 6px; margin-bottom: 10px; }
.metric {
  position: relative; padding: 8px 10px; border-radius: var(--radius-sm);
  background: var(--surface-elevated); border: 1px solid var(--border); cursor: help;
}
.metric-label { display: flex; align-items: center; gap: 5px; font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-tertiary); }
.metric-value { font-size: 17px; font-weight: 620; color: var(--text); font-variant-numeric: tabular-nums; margin-top: 2px; }
.rec-caption { font-size: 12px; color: var(--text-secondary); line-height: 1.5; margin: 0 0 10px; }
.talking-point {
  padding: 10px 12px; border-radius: var(--radius-sm); background: var(--accent-soft); border: 1px solid var(--accent-border);
  font-size: 12.5px; font-weight: 500; line-height: 1.5; color: var(--text);
}
.talking-point .section-label { color: var(--accent); margin: 0 0 4px; }

.tip:hover::after {
  content: attr(data-tip); position: absolute; left: 0; bottom: calc(100% + 6px); z-index: 100; width: 250px;
  background: var(--text); color: var(--on-color); font-size: 11px; font-weight: 500; line-height: 1.4;
  text-transform: none; letter-spacing: 0; padding: 6px 9px; border-radius: 6px; box-shadow: var(--shadow-lg); white-space: normal;
}
.metric-grid .tip:last-child:hover::after { left: auto; right: 0; }

.data-list { display: flex; flex-direction: column; gap: 7px; margin: 0; }
.data-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12px; }
.data-row dt { display: flex; align-items: center; gap: 6px; color: var(--text-tertiary); font-weight: 540; }
.data-row dd { margin: 0; font-variant-numeric: tabular-nums; font-weight: 580; text-align: right; color: var(--text); }
.persona-box {
  display: flex; align-items: center; gap: 10px; padding: 9px 10px; border-radius: var(--radius-sm);
  background: var(--surface-elevated); border: 1px solid var(--border); margin-bottom: 11px;
}
.persona-name { font-size: 12.5px; font-weight: 600; color: var(--text); line-height: 1.3; }
.persona-sub { font-size: 10.5px; color: var(--text-tertiary); }

.rank-row {
  display: flex; align-items: center; gap: 10px; padding: 8px 10px; margin-bottom: 4px; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--surface-elevated);
}
.rank-row .rec-name { font-size: 12.5px; }
.rank-row .rec-sub { line-height: 1.4; }
.rank-chevron { color: var(--text-tertiary); display: flex; }

details.card summary { list-style: none; cursor: pointer; }
details.card summary::-webkit-details-marker { display: none; }
details.card summary .rank-chevron { transition: transform 0.18s ease; }
details.card[open] summary .rank-chevron { transform: rotate(90deg); }
.explain { font-size: 12px; line-height: 1.55; color: var(--text-secondary); margin: 0; padding-left: 0; list-style: none; }
.explain li { padding: 7px 0; border-top: 1px solid var(--border); }

.foot { display: flex; align-items: center; gap: 7px; font-size: 11px; color: var(--text-tertiary); margin-top: 18px; }
</style>
"""
st.html(STYLE)


@st.cache_data
def load():
    items = pd.read_csv(ART / "items.csv", index_col="item_code")
    rules = pd.read_csv(ART / "rules_validated.csv")
    for c in ["antecedent_codes", "consequent_codes"]:
        rules[c] = rules[c].str.split("|")
    cat_rules = pd.read_csv(ART / "category_rules_validated.csv")
    choices = pd.read_csv(ART / "category_products.csv")
    segs = pd.read_csv(ART / "client_segments.csv", index_col="customer_code")
    profiles = pd.read_csv(ART / "cluster_profiles.csv")
    products = pd.read_csv(ART / "products.csv", index_col="item_code")
    return items, rules, cat_rules, choices, segs, profiles, products


items, rules, cat_rules, choices, segs, profiles, products = load()
services = items[items["kind"] == "service"]
rule_services = {c for codes in rules["antecedent_codes"] for c in codes}


def trial_size(code: str):
    """Cheaper variant of the same base product (e.g. 30ml instead of 200ml), if there is one."""
    price = products.loc[code, "unit_price"]
    same = products[(products["base_code"] == products.loc[code, "base_code"])
                     & (products.index != code) & (products["unit_price"] < price)]
    if same.empty:
        return None
    best = same.sort_values("unit_price").iloc[0]
    return best["item_name"], best["unit_price"]


def zhang_label(z: float) -> str:
    if z >= 0.8:
        return "very strong link"
    if z >= 0.5:
        return "strong link"
    if z >= 0.2:
        return "moderate link"
    return "weak link"


def fmt_myr(x) -> str:
    return "price n/a" if pd.isna(x) else f"MYR {x:,.0f}"


def e(x) -> str:
    return html.escape(str(x))


def show(markup: str, where=st):
    where.markdown(markup, unsafe_allow_html=True)


def label(icon_name: str, text: str) -> str:
    return f'<div class="section-label">{icon(icon_name, 13)} {text}</div>'


def card_header(icon_name: str, title: str, meta: str = "") -> str:
    meta_html = f'<span class="card-meta">{meta}</span>' if meta else ""
    return f'<div class="card-header"><span class="card-title">{icon(icon_name, 15)} {title}</span>{meta_html}</div>'


def note(kind: str, icon_name: str, text: str) -> str:
    return f'<div class="note note-{kind}">{icon(icon_name, 16)}<div>{text}</div></div>'


def metric(icon_name: str, name: str, value: str, tip: str) -> str:
    return (f'<div class="metric tip" data-tip="{e(tip)}"><div class="metric-label">{icon(icon_name, 12)} {name}</div>'
            f'<div class="metric-value">{e(value)}</div></div>')


def stability_pill(stable: bool) -> str:
    if stable:
        return f'<span class="pill status-good">{icon("circle-check", 11)} Still holds in recent months</span>'
    return f'<span class="pill status-watch">{icon("clock-hour-4", 11)} Older pattern, not confirmed in recent months</span>'


TIER_STATUS = {"Champion": "good", "Active Regular": "good", "At-Risk Regular": "watch"}


with st.sidebar:
    show(label("user-search", "Client"))
    code = st.text_input("Customer Code (optional)", placeholder="e.g. CS00142").strip().upper()
    client = segs.loc[code] if code and code in segs.index else None
    if code and client is None:
        show(note("watch", "alert-triangle", "Customer Code not found. The client is treated as a walk-in."))

    personas = [UNKNOWN] + sorted(profiles["persona"].tolist())
    default_persona = client["persona"] if client is not None else UNKNOWN
    persona = st.selectbox("Behavioral persona", personas, index=personas.index(default_persona),
                           help="Set automatically from the Customer Code. You can change it if you know the client better.")
    persona_arg = None if persona == UNKNOWN else persona

    st.divider()
    show(label("adjustments-horizontal", "Settings"))
    stable_only = st.toggle("Only patterns confirmed in recent months", value=False,
                            help="Only show rules that still hold in the last 20% of dates.")
    max_recs = st.slider("Max. product suggestions", 1, 5, 3)

show(f"""<div class="app-head"><div class="brand-chip">{icon("massage", 24)}</div><div>
<div class="app-title">Front-Desk Checkout Assistant</div>
<div class="app-sub">Select the treatment(s) the client just finished. The app suggests take-home products that
clients with the same treatment buy more often than average, together with a talking point.</div></div></div>""")

left, right = st.columns([2.1, 1], gap="medium")

client_html = card_header("user-circle", "Client", e(code) if client is not None else "Walk-in")
client_html += (f'<div class="persona-box"><span class="kind-chip kind-booking">{icon("user-circle", 17)}</span>'
                f'<div><div class="persona-name">{e(persona)}</div><div class="persona-sub">Behavioral persona</div></div></div>')
if client is not None:
    tier = client["RFM_Tier"]
    client_html += f"""<dl class="data-list">
<div class="data-row"><dt>{icon("crown", 13)} Value tier</dt><dd><span class="pill status-{TIER_STATUS.get(tier, 'accent')}">{e(tier)}</span></dd></div>
<div class="data-row"><dt>{icon("calendar-event", 13)} Visits</dt><dd>{int(client['N_Visits'])}</dd></div>
<div class="data-row"><dt>{icon("shopping-bag", 13)} Retail share of spend</dt><dd>{client['Retail_Spend_Ratio']:.0%}</dd></div>
<div class="data-row"><dt>{icon("package", 13)} Package visits</dt><dd>{client['Package_FOC_Ratio']:.0%}</dd></div>
</dl>"""
    if tier == "At-Risk Regular":
        client_html += note("watch", "alert-triangle", "At-Risk Regular: this client has not come for a while. Offer to "
                                                       "book the next session today with the current win-back offer.")
else:
    client_html += '<div class="rec-sub">Enter a Customer Code in the sidebar to see the client snapshot.</div>'
show(f'<div class="card">{client_html}</div>', right)

rule_categories = set(cat_rules["service_category"])
order = sorted(services.index, key=lambda c: (c not in rule_services, services.loc[c, "item_name"].lower()))
with left.container(key="card_treatments"):
    show(card_header("hand-finger", "Completed treatment(s)", "★ = proven product pairing"))
    selected = st.multiselect(
        "Completed treatment(s)", order,
        format_func=lambda c: ("★ " if c in rule_services else "") + services.loc[c, "item_name"],
        placeholder="Start typing a treatment name…", label_visibility="collapsed",
        help="★ = the treatment has its own proven product pairing. Treatments without ★ still get suggestions "
             "from their treatment category if the category has one.")

if not selected:
    show(note("empty", "hand-finger", "Choose at least one treatment to see recommendations."), left)
    st.stop()

sel = set(selected)
sel_cats = list(dict.fromkeys(services.loc[selected, "category"]))


def product_info(pcode: str, fallback_name: str = ""):
    if pcode in products.index:
        return products.loc[pcode, "item_name"], products.loc[pcode, "category"], products.loc[pcode, "unit_price"]
    return fallback_name or pcode, "Other Retail", float("nan")


def pitch_html(scat: str, pcode: str, pname: str, pcat: str) -> str:
    out = (f'<div class="talking-point">{label("message-chatbot", "Talking point")}'
           f'{e(talking_point(scat, pname, pcat, persona_arg))}</div>')
    if persona_arg and ("Package" in persona_arg or "Promo" in persona_arg) and pcode in products.index:
        t = trial_size(pcode)
        if t:
            out += (f'<div class="flag-chip">{icon("bulb", 14)} Cheaper option for this client: '
                    f'{e(t[0])} ({fmt_myr(t[1])})</div>')
    return out


rank = 0


def rec_card(kind: str, kind_icon: str, status: str, pname: str, sub: str, price, body: str) -> str:
    global rank
    rank += 1
    return (f'<div class="card"><div class="rec-head"><span class="rank-badge status-{status}">{rank}</span>'
            f'<span class="kind-chip kind-{kind}">{icon(kind_icon, 17)}</span>'
            f'<div class="rec-info"><div class="rec-name">{e(pname)}</div><div class="rec-sub">{sub}</div></div>'
            f'<div class="rec-price">{fmt_myr(price)}</div></div>{body}</div>')


sp = rules[(rules["direction"] == "S->P") & rules["antecedent_codes"].map(lambda a: set(a) <= sel)].copy()
if stable_only:
    sp = sp[sp["stable"]]
sp["product"] = sp["consequent_codes"].str[0]
sp = sp[~sp["product"].isin(sel)]
sp_all = sp.sort_values(["stable", "lift", "confidence"], ascending=False).drop_duplicates("product")
sp = sp_all.head(max_recs - 1 if max_recs > 1 else max_recs)
shown = set(sp["product"])

cr = cat_rules[cat_rules["service_category"].isin(sel_cats)].copy()
if stable_only:
    cr = cr[cr["stable"]]
cr = cr.sort_values(["stable", "lift"], ascending=False)
pick = choices[choices["active"] & (choices["visits_with_both"] >= 2) & (choices["lift"] > 1)]
cat_cards = []
for _, r in cr.iterrows():
    if len(shown) + len(cat_cards) >= max_recs:
        break
    cand = pick[(pick["service_category"] == r["service_category"]) & (pick["retail_category"] == r["retail_category"])
                & ~pick["item_code"].isin(shown | {c["item_code"] for c in cat_cards})]
    if len(cand):
        cat_cards.append({**r.to_dict(), **cand.iloc[0].add_prefix("p_").to_dict(), "item_code": cand.iloc[0]["item_code"]})
if not cat_cards:
    sp = sp_all.head(max_recs)

with left:
    show(card_header("shopping-bag", "Recommended take-home products", f"{len(sel)} treatment(s) selected"))
    if sp.empty and not cat_cards:
        show(note("info", "info-circle", "There is no proven product pairing for this treatment or its category yet. "
                  "These are the products that clients with the same type of treatment buy most often."))
        fb = (choices[choices["service_category"].isin(sel_cats) & choices["active"] & ~choices["item_code"].isin(sel)]
              .sort_values(["visits_with_both", "lift"], ascending=False).drop_duplicates("item_code").head(max_recs))
        if fb.empty:
            show(note("watch", "alert-triangle", "No retail purchase history for this treatment category yet."))
        for _, r in fb.iterrows():
            pname, pcat, price = product_info(r["item_code"], r["product_name"])
            body = (f'<p class="rec-caption">Bought in {r["attach_share"]:.1%} of {e(r["service_category"])} visits '
                    f'({int(r["visits_with_both"])} visits)</p>'
                    + pitch_html(r["service_category"], r["item_code"], pname, pcat))
            show(rec_card("popular", "shopping-cart", "stale", pname, e(pcat), price, body))

    for _, r in sp.iterrows():
        pcode = r["product"]
        pname, pcat, price = product_info(pcode, r["consequent_names"])
        scat = services.loc[r["antecedent_codes"][0], "category"]
        n_b, n_c = int(r["n_baskets_with_rule"]), int(r["n_clients_with_rule"])
        body = (f'<div class="rec-pills"><span class="pill status-accent">{icon("target", 11)} Proven for this treatment</span>'
                f'{stability_pill(r["stable"])}</div><div class="metric-grid">'
                + metric("trending-up", "Lift", f"{r['lift']:.1f}×", "How many times more likely the client is to buy "
                         "the product after this treatment, compared to the average treatment client. 1× = no effect.")
                + metric("percentage", "Confidence", f"{r['confidence']:.0%}", "Share of clients with this treatment "
                         "who bought the product in the same visit.")
                + metric("link", "Zhang", f"{r['zhangs_metric']:+.2f}", "Strength of the link from -1 (clients avoid "
                         "it) to +1 (always bought together). Above 0 = positive link.")
                + metric("receipt", "Evidence", f"{n_b} visits", f"Seen in {n_b} visits by {n_c} different clients. "
                         "The rule is specific to this treatment, so the evidence is thin. Use it as a strong hint.")
                + f'</div><p class="rec-caption">Clients with this treatment are {r["lift"]:.1f}× more likely '
                  f'to buy this product ({zhang_label(r["zhangs_metric"])}).</p>'
                + pitch_html(scat, pcode, pname, pcat))
        sub = f'{e(pcat)} · proven for {e(r["antecedent_names"])}'
        show(rec_card("item", "target", "good" if r["stable"] else "watch", pname, sub, price, body))

    for c in cat_cards:
        pcode = c["item_code"]
        pname, pcat, price = product_info(pcode, c["p_product_name"])
        n_b, n_c, p_v = int(c["n_baskets_with_rule"]), int(c["n_clients_with_rule"]), int(c["p_visits_with_both"])
        body = (f'<div class="rec-pills"><span class="pill status-accent">{icon("category-2", 11)} Proven for the '
                f'treatment category</span>{stability_pill(c["stable"])}</div><div class="metric-grid">'
                + metric("trending-up", "Category lift", f"{c['lift']:.1f}×", f"After a {c['service_category']} "
                         "treatment, clients are this many times more likely than the average treatment client to buy "
                         f"a {c['retail_category']} product.")
                + metric("percentage", "Confidence", f"{c['confidence']:.0%}", f"Share of {c['service_category']} "
                         f"visits that include a {c['retail_category']} product.")
                + metric("receipt", "Evidence", f"{n_b} visits", f"The category pattern was seen in {n_b} visits by "
                         f"{n_c} different clients.")
                + metric("shopping-cart", "This product", f"{p_v} visits", f"Bought on {p_v} {c['service_category']} "
                         f"visits ({c['p_attach_share']:.1%}), {c['p_lift']:.1f}× its rate on other treatment visits. "
                         f"It is the most bought {c['retail_category']} product after these treatments.")
                + f'</div><p class="rec-caption">Clients after {e(c["service_category"])} treatments are '
                  f'{c["lift"]:.1f}× more likely to buy {e(c["retail_category"].lower())}. This is the product '
                  'they choose most often.</p>'
                + pitch_html(c["service_category"], pcode, pname, pcat))
        sub = f'{e(pcat)} · proven for all {e(c["service_category"])} treatments'
        show(rec_card("category", "category-2", "good" if c["stable"] else "watch", pname, sub, price, body))

ss = rules[(rules["direction"] == "S->S") & rules["antecedent_codes"].map(lambda a: set(a) <= sel)].copy()
ss["next"] = ss["consequent_codes"].str[0]
ss = ss[~ss["next"].isin(sel)]
if stable_only:
    ss = ss[ss["stable"]]
ss = ss.sort_values(["stable", "lift"], ascending=False).drop_duplicates("next").head(3)
if not ss.empty:
    rows = "".join(
        f'<div class="rank-row"><span class="kind-chip kind-booking">{icon("calendar-plus", 16)}</span>'
        f'<div class="rec-info"><div class="rec-name">{e(r["consequent_names"])}</div>'
        f'<div class="rec-sub">Clients with {e(r["antecedent_names"])} are {r["lift"]:.0f}× more likely to also '
        f'book it ({r["confidence"]:.0%} did).</div></div><span class="rank-chevron">{icon("chevron-right", 15)}</span></div>'
        for _, r in ss.iterrows())
    show(f'<div class="card">{card_header("calendar-plus", "Suggest for the next booking")}{rows}</div>', right)

show(f"""<details class="card"><summary>{card_header("info-circle", "What do these numbers mean?",
     '<span class="rank-chevron">' + icon("chevron-right", 15) + '</span>')}</summary><ul class="explain">
<li>Lift ("How much more likely?"): a lift of 3× means that clients with this treatment buy the product three times
  as often as clients in general. We count everything above 1.2× as a real pattern.</li>
<li>Confidence ("How often does it happen today?"): 10% means that 1 in 10 clients with this treatment already buy the
  product. Low confidence with high lift is an opportunity: the link is real, but most clients never get the offer.</li>
<li>Zhang's metric ("How reliable is the link?"): goes from -1 to +1. Values near +1 mean the two are almost always
  bought together. Values of 0 or lower mean there is no link.</li>
<li>{icon("target", 13)} Proven for this treatment / {icon("category-2", 13)} proven for the treatment category: a
  treatment suggestion comes from clients who had exactly this treatment. It is specific, but based on few visits. A
  category suggestion comes from the whole treatment category (e.g. all laser treatments). It is based on many more
  visits, and the product shown is the one these clients choose most often in that product category.</li>
<li>Still holds in recent months: the pattern was found in older sales and checked again on the last 20% of
  dates.</li>
<li>Persona: the buying style of the client (e.g. Skincare Retail Buyers, Prepaid Package Redeemers). It changes how to
  pitch (full-size routine, trial size or member offer), not what to recommend.</li>
</ul></details>""", right)

show(f'<div class="foot">{icon("shield-lock", 13)} Data: anonymized salon POS history (clients are only identified '
     'by Customer Code). Recommendations come from FP-Growth association rules on item and category level, see '
     'notebooks 02-03.</div>')
