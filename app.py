"""Front-Desk Checkout Assistant built with Streamlit.

Start with: streamlit run app.py
The app only reads the anonymized files in artifacts/ (created by notebooks 01-04).
Offers are saved in artifacts/pilot_log.csv. Set SALON_PILOT_LOG to use another file.
"""
import html
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from salon import checkout
from salon.icons import TABLER_PATHS, icon
from salon.talking_points import talking_point

ART = ROOT / "artifacts"
PILOT_LOG = Path(os.environ.get("SALON_PILOT_LOG", ART / "pilot_log.csv"))
UNKNOWN = "Unknown (walk-in)"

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
[data-testid="stMainBlockContainer"], .block-container { max-width: 1480px; padding: 0.8rem 2.2rem 1rem; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0.6rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--border); box-shadow: var(--shadow); }
.tabler-icon { display: inline-block; vertical-align: middle; flex-shrink: 0; }

[class*="st-key-card_"], .card {
  background: var(--surface); border: 1px solid var(--border) !important;
  border-radius: var(--radius); box-shadow: var(--shadow);
}
[class*="st-key-card_"] { padding: 2px 15px 12px; gap: 0.3rem; }
[class*="st-key-card_rec_"] { padding: 10px 15px 5px; }
[class*="st-key-card_rec_"] [data-testid="stVerticalBlock"] { gap: 0.4rem; }
[class*="st-key-card_rec_"] [data-testid="stExpander"] details { border: 0; background: transparent; }
[class*="st-key-card_rec_"] [data-testid="stExpander"] summary { padding: 1px 0; min-height: 0; color: var(--text-tertiary); }
[class*="st-key-card_rec_"] [data-testid="stExpander"] summary p { font-size: 11.5px; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.card { padding: 0 15px 11px; }
.card-header { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 9px 0 6px; }
.card-title { display: inline-flex; align-items: center; gap: 7px; font-size: 0.9rem; font-weight: 650; color: var(--text-secondary); }
.card-meta { font-size: 10.5px; color: var(--text-tertiary); font-variant-numeric: tabular-nums; }

.app-head { display: flex; align-items: center; gap: 13px; margin: 0; }
.brand-chip {
  width: 40px; height: 40px; min-width: 40px; border-radius: 50%; display: grid; place-items: center;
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

.rec-grid { display: grid; grid-template-columns: 1.1fr 1fr; gap: 20px; align-items: center; }
@media (max-width: 1000px) { .rec-grid { grid-template-columns: 1fr; gap: 8px; } }
.rec-head { display: flex; align-items: center; gap: 10px; padding: 0 0 7px; }
.rank-badge {
  width: 22px; height: 22px; min-width: 22px; border-radius: 50%; display: grid; place-items: center;
  font-size: 10.5px; font-weight: 620; font-variant-numeric: tabular-nums; color: var(--on-color); background: var(--stale);
}
.rank-badge.status-good { background: var(--good); color: var(--on-color); }
.rank-badge.status-accent { background: var(--accent); color: var(--on-color); }
.rank-badge.status-watch { background: var(--watch); color: var(--on-color); }
.kind-chip { width: 34px; height: 34px; min-width: 34px; border-radius: 50%; display: grid; place-items: center; color: var(--on-color); }
.kind-item { background: var(--kind-item); }
.kind-category { background: var(--kind-category); }
.kind-fallback { background: var(--kind-popular); }
.kind-booking { background: var(--kind-booking); }
.rec-info { flex: 1; min-width: 0; }
.rec-name { line-height: 1.35; font-size: 14px; font-weight: 620; letter-spacing: -0.01em; color: var(--text); }
.rec-sub { font-size: 11.5px; color: var(--text-tertiary); margin-top: 1px; }
.rec-price { font-family: var(--mono); font-size: 15px; font-weight: 600; color: var(--text); white-space: nowrap; }
.rec-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 6px; }
.rec-caption { font-size: 12px; color: var(--text-secondary); line-height: 1.45; margin: 0 !important; }
.talking-point {
  padding: 10px 12px; border-radius: var(--radius-sm); background: var(--accent-soft); border: 1px solid var(--accent-border);
  font-size: 12.5px; font-weight: 500; line-height: 1.5; color: var(--text);
}
.talking-point .section-label { color: var(--accent); margin: 0 0 4px; }

.tip { position: relative; cursor: help; }
.tip:hover::after {
  content: attr(data-tip); position: absolute; right: 0; top: calc(100% + 6px); z-index: 100; width: 250px;
  background: var(--text); color: var(--on-color); font-size: 11px; font-weight: 500; line-height: 1.4;
  text-transform: none; letter-spacing: 0; padding: 6px 9px; border-radius: 6px; box-shadow: var(--shadow-lg); white-space: normal;
}

.client-strip { display: flex; align-items: center; gap: 12px; padding-top: 11px; }
.client-history { font-size: 12.5px; color: var(--text-secondary); margin-top: 1px; }
.client-pills { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
.client-strip + .note { margin: 10px 0 0; }

.rank-row {
  display: flex; align-items: center; gap: 10px; padding: 8px 10px; margin-bottom: 4px; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--surface-elevated);
}
.rank-row .rec-name { font-size: 12.5px; }
.rank-row .rec-sub { line-height: 1.4; }
.explain { font-size: 12px; line-height: 1.55; color: var(--text-secondary); margin: 0; padding-left: 0; list-style: none; }
.explain li { padding: 7px 0; border-top: 1px solid var(--border); }

.saved { display: flex; align-items: center; gap: 5px; font-size: 11px; color: var(--good); }
.saved-error { color: var(--critical); }
.pilot-table { width: 100%; max-width: 560px; font-size: 12.5px; font-variant-numeric: tabular-nums; border-collapse: collapse; }
.pilot-table th, .pilot-table td { text-align: left; padding: 6px 10px 6px 0; border: 0; border-bottom: 1px solid var(--border); }
.pilot-table th { font-size: 10.5px; color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.05em; }
[class*="st-key-log_"] button { min-height: 30px; padding: 3px 8px; }
[class*="st-key-log_"] button p { font-size: 11.5px; }

.foot { display: flex; align-items: center; gap: 7px; font-size: 11px; color: var(--text-tertiary); margin-top: 4px; }
</style>
"""
st.html(STYLE)

BADGES = {  # tier: (text, colour, icon, meaning)
    "proven": ("Strong evidence", "good", "circle-check",
               "the pattern is clear in the older sales and it came back in the newest sales."),
    "promising": ("Some evidence", "accent", "trending-up", "only one of these two checks was passed."),
    "exploratory": ("Exploratory", "watch", "bulb", "not enough proof yet, so use it as an idea and not as a fact."),
}
TIER_STATUS = {"Champion": "good", "Active Regular": "good", "At-Risk Regular": "watch"}
KIND_ICON = {"item": "target", "category": "category-2", "fallback": "shopping-cart"}


@st.cache_data
def load():
    items = pd.read_csv(ART / "items.csv", index_col="item_code")
    rules = pd.read_csv(ART / "rules_validated.csv")
    for c in ["antecedent_codes", "consequent_codes"]:
        rules[c] = rules[c].str.split("|")
    clients = pd.read_csv(ART / "client_segments.csv", index_col="customer_code")[["persona", "RFM_Tier"]]
    clients = clients.join(pd.read_csv(ART / "client_history.csv", index_col="customer_code"))
    lines = pd.read_parquet(ART / "clean_lines.parquet", columns=["line_class", "base_code", "day"])
    return {
        "services": items[items["kind"] == "service"], "rules": rules, "clients": clients,
        "cat_rules": pd.read_csv(ART / "category_rules_validated.csv"),
        "choices": pd.read_csv(ART / "category_products.csv"),
        "products": pd.read_csv(ART / "products.csv", index_col="item_code"),
        "personas": sorted(pd.read_csv(ART / "cluster_profiles.csv")["persona"]),
        "rates": pd.read_csv(ART / "propensity_metrics.csv").iloc[0][["rate_bought_before", "rate_not_bought_before"]],
        "recent": checkout.recent_treatments(lines), "last_day": lines["day"].max(),
    }


data = load()
services, rules, cat_rules, products = data["services"], data["rules"], data["cat_rules"], data["products"]
visited, sold = data["recent"]
starred = checkout.starred_treatments(services, rules, cat_rules)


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


def badge(tier: str) -> str:
    text, status, icon_name, _ = BADGES[tier]
    return f'<span class="pill status-{status}">{icon(icon_name, 11)} {text}</span>'


def client_strip(code: str, client, persona: str, package: bool) -> str:
    """One row with persona, value tier and the purchase history of the client."""
    who = code if client is not None else "Walk-in"
    title = persona if client is None and persona == UNKNOWN else f"{who} · {persona}"
    history, extra = "No Customer Code: walk-in or new client", ""
    if client is not None:
        history = checkout.history_text(client)
        tier = client["RFM_Tier"]
        extra = f'<span class="pill status-{TIER_STATUS.get(tier, "stale")}">{icon("crown", 11)} {e(tier)}</span>'
        if client["prior_retail_visits"] > 0 and not package:
            before, others = data["rates"]
            tip = (f"On the newest visits, clients who had bought products before bought again on {before:.0%} of "
                   f"visits, others on {others:.0%}")
            extra += (f'<span class="pill status-good tip" data-tip="{e(tip)}">{icon("shopping-bag", 11)} '
                      'Retail-friendly client</span>')
    out = (f'<div class="client-strip"><span class="kind-chip kind-booking">{icon("user-circle", 17)}</span>'
           f'<div class="rec-info"><div class="rec-name">{e(title)}'
           f'</div><div class="client-history">{e(history)}</div></div><div class="client-pills">{extra}</div></div>')
    if client is not None and client["RFM_Tier"] == "At-Risk Regular":
        out += note("watch", "alert-triangle", "At-Risk Regular: this client has not come for a while. Offer to book "
                                               "the next session today with the current win-back offer.")
    return f'<div class="card">{out}</div>'


def card_markup(rank: int, c: dict, persona: str | None) -> str:
    """Product, price, evidence and talking point of one card."""
    known = c["product"] in products.index
    name = products.loc[c["product"], "item_name"] if known else c.get("product_name", c["product"])
    category = products.loc[c["product"], "category"] if known else "Other Retail"
    price = products.loc[c["product"], "unit_price"] if known else float("nan")
    trial = checkout.trial_size(c["product"], products)
    source = {"item": f'After {c["treatment"]}',
              "category": f'After {c["service_category"]} ({c["treatment"]})',
              "fallback": f'Most bought after {c["service_category"]} ({c["treatment"]})'}[c["kind"]]
    pitch = talking_point(c["service_category"], name, category, persona, trial=trial[0] if trial else None)
    chip = ""
    if trial and persona and ("Package" in persona or "Promo" in persona):
        chip = (f'<div class="flag-chip">{icon("bulb", 14)} Smaller size: {e(trial[0])} ({fmt_myr(trial[1])}), '
                'check the stock</div>')
    status = BADGES[c["evidence_tier"]][1]
    return (f'<div class="rec-grid"><div><div class="rec-head"><span class="rank-badge status-{status}">{rank}</span>'
            f'<span class="kind-chip kind-{c["kind"]}">{icon(KIND_ICON[c["kind"]], 17)}</span>'
            f'<div class="rec-info"><div class="rec-name">{e(name)}</div>'
            f'<div class="rec-sub" title="{e(source)}">{e(source)}</div></div></div>'
            f'<div class="rec-pills">{badge(c["evidence_tier"])}<span class="rec-price">{fmt_myr(price)}</span></div>'
            f'<p class="rec-caption">{e(checkout.evidence_line(c))}</p></div>'
            f'<div class="rec-pitch"><div class="talking-point">{label("message-chatbot", "Talking point")}{e(pitch)}'
            f'</div>{chip}</div></div>')


def explain_markup(c: dict) -> str:
    """The numbers of one card, one sentence each, and the meaning of the three badges."""
    what = "a product of this type" if c["kind"] == "category" else "the product"
    if c["kind"] == "fallback":
        rows = [("Lift", f'{c["lift"]:.1f}x', "how often these clients buy the product compared with the average "
                                              "treatment client (1x = no difference)."),
                ("Confidence", f'{c["attach_share"]:.1%}', "the share of visits with this type of treatment that "
                                                           "included the product."),
                ("Zhang and q-value", "not calculated", "there are too few visits for a rule.")]
    else:
        q = "not tested" if pd.isna(c["q_value"]) else f'{c["q_value"]:.2f}'
        rows = [("Lift", f'{c["lift"]:.1f}x', f"how often these clients buy {what} compared with the average "
                 f'treatment client. The card shows {c["shrunk_lift"]:.1f}x, a careful estimate that moves closer to '
                 "1x when there are few visits."),
                ("Confidence", f'{c["confidence"]:.1%}', f"the share of visits with this treatment that included {what}."),
                ("Zhang", f'{c["zhangs_metric"]:+.2f}', "+1 = clients buy it much more often with this treatment than "
                                                       "without it, 0 = no link, below 0 = less often."),
                ("q-value", q, "the expected share of false alarms among patterns at least this strong. It is strict "
                               "because we checked many pairs at once."),
                ("P(lift &gt; 1)", checkout.certainty(c["prob_lift_gt1"]), "the chance that the lift is really above 1x, "
                 "if we look at this pair alone and ignore that we checked many pairs.")]
    metrics = "".join(f"<li><b>{name}</b> {value}: {text}</li>" for name, value, text in rows)
    meanings = "".join(f"<li>{badge(tier)} {BADGES[tier][3]}</li>" for tier in checkout.TIERS)
    return f'<ul class="explain">{metrics}{meanings}</ul>'


def log_buttons(c: dict, code: str | None, selected: list[str]):
    """Three buttons for the pilot. Each click adds one row to the pilot log."""
    message = ""  # shown below the buttons, so that they do not move after a click
    for outcome, text in [("bought", "Offered - bought"), ("not bought", "Offered - not bought"),
                          ("not offered", "Not offered")]:
        if st.button(text, key=f"log_{c['product']}_{outcome}", width="stretch"):
            try:
                checkout.log_offer(PILOT_LOG, code, selected, c["product"], c["evidence_tier"], outcome)
                message = (f'<div class="saved">{icon("circle-check", 12)} Saved: {outcome}</div>')
            except OSError:
                message = ('<div class="saved saved-error">The answer could not be saved. Is the pilot log open in '
                           'another program?</div>')
    if message:
        show(message)


with st.sidebar:
    show(label("user-search", "Client"))
    code = st.text_input("Customer Code (optional)", placeholder="e.g. CS00142", key="code").strip().upper()
    client = data["clients"].loc[code] if code in data["clients"].index else None
    if code and client is None:
        show(note("watch", "alert-triangle", "Customer Code not found. The client is treated as a walk-in."))
    client_key = code if client is not None else checkout.WALK_IN
    personas = [UNKNOWN] + data["personas"]
    default = client["persona"] if client is not None and client["persona"] in personas else UNKNOWN
    persona = st.selectbox("Persona", personas, index=personas.index(default), key=f"persona_{client_key}",
                           help="Filled in from the Customer Code. Change it if you know the client better.")
    package = st.checkbox("Paid with package", key="package",
                          help="The client pays this visit with a prepaid package.")
    st.divider()
    show(label("adjustments-horizontal", "Settings"))
    solid_only = st.toggle("Only strong or some evidence", key="solid_only", help="Hide the exploratory suggestions.")

show(f'<div class="app-head"><div class="brand-chip">{icon("massage", 22)}</div><div>'
     '<div class="app-title">Front-Desk Checkout Assistant</div>'
     '<div class="app-sub">What to offer after the treatment, how sure we are, and what to say.</div></div></div>')
show(client_strip(code, client, persona, package))

with st.container(key="card_treatments"):
    show(card_header("hand-finger", "Completed treatment(s)",
                     "★ = we have strong or some evidence for a product after this treatment"))
    box, option = st.columns([5, 1.15], vertical_alignment="center")
    older = option.checkbox("Show older treatments", key="older", help="Also show treatments without any visit in the "
                                                                       "last 12 months of the data.")
    keep = visited | set(st.session_state.get("treatments", []))
    options = sorted(services.index if older else services.index[services.index.isin(keep)],
                     key=lambda c: (c not in starred, services.loc[c, "item_name"].lower()))
    selected = box.multiselect("Completed treatment(s)", options, key="treatments", label_visibility="collapsed",
                               format_func=lambda c: ("★ " if c in starred else "") + services.loc[c, "item_name"],
                               placeholder="Start typing a treatment name…")

if not selected:
    show(note("empty", "hand-finger", "Choose at least one treatment to see recommendations."))
else:
    cards = checkout.product_cards(selected, services, rules, cat_rules, data["choices"], solid_only)
    if not cards and solid_only:
        show(note("empty", "info-circle", "No pattern with strong or some evidence for this treatment yet. Switch off "
                                          "“Only strong or some evidence” to see exploratory ideas."))
    elif not cards:
        show(note("empty", "info-circle", "No product purchases after this type of treatment yet."))
    for rank, c in enumerate(cards, start=1):
        with st.container(key=f"card_rec_{rank}"):
            left, right = st.columns([5, 1.15], gap="medium", vertical_alignment="center")
            with left:
                show(card_markup(rank, c, None if persona == UNKNOWN else persona))
                with st.expander("What do these numbers mean?"):
                    show(explain_markup(c))
            with right:
                log_buttons(c, code if client is not None else None, selected)

    bookings = checkout.next_bookings(selected, rules, sold, solid_only)
    if not bookings.empty:
        rows = "".join(
            f'<div class="rank-row"><span class="kind-chip kind-booking">{icon("calendar-plus", 16)}</span>'
            f'<div class="rec-info"><div class="rec-name">{e(r["consequent_names"])}</div>'
            f'<div class="rec-sub">{e(checkout.evidence_line(r | {"kind": "item", "treatment": r["antecedent_names"]}))}'
            f'</div></div>{badge(r["evidence_tier"])}</div>' for r in bookings.to_dict("records"))
        show(f'<div class="card">{card_header("calendar-plus", "Suggest for the next booking")}{rows}</div>')

with st.expander("Pilot so far"):
    log = checkout.read_pilot_log(PILOT_LOG)
    if log.empty:
        show('<p class="rec-caption">No offers saved yet. Use the buttons next to a product.</p>')
    else:
        rows = "".join(
            f'<tr><td>{badge(tier)}</td><td>{int(r["offers"])}</td><td>{int(r["purchases"])}</td>'
            f'<td>{"-" if pd.isna(r["conversion"]) else format(r["conversion"], ".0%")}</td></tr>'
            for tier, r in checkout.pilot_summary(log).iterrows())
        show('<table class="pilot-table"><tr><th>Evidence</th><th>Offers</th><th>Purchases</th><th>Conversion</th></tr>'
             f'{rows}</table>')

last_day = data["last_day"]
show(f'<div class="foot">{icon("shield-lock", 13)} Anonymized sales history until {last_day.day} {last_day:%b %Y}. '
     'Clients are only identified by Customer Code.</div>')
