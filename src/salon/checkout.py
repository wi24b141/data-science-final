"""Logic behind the checkout screen: product cards, next booking, client history text and the pilot log."""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

TIERS = ["proven", "promising", "exploratory"]  # best first
SOLID_TIERS = ["proven", "promising"]
OUTCOMES = ["bought", "not bought", "not offered"]
PILOT_COLUMNS = ["timestamp", "customer_code", "treatment_codes", "product_code", "evidence_tier", "outcome"]
WALK_IN = "walk-in"
VISIT_CLASSES = ["paid_service", "foc_redemption", "zero_value_redemption"]


def recent_treatments(lines: pd.DataFrame, months: int = 12) -> tuple[set, set]:
    """Treatments of the last months of the data: (visited = paid or redeemed, sold = paid)."""
    recent = lines[lines["day"] > lines["day"].max() - pd.DateOffset(months=months)]
    visited = recent.loc[recent["line_class"].isin(VISIT_CLASSES), "base_code"]
    sold = recent.loc[recent["line_class"] == "paid_service", "base_code"]
    return set(visited), set(sold)


def starred_treatments(services: pd.DataFrame, rules: pd.DataFrame, cat_rules: pd.DataFrame) -> set:
    """Treatments with a proven or promising Service -> Retail rule of their own or of their category."""
    solid = rules[(rules["direction"] == "S->P") & rules["evidence_tier"].isin(SOLID_TIERS)]
    own = {codes[0] for codes in solid["antecedent_codes"] if len(codes) == 1}
    categories = cat_rules.loc[cat_rules["evidence_tier"].isin(SOLID_TIERS), "service_category"]
    return own | set(services.index[services["category"].isin(categories)])


def _rank(rules: pd.DataFrame) -> pd.DataFrame:
    """Best evidence tier first, then the highest shrunk lift."""
    order = rules["evidence_tier"].map(TIERS.index)
    return (rules.assign(_tier=order).sort_values(["_tier", "shrunk_lift"], ascending=[True, False], kind="stable")
                 .drop(columns="_tier"))


def product_cards(selected: list[str], services: pd.DataFrame, rules: pd.DataFrame, cat_rules: pd.DataFrame,
                  choices: pd.DataFrame, solid_only: bool = False, max_cards: int = 3) -> list[dict]:
    """Product suggestions for the selected treatments, best evidence first.

    Item rules and category rules are ranked together. A category rule shows the most bought product that is
    still sold. Free places are filled with the most bought products of the categories without any rule.
    """
    sel = set(selected)
    names = services.loc[list(dict.fromkeys(selected))].groupby("category", sort=False)["item_name"].agg(", ".join)

    item = rules[(rules["direction"] == "S->P") & rules["antecedent_codes"].map(lambda a: set(a) <= sel)]
    item = item.assign(kind="item", product=item["consequent_codes"].str[0], treatment=item["antecedent_names"],
                       service_category=item["antecedent_codes"].str[0].map(services["category"]))
    category = cat_rules[cat_rules["service_category"].isin(names.index)]
    category = category.assign(kind="category", treatment=category["service_category"].map(names))
    candidates = [r for part in (item, category) if len(part) for r in part.to_dict("records")]
    ranked = _rank(pd.DataFrame(candidates)).to_dict("records") if candidates else []

    buyable = choices[choices["active"]]
    pick = buyable[(buyable["visits_with_both"] >= 2) & (buyable["lift"] > 1)]
    cards, shown, covered = [], set(), set()
    for r in ranked:
        if r["kind"] == "category":
            options = pick[(pick["service_category"] == r["service_category"])
                           & (pick["retail_category"] == r["retail_category"]) & ~pick["item_code"].isin(shown)]
            if options.empty:
                continue
            best = options.sort_values(["visits_with_both", "lift"], ascending=False).iloc[0]
            r |= {"product": best["item_code"], "product_visits": int(best["visits_with_both"])}
        covered.add(r["service_category"])
        if r["product"] in shown or (solid_only and r["evidence_tier"] not in SOLID_TIERS):
            continue
        shown.add(r["product"])
        cards.append(r)
    if not solid_only:
        rest = buyable[buyable["service_category"].isin(set(names.index) - covered) & ~buyable["item_code"].isin(shown)]
        rest = rest.sort_values(["visits_with_both", "lift"], ascending=False).drop_duplicates("item_code")
        for r in rest.to_dict("records"):
            cards.append(r | {"kind": "fallback", "product": r["item_code"], "evidence_tier": "exploratory",
                              "treatment": names[r["service_category"]]})
    return cards[:max_cards]


def next_bookings(selected: list[str], rules: pd.DataFrame, sold: set, solid_only: bool = False,
                  max_rows: int = 2) -> pd.DataFrame:
    """Service -> Service rules for the next booking, with the suggested treatment in the column next.

    Package compositions are left out, and every treatment of the rule must still be sold.
    """
    sel = set(selected)
    r = rules[(rules["direction"] == "S->S") & ~rules["is_package_composition"].astype(bool)]
    r = r.assign(next=r["consequent_codes"].str[0])
    keep = [set(a) <= sel and n not in sel and {*a, n} <= sold for a, n in zip(r["antecedent_codes"], r["next"])]
    r = r[np.array(keep, dtype=bool)]
    if solid_only:
        r = r[r["evidence_tier"].isin(SOLID_TIERS)]
    return _rank(r).drop_duplicates("next").head(max_rows)


def certainty(p: float) -> str:
    """Probability as text, always rounded down."""
    return "over 99%" if p > 0.99 else f"{int(np.floor(round(p * 100, 6)))}%"


def holdout_line(card: dict) -> str:
    """What happened with the rule in the newest year of the data (the Test window of notebook 03)."""
    visits, bought = int(card["test_n_antecedent"]), int(card["test_n_rule"])
    if visits == 0:
        return "This treatment was not sold in the newest year, so we could not check it."
    if bought == 0:
        return "Not seen again in the newest year."
    what, after = ("", card["treatment"]) if card["kind"] == "item" else (
        f"{card['retail_category']} ", card["service_category"])
    return (f"Also seen in the newest year: {what}bought on {bought} of {visits} {after} "
            f"visit{'s' if visits != 1 else ''}.")


def evidence_line(card: dict) -> str:
    """The numbers behind a product card in plain sentences. Rules also say what happened in the newest year."""
    if card["kind"] == "fallback":
        n = int(card["visits_with_both"])
        return (f"Bought in {card['attach_share']:.1%} of {card['service_category']} visits "
                f"({n} visit{'s' if n != 1 else ''}).")
    counts = f"een in {int(card['n_baskets_with_rule'])} of {int(card['n_baskets_with_antecedent'])}"
    effect = (f"visits from {int(card['n_clients_with_rule'])} clients; {card['shrunk_lift']:.1f}x more likely than "
              "an average treatment client.")
    if card["kind"] == "item":
        return f"S{counts} {card['treatment']} {effect} {holdout_line(card)}"
    return (f"{card['retail_category']}: s{counts} {card['service_category']} {effect} "
            f"This product was bought on {card['product_visits']} of these visits. {holdout_line(card)}")


def history_text(row: pd.Series) -> str:
    """Product purchases of a client in one line, from a row of client_history.csv."""
    visits, retail = int(row["visit_days"]), int(row["prior_retail_visits"])
    if visits == 0:
        return "First visit"
    if retail == 0:
        return f"No earlier product purchase ({visits} earlier visit{'s' if visits != 1 else ''})"
    last = pd.Timestamp(row["last_product_date"])
    return (f"Bought products on {retail} of {visits} earlier visit{'s' if visits != 1 else ''}, "
            f"last product purchase {last.day} {last:%b %Y}")


def trial_size(code: str, products: pd.DataFrame) -> tuple[str, float] | None:
    """Cheapest smaller variant of the same base product (e.g. 30ml instead of 200ml), if there is one."""
    if code not in products.index:
        return None
    product = products.loc[code]
    same = products[(products["base_code"] == product["base_code"]) & (products["unit_price"] < product["unit_price"])]
    if same.empty:
        return None
    best = same.sort_values("unit_price").iloc[0]
    return best["item_name"], float(best["unit_price"])


def log_offer(path, customer_code: str | None, treatment_codes: list[str], product_code: str, evidence_tier: str,
              outcome: str) -> None:
    """Append one offer to the pilot log. The file is created with a header if it does not exist."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome: {outcome}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = [datetime.now().isoformat(timespec="seconds"), customer_code or WALK_IN, "|".join(treatment_codes),
           product_code, evidence_tier, outcome]
    is_new = not path.exists() or path.stat().st_size == 0
    pd.DataFrame([row], columns=PILOT_COLUMNS).to_csv(path, mode="a", header=is_new, index=False)


def read_pilot_log(path) -> pd.DataFrame:
    """The pilot log, or an empty table if there is no readable log."""
    empty = pd.DataFrame(columns=PILOT_COLUMNS)
    try:
        log = pd.read_csv(path, dtype=str, on_bad_lines="skip")
    except (OSError, ValueError):  # no file, or an empty or damaged one
        return empty
    return log if list(log.columns) == PILOT_COLUMNS else empty


def pilot_summary(log: pd.DataFrame) -> pd.DataFrame:
    """Offers, purchases and conversion rate per evidence tier. Products that were not offered do not count."""
    counts = pd.crosstab(log["evidence_tier"], log["outcome"]).reindex(index=TIERS, columns=OUTCOMES, fill_value=0)
    out = pd.DataFrame({"offers": counts["bought"] + counts["not bought"], "purchases": counts["bought"]})
    out["conversion"] = out["purchases"] / out["offers"].where(out["offers"] > 0)
    return out
