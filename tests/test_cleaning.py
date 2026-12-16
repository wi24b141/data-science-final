import pandas as pd
import pytest

from salon import baskets, categories, cleaning, propensity, rules, segments


def raw_line(item_code, item_name, type_, total, package="No", foc="No", customer="CS00001", day="10-02-2025"):
    """One line with the column names of the raw POS export after loading."""
    return {"date_raw": f"{day} 03:00 PM", "reference_no": f"TK00001: IN00001-{customer}-{day}", "customer_code": customer,
            "item_code_raw": item_code, "item_name": item_name, "type": type_, "package_item": package, "prepaid": "No",
            "foc": foc, "price": total, "qty": 1, "line_discount": 0, "credit": 0, "line_total": total}


def clean(rows):
    """The same steps as cleaning.clean_ticket_lines, without the lookup tables."""
    raw = pd.DataFrame(rows).reindex(columns=[*rows[0], *cleaning.TICKET_LEVEL_COLS])
    return categories.add_categories(cleaning.classify_lines(cleaning.cast_types(raw)))


SKIN_TAG_VISIT = [
    raw_line("G00133", "SKIN TAG REMOVAL FACE", "G", 0),
    raw_line("S00070", "SKIN TAG REMOVAL", "S", 74.45, package="Yes"),
    raw_line("RCM60", "Biovegetal Relaxing Mask (75g)", "P", 811.51, package="Yes"),
]


def test_retail_package_component_is_not_paid_retail():
    lines = clean(SKIN_TAG_VISIT)
    assert lines["line_class"].tolist() == ["package_purchase", "paid_service", "package_component"]
    assert lines["is_paid_item"].tolist() == [False, True, False]
    assert baskets.basket_lines(lines)["item_code"].tolist() == ["S00070"]
    assert baskets.attachment_rate(baskets.session_summary(lines)) == 0
    assert propensity.visit_table(lines)["bought_retail"].tolist() == [0]


def test_other_retail_lines_keep_their_class():
    lines = clean([
        raw_line("RCM60", "Biovegetal Relaxing Mask (75g)", "P", 218),
        raw_line("L00001", "Pouch", "L", 50, package="Yes"),
        raw_line("RCM60", "Biovegetal Relaxing Mask (75g)", "P", 0, package="Yes"),
        raw_line("RCM60", "Biovegetal Relaxing Mask (75g)", "P", 218, package="Yes", foc="Yes"),
        raw_line("RCM60", "Biovegetal Relaxing Mask (75g)", "P", -218, package="Yes"),
    ])
    assert lines["line_class"].tolist() == ["paid_retail", "package_component", "promo_freebie", "promo_freebie", "refund"]


def test_package_components_are_client_value_but_not_retail_spend():
    lines = clean(SKIN_TAG_VISIT)
    assert segments.rfm_table(lines).loc["CS00001", "Monetary"] == pytest.approx(74.45 + 811.51)
    features = segments.behavioural_features(lines).loc["CS00001"]
    assert features["Retail_Spend_Ratio"] == 0
    assert features["Paid_Spend"] == pytest.approx(74.45)


def test_kind_override_harmony_facial():
    lines = clean([raw_line(" p00058", "HARMONY FACIAL", "P", 1104, package="Yes"),
                   raw_line("P00004", "Swiss Kit RM60", "P", 60)])
    assert lines["kind"].tolist() == ["service", "retail"]
    assert lines["line_class"].tolist() == ["paid_service", "paid_retail"]
    assert lines["category"].tolist()[0] == "Classic Facials"


def s_rule_lines(package_days):
    """Three visits with the services A and B. On package_days both lines are package items."""
    rows = []
    for day in ["01-02-2025", "02-02-2025", "03-02-2025"]:
        package = "Yes" if day in package_days else "No"
        rows += [raw_line("A", "HIFU", "S", 100, package, day=day), raw_line("B", "EMPulseX (EMS)", "S", 100, package, day=day)]
    return rows


RULE = pd.DataFrame({"antecedent_codes": [["A"]], "consequent_codes": [["B"]]})


@pytest.mark.parametrize("package_days, share, flag", [
    (["01-02-2025", "02-02-2025", "03-02-2025"], 1.0, True),
    (["01-02-2025"], 1 / 3, False),
    ([], 0.0, False),
])
def test_package_composition_flag(package_days, share, flag):
    out = rules.add_package_share(RULE, clean(s_rule_lines(package_days)))
    assert out.loc[0, "package_share"] == pytest.approx(share)
    assert bool(out.loc[0, "is_package_composition"]) is flag


def test_package_composition_needs_all_items_in_the_package():
    rows = s_rule_lines(["01-02-2025", "02-02-2025", "03-02-2025"])
    for r in rows:
        if r["item_code_raw"] == "B":
            r["package_item"] = "No"
    # a visit with only one of the two items does not support the rule and does not count
    rows.append(raw_line("A", "HIFU", "S", 100, "Yes", day="04-02-2025"))
    assert rules.add_package_share(RULE, clean(rows)).loc[0, "package_share"] == 0
