import numpy as np
import pandas as pd
import pytest

from salon import checkout as C
from salon.talking_points import PERSONA_ANGLE, talking_point

SERVICES = pd.DataFrame(
    {"item_name": ["Laser A", "Laser B", "Needles", "Body Tone"],
     "category": ["Laser & Energy Devices", "Laser & Energy Devices", "TCM & Wellness", "Slimming & Body Contouring"]},
    index=["L1", "L2", "T1", "B1"])


def rule(ante, cons, tier, lift, direction="S->P", package=False, test=(2, 13)):
    return {"direction": direction, "antecedent_codes": ante, "consequent_codes": [cons],
            "antecedent_names": " + ".join(SERVICES["item_name"].get(a, a) for a in ante), "consequent_names": cons,
            "evidence_tier": tier, "lift": lift + 0.5, "shrunk_lift": lift, "confidence": 0.05, "zhangs_metric": 0.4,
            "q_value": 0.3, "prob_lift_gt1": 0.956, "n_baskets_with_rule": 3, "n_baskets_with_antecedent": 60,
            "n_clients_with_rule": 3, "is_package_composition": package, "test_n_rule": test[0],
            "test_n_antecedent": test[1]}


RULES = pd.DataFrame([
    rule(["L1"], "P1", "exploratory", 9.0, test=(0, 13)),
    rule(["L1"], "P2", "promising", 1.5),
    rule(["L1"], "P3", "proven", 1.2, test=(0, 0)),
    rule(["L1"], "T1", "proven", 5.0, "S->S", package=True),
    rule(["L1"], "L2", "exploratory", 2.0, "S->S"),
    rule(["T1"], "B1", "promising", 8.0, "S->S"),
])
CAT_RULES = pd.DataFrame([
    {**rule([], "", "promising", 1.8), "service_category": "Laser & Energy Devices", "retail_category": "Masks",
     "n_baskets_with_rule": 33, "n_baskets_with_antecedent": 731, "n_clients_with_rule": 29,
     "test_n_rule": 4, "test_n_antecedent": 90},
]).drop(columns=["antecedent_codes", "consequent_codes", "antecedent_names", "consequent_names", "direction"])


def choice(service_category, retail_category, code, visits, lift=1.5, active=True):
    return {"service_category": service_category, "retail_category": retail_category, "item_code": code,
            "product_name": code, "active": active, "visits_with_both": visits, "category_visits": 100,
            "attach_share": visits / 100, "lift": lift}


CHOICES = pd.DataFrame([
    choice("Laser & Energy Devices", "Masks", "OLD", 20, active=False),
    choice("Laser & Energy Devices", "Masks", "M1", 17),
    choice("TCM & Wellness", "Masks", "P9", 2, lift=0.8),
    choice("TCM & Wellness", "Masks", "M1", 1),
])


def cards(selected, **kw):
    return C.product_cards(selected, SERVICES, RULES, CAT_RULES, CHOICES, **kw)


def test_cards_are_ranked_by_tier_and_then_by_shrunk_lift():
    out = cards(["L1"])
    assert [c["product"] for c in out] == ["P3", "M1", "P2"]
    assert [c["evidence_tier"] for c in out] == ["proven", "promising", "promising"]


def test_filter_drops_exploratory_cards():
    assert "P1" in [c["product"] for c in cards(["L1"], max_cards=9)]
    assert "P1" not in [c["product"] for c in cards(["L1"], max_cards=9, solid_only=True)]


def test_a_product_is_shown_once():
    both = pd.concat([RULES, pd.DataFrame([rule(["L1"], "M1", "exploratory", 4.0)])], ignore_index=True)
    out = C.product_cards(["L1"], SERVICES, both, CAT_RULES, CHOICES, max_cards=9)
    assert [c["product"] for c in out].count("M1") == 1
    assert next(c for c in out if c["product"] == "M1")["evidence_tier"] == "promising"


def test_card_uses_the_category_of_its_own_rule():
    out = cards(["T1", "L1"])
    assert {c["service_category"] for c in out} == {"Laser & Energy Devices"}
    assert all(c["treatment"] == "Laser A" for c in out)


def test_fallback_cards_are_exploratory_and_come_last():
    out = cards(["T1", "L2"], max_cards=3)
    assert [(c["product"], c["kind"]) for c in out] == [("M1", "category"), ("P9", "fallback")]
    assert out[-1]["evidence_tier"] == "exploratory"
    assert out[-1]["treatment"] == "Needles"
    assert C.product_cards(["T1"], SERVICES, RULES, CAT_RULES, CHOICES, solid_only=True) == []


def test_no_card_for_a_category_without_any_purchase():
    assert cards(["B1"]) == []
    assert cards([]) == []


def test_star_needs_a_service_to_retail_rule_with_evidence():
    assert C.starred_treatments(SERVICES, RULES, CAT_RULES) == {"L1", "L2"}  # T1 has only a service rule
    assert C.starred_treatments(SERVICES, RULES, CAT_RULES.assign(evidence_tier="exploratory")) == {"L1"}


def test_next_booking_hides_packages_and_old_treatments():
    sold = {"L1", "L2", "T1", "B1"}
    assert C.next_bookings(["L1"], RULES, sold)["next"].tolist() == ["L2"]
    assert C.next_bookings(["L1"], RULES, sold - {"L2"}).empty
    assert C.next_bookings(["T1"], RULES, sold - {"T1"}).empty
    assert C.next_bookings(["L1"], RULES, sold, solid_only=True).empty
    assert C.next_bookings(["L1", "T1"], RULES, sold)["next"].tolist() == ["B1", "L2"]
    assert len(C.next_bookings(["L1", "T1"], RULES, sold, max_rows=1)) == 1


def test_recent_treatments():
    L = pd.DataFrame({"line_class": ["paid_service", "foc_redemption", "paid_service", "paid_retail"],
                      "base_code": ["L1", "L2", "T1", "P1"],
                      "day": pd.to_datetime(["2025-06-01", "2025-06-01", "2024-01-01", "2025-11-15"])})
    visited, sold = C.recent_treatments(L)
    assert visited == {"L1", "L2"}
    assert sold == {"L1"}


@pytest.mark.parametrize("p, text", [(0.9999, "over 99%"), (0.956, "95%"), (0.9899, "98%"), (0.5671, "56%")])
def test_certainty_is_never_rounded_up(p, text):
    assert C.certainty(p) == text


def test_evidence_line():
    by_product = {c["product"]: c for c in cards(["L1"], max_cards=9)}
    assert C.evidence_line(by_product["P2"]) == (
        "Seen in 3 of 60 Laser A visits from 3 clients; 1.5x more likely than an average treatment client. "
        "Also seen in the newest year: bought on 2 of 13 Laser A visits.")
    assert C.evidence_line(by_product["M1"]) == (
        "Masks: seen in 33 of 731 Laser & Energy Devices visits from 29 clients; 1.8x more likely than an average "
        "treatment client. This product was bought on 17 of these visits. Also seen in the newest year: Masks bought "
        "on 4 of 90 Laser & Energy Devices visits.")
    assert C.evidence_line(by_product["P1"]) == (
        "Seen in 3 of 60 Laser A visits from 3 clients; 9.0x more likely than an average treatment client. "
        "Not seen again in the newest year.")
    assert C.evidence_line(by_product["P3"]).endswith(
        "average treatment client. This treatment was not sold in the newest year, so we could not check it.")
    fallback = cards(["T1"])[0]
    assert C.evidence_line(fallback) == "Bought in 2.0% of TCM & Wellness visits (2 visits)."


def test_holdout_line_with_one_visit():
    card = {"kind": "item", "treatment": "Laser A", "test_n_rule": 1, "test_n_antecedent": 1}
    assert C.holdout_line(card) == "Also seen in the newest year: bought on 1 of 1 Laser A visit."


def test_history_text():
    def row(visits, retail, last=None):
        return pd.Series({"visit_days": visits, "prior_retail_visits": retail, "last_product_date": last})
    assert C.history_text(row(9, 4, "2025-03-02")) == (
        "Bought products on 4 of 9 earlier visits, last product purchase 2 Mar 2025")
    assert C.history_text(row(9, 0, np.nan)) == "No earlier product purchase (9 earlier visits)"
    assert C.history_text(row(1, 0, np.nan)) == "No earlier product purchase (1 earlier visit)"
    assert C.history_text(row(0, 0, np.nan)) == "First visit"


def test_trial_size():
    products = pd.DataFrame({"item_name": ["Mask 50g", "Mask 15g", "Cream"], "unit_price": [250.0, 100.0, 300.0],
                             "base_code": ["M", "M", "C"]}, index=["M1", "M2", "C1"])
    assert C.trial_size("M1", products) == ("Mask 15g", 100.0)
    assert C.trial_size("M2", products) is None
    assert C.trial_size("C1", products) is None
    assert C.trial_size("unknown", products) is None


def test_pilot_log(tmp_path):
    path = tmp_path / "new folder" / "log.csv"
    assert C.read_pilot_log(path).empty
    C.log_offer(path, None, ["L1", "T1"], "P1", "promising", "bought")
    C.log_offer(path, "CS00001", ["L1"], "P1", "promising", "not bought")
    C.log_offer(path, "CS00001", ["L1"], "P2", "exploratory", "not offered")
    log = C.read_pilot_log(path)
    assert list(log.columns) == C.PILOT_COLUMNS
    assert log["customer_code"].tolist() == ["walk-in", "CS00001", "CS00001"]
    assert log.loc[0, "treatment_codes"] == "L1|T1"
    summary = C.pilot_summary(log)
    assert summary.loc["promising", ["offers", "purchases", "conversion"]].tolist() == [2, 1, 0.5]
    assert summary.loc["exploratory", "offers"] == 0
    assert pd.isna(summary.loc["exploratory", "conversion"])


def test_unknown_outcome_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        C.log_offer(tmp_path / "log.csv", None, ["L1"], "P1", "promising", "maybe")


def test_empty_or_damaged_pilot_log(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("")
    assert C.read_pilot_log(path).empty
    path.write_text("a,b\n1,2\n")
    assert C.read_pilot_log(path).empty


def test_package_pitch_offers_a_trial_size_only_if_there_is_one():
    args = ("Laser & Energy Devices", "Cream (50g)", "Moisturizers & Creams", "Prepaid Package Redeemers")
    assert "a trial or travel size of Cream (15g)" in talking_point(*args, trial="Cream (15g)")
    without = talking_point(*args)
    assert "trial or travel size" not in without and "Cream (50g)" in without
    buyer = talking_point(*args[:3], "Skincare Retail Buyers", trial="Cream (15g)")
    assert "full-size Cream (50g)" in buyer


def test_neutral_pitch_for_unknown_persona():
    text = talking_point("TCM & Wellness", "Oil", "Serums & Ampoules", None)
    assert PERSONA_ANGLE["default"].format(product="Oil") in text
    assert "Many clients" not in text  # only a few percent of the visits include a product
