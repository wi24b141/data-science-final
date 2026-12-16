"""Runs the whole app without a browser. Needs the artifacts from notebooks 01-04."""
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from salon import checkout, config

ROOT = Path(__file__).resolve().parents[1]
ART = config.ARTIFACTS_DIR
if not (ART / "client_history.csv").exists():
    pytest.skip("needs the artifacts from notebooks 01-04", allow_module_level=True)

LASER, HIFU, ACUPUNCTURE, EMS = "S00005", "S00062", "TCM", "S00067"
WALK_IN = "Unknown (walk-in)"
BADGES = ["Strong evidence", "Some evidence", "Exploratory"]
HOLDOUT_LINES = ["Also seen in the newest year: ", "Not seen again in the newest year.",
                 "This treatment was not sold in the newest year, so we could not check it."]


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "pilot_log.csv"
    monkeypatch.setenv("SALON_PILOT_LOG", str(path))
    return path


@pytest.fixture
def app(log_path):
    return run(AppTest.from_file(str(ROOT / "app.py"), default_timeout=60))


def run(at):
    at.run()
    assert not at.exception
    return at


def select(at, *codes, older=False):
    if older:
        at.checkbox(key="older").check()
        run(at)
    at.multiselect(key="treatments").set_value(list(codes))
    return run(at)


def text(at):
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def product_cards(at):
    """The head of every product card (badge, name, evidence line, talking point)."""
    return [m.value for m in at.markdown if 'class="rec-head"' in m.value]


def badges(at):
    return [next(b for b in BADGES if b in card) for card in product_cards(at)]


def clients():
    segs = pd.read_csv(ART / "client_segments.csv", index_col="customer_code")
    return segs.join(pd.read_csv(ART / "client_history.csv", index_col="customer_code"))


def client_code(mask):
    return clients()[mask].index[0]


def test_no_input(app):
    assert app.selectbox(key="persona_walk-in").value == WALK_IN
    assert "Choose at least one treatment" in text(app)
    assert product_cards(app) == []


def test_known_client_with_laser_treatment(app):
    code = client_code(lambda d: (d["persona"] == "Laser & Device Clients") & (d["prior_retail_visits"] > 1))
    app.text_input(key="code").set_value(f" {code.lower()} ")
    select(app, LASER)
    row = clients().loc[code]
    assert app.selectbox(key=f"persona_{code}").value == "Laser & Device Clients"
    assert f"Bought products on {int(row['prior_retail_visits'])} of {row['visit_days']} earlier visits" in text(app)
    assert 1 <= len(product_cards(app)) <= 3
    assert "Some evidence" in badges(app)


def test_retail_friendly_badge_uses_the_exported_rates(app):
    buyer = client_code(lambda d: d["prior_retail_visits"] > 0)
    other = client_code(lambda d: (d["prior_retail_visits"] == 0) & (d["visit_days"] > 0))
    m = pd.read_csv(ART / "propensity_metrics.csv").iloc[0]
    app.text_input(key="code").set_value(buyer)
    run(app)
    assert "Retail-friendly client" in text(app)
    assert (f"bought again on {m['rate_bought_before']:.0%} of visits, others on "
            f"{m['rate_not_bought_before']:.0%}") in text(app)
    app.text_input(key="code").set_value(other)
    run(app)
    assert "Retail-friendly client" not in text(app)
    assert "No earlier product purchase" in text(app)


def test_package_visit_shows_only_the_history(app):
    app.text_input(key="code").set_value(client_code(lambda d: d["prior_retail_visits"] > 0))
    app.checkbox(key="package").check()
    run(app)
    assert "Retail-friendly client" not in text(app)
    assert "Bought products on" in text(app)


def test_client_without_any_visit(app):
    app.text_input(key="code").set_value(client_code(lambda d: d["visit_days"] == 0))
    run(app)
    assert "First visit" in text(app)


def test_at_risk_warning(app):
    app.text_input(key="code").set_value(client_code(lambda d: d["RFM_Tier"] == "At-Risk Regular"))
    run(app)
    assert "has not come for a while" in text(app)


@pytest.mark.parametrize("code", ["CS99999", "???", "<b>x</b>", "ß" * 300])
def test_unknown_customer_code(app, code):
    app.text_input(key="code").set_value(code)
    select(app, LASER)
    assert "not found" in text(app)
    assert app.selectbox(key="persona_walk-in").value == WALK_IN


def test_persona_choice_does_not_stay_for_the_next_client(app):
    a, b = clients()[clients()["persona"] == "Laser & Device Clients"].index[:2]
    app.text_input(key="code").set_value(a)
    run(app)
    app.selectbox(key=f"persona_{a}").set_value("Prepaid Package Redeemers")
    run(app)
    app.text_input(key="code").set_value(b)
    run(app)
    assert app.selectbox(key=f"persona_{b}").value == "Laser & Device Clients"
    app.text_input(key="code").set_value("")
    run(app)
    assert app.selectbox(key="persona_walk-in").value == WALK_IN


def test_package_persona_gets_the_trial_size(app):
    select(app, LASER)
    assert "Smaller size" not in text(app)
    app.selectbox(key="persona_walk-in").set_value("Prepaid Package Redeemers")
    run(app)
    assert "Smaller size" in text(app)
    for card in product_cards(app):
        assert ("trial or travel size" in card) == ("Smaller size" in card)


def test_treatment_without_rule_gets_exploratory_fallback(app):
    select(app, ACUPUNCTURE)
    assert set(badges(app)) == {"Exploratory"}
    assert "Bought in" in text(app)
    assert all("Most bought after TCM &amp; Wellness" in card for card in product_cards(app))


def test_star_matches_the_cards(app):
    """A star means: this treatment alone gets a card with strong or some evidence."""
    app.checkbox(key="older").check()
    run(app)
    box = app.multiselect(key="treatments")
    services = pd.read_csv(ART / "items.csv", index_col="item_code").query("kind == 'service'")
    starred = {o[2:] for o in box.options if o.startswith("★ ")}
    assert len(box.options) == len(services)
    assert starred and not starred & set(services.loc[[ACUPUNCTURE, EMS], "item_name"])
    for code in services.drop_duplicates("category").index.union([LASER, HIFU]):
        select(app, code)
        solid = set(badges(app)) & {"Strong evidence", "Some evidence"}
        assert bool(solid) == (services.loc[code, "item_name"] in starred)


def test_talking_point_matches_the_category_of_the_card(app):
    select(app, EMS, ACUPUNCTURE, older=True)
    cards = product_cards(app)
    assert cards
    for card in cards:
        body, wellness = "Slimming &amp; Body Contouring" in card, "TCM &amp; Wellness" in card
        assert body != wellness
        assert ("your body treatment works best" in card) == body
        assert ("supports your balance from the inside" in card) == wellness
        assert ("EMPulseX" if body else "Acupuncture Treatment") in card


def test_mixed_selection_puts_exploratory_cards_last(app):
    select(app, ACUPUNCTURE, HIFU)
    assert badges(app) == sorted(badges(app), key=BADGES.index)
    assert "Some evidence" in badges(app)


def test_old_treatments_are_hidden_by_default(app):
    names = pd.read_csv(ART / "items.csv", index_col="item_code")["item_name"]
    options = [o.removeprefix("★ ") for o in app.multiselect(key="treatments").options]
    assert names[LASER] in options and names[EMS] not in options
    select(app, EMS, older=True)
    app.checkbox(key="older").uncheck()  # the selected old treatment must survive
    run(app)
    assert app.multiselect(key="treatments").value == [EMS]


def test_next_booking_has_no_package_or_old_treatment(app):
    select(app, LASER, HIFU, EMS, older=True)
    assert "Suggest for the next booking" not in text(app)  # all rules are package compositions or not sold any more
    select(app, "TB00008")  # wellness cupping -> acupuncture
    panel = next(m.value for m in app.markdown if "Suggest for the next booking" in m.value)
    assert "Acupuncture Treatment" in panel and "Exploratory" in panel
    assert panel.count('class="rank-row"') <= 2


def test_filter_without_any_solid_rule_shows_a_friendly_message(app):
    app.toggle(key="solid_only").set_value(True)
    select(app, ACUPUNCTURE)
    assert product_cards(app) == []
    assert "No pattern with strong or some evidence" in text(app)
    select(app, LASER)
    assert set(badges(app)) <= {"Strong evidence", "Some evidence"}


def test_metric_texts(app):
    select(app, LASER)
    panels = [x for x in app.expander if x.label == "What do these numbers mean?"]
    assert len(panels) == len(product_cards(app))
    assert not any(x.proto.expanded for x in app.expander)
    inside = "\n".join(m.value for m in panels[0].markdown)
    for word in ["Lift", "Confidence", "Zhang", "q-value", *BADGES]:
        assert word in inside
    assert "clients buy it much more often with this treatment than without it" in inside
    assert "almost always" not in text(app) and "above 1.2" not in text(app)


def test_cards_show_the_newest_year_and_no_certainty(app):
    select(app, LASER)
    assert {"Some evidence", "Exploratory"} <= set(badges(app))
    assert "Also seen in the newest year: bought on 2 of 13 Picojoie Laser visits." in text(app)
    panels = [x.markdown[0].value for x in app.expander if x.label == "What do these numbers mean?"]
    for card, panel in zip(product_cards(app), panels, strict=True):
        assert sum(line in card for line in HOLDOUT_LINES) == 1
        assert "% sure" not in card and "P(lift" not in card
        assert "P(lift &gt; 1)" in panel and "this pair alone" in panel


def test_every_rule_card_has_one_newest_year_line(app):
    services = pd.read_csv(ART / "items.csv", index_col="item_code").query("kind == 'service'")
    seen = set()
    for code in services.drop_duplicates("category").index.union([LASER, HIFU, "S00002"]):
        select(app, code, older=True)
        for card in product_cards(app):
            lines = [line for line in HOLDOUT_LINES if line in card]
            assert len(lines) == (0 if "Most bought after" in card else 1)
            seen.update(lines)
    assert seen == set(HOLDOUT_LINES)


def test_internal_words_are_not_in_the_ui(app):
    select(app, LASER, ACUPUNCTURE, HIFU, "TB00008")
    labels = [w.label + " " + (w.help or "") for kind in (app.checkbox, app.toggle, app.multiselect, app.selectbox)
              for w in kind]
    visible = re.sub(r"<[^>]*>", " ", text(app)) + " ".join(labels)
    assert not re.search(r"proven|confirmed|promising", visible, re.IGNORECASE)


def test_each_click_adds_one_row_to_the_pilot_log(app, log_path):
    select(app, LASER)
    product = next(b.key for b in app.button).split("_")[1]
    app.button(key=f"log_{product}_bought").click()
    run(app)
    log = checkout.read_pilot_log(log_path)
    assert len(log) == 1
    assert log.iloc[0][["customer_code", "treatment_codes", "product_code", "outcome"]].tolist() == [
        "walk-in", LASER, product, "bought"]
    run(app)  # a normal rerun must not log again
    assert len(checkout.read_pilot_log(log_path)) == 1
    app.button(key=f"log_{product}_not bought").click()
    run(app)
    assert len(checkout.read_pilot_log(log_path)) == 2
    table = next(m.value for m in app.markdown if "pilot-table" in m.value)
    assert "<td>2</td><td>1</td><td>50%</td>" in table


def test_locked_pilot_log_does_not_crash(app, log_path):
    select(app, LASER)
    log_path.mkdir()  # writing to a folder fails like writing to a file that is open in Excel
    next(iter(app.button)).click()
    run(app)
    assert "could not be saved" in text(app)


def test_all_personas_and_all_treatments(app):
    box = app.selectbox(key="persona_walk-in")
    assert len(box.options) == 9
    everything = pd.read_csv(ART / "items.csv").query("kind == 'service'")["item_code"]
    select(app, *everything, older=True)
    for persona in box.options:
        app.selectbox(key="persona_walk-in").set_value(persona)
        run(app)
        assert len(product_cards(app)) == 3
