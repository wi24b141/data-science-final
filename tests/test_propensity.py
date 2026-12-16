import numpy as np
import pandas as pd
import pytest

from salon import propensity as P

KIND = {"paid_service": "service", "foc_redemption": "service", "zero_value_redemption": "service",
        "paid_retail": "retail", "package_purchase": "package"}
REDEMPTION = ["foc_redemption", "zero_value_redemption", "package_purchase"]


def line(customer, day, line_class, code, category=None, price=100.0, qty=1, discount=0.0):
    """One ticket line. Redemptions have a total of 0 like in the POS export."""
    total = 0.0 if line_class in ("foc_redemption", "zero_value_redemption") else price * qty - discount
    return {"customer_code": customer, "day": pd.Timestamp(day), "reference_no": f"TK-{customer}-{day}",
            "line_class": line_class, "kind": KIND[line_class], "category": category,
            "item_code": code, "base_code": code, "price": price, "qty": qty,
            "line_discount": discount, "line_total": total,
            "is_paid_item": line_class in ("paid_service", "paid_retail"),
            "is_package_or_foc": line_class in REDEMPTION}


def frame(rows):
    """Lines with the same column types as clean_lines.parquet."""
    return pd.DataFrame(rows).astype({"customer_code": "string", "category": "string", "price": "Float64",
                                      "qty": "Int64", "line_discount": "Float64", "line_total": "Float64",
                                      "is_package_or_foc": "bool[pyarrow]"})


def base_rows():
    return [
        line("CS00001", "2024-01-10", "paid_service", "S1", "Laser & Energy Devices", price=200.0, discount=50.0),
        line("CS00001", "2024-01-10", "paid_retail", "P1", "Masks", price=80.0),
        line("CS00001", "2024-01-20", "zero_value_redemption", "S2", "Classic Facials"),
        line("CS00001", "2024-03-10", "paid_service", "S1", "Laser & Energy Devices"),
        line("CS00002", "2024-02-01", "paid_service", "S2", "Classic Facials"),
        line("CS00002", "2024-02-01", "paid_service", "S3", "Eye & Lash"),
        line(None, "2024-02-05", "paid_service", "S1", "Laser & Energy Devices"),
        line("CS00003", "2024-02-07", "paid_retail", "P1", "Masks"),
    ]


def features(rows):
    L = frame(rows)
    return P.add_history_features(P.visit_table(L), L)


def visit(table, customer, day):
    row = table[(table["customer_code"] == customer) & (table["day"] == pd.Timestamp(day))]
    assert len(row) == 1
    return row.iloc[0]


def test_one_row_per_service_visit():
    visits = P.visit_table(frame(base_rows()))
    assert visits.index.name == "session_id"
    assert visits.index.is_unique
    assert len(visits) == 5  # the retail-only day of CS00003 is not a treatment visit
    assert visits["bought_retail"].sum() == 1


def test_visit_table_paid_population():
    L = frame(base_rows())
    every, paid = P.visit_table(L), P.visit_table(L, population="paid")
    assert every["is_redemption_only"].sum() == 1
    assert len(paid) == len(every) - 1
    assert paid["is_redemption_only"].sum() == 0
    pd.testing.assert_frame_equal(paid, every[every["is_redemption_only"] == 0])


def test_visit_table_rejects_an_unknown_population():
    with pytest.raises(ValueError):
        P.visit_table(frame(base_rows()), population="retail")


def test_paid_population_keeps_the_full_history():
    L = frame(base_rows())
    row = visit(P.add_history_features(P.visit_table(L, population="paid"), L), "CS00001", "2024-03-10")
    assert row["prior_visits"] == 2  # the redemption visit in between still counts as an earlier visit
    assert row["prior_package_share"] == pytest.approx(0.5)


def test_paid_model_has_no_redemption_feature():
    assert "is_redemption_only" not in P.FEATURES  # always 0 on paid treatment visits
    assert set(P.ALL_VISITS_FEATURES) - set(P.FEATURES) == {"is_redemption_only"}


def test_prior_buyer_baseline():
    visits = pd.DataFrame({"prior_retail_visits": [0.0, 1.0, 5.0, 0.0]})
    assert P.prior_buyer_score(visits).tolist() == [0.0, 1.0, 1.0, 0.0]


def test_prior_buyer_table():
    out = P.prior_buyer_table(prior_buyer=[1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bought=[1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    assert out.loc["bought products before", ["bought today", "did not buy today", "visits"]].tolist() == [3, 1, 4]
    assert out.loc["no earlier product purchase", ["bought today", "did not buy today", "visits"]].tolist() == [1, 5, 6]
    assert out["purchase rate"].tolist() == pytest.approx([3 / 4, 1 / 6])


def test_visit_features():
    visits = P.visit_table(frame(base_rows()))
    laser = visit(visits, "CS00001", "2024-01-10")
    assert laser["log_paid_service_myr"] == pytest.approx(np.log1p(150.0))  # the mask is not included
    assert laser["visit_discount_rate"] == pytest.approx(0.25)
    assert laser["month_sin"] == pytest.approx(np.sin(2 * np.pi / 12))
    two = visit(visits, "CS00002", "2024-02-01")
    assert two["n_services"] == 2
    assert [two["cat_Classic Facials"], two["cat_Eye & Lash"], two["cat_Laser & Energy Devices"]] == [1, 1, 0]


def test_history_ignores_future():
    before = features(base_rows())
    later = line("CS00001", "2024-03-01", "paid_retail", "P2", "Masks", price=500.0)
    after = features(base_rows() + [later])
    early = ["2024-01-10", "2024-01-20"]
    for day in early:
        pd.testing.assert_series_equal(visit(before, "CS00001", day), visit(after, "CS00001", day))
    # the later visit does see the new purchase
    assert visit(after, "CS00001", "2024-03-10")["prior_retail_visits"] == 2


def test_same_day_retail_not_in_features():
    with_retail = features(base_rows())
    without = features([r for r in base_rows() if r["line_class"] != "paid_retail"])
    row = visit(with_retail, "CS00001", "2024-01-10")
    assert row["bought_retail"] == 1
    assert row["prior_retail_visits"] == 0
    pd.testing.assert_series_equal(row[P.FEATURES], visit(without, "CS00001", "2024-01-10")[P.FEATURES])


def test_history_values():
    row = visit(features(base_rows()), "CS00001", "2024-03-10")
    assert row["prior_visits"] == 2
    assert row["is_first_visit"] == 0
    assert row["days_since_prev"] == 50
    assert row["tenure_days"] == 60
    assert row["prior_retail_visits"] == 1
    assert row["prior_retail_share"] == pytest.approx(0.5)
    assert row["log_prior_retail_myr"] == pytest.approx(np.log1p(80.0))
    assert row["prior_package_share"] == pytest.approx(0.5)


def test_first_visit_and_walkin():
    rows = base_rows() + [line(None, "2024-04-05", "paid_service", "S1", "Laser & Energy Devices")]
    table = features(rows)
    first = visit(table, "CS00002", "2024-02-01")
    assert [first["prior_visits"], first["is_first_visit"], first["days_since_prev"]] == [0, 1, 0]
    walkins = table[table["customer_code"].isna()]
    assert len(walkins) == 2
    for _, walkin in walkins.iterrows():
        assert walkin[P.HISTORY_FEATURES].tolist() == first[P.HISTORY_FEATURES].tolist()


def test_redemption_only_visit():
    row = visit(features(base_rows()), "CS00001", "2024-01-20")
    assert row["is_redemption_only"] == 1
    assert row["log_paid_service_myr"] == 0
    assert row["visit_discount_rate"] == 0


def test_features_are_complete_numbers():
    X = features(base_rows())[P.FEATURES]
    assert X.notna().all().all()
    assert all(dtype == float for dtype in X.dtypes)


def test_client_history_now_counts_everything_up_to_the_last_day():
    history = P.client_history_now(frame(base_rows()))
    assert history.index.name == "customer_code"
    assert sorted(history.index) == ["CS00001", "CS00002", "CS00003"]
    assert list(history.columns) == P.HISTORY_FEATURES + P.HISTORY_DISPLAY
    row = history.loc["CS00001"]
    assert row["prior_visits"] == 3
    assert row["days_since_prev"] == 1  # as of 2024-03-11
    assert history.loc["CS00003", "is_first_visit"] == 1  # only bought retail so far
    assert history.loc["CS00003", "prior_retail_visits"] == 1


def test_client_history_now_has_the_last_product_purchase():
    later = line("CS00001", "2024-03-01", "paid_retail", "P2", "Masks")
    package = line("CS00001", "2024-03-05", "package_purchase", "PK", "Packages & Promos")
    history = P.client_history_now(frame(base_rows() + [later, package]))
    assert history.loc["CS00001", "last_product_date"] == pd.Timestamp("2024-03-01")
    assert pd.isna(history.loc["CS00002", "last_product_date"])
    # 3 treatment days and 1 product-only day, the day with only a package purchase is not a visit
    assert history.loc["CS00001", "visit_days"] == 4
    assert history.loc["CS00003", "visit_days"] == 1
    assert (history["prior_retail_visits"] <= history["visit_days"]).all()


ITEMS = pd.DataFrame({"unit_price": [200.0, 100.0, np.nan]}, index=["S1", "S2", "S3"])


def test_app_features_shape_and_order():
    known = P.client_history_now(frame(base_rows())).loc["CS00001"]
    for history_row in (known, None):
        row = P.app_features(history_row, ["Laser & Energy Devices", "Classic Facials"], 3, ITEMS, ["S1", "S2"])
        assert list(row.columns) == P.FEATURES
        assert len(row) == 1
        assert row.notna().all().all()
    assert row["is_first_visit"].iloc[0] == 1
    assert row["log_paid_service_myr"].iloc[0] == pytest.approx(np.log1p(300.0))
    assert row["cat_Laser & Energy Devices"].iloc[0] == 1


def test_app_features_match_the_training_features():
    rows = base_rows()
    L = frame(rows)
    today = frame(rows + [line("CS00001", "2024-03-11", "paid_service", "S1", "Laser & Energy Devices", price=200.0)])
    trained = visit(P.add_history_features(P.visit_table(today), today), "CS00001", "2024-03-11")
    live = P.app_features(P.client_history_now(L).loc["CS00001"], ["Laser & Energy Devices"], 3, ITEMS, ["S1"])
    assert live.iloc[0].to_dict() == pytest.approx(trained[P.FEATURES].astype(float).to_dict())


def test_app_features_odd_input():
    odd = P.app_features(None, ["No such category"], 3, ITEMS, ["S3", "unknown"])
    assert odd.notna().all().all()
    assert odd["log_paid_service_myr"].iloc[0] == 0


def test_capture_and_lift():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    score = np.arange(10, 0, -1)
    assert P.capture_at(y, score, 0.3) == pytest.approx(2 / 3)
    assert P.lift_at(y, score, 0.1) == pytest.approx(1 / 0.3)


def test_capture_of_constant_score_is_the_share_of_visits():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert P.capture_at(y, np.full(10, 0.3), 0.3) == pytest.approx(0.3)


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    score = y + rng.normal(0, 1, 200)
    out = P.bootstrap_metrics(y, score, n_boot=200)
    assert list(out.index) == ["ROC-AUC", "PR-AUC"]
    assert ((out["low"] < out["estimate"]) & (out["estimate"] < out["high"])).all()
