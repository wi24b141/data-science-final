import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control, fisher_exact

from salon import baskets, rules, stats


def rule_table(rows, n_total):
    """Rule table in the format of rules.directed_rules, from (n_both, n_ante, n_cons) rows."""
    df = pd.DataFrame(rows, columns=["n_baskets_with_rule", "n_baskets_with_antecedent", "n_cons"])
    df["consequent support"] = df["n_cons"] / n_total
    return df


def test_fisher_matches_scipy_known_table():
    expected = fisher_exact([[5, 9], [1, 403]], alternative="greater")[1]
    assert stats.fisher_greater(5, 14, 6, 418) == pytest.approx(expected)


def test_fisher_zero_overlap_is_one():
    assert stats.fisher_greater(0, 10, 10, 1000) == pytest.approx(1.0)


def test_bh_matches_scipy(monkeypatch):
    p = [0.001, 0.01, 0.03, 0.2, 0.9]
    values = iter(p)
    monkeypatch.setattr(stats, "fisher_greater", lambda *a: next(values))
    out = stats.add_significance(rule_table([(1, 5, 5)] * 5, 100), n_total=100)
    assert out["p_value"].tolist() == p
    np.testing.assert_allclose(out["q_value"], false_discovery_control(p))
    assert out["sig_label"].tolist() == ["significant", "significant", "suggestive",
                                         "not significant", "not significant"]


def test_family_mask_limits_the_bh_family():
    df = rule_table([(5, 14, 6), (4, 40, 20), (3, 100, 30)], 418)
    mask = pd.Series([True, False, True])
    out = stats.add_significance(df, n_total=418, family_mask=mask)
    np.testing.assert_allclose(out.loc[mask, "q_value"], false_discovery_control(out.loc[mask, "p_value"]))
    assert np.isnan(out.loc[1, "q_value"])
    assert out["p_value"].notna().all()


def test_min_achievable_p_matches_perfect_table():
    out = stats.min_achievable_p([3, 2], [3, 5], 1808)
    assert out[0] == pytest.approx(stats.fisher_greater(3, 3, 3, 1808))
    assert out[1] == pytest.approx(stats.fisher_greater(2, 2, 5, 1808))


def test_testable_family_drops_rare_pairs():
    # One visit with a very common product: even a perfect overlap has p = 1000/1808.
    out = stats.testable_family([1, 1, 50], [1, 1000, 1000], 1808)
    assert out.dtype == bool
    assert out.tolist() == [True, False, True]


def test_testable_family_drops_items_without_visits():
    assert stats.testable_family([0, 5], [5, 0], 1808).tolist() == [False, False]


def test_prefix_columns():
    df = stats.add_significance(rule_table([(5, 14, 6), (4, 40, 20)], 418), n_total=418)
    train = rule_table([(3, 10, 5), (1, 30, 15)], 300).assign(**df[["p_value", "q_value", "sig_label"]])
    out = stats.add_significance(train, n_total=300, prefix="train_")
    assert set(out.columns) - set(train.columns) == {"train_p_value", "train_q_value", "train_sig_label"}
    pd.testing.assert_frame_equal(out[train.columns], train)
    assert out.loc[0, "train_p_value"] == pytest.approx(stats.fisher_greater(3, 10, 5, 300))


def test_candidate_pairs_has_every_single_pair_and_the_mined_multi_item_rules():
    basket = pd.DataFrame({"s1": [1, 1, 1, 0], "s2": [1, 1, 0, 1], "p1": [1, 1, 0, 0], "p2": [0, 0, 0, 1]},
                          index=[f"C{i}|d" for i in range(4)]).astype(bool)
    catalog = pd.DataFrame({"item_name": list(basket), "kind": ["service", "service", "retail", "retail"]},
                           index=list(basket))
    mined = rules.directed_rules(rules.mine(basket, 0.25), len(basket), catalog)
    out = rules.candidate_pairs(basket, catalog, "S->P", mined).set_index("rule_key")
    assert sorted(out.index) == ["s1>p1", "s1>p2", "s1|s2>p1", "s2>p1", "s2>p2"]
    assert out.loc["s1>p2", "n_baskets_with_rule"] == 0
    assert out.loc["s2>p1", ["n_baskets_with_rule", "n_baskets_with_antecedent"]].tolist() == [2, 3]
    assert out.loc["s1|s2>p1", ["n_baskets_with_rule", "n_baskets_with_antecedent"]].tolist() == [2, 2]
    assert out.loc["s1>p1", "consequent support"] == pytest.approx(0.5)
    assert out.loc[["s1>p1", "s1|s2>p1", "s2>p2"], "n_baskets_with_consequent"].tolist() == [2, 2, 1]
    assert sorted(rules.candidate_pairs(basket, catalog, "S->S")["rule_key"]) == ["s1>s2", "s2>s1"]


def test_shrink_pulls_small_rules_to_one():
    out = stats.beta_shrink([6, 33], [6, 731], [0.0077, 0.0315])
    raw = np.array([6 / 6 / 0.0077, 33 / 731 / 0.0315])
    assert out.loc[0, "shrunk_lift"] < 0.35 * raw[0]
    assert out.loc[1, "shrunk_lift"] == pytest.approx(raw[1], rel=0.03)
    assert (out["shrunk_lift_lo"] < out["shrunk_lift"]).all()
    assert (out["shrunk_lift"] < out["shrunk_lift_hi"]).all()


def test_shrink_keeps_the_input_index():
    df = pd.DataFrame({"k": [3, 4], "n": [30, 50], "p0": [0.02, 0.03]}, index=[7, 2])
    assert stats.beta_shrink(df["k"], df["n"], df["p0"]).index.tolist() == [7, 2]


def test_prob_lift_gt1_bounds():
    out = stats.beta_shrink([0, 40], [50, 100], 0.05)
    assert out.loc[0, "prob_lift_gt1"] < 0.5
    assert out.loc[1, "prob_lift_gt1"] > 0.99


def test_permutation_reproducible_and_agrees_with_fisher():
    ante = np.zeros(500, dtype=bool)
    cons = np.zeros(500, dtype=bool)
    ante[:50] = True
    cons[:15] = True
    cons[100:115] = True
    lift, null, p = stats.permutation_lift(ante, cons, n_perm=2000, seed=42)
    lift2, null2, p2 = stats.permutation_lift(ante, cons, n_perm=2000, seed=42)
    assert lift == lift2 and p == p2
    np.testing.assert_array_equal(null, null2)
    assert lift == pytest.approx((15 / 50) / (30 / 500))
    assert len(null) == 2000 and null.mean() == pytest.approx(1.0, abs=0.05)
    assert p < 0.01
    assert stats.fisher_greater(15, 50, 30, 500) < 0.01


def test_nan_safe():
    df = rule_table([(5, 14, 6), (0, 0, 10), (4, 40, 20)], 418)
    out = stats.add_significance(df, n_total=418)
    assert np.isnan(out.loc[1, "p_value"]) and np.isnan(out.loc[1, "q_value"])
    ok = [0, 2]
    np.testing.assert_allclose(out.loc[ok, "q_value"], false_discovery_control(out.loc[ok, "p_value"]))
    shrunk = stats.beta_shrink(df["n_baskets_with_rule"], df["n_baskets_with_antecedent"], df["consequent support"])
    assert shrunk.loc[1].isna().all()
    assert shrunk.loc[ok].notna().all().all()


def test_bootstrap_total_resamples_visits():
    visits = pd.DataFrame({"a": np.r_[np.zeros(300), np.ones(100)], "b": 2.0})
    draws = stats.bootstrap_total(visits, lambda s: s["a"].sum(), n_boot=500, seed=1)
    assert draws.shape == (500,)
    assert np.median(draws) == pytest.approx(100, abs=3)
    assert draws.std() == pytest.approx(np.sqrt(400 * 0.25 * 0.75), rel=0.15)
    np.testing.assert_array_equal(draws, stats.bootstrap_total(visits, lambda s: s["a"].sum(), n_boot=500, seed=1))
    both = stats.bootstrap_total(visits, lambda s: s.sum().to_numpy(), n_boot=20)
    assert both.shape == (20, 2) and (both[:, 1] == 800).all()


def test_holdout_status_needs_two_test_purchases():
    df = pd.DataFrame({"test_n_antecedent": [20, 20, 20, 20, 0],
                       "test_n_rule": [2, 1, 3, 0, 0],
                       "test_lift": [3.0, 9.0, 1.1, 0.0, np.nan]})
    assert stats.holdout_status(df).tolist() == [
        "confirmed", "too few test purchases", "not confirmed", "not confirmed", "not observable"]


def tiers(rows):
    """Tiers for (train_sig_label, confirmed, train_lift, test_lift) rows."""
    df = pd.DataFrame(rows, columns=["train_sig_label", "confirmed", "train_lift", "test_lift"])
    return stats.evidence_tier(df["train_sig_label"], df["confirmed"], df["train_lift"], df["test_lift"]).tolist()


def test_evidence_tier():
    assert tiers([("significant", True, 5.0, 3.0), ("significant", False, 5.0, 1.1), ("suggestive", True, 5.0, 3.0),
                  ("suggestive", False, 5.0, 1.1), ("not significant", False, 5.0, 1.1)]) == [
        "proven", "promising", "promising", "exploratory", "exploratory"]


def test_evidence_tier_needs_consistent_direction():
    assert tiers([("not significant", True, 0.55, 3.0),       # confirmed on Test, but Train points the other way
                  ("not significant", True, np.nan, 3.0),     # the treatment was never seen in Train
                  ("significant", False, 8.0, 0.4),           # significant on Train, but Test points the other way
                  ("significant", False, 8.0, 0.0),
                  ("significant", False, 8.0, np.nan)]) == [  # not observable in Test
        "exploratory", "exploratory", "exploratory", "exploratory", "promising"]


def test_chronological_cut_is_last_train_day():
    days = pd.Series(pd.date_range("2024-01-01", periods=10)).repeat(3).sample(frac=1, random_state=0)
    assert baskets.chronological_cut(days) == pd.Timestamp("2024-01-08")
    assert baskets.chronological_cut(days, frac=0.5) == pd.Timestamp("2024-01-05")
