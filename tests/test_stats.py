import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control, fisher_exact

from salon import baskets, stats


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


def test_evidence_tier():
    sig = pd.Series(["significant", "significant", "suggestive", "suggestive", "not significant"])
    confirmed = pd.Series([True, False, True, False, False])
    assert stats.evidence_tier(sig, confirmed).tolist() == [
        "proven", "promising", "promising", "exploratory", "exploratory"]


def test_chronological_cut_is_last_train_day():
    days = pd.Series(pd.date_range("2024-01-01", periods=10)).repeat(3).sample(frac=1, random_state=0)
    assert baskets.chronological_cut(days) == pd.Timestamp("2024-01-08")
    assert baskets.chronological_cut(days, frac=0.5) == pd.Timestamp("2024-01-05")
