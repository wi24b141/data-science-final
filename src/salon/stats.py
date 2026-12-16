"""Statistical evidence for rules: significance tests, Bayesian shrinkage and bootstrap."""
import numpy as np
import pandas as pd
from scipy.stats import beta, false_discovery_control, fisher_exact, hypergeom

from .config import MIN_LIFT

Q_SIGNIFICANT = 0.05
Q_SUGGESTIVE = 0.20
MIN_TEST_PURCHASES = 2


def fisher_greater(n_both: int, n_ante: int, n_cons: int, n_total: int) -> float:
    """One-sided Fisher exact p-value: chance of at least n_both joint visits if both sides are independent."""
    table = [[n_both, n_ante - n_both],
             [n_cons - n_both, n_total - n_ante - n_cons + n_both]]
    return float(fisher_exact(table, alternative="greater")[1])


def min_achievable_p(n_ante, n_cons, n_total: int) -> np.ndarray:
    """Smallest one-sided Fisher p-value that the marginal counts allow (the largest possible overlap)."""
    n_ante, n_cons = np.asarray(n_ante), np.asarray(n_cons)
    return hypergeom.sf(np.minimum(n_ante, n_cons) - 1, n_total, n_cons, n_ante)


def testable_family(n_ante, n_cons, n_total: int, alpha: float = 0.05) -> np.ndarray:
    """Tarone filter: True for pairs that could reach p <= alpha.

    It uses only the marginal counts, so it does not look at the joint visits.
    """
    return min_achievable_p(n_ante, n_cons, n_total) <= alpha


def add_significance(df: pd.DataFrame, n_total: int, family_mask=None, prefix: str = "") -> pd.DataFrame:
    """Add p_value, q_value (Benjamini-Hochberg) and sig_label, with an optional column prefix.

    The BH correction runs over the rows in family_mask (default: all rows).
    Rows outside the family and rows without antecedent visits get no q-value.
    """
    out = df.copy()
    n_cons = (out["consequent support"] * n_total).round()
    out[f"{prefix}p_value"] = [
        fisher_greater(int(k), int(a), int(c), n_total) if a > 0 else np.nan
        for k, a, c in zip(out["n_baskets_with_rule"], out["n_baskets_with_antecedent"], n_cons)]
    family = np.ones(len(out), dtype=bool) if family_mask is None else np.asarray(family_mask, dtype=bool)
    family = family & out[f"{prefix}p_value"].notna().to_numpy()
    q = np.full(len(out), np.nan)
    if family.any():
        q[family] = false_discovery_control(out[f"{prefix}p_value"].to_numpy()[family])
    out[f"{prefix}q_value"] = q
    out[f"{prefix}sig_label"] = np.select([q < Q_SIGNIFICANT, q < Q_SUGGESTIVE],
                                          ["significant", "suggestive"], default="not significant")
    return out


def beta_shrink(n_both, n_ante, p0, m: float = 20.0) -> pd.DataFrame:
    """Beta-Binomial shrinkage of the confidence towards the base rate p0.

    The prior Beta(m * p0, m * (1 - p0)) is worth m visits at the base rate.
    The credible interval goes from the 5% to the 95% posterior quantile.
    """
    index = n_both.index if isinstance(n_both, pd.Series) else None
    k, n, p0 = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=float)) for x in (n_both, n_ante, p0)))
    ok = (n > 0) & (p0 > 0) & (p0 < 1)
    k, n, p0 = (np.where(ok, x, np.nan) for x in (k, n, p0))
    a = m * p0 + k
    b = m * (1 - p0) + n - k
    conf = a / (a + b)
    return pd.DataFrame({
        "shrunk_conf": conf,
        "shrunk_lift": conf / p0,
        "shrunk_lift_lo": beta.ppf(0.05, a, b) / p0,
        "shrunk_lift_hi": beta.ppf(0.95, a, b) / p0,
        "prob_lift_gt1": beta.sf(p0, a, b),
    }, index=index)


def permutation_lift(ante: np.ndarray, cons: np.ndarray, n_perm: int = 10_000,
                     seed: int = 42) -> tuple[float, np.ndarray, float]:
    """Permutation test for lift: shuffle the purchases across visits n_perm times.

    Returns the observed lift, the null lifts and the one-sided p-value.
    """
    ante, cons = np.asarray(ante, dtype=bool), np.asarray(cons, dtype=bool)
    rng = np.random.default_rng(seed)
    observed = int((ante & cons).sum())
    null = np.array([rng.permutation(cons)[ante].sum() for _ in range(n_perm)])
    to_lift = len(ante) / (ante.sum() * cons.sum())
    p = (1 + int((null >= observed).sum())) / (1 + n_perm)
    return float(observed * to_lift), null * to_lift, p


def bootstrap_total(df_visits: pd.DataFrame, fn, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """Resample visits with replacement and return fn(sample) for every draw."""
    rng = np.random.default_rng(seed)
    n = len(df_visits)
    return np.array([fn(df_visits.iloc[rng.integers(0, n, n)]) for _ in range(n_boot)])


def holdout_status(df: pd.DataFrame, min_lift: float = MIN_LIFT,
                   min_purchases: int = MIN_TEST_PURCHASES) -> pd.Series:
    """Holdout label from test_n_antecedent, test_n_rule and test_lift."""
    lift_ok = df["test_lift"] > min_lift
    return pd.Series(np.select(
        [df["test_n_antecedent"] == 0,
         lift_ok & (df["test_n_rule"] >= min_purchases),
         lift_ok],
        ["not observable", "confirmed", "too few test purchases"], default="not confirmed"), index=df.index)


def evidence_tier(train_sig_label: pd.Series, confirmed: pd.Series, train_lift: pd.Series,
                  test_lift: pd.Series) -> pd.Series:
    """proven = significant on Train and confirmed on Test, promising = one of the two, else exploratory.

    The lift must be above 1 in Train, and also in Test if it is observable there (not NaN).
    Otherwise the two periods point in different directions and the rule is exploratory.
    """
    sig = train_sig_label == "significant"
    confirmed = confirmed.astype(bool)
    same_direction = (train_lift > 1) & (test_lift.isna() | (test_lift > 1))
    return pd.Series(np.select([same_direction & sig & confirmed, same_direction & (sig | confirmed)],
                               ["proven", "promising"], default="exploratory"), index=train_sig_label.index)
