"""Visit-level features and scores for the purchase-propensity model.

One row is one treatment visit. The target is a paid retail purchase on the same customer-day.
The main model uses only visits with a paid treatment, the same population as the rules.
All features are known at the counter before the purchase: the treatments of this visit and the history
of the client up to the day before.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import baskets
from .categories import SERVICE_RULES

VISIT_CLASSES = ["paid_service", "foc_redemption", "zero_value_redemption"]
SERVICE_CATEGORIES = [name for name, _ in SERVICE_RULES]
CATEGORY_FEATURES = [f"cat_{c}" for c in SERVICE_CATEGORIES]
VISIT_FEATURES = CATEGORY_FEATURES + ["n_services", "is_redemption_only", "log_paid_service_myr",
                                      "visit_discount_rate", "month_sin", "month_cos"]
HISTORY_FEATURES = ["prior_visits", "is_first_visit", "days_since_prev", "tenure_days", "prior_retail_visits",
                    "prior_retail_share", "log_prior_retail_myr", "prior_package_share"]
ALL_VISITS_FEATURES = VISIT_FEATURES + HISTORY_FEATURES
# is_redemption_only is always 0 on visits with a paid treatment
FEATURES = [f for f in ALL_VISITS_FEATURES if f != "is_redemption_only"]
HISTORY_DISPLAY = ["visit_days", "last_product_date"]  # shown in the app, not used by the model
FIRST_VISIT = {f: float(f == "is_first_visit") for f in HISTORY_FEATURES}


def _month_features(month) -> tuple:
    angle = 2 * np.pi * month / 12
    return np.sin(angle), np.cos(angle)


def visit_table(L: pd.DataFrame, population: str = "all") -> pd.DataFrame:
    """One row per treatment visit with the target bought_retail and the features of the visit itself.

    population="all" also has the visits with only package redemptions, population="paid" drops them.
    Walk-ins without a code stay separate sessions.
    """
    if population not in ("all", "paid"):
        raise ValueError(f"unknown population: {population}")
    lines = baskets.add_session_id(L)
    services = lines[lines["line_class"].isin(VISIT_CLASSES)]
    g = services.groupby("session_id")
    out = pd.DataFrame({"customer_code": g["customer_code"].first(), "day": g["day"].first()})
    retail_sessions = lines.loc[lines["line_class"] == "paid_retail", "session_id"]
    out["bought_retail"] = out.index.isin(retail_sessions).astype(int)

    seen = pd.crosstab(services["session_id"], services["category"]).reindex(columns=SERVICE_CATEGORIES, fill_value=0)
    out[CATEGORY_FEATURES] = (seen > 0).astype(float).reindex(out.index).to_numpy()
    out["n_services"] = g[baskets.item_col(lines)].nunique().astype(float)

    paid = services[services["line_class"] == "paid_service"]
    money = pd.DataFrame({"session_id": paid["session_id"],
                          "total": paid["line_total"].astype(float),
                          "discount": paid["line_discount"].astype(float),
                          "gross": (paid["price"] * paid["qty"]).astype(float)})
    money = money.groupby("session_id").sum().reindex(out.index)  # redemption-only visits stay empty
    out["is_redemption_only"] = money["total"].isna().astype(float)
    out["log_paid_service_myr"] = np.log1p(money["total"].fillna(0.0))
    out["visit_discount_rate"] = (money["discount"] / money["gross"].where(money["gross"] > 0)).clip(0, 1).fillna(0.0)
    out["month_sin"], out["month_cos"] = _month_features(out["day"].dt.month)
    return out[out["is_redemption_only"] == 0] if population == "paid" else out


def _client_days(L: pd.DataFrame) -> pd.DataFrame:
    """One row per client and day with flags for treatment visit, retail purchase and package use."""
    known = L[L["customer_code"].notna()]
    is_retail = known["line_class"] == "paid_retail"
    days = pd.DataFrame({
        "customer_code": known["customer_code"], "day": known["day"],
        "visit": known["line_class"].isin(VISIT_CLASSES).astype(float),
        "retail": is_retail.astype(float),
        "package": known["is_package_or_foc"].astype(float),
        "retail_myr": known["line_total"].astype(float).where(is_retail, 0.0),
    })
    return days.groupby(["customer_code", "day"], as_index=False).agg(
        visit=("visit", "max"), retail=("retail", "max"), package=("package", "max"), retail_myr=("retail_myr", "sum"))


def _history(days: pd.DataFrame) -> pd.DataFrame:
    """History features for every client-day, only from strictly earlier days of the same client."""
    d = days.sort_values(["customer_code", "day"]).reset_index(drop=True)
    d["visit_retail"] = d["visit"] * d["retail"]
    d["visit_package"] = d["visit"] * d["package"]
    client = d["customer_code"]
    sums = ["visit", "retail", "retail_myr", "visit_retail", "visit_package"]
    prior = d.groupby(client)[sums].cumsum() - d[sums]  # running total without the current day
    n_visits = prior["visit"]
    visit_day = d["day"].where(d["visit"] > 0)
    previous = visit_day.groupby(client).shift().groupby(client).ffill()
    first = visit_day.groupby(client).transform("min")

    out = d[["customer_code", "day"]].copy()
    out["prior_visits"] = n_visits
    out["is_first_visit"] = (n_visits == 0).astype(float)
    out["days_since_prev"] = (d["day"] - previous).dt.days.fillna(0).astype(float)
    out["tenure_days"] = (d["day"] - first).dt.days.where(n_visits > 0, 0).astype(float)
    out["prior_retail_visits"] = prior["retail"]
    out["prior_retail_share"] = (prior["visit_retail"] / n_visits.where(n_visits > 0)).fillna(0.0)
    out["log_prior_retail_myr"] = np.log1p(prior["retail_myr"].clip(lower=0))
    out["prior_package_share"] = (prior["visit_package"] / n_visits.where(n_visits > 0)).fillna(0.0)
    return out


def add_history_features(visits: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    """Add the history of the client before the visit day. Walk-ins get the values of a first visit."""
    history = _history(_client_days(L)).set_index(["customer_code", "day"])
    return visits.join(history, on=["customer_code", "day"]).fillna(FIRST_VISIT)


def client_history_now(L: pd.DataFrame) -> pd.DataFrame:
    """History features per client as of the day after the last date in the data (input for the app).

    visit_days counts the days with a treatment or a product purchase, last_product_date is the last purchase.
    """
    days = _client_days(L)
    today = L["day"].max() + pd.Timedelta(days=1)
    now = pd.DataFrame({"customer_code": days["customer_code"].unique(), "day": today,
                        "visit": 0.0, "retail": 0.0, "package": 0.0, "retail_myr": 0.0})
    history = _history(pd.concat([days, now], ignore_index=True))
    history = history[history["day"] == today].set_index("customer_code")[HISTORY_FEATURES]
    history["visit_days"] = days[(days["visit"] > 0) | (days["retail"] > 0)].groupby("customer_code").size()
    history["visit_days"] = history["visit_days"].fillna(0).astype(int)
    history["last_product_date"] = days[days["retail"] > 0].groupby("customer_code")["day"].max()
    return history


def app_features(history_row: pd.Series | None, categories: list[str], month: int,
                 items: pd.DataFrame, selected_codes: list[str]) -> pd.DataFrame:
    """One row in FEATURES order for a paid treatment visit. history_row=None means a new or walk-in client.

    The model is fitted on paid treatments, so it has no score for a visit that only redeems a package.
    items has the item code as index. The paid amount is the sum of the list prices, without a discount.
    """
    codes = list(dict.fromkeys(selected_codes))
    paid = float(items["unit_price"].reindex(codes).fillna(0.0).sum())
    month_sin, month_cos = _month_features(month)
    row = {f"cat_{c}": float(c in categories) for c in SERVICE_CATEGORIES}
    row |= {"n_services": len(codes), "log_paid_service_myr": np.log1p(paid), "visit_discount_rate": 0.0,
            "month_sin": month_sin, "month_cos": month_cos}
    row |= FIRST_VISIT if history_row is None else history_row[HISTORY_FEATURES].to_dict()
    return pd.DataFrame([row])[FEATURES].astype(float)


def prior_buyer_score(visits: pd.DataFrame) -> np.ndarray:
    """Baseline with one feature: 1 if the client bought a retail product on an earlier day, else 0."""
    return (visits["prior_retail_visits"] > 0).to_numpy(dtype=float)


def prior_buyer_table(prior_buyer, bought) -> pd.DataFrame:
    """2x2 table of visits: earlier retail buyer yes or no against a purchase today, with both purchase rates."""
    prior_buyer, bought = np.asarray(prior_buyer, dtype=bool), np.asarray(bought, dtype=bool)
    out = pd.DataFrame({name: {"bought today": int(bought[g].sum()), "did not buy today": int((~bought[g]).sum())}
                        for name, g in [("bought products before", prior_buyer),
                                        ("no earlier product purchase", ~prior_buyer)]}).T
    out["visits"] = out.sum(axis=1)
    out["purchase rate"] = out["bought today"] / out["visits"]
    return out


def gains(y, score) -> np.ndarray:
    """Cumulative buyers after the first 0, 1, ..., n visits, ranked by score.

    Visits with the same score share their buyers equally, so the row order does not matter.
    """
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "score": np.asarray(score, dtype=float)})
    df["y"] = df.groupby("score")["y"].transform("mean")
    return np.concatenate([[0.0], df.sort_values("score", ascending=False)["y"].cumsum()])


def capture_at(y, score, frac: float) -> float:
    """Share of all buyers inside the top frac of the visits, ranked by score."""
    curve = gains(y, score)
    return float(curve[round(frac * (len(curve) - 1))] / curve[-1])


def lift_at(y, score, frac: float) -> float:
    """Purchase rate in the top frac of the visits divided by the purchase rate of all visits."""
    n = len(np.asarray(y))
    return capture_at(y, score, frac) / (round(frac * n) / n)


def score_metrics(y, p) -> dict:
    """All Test metrics of one model. p is the predicted purchase probability."""
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "capture@30%": capture_at(y, p, 0.3), "top-decile lift": lift_at(y, p, 0.1)}


def bootstrap_metrics(y, p, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """ROC-AUC and PR-AUC with a 90% interval from resampled visits."""
    y, p = np.asarray(y), np.asarray(p)
    metrics = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score}
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):  # both classes are needed
            draws.append([fn(y[i], p[i]) for fn in metrics.values()])
    low, high = np.quantile(draws, [0.05, 0.95], axis=0)
    return pd.DataFrame({"estimate": [fn(y, p) for fn in metrics.values()], "low": low, "high": high},
                        index=list(metrics))
