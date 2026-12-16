"""Two-level Service -> Retail rules.

Level 1: rules from treatment category to product category, e.g. Laser & Energy Devices -> Masks.
Level 2: the product that is bought most often inside the recommended category.
"""
import numpy as np
import pandas as pd

from . import baskets as B
from . import rules as R

PREFIX = {"service": "S: ", "retail": "P: "}
CAT_MIN_COUNT = 5
CAT_MIN_CLIENTS = 5


def category_transactions(lines: pd.DataFrame, key=B.SESSION_KEY) -> pd.Series:
    """Session id -> sorted list of categories, e.g. 'S: Classic Facials' or 'P: Masks'."""
    bl = B.add_session_id(B.basket_lines(lines), key)
    tok = bl["kind"].map(PREFIX) + bl["category"].astype(str)
    return tok.groupby(bl["session_id"]).agg(lambda s: sorted(set(s)))


def category_catalog(columns) -> pd.DataFrame:
    """Catalog of the categories in the format that rules.directed_rules needs."""
    cols = list(columns)
    return pd.DataFrame({"item_name": [c[3:] for c in cols],
                         "kind": ["service" if c.startswith(PREFIX["service"]) else "retail" for c in cols]},
                        index=cols)


def category_basket(lines: pd.DataFrame, key=B.SESSION_KEY) -> pd.DataFrame:
    """One-hot category baskets, only visits with a paid treatment."""
    cb = B.one_hot(category_transactions(lines, key))
    return B.service_visits(cb, category_catalog(cb.columns))


def category_rules(cb: pd.DataFrame, min_support: float = 0.001, min_count: int = CAT_MIN_COUNT,
                   min_clients: int = CAT_MIN_CLIENTS, actionable_only: bool = True) -> pd.DataFrame:
    """Rules from one treatment category to one product category.

    With actionable_only=False all S->P pairs are returned.
    """
    cat = category_catalog(cb.columns)
    freq = R.mine(cb, min_support, max_len=2)
    rules = R.add_client_counts(R.directed_rules(freq, len(cb), cat), cb)
    if actionable_only:
        out = R.actionable(rules, "S->P", min_count=min_count, min_clients=min_clients)
    else:
        out = rules[rules["direction"] == "S->P"].sort_values("lift", ascending=False).reset_index(drop=True)
    out = out.copy()
    out["service_category"] = out["antecedent_names"]
    out["retail_category"] = out["consequent_names"]
    return out


def product_choices(lines: pd.DataFrame, catalog: pd.DataFrame, key=B.SESSION_KEY,
                    recent_days: int = 365) -> pd.DataFrame:
    """Level 2: every pair of treatment category and product seen on treatment visits.

    active means the product had a paid sale in the last recent_days days.
    """
    bl = B.add_session_id(B.basket_lines(lines), key)
    ic = B.item_col(bl)
    svc_sessions = set(bl.loc[bl["kind"] == "service", "session_id"])
    bl = bl[bl["session_id"].isin(svc_sessions)]
    sess_cat = bl.loc[bl["kind"] == "service", ["session_id", "category"]].drop_duplicates()
    sess_prod = bl.loc[bl["kind"] == "retail", ["session_id", ic]].drop_duplicates().rename(columns={ic: "item_code"})
    n_sess = len(svc_sessions)
    p_prod = sess_prod.groupby("item_code").size() / n_sess
    pairs = sess_cat.merge(sess_prod, on="session_id")
    pairs["client"] = pairs["session_id"].str.split("|").str[0]
    out = (pairs.groupby(["category", "item_code"])
                .agg(visits_with_both=("session_id", "nunique"), clients_with_both=("client", "nunique"))
                .reset_index().rename(columns={"category": "service_category"}))
    out["category_visits"] = out["service_category"].map(sess_cat.groupby("category").size())
    out["attach_share"] = out["visits_with_both"] / out["category_visits"]
    out["lift"] = out["attach_share"] / out["item_code"].map(p_prod)
    out["product_name"] = out["item_code"].map(catalog["item_name"])
    out["retail_category"] = out["item_code"].map(catalog["category"])
    out["unit_price"] = out["item_code"].map(catalog["unit_price"])
    since = lines["day"].max() - pd.Timedelta(days=recent_days)
    recent = lines[(lines["line_class"] == "paid_retail") & (lines["day"] > since)]
    out["active"] = out["item_code"].isin(set(recent[B.item_col(recent)]))
    out = out.sort_values(["service_category", "retail_category", "active", "visits_with_both", "lift"],
                          ascending=[True, True, False, False, False])
    out["rank"] = out.groupby(["service_category", "retail_category"]).cumcount() + 1
    cols = ["service_category", "retail_category", "rank", "item_code", "product_name", "active",
            "visits_with_both", "clients_with_both", "category_visits", "attach_share", "lift", "unit_price"]
    return out[cols].reset_index(drop=True)


def median_paid_price(lines: pd.DataFrame) -> pd.Series:
    """Median price per unit of the products bought at the counter, per product category."""
    paid = lines[(lines["line_class"] == "paid_retail") & (lines["qty"] > 0)]
    return (paid["line_total"] / paid["qty"]).astype(float).groupby(paid["category"]).median()


def two_level_table(cat_rules: pd.DataFrame, choices: pd.DataFrame, per_rule: int = 2,
                    min_product_visits: int = 2) -> pd.DataFrame:
    """Join each category rule with its top products.

    A product must be active, have at least min_product_visits visits and a product lift above 1.
    """
    pick = choices[choices["active"] & (choices["visits_with_both"] >= min_product_visits)
                   & (choices["lift"] > 1)]
    pick = pick.copy()
    pick["rank"] = pick.groupby(["service_category", "retail_category"]).cumcount() + 1
    pick = pick[pick["rank"] <= per_rule]
    keep = ["service_category", "retail_category", "confidence", "lift", "zhangs_metric",
            "n_baskets_with_rule", "n_clients_with_rule"]
    t = cat_rules[keep].rename(columns={"confidence": "category_confidence", "lift": "category_lift",
                                        "zhangs_metric": "category_zhang",
                                        "n_baskets_with_rule": "category_visits_with_rule",
                                        "n_clients_with_rule": "category_clients_with_rule"})
    return t.merge(pick.rename(columns={"lift": "product_lift"}), on=["service_category", "retail_category"],
                   how="left")


def plain_english(row) -> str:
    return (f"Clients after {row['service_category']} treatments were {row['lift']:.1f}x more likely than "
            f"the average treatment client to buy a product from {row['retail_category']} in the same visit "
            f"({row['confidence']:.0%} did, {row['n_baskets_with_rule']} visits, "
            f"{row['n_clients_with_rule']} clients).")
