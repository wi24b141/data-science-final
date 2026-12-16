"""FP-Growth mining, filtering of directed rules and validation on new data."""
import inspect

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from . import baskets
from .config import MIN_LIFT

PACKAGE_SHARE_LIMIT = 0.5


def item_catalog(lines: pd.DataFrame, merged: bool = True) -> pd.DataFrame:
    """One row per item with name, kind, category and reference price.

    The price is the list price, or the median paid price if there is no list price.
    With merged=True the rows are base items.
    """
    paid = lines[lines["is_paid_item"] & (lines["qty"] > 0)].copy()
    paid["unit_paid"] = paid["line_total"] / paid["qty"]
    med = paid.groupby("item_code")["unit_paid"].median()
    items = lines[lines["kind"].isin(["service", "retail"])]
    cat = (items.sort_values("date")
           .groupby("item_code")
           .agg(item_name=("item_name", "last"), kind=("kind", "first"),
                category=("category", "first"),
                retail_list_price=("retail_list_price", "first"),
                service_list_price=("service_list_price", "first")))
    list_price = cat["retail_list_price"].where(cat["kind"] == "retail", cat["service_list_price"])
    cat["unit_price"] = list_price.where(list_price > 0, med.reindex(cat.index))
    cat["median_paid_price"] = med.reindex(cat.index)
    cat = cat.drop(columns=["retail_list_price", "service_list_price"])
    if not merged or "base_code" not in lines.columns:
        return cat
    m = items.groupby("item_code")[["base_code", "base_name"]].first()
    cat = cat.join(m)
    n_var = cat.groupby("base_code").size()
    base = cat.loc[cat.index.isin(cat["base_code"])].copy()
    base["item_name"] = base["base_name"]
    base["n_variants"] = n_var.reindex(base.index).fillna(1).astype(int)
    return base.drop(columns=["base_code", "base_name"])


def mine(basket: pd.DataFrame, min_support: float, max_len: int = 3) -> pd.DataFrame:
    return fpgrowth(basket, min_support=min_support, use_colnames=True, max_len=max_len)


def _association_rules(freq: pd.DataFrame, n_baskets: int) -> pd.DataFrame:
    kw = dict(metric="lift", min_threshold=0.0)
    if "num_itemsets" in inspect.signature(association_rules).parameters:
        kw["num_itemsets"] = n_baskets
    return association_rules(freq, **kw)


def zhangs_metric(p_a, p_c, p_ac):
    """Zhang's metric between -1 and 1. Above 0 means positive association."""
    p_a, p_c, p_ac = map(np.asarray, (p_a, p_c, p_ac))
    num = p_ac - p_a * p_c
    den = np.maximum(p_ac * (1 - p_a), p_a * (p_c - p_ac))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, 0.0)


def directed_rules(freq: pd.DataFrame, n_baskets: int, catalog: pd.DataFrame) -> pd.DataFrame:
    """All rules with their direction (S->P, S->S, ...) and counts."""
    if freq.empty:
        return pd.DataFrame()
    r = _association_rules(freq, n_baskets)
    if r.empty:
        return r
    kind = catalog["kind"].to_dict()

    def kinds(itemset):
        return {kind.get(i, "unknown") for i in itemset}

    ak = r["antecedents"].map(kinds)
    ck = r["consequents"].map(kinds)
    r["direction"] = np.select(
        [ak.map(lambda k: k == {"service"}) & ck.map(lambda k: k == {"retail"}),
         ak.map(lambda k: k == {"service"}) & ck.map(lambda k: k == {"service"}),
         ak.map(lambda k: k == {"retail"}) & ck.map(lambda k: k == {"retail"}),
         ak.map(lambda k: k == {"retail"}) & ck.map(lambda k: k == {"service"})],
        ["S->P", "S->S", "P->P", "P->S"], default="mixed")
    if "zhangs_metric" not in r.columns:
        r["zhangs_metric"] = zhangs_metric(r["antecedent support"], r["consequent support"], r["support"])
    r["n_baskets_with_rule"] = (r["support"] * n_baskets).round().astype(int)
    r["n_baskets_with_antecedent"] = (r["antecedent support"] * n_baskets).round().astype(int)
    r["antecedent_codes"] = r["antecedents"].map(lambda s: sorted(s))
    r["consequent_codes"] = r["consequents"].map(lambda s: sorted(s))
    names = catalog["item_name"].to_dict()
    r["antecedent_names"] = r["antecedent_codes"].map(lambda c: " + ".join(names.get(i, i) for i in c))
    r["consequent_names"] = r["consequent_codes"].map(lambda c: " + ".join(names.get(i, i) for i in c))
    return r


def rule_key(rules: pd.DataFrame) -> pd.Series:
    """Text key of a rule, e.g. 'A|B>C', from the code lists."""
    return rules["antecedent_codes"].map("|".join) + ">" + rules["consequent_codes"].map("|".join)


def candidate_pairs(basket: pd.DataFrame, catalog: pd.DataFrame, direction: str,
                    mined: pd.DataFrame | None = None) -> pd.DataFrame:
    """All single-item pairs of one direction, also pairs that were never seen together.

    Rules from mined with two or more antecedents and one consequent are added at the end.
    """
    kinds = {"S": "service", "P": "retail"}
    left, right = ([c for c in basket.columns if catalog["kind"].get(c) == kinds[k]] for k in direction.split("->"))
    n_visits = basket.sum()
    both = basket[left].astype(int).T @ basket[right].astype(int)
    out = pd.DataFrame([{"antecedent_codes": [a], "consequent_codes": [c],
                         "n_baskets_with_rule": int(both.at[a, c]),
                         "n_baskets_with_antecedent": int(n_visits[a]),
                         "n_baskets_with_consequent": int(n_visits[c]),
                         "consequent support": n_visits[c] / len(basket)}
                        for a in left for c in right if a != c])
    if mined is not None:
        multi = mined[(mined["direction"] == direction) & (mined["antecedent_codes"].map(len) > 1)
                      & (mined["consequent_codes"].map(len) == 1)]
        n_cons = (multi["consequent support"] * len(basket)).round().astype(int)
        multi = multi.assign(n_baskets_with_consequent=n_cons)
        out = pd.concat([out, multi[out.columns]], ignore_index=True)
    out["rule_key"] = rule_key(out)
    return out


def add_client_counts(rules: pd.DataFrame, basket: pd.DataFrame) -> pd.DataFrame:
    """Number of different clients behind each rule.

    A rule can come from one client who buys the same thing again and again.
    """
    if rules.empty:
        return rules
    client = pd.Series(basket.index.str.split("|").str[0], index=basket.index)
    out = rules.copy()
    out["n_clients_with_rule"] = [
        client[basket[list(a) + list(c)].all(axis=1)].nunique()
        for a, c in zip(out["antecedent_codes"], out["consequent_codes"])]
    return out


def add_package_share(rules: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Share of the visits behind each rule in which all items of the rule were sold inside a package.

    is_package_composition marks the rules where this share is at least PACKAGE_SHARE_LIMIT.
    These rules show what is in a package and not what clients add to a treatment.
    """
    paid = baskets.add_session_id(baskets.basket_lines(lines))
    col = baskets.item_col(paid)
    bought = paid.groupby("session_id")[col].agg(frozenset)
    in_package = paid[paid["package_item"].astype(bool)].groupby("session_id")[col].agg(frozenset)
    in_package = in_package.reindex(bought.index).map(lambda s: s if isinstance(s, frozenset) else frozenset())
    shares = []
    for a, c in zip(rules["antecedent_codes"], rules["consequent_codes"]):
        items = {*a, *c}
        support = bought.map(lambda s: items <= s)
        shares.append(in_package[support].map(lambda s: items <= s).mean())
    out = rules.copy()
    out["package_share"] = np.array(shares, dtype=float)
    out["is_package_composition"] = out["package_share"] >= PACKAGE_SHARE_LIMIT
    return out


def actionable(rules: pd.DataFrame, direction: str, min_lift: float = MIN_LIFT,
               min_count: int = 3, min_clients: int = 2,
               single_consequent: bool = True) -> pd.DataFrame:
    """Keep rules of one direction with enough Lift, Zhang and evidence, ranked by Lift."""
    if rules.empty:
        return rules
    r = rules[(rules["direction"] == direction)
              & (rules["lift"] > min_lift)
              & (rules["zhangs_metric"] > 0)
              & (rules["n_baskets_with_rule"] >= min_count)]
    if "n_clients_with_rule" in r.columns:
        r = r[r["n_clients_with_rule"] >= min_clients]
    if single_consequent:
        r = r[r["consequents"].map(len) == 1]
    r = prune_redundant(r)
    return r.sort_values(["lift", "confidence", "zhangs_metric"], ascending=False).reset_index(drop=True)


def prune_redundant(rules: pd.DataFrame) -> pd.DataFrame:
    """Drop a rule if a simpler rule with the same consequent has at least the same confidence."""
    if rules.empty:
        return rules
    keep = []
    for idx, row in rules.iterrows():
        simpler = rules[(rules["consequents"] == row["consequents"])
                        & rules["antecedents"].map(lambda a: a < row["antecedents"])
                        & (rules["confidence"] >= row["confidence"] - 1e-12)]
        keep.append(simpler.empty)
    return rules[keep]


def support_sweep(basket: pd.DataFrame, catalog: pd.DataFrame, supports, max_len: int = 3,
                  min_count: int = 3) -> pd.DataFrame:
    rows = []
    n = len(basket)
    for s in supports:
        freq = mine(basket, s, max_len)
        rules = add_client_counts(directed_rules(freq, n, catalog), basket)
        sp = actionable(rules, "S->P", min_count=min_count) if len(rules) else rules
        ss = actionable(rules, "S->S", min_count=min_count) if len(rules) else rules
        rows.append({"min_support": s, "min_baskets": int(np.ceil(s * n)),
                     "n_itemsets": len(freq), "n_rules": len(rules),
                     "n_S->P (lift>1.2)": len(sp), "n_S->S (lift>1.2)": len(ss)})
    return pd.DataFrame(rows)


def evaluate_on(basket: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Compute support, confidence, lift and Zhang of the rules on another basket matrix."""
    n = len(basket)
    out = []
    for _, row in rules.iterrows():
        a, c = list(row["antecedent_codes"]), list(row["consequent_codes"])
        cols = set(basket.columns)
        if not set(a + c) <= cols:
            ha = basket[[x for x in a if x in cols]].all(axis=1) if set(a) <= cols else pd.Series(False, index=basket.index)
            hc = basket[[x for x in c if x in cols]].all(axis=1) if set(c) <= cols else pd.Series(False, index=basket.index)
        else:
            ha = basket[a].all(axis=1)
            hc = basket[c].all(axis=1)
        n_a, n_c, n_ac = int(ha.sum()), int(hc.sum()), int((ha & hc).sum())
        p_a, p_c, p_ac = n_a / n, n_c / n, n_ac / n
        conf = n_ac / n_a if n_a else np.nan
        lift = conf / p_c if n_a and p_c else np.nan
        out.append({"test_n_antecedent": n_a, "test_n_rule": n_ac, "test_support": p_ac,
                    "test_confidence": conf, "test_lift": lift,
                    "test_zhang": float(zhangs_metric(p_a, p_c, p_ac)) if n_a else np.nan})
    return pd.DataFrame(out, index=rules.index)


def plain_english(row) -> str:
    return (f"Clients who had {row['antecedent_names']} were {row['lift']:.1f}x more likely than "
            f"the average treatment client to buy {row['consequent_names']} in the same visit "
            f"({row['confidence']:.0%} of them did, {row['n_baskets_with_rule']} visits).")
