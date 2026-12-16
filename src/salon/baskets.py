"""Sessions and one-hot baskets."""
import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

SESSION_KEY = ["customer_code", "day"]
TICKET_KEY = ["reference_no"]


def item_col(lines: pd.DataFrame) -> str:
    """Column used as basket item: the merged base item if it exists."""
    return "base_code" if "base_code" in lines.columns else "item_code"


def basket_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """Only paid services and paid retail products with Total > 0 go into baskets.

    Free items and package sessions would create fake co-occurrences.
    """
    return lines[lines["is_paid_item"] & (lines["line_total"] > 0)].copy()


def add_session_id(lines: pd.DataFrame, key=SESSION_KEY) -> pd.DataFrame:
    out = lines.copy()
    cust = out["customer_code"].fillna("WALKIN-" + out["reference_no"].astype("string"))
    parts = [cust if c == "customer_code" else out[c].astype(str) for c in key]
    out["session_id"] = pd.concat(parts, axis=1).astype(str).agg("|".join, axis=1)
    return out


def build_transactions(lines: pd.DataFrame, key=SESSION_KEY) -> pd.Series:
    """Session id -> sorted list of distinct item codes."""
    bl = add_session_id(basket_lines(lines), key)
    return bl.groupby("session_id")[item_col(bl)].agg(lambda s: sorted(set(s)))


def one_hot(transactions: pd.Series) -> pd.DataFrame:
    """Boolean basket matrix with sessions as rows and item codes as columns."""
    te = TransactionEncoder()
    arr = te.fit(transactions.tolist()).transform(transactions.tolist())
    return pd.DataFrame(arr, columns=te.columns_, index=transactions.index)


def session_summary(lines: pd.DataFrame, key=SESSION_KEY) -> pd.DataFrame:
    """One row per session with service and retail counts and spend."""
    bl = add_session_id(basket_lines(lines), key)
    ic = item_col(bl)
    g = bl.groupby("session_id")
    out = pd.DataFrame({
        "customer_code": g["customer_code"].first(),
        "day": g["day"].first(),
        "n_items": g[ic].nunique(),
        "n_services": g.apply(lambda d: d.loc[d["kind"] == "service", ic].nunique()),
        "n_retail": g.apply(lambda d: d.loc[d["kind"] == "retail", ic].nunique()),
        "service_spend": g.apply(lambda d: d.loc[d["kind"] == "service", "line_total"].sum()),
        "retail_spend": g.apply(lambda d: d.loc[d["kind"] == "retail", "line_total"].sum()),
    })
    out["has_service"] = out["n_services"] > 0
    out["has_retail"] = out["n_retail"] > 0
    return out


def service_visits(basket: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Only baskets with at least one paid treatment.

    Retail-only visits would make P(product) too high and push the lift of almost every treatment below 1.
    """
    svc = catalog.index[catalog["kind"] == "service"].intersection(basket.columns)
    return basket[basket[svc].any(axis=1)]


def chronological_cut(days: pd.Series, frac: float = 0.8) -> pd.Timestamp:
    """Last Train day: the first frac of the unique visit days are Train, the later days are Test."""
    unique = np.sort(pd.to_datetime(pd.Series(days)).unique())
    return pd.Timestamp(unique[int(np.floor(frac * len(unique))) - 1])


def attachment_rate(sessions: pd.DataFrame) -> float:
    """Share of service sessions with at least one paid retail product."""
    svc = sessions[sessions["has_service"]]
    return float(svc["has_retail"].mean()) if len(svc) else float("nan")
