"""Phase 1 cleaning: report artifacts, PII, types, code normalization and line classes."""
import re

import numpy as np
import pandas as pd

from . import config, io
from .categories import add_categories
from .variants import add_base_items

NUMERIC_COLS = ["price", "qty", "line_discount", "credit", "line_total",
                "ticket_subtotal", "ticket_discount", "ticket_tax", "ticket_total",
                "ticket_received"]
TICKET_LEVEL_COLS = ["ticket_no", "ticket_subtotal", "ticket_discount", "ticket_tax",
                     "ticket_total", "ticket_received", "payment_method"]
PII_COLS = ["customer"]
# Items with the wrong POS type. HARMONY FACIAL is a facial treatment, but the POS codes it as a retail product (type P).
KIND_OVERRIDES = {"P00058": "service"}


def normalize_code(s: pd.Series) -> pd.Series:
    """Trim, convert to upper case and remove all whitespace, e.g. ' S00033' or 'FFS 565'."""
    return (s.astype("string").str.strip().str.upper()
            .str.replace(r"\s+", "", regex=True))


def to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def remove_report_artifacts(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove the Grand Total row and blank rows. Returns (clean, removed).

    A real line item always has a date and an item code.
    """
    is_artifact = raw["date_raw"].isna() | raw["item_code_raw"].isna()
    return raw.loc[~is_artifact].copy(), raw.loc[is_artifact].copy()


def drop_pii(df: pd.DataFrame) -> pd.DataFrame:
    """Remove client names. Clients are only identified by Customer Code."""
    return df.drop(columns=[c for c in PII_COLS if c in df.columns])


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in NUMERIC_COLS:
        out[c] = to_number(out[c])
    out["date"] = pd.to_datetime(out["date_raw"], format="%d-%m-%Y %I:%M %p")
    out["day"] = out["date"].dt.normalize()
    out["item_code"] = normalize_code(out["item_code_raw"])
    out["item_name"] = (out["item_name"].astype("string").str.replace("�", "-", regex=False)
                        .str.replace(r"\s+", " ", regex=True).str.strip())
    cc = out["customer_code"].astype("string").str.strip().str.upper()
    out["customer_code"] = cc.where(cc.str.fullmatch(r"CS\d+", na=False))
    for c in ["prepaid", "foc", "package_item"]:
        out[c] = out[c].astype("string").str.strip().eq("Yes")
    out["type"] = out["type"].astype("string").str.strip()
    by_type = out["type"].map(config.TYPE_TO_KIND)
    out["kind"] = out["item_code"].map(KIND_OVERRIDES).fillna(by_type).fillna("other")
    return out


def fill_ticket_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill the ticket fields inside each ticket and flag the first line.

    The POS prints these fields only on the first line of a ticket.
    """
    out = df.copy()
    out["is_ticket_first_line"] = out["ticket_no"].notna()
    out[TICKET_LEVEL_COLS] = out.groupby("reference_no", sort=False)[TICKET_LEVEL_COLS].ffill()
    out["ticket_id"] = out["reference_no"].str.extract(r"^(TK\d+)", expand=False)
    out["invoice_id"] = out["reference_no"].str.extract(r"(IN\d+)\s*$", expand=False)
    return out


def classify_lines(df: pd.DataFrame) -> pd.DataFrame:
    """Give every line exactly one line_class.

    paid_service / paid_retail: real purchase with Total > 0, used for baskets
    foc_redemption: service with FOC = Yes (prepaid package session)
    zero_value_redemption: service with Total = 0 and FOC = No
    promo_freebie: free retail item
    package_component: retail item with Package Item = Yes and Total > 0. The total is a share of the
        package price and not a purchase at the counter, so it counts as package revenue.
    package_purchase: C/G lines
    credit_movement: T/U/CP/CP(R)/SP(R) lines
    refund: service or retail line with a negative total
    """
    t = df["line_total"].fillna(0)
    kind = df["kind"]
    conditions = [
        kind.eq("package"),
        kind.isin(["credit", "other"]),
        kind.isin(["service", "retail"]) & (t < 0),
        kind.eq("service") & df["foc"],
        kind.eq("retail") & (df["foc"] | (t == 0)),
        kind.eq("retail") & df["package_item"],
        kind.eq("service") & (t == 0),
        kind.eq("service") & (t > 0),
        kind.eq("retail") & (t > 0),
    ]
    choices = ["package_purchase", "credit_movement", "refund", "foc_redemption",
               "promo_freebie", "package_component", "zero_value_redemption", "paid_service", "paid_retail"]
    out = df.copy()
    out["line_class"] = np.select(conditions, choices, default="unclassified")
    out["is_paid_item"] = out["line_class"].isin(["paid_service", "paid_retail"])
    out["is_package_or_foc"] = (
        out["line_class"].isin(["foc_redemption", "zero_value_redemption",
                                "package_purchase", "credit_movement"])
        | out["prepaid"] | out["package_item"]
    )
    return out


def join_lookups(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join the product and service lookup tables on the normalized code.

    Returns (lines, match_report). The Salon Product List is the fallback for retail items.
    """
    retail = io.load_retail_products()
    salon = io.load_salon_products()
    services = io.load_services()
    for t in (retail, salon, services):
        t["code"] = normalize_code(t["code"])
        t["list_price"] = to_number(t["list_price"])
    retail_all = pd.concat([retail.assign(source="retail_list"),
                            salon.assign(source="salon_list")])
    retail_all = retail_all.drop_duplicates("code", keep="first")

    out = df.merge(
        retail_all[["code", "category", "list_price", "source"]].rename(columns={
            "code": "item_code", "category": "pos_retail_category",
            "list_price": "retail_list_price", "source": "retail_source"}),
        on="item_code", how="left")
    out = out.merge(
        services[["code", "section", "list_price"]].drop_duplicates("code").rename(columns={
            "code": "item_code", "section": "pos_service_section",
            "list_price": "service_list_price"}),
        on="item_code", how="left")

    rows = []
    for kind, col in [("retail", "retail_source"), ("service", "pos_service_section")]:
        sub = out[out["kind"] == kind]
        if kind == "service":
            matched = sub["item_code"].isin(services["code"])
        else:
            matched = sub[col].notna()
        rows.append({"kind": kind,
                     "distinct_codes": sub["item_code"].nunique(),
                     "matched_codes": sub.loc[matched, "item_code"].nunique(),
                     "line_match_rate": matched.mean(),
                     "unmatched_codes": sorted(sub.loc[~matched, "item_code"].unique())})
    return out, pd.DataFrame(rows)


def clean_ticket_lines() -> dict:
    """Run all Phase 1 cleaning steps. Returns the clean lines and the audit tables."""
    raw = io.load_ticket_detail_raw()
    lines, removed = remove_report_artifacts(raw)
    lines = drop_pii(lines)
    lines = cast_types(lines)
    lines = fill_ticket_fields(lines)
    lines = classify_lines(lines)
    lines, match_report = join_lookups(lines)
    lines = add_categories(lines)
    lines = add_base_items(lines)
    lines = lines.sort_values(["date", "reference_no"], kind="stable").reset_index(drop=True)
    return {"raw": drop_pii(raw), "removed": removed.pipe(drop_pii), "lines": lines,
            "match_report": match_report}


def assert_no_pii(df: pd.DataFrame) -> None:
    """Raise an error if a pseudonymized client name (CUST_####) is found."""
    assert not any(c in df.columns for c in PII_COLS), "PII column still present"
    pattern = re.compile(r"CUST_\d+")
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("string"):
            hit = df[c].astype("string").str.contains(pattern, na=False)
            assert not hit.any(), f"client name pattern found in column {c}"
