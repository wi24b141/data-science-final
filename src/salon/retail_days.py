"""Retail sales per day and the days with the most retail purchases."""
import pandas as pd


def _paid_retail(lines: pd.DataFrame) -> pd.DataFrame:
    """Paid retail lines with the discount rate of each line (discount / full price)."""
    out = lines[lines["line_class"] == "paid_retail"].copy()
    gross = (out["price"] * out["qty"]).astype(float)
    out["discount_rate"] = (out["line_discount"].astype(float) / gross.where(gross > 0)).clip(0, 1)
    return out


def daily_retail(lines: pd.DataFrame, n_top: int = 10) -> pd.DataFrame:
    """One row per day with a retail sale. top marks the n_top days with the most paid retail lines."""
    out = _paid_retail(lines).groupby("day").agg(
        lines=("line_total", "size"), clients=("customer_code", "nunique"), myr=("line_total", "sum"),
        discount_rate=("discount_rate", "mean"))
    ranked = out.sort_values(["lines", "myr"], ascending=False).index[:n_top]
    out["top"] = out.index.isin(ranked)
    return out


def top_day_summary(lines: pd.DataFrame, n_top: int = 10) -> pd.DataFrame:
    """The top days against all other days: share of lines, share of MYR and mean discount rate per line."""
    paid = _paid_retail(lines)
    daily = daily_retail(lines, n_top)
    is_top = paid["day"].isin(daily.index[daily["top"]]).map({True: "top days", False: "all other days"})
    out = paid.groupby(is_top).agg(days=("day", "nunique"), lines=("line_total", "size"), myr=("line_total", "sum"),
                                   mean_discount=("discount_rate", "mean"))
    out["share of lines"] = out["lines"] / out["lines"].sum()
    out["share of MYR"] = out["myr"] / out["myr"].sum()
    return out.rename(columns={"mean_discount": "mean discount rate"}).rename_axis(None).sort_index(ascending=False)
