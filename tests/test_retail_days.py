import pandas as pd
import pytest

from salon import retail_days


def lines():
    """Day 1: 3 paid lines of 2 clients with 40% off. Day 2: 1 expensive line. Day 3: 2 lines, one of them not paid."""
    rows = [("2025-02-15", "CS1", "paid_retail", 100, 40), ("2025-02-15", "CS1", "paid_retail", 100, 40),
            ("2025-02-15", "CS2", "paid_retail", 200, 80), ("2025-03-01", "CS1", "paid_retail", 500, 0),
            ("2025-04-01", "CS3", "paid_retail", 100, 20), ("2025-04-01", "CS3", "package_component", 900, 0)]
    df = pd.DataFrame(rows, columns=["day", "customer_code", "line_class", "price", "line_discount"])
    return df.assign(day=pd.to_datetime(df["day"]), qty=1, line_total=df["price"] - df["line_discount"])


def test_daily_retail_counts_only_paid_retail():
    daily = retail_days.daily_retail(lines(), n_top=1)
    assert daily["lines"].tolist() == [3, 1, 1]
    assert daily["clients"].tolist() == [2, 1, 1]
    assert daily["myr"].tolist() == [240, 500, 80]


def test_top_days_have_the_most_purchases_and_not_the_most_money():
    daily = retail_days.daily_retail(lines(), n_top=1)
    assert daily.index[daily["top"]].tolist() == [pd.Timestamp("2025-02-15")]


def test_top_day_summary():
    out = retail_days.top_day_summary(lines(), n_top=1)
    top, other = out.loc["top days"], out.loc["all other days"]
    assert [top["days"], top["lines"], top["myr"]] == [1, 3, 240]
    assert top["share of lines"] == pytest.approx(3 / 5)
    assert top["share of MYR"] == pytest.approx(240 / 820)
    assert top["mean discount rate"] == pytest.approx(0.4)
    assert other["mean discount rate"] == pytest.approx((0 + 0.2) / 2)
