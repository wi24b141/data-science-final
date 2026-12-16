import pandas as pd

from salon import two_level


def test_median_paid_price_per_retail_category():
    lines = pd.DataFrame({
        "line_class": ["paid_retail", "paid_retail", "paid_retail", "paid_retail", "promo_freebie", "package_component", "paid_service"],
        "category": ["Masks", "Masks", "Masks", "Eye Care", "Masks", "Masks", "Classic Facials"],
        "line_total": [100.0, 400.0, 250.0, 90.0, 0.0, 811.0, 300.0],
        "qty": [1, 2, 1, 1, 1, 1, 1]})
    out = two_level.median_paid_price(lines)
    assert out.to_dict() == {"Eye Care": 90.0, "Masks": 200.0}  # price per unit, only products bought at the counter
