"""Loaders for the raw POS exports.

Each export starts with a blank line and a title line, so all loaders use skiprows=2.
Everything is read as string. The conversion to numbers happens in cleaning.py.
"""
import pandas as pd

from . import config

TICKET_RENAME = {
    "#": "ticket_no",
    "Date": "date_raw",
    "Reference No.": "reference_no",
    "Customer Code": "customer_code",
    "Customer": "customer",
    "Employee": "employee",
    "Item Code": "item_code_raw",
    "Item Name": "item_name",
    "Remark": "remark",
    "Type": "type",
    "Package Item": "package_item",
    "Price (MYR)": "price",
    "Qty": "qty",
    "Discount (MYR)": "line_discount",
    "Credit": "credit",
    "Total (MYR)": "line_total",
    "Prepaid": "prepaid",
    "FOC": "foc",
    "Subtotal (MYR)": "ticket_subtotal",
    "Discount (MYR).1": "ticket_discount",
    "Tax (MYR)": "ticket_tax",
    "Total (MYR).1": "ticket_total",
    "Received (MYR)": "ticket_received",
    "Payment Method": "payment_method",
}


def _read(path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, skiprows=2, encoding="utf-8-sig", dtype=str,
                       keep_default_na=True, **kw)


def load_ticket_detail_raw(path=config.TICKET_FILE) -> pd.DataFrame:
    """Sale Ticket Detail as exported (string columns) with clear column names.

    The payment columns (Cash, Card, ...) are dropped because we do not need them.
    """
    df = _read(path)
    df = df.rename(columns=TICKET_RENAME)
    keep = list(TICKET_RENAME.values())
    return df[keep]


def load_retail_products(path=config.RETAIL_FILE) -> pd.DataFrame:
    df = _read(path)
    df = df.rename(columns={"Code": "code", "Name": "name", "Section": "section",
                            "Category": "category", "Cost (MYR)": "cost",
                            "Price (MYR)": "list_price"})
    return df[["code", "name", "section", "category", "cost", "list_price"]]


def load_services(path=config.SERVICE_FILE) -> pd.DataFrame:
    df = _read(path)
    df = df.rename(columns={"Code": "code", "Name": "name", "Section": "section",
                            "Category": "category", "Processing Time": "minutes",
                            "Price (MYR)": "list_price"})
    return df[["code", "name", "section", "category", "minutes", "list_price"]]


def load_salon_products(path=config.SALON_PRODUCT_FILE) -> pd.DataFrame:
    df = _read(path)
    df = df.rename(columns={"Code": "code", "Name": "name", "Section": "section",
                            "Category": "category", "Price (MYR)": "list_price"})
    return df[["code", "name", "section", "category", "list_price"]]
