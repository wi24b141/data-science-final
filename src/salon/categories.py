"""Business categories for services and retail products.

Most items have no category in the POS lookup tables, so we use keyword rules on the item name.
The first matching rule wins, so the more specific rules come first.
"""
import re

import pandas as pd

SERVICE_RULES = [
    ("Packages & Promos", r"PACKAGE|PKG|FLEXI|PROMO|VOUCHER|DEPOSIT|TOP UP|GRAND OPENING|\d+\s*\+\s*\d+"),
    ("Eye & Lash", r"EYE|LASH|BROW"),
    ("TCM & Wellness", r"TCM|ACC?UPUN|CUPPING|MOXI|MERID|BO JIN|HORMON|BLOOD|DRIP|CONSULT|SCREENING|"
                       r"FIRE THERAPY|HONEYMOON|EAR CANDL|ACUPRESSURE"),
    ("Slimming & Body Contouring", r"SLIM|SCULPT|FAT|EMPULSE|\bEMS\b|LIPO|VACU|WAVE|BODY FIRM|MUSCLE|"
                                   r"DE-FAT|WHOLE BODY|TARGETED BODY|GLACIAL|BODY FAT|SNOW WHITE"),
    ("Laser & Energy Devices", r"PICO|LASER|HIFU|\bDPL\b|CO2|\bPDT\b|\bSHRS?\b|UPPER LIP|SKIN TAG"),
    ("Body Care & Massage", r"MASSAGE|\bSPA\b|MANICURE|PEDICURE|BODY GUASA|BACK ?CIAL"),
    ("Machine & Luxe Facials", r"MACHINE|LUXE|OXY|STEM CELL|STEAM CELL|DELUXE|HARMONIE|INSTANT FACELIFT|"
                               r"DETOX|IMMUNE|F-LIFT|POST CARE|REJUVENATION|DOC2SKIN|PRE ?MATT?URE|GLOW"),
    ("Classic Facials", r"FACIAL|WELLNESS|CLASSIC|GUA ?SH?A|GUASA|FACE|NECK|JUBILATION|PIGMENTATION|SKIN"),
]

SERVICE_GROUP = {
    "Classic Facials": "Classic Facials",
    "Machine & Luxe Facials": "Machine & Luxe Facials",
    "Laser & Energy Devices": "Laser & Energy Devices",
    "Slimming & Body Contouring": "Slimming & Body",
    "Body Care & Massage": "Slimming & Body",
    "TCM & Wellness": "TCM & Wellness",
    "Eye & Lash": "Eye & Other",
    "Packages & Promos": "Eye & Other",
    "Other Service": "Eye & Other",
}

RETAIL_RULES = [
    ("Kits & Sets", r"\bKIT\b|\bSET\b|TRIO|3 FOR|\+ BIOVEGETAL"),
    ("Tools & Accessories", r"GUA ?SH?A|POUCH|TUMBLER|MUG|TIFFIN|THERMAL|BAG"),
    ("Eye Care", r"\bEYE\b"),
    ("Sun Protection", r"SPF|SOLAR|PROTECT|DEFENCE"),
    ("Masks", r"MASK"),
    ("Cleansers & Toners", r"CLEANS|WASH|MOUSSE|MILK|TONIC|TONER|LOTION|MAKE-? ?UP REMOVER|EXFOLIAT|"
                           r"REFINER|SPRING WATER|SOLUTION|FOAMING"),
    ("Serums & Ampoules", r"SERUM|AMPOULE|CONCENTRATE|ESSENCE|\bOIL\b|FLUID|ELIXIR|SUPER OXYGEN 4G"),
    ("Moisturizers & Creams", r"CREAM|GEL|MATTIFIER|BEAUTY|WHOLISTIC|FLASH LINES|SMART TONE"),
    ("Body Care", r"BODY|BATH"),
]


def _match(name: str, rules, default: str) -> str:
    text = str(name).upper()
    for label, pattern in rules:
        if re.search(pattern, text):
            return label
    return default


def service_category(name: str) -> str:
    return _match(name, SERVICE_RULES, "Other Service")


def retail_category(name: str) -> str:
    return _match(name, RETAIL_RULES, "Other Retail")


def add_categories(lines: pd.DataFrame) -> pd.DataFrame:
    """Add the columns category and service_group."""
    out = lines.copy()
    is_service = out["kind"] == "service"
    is_retail = out["kind"] == "retail"
    out["category"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[is_service, "category"] = out.loc[is_service, "item_name"].map(service_category)
    out.loc[is_retail, "category"] = out.loc[is_retail, "item_name"].map(retail_category)
    out["service_group"] = out["category"].map(SERVICE_GROUP).where(is_service)
    return out
