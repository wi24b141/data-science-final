"""Merge item variants (sizes, trial codes, re-coded names) into one base item.

Each name is reduced to a normalized key. Items of the same kind with the same key become one base item.
The base item gets the code and name of its most sold regular variant.
"""
import re

import pandas as pd

TYPOS = {
    r"THERAPAUTIC": "THERAPEUTIC",
    r"ACC?UPUN(C)?TURE": "ACUPUNCTURE",
    r"TRAIL": "TRIAL",
    r"PHASES": "PHASE",
    r"STEAM CELL": "STEM CELL",
    r"DOLPHINE": "DOLPHIN",
}
SIZE_PAREN = re.compile(r"\([^)]*\d\s*(?:ML|GM|G|PCS|BTLS?)\b[^)]*\)")
SIZE_BARE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ML|GM|G)\b")
NOISE_PAREN = re.compile(r"\(\s*(?:STAFF|EMS)\s*\)")
TRIAL = re.compile(r"\b(?:1ST|FIRST)\s+TRIAL\b")

ALIASES = {
    "THERAPEUTIC WELLNESS": "THERAPEUTIC WELLNESS FACIAL",
    "EYE TREATMENT THERAPEUTIC": "THERAPEUTIC EYE TREATMENT",
    "ACUPUNCTURE TREATMENT": "ACUPUNCTURE",
    "HARMONIE DE LUXE FACIAL": "HARMONIE DELUXE",
    "LIP PICO LASER TREATMENT": "PICO LASER LIPS",
    "HORMONAL INBALANCE TCM": "HORMONAL INBALANCE",
    "FACIAL PKG X 3": "FACIAL PACKAGES X3",
    "DOCTOR OXYGEN SKIN REPAIR CONCENTRATE": "DOCTOR OXYGEN EXTRAORDINARY SKIN REPAIR CONCENTRATE",
    "P SKIN HYDRATING HYALURONIC ACID AMPOULE": "SKIN HYDRATING HYALURONIC ACID AMPOULE",
    "BB BALL SHAPE DOLPHIN GUASHA": "BALL SHAPED DOLPHIN GUASHA TOOL",
}


def variant_key(name: str) -> str:
    """Normalized key: upper case, typos fixed, sizes, trial markers and punctuation removed."""
    s = str(name).upper().replace("CLASSI+B19:J20C", "CLASSIC")
    for pat, rep in TYPOS.items():
        s = re.sub(rf"\b{pat}\b", rep, s)
    s = SIZE_PAREN.sub(" ", s)
    s = NOISE_PAREN.sub(" ", s)
    s = SIZE_BARE.sub(" ", s)
    is_trial = bool(TRIAL.search(s))
    s = TRIAL.sub(" ", s)
    s = re.sub(r"[^A-Z0-9&]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


def is_trial_variant(name: str) -> bool:
    s = str(name).upper()
    s = re.sub(r"\bTRAIL\b", "TRIAL", s)
    return bool(TRIAL.search(s))


def display_name(name: str) -> str:
    """Item name for display, with fixed spelling and without staff labels."""
    s = str(name)
    for pat, rep in TYPOS.items():
        s = re.sub(rf"\b{pat}\b", rep.title() if s[:1].islower() or not s.isupper() else rep, s,
                   flags=re.IGNORECASE)
    s = re.sub(r"\s*\(\s*STAFF\s*\)", "", s, flags=re.IGNORECASE)
    s = s.replace("Classi+B19:J20c", "Classic")
    return re.sub(r"\s+", " ", s).strip()


def variant_map(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per service or retail item code with its base code and base name."""
    items = lines[lines["kind"].isin(["service", "retail"])]
    last_name = items.sort_values("date").groupby("item_code")["item_name"].last()
    kind = items.groupby("item_code")["kind"].first()
    paid = lines[lines["is_paid_item"]].groupby("item_code").size()
    m = pd.DataFrame({"item_name": last_name, "kind": kind})
    m["n_paid"] = paid.reindex(m.index).fillna(0).astype(int)
    m["variant_key"] = m["item_name"].map(variant_key)
    m["is_trial"] = m["item_name"].map(is_trial_variant)
    m["is_messy"] = m["item_name"].map(lambda n: display_name(n) != str(n))
    m = m.reset_index().sort_values(["kind", "variant_key", "is_trial", "is_messy", "n_paid", "item_code"],
                                    ascending=[True, True, True, True, False, True])
    first = m.groupby(["kind", "variant_key"]).head(1).set_index(["kind", "variant_key"])
    idx = pd.MultiIndex.from_frame(m[["kind", "variant_key"]])
    m["base_code"] = first["item_code"].reindex(idx).to_numpy()
    m["base_name"] = first["item_name"].reindex(idx).map(display_name).to_numpy()
    m["n_variants"] = m.groupby(["kind", "variant_key"])["item_code"].transform("size")
    return m.set_index("item_code")[["item_name", "base_code", "base_name", "variant_key", "n_variants", "is_trial", "kind", "n_paid"]]


def add_base_items(lines: pd.DataFrame, vmap: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add the columns base_code and base_name."""
    vmap = variant_map(lines) if vmap is None else vmap
    out = lines.copy()
    out["base_code"] = out["item_code"].map(vmap["base_code"]).fillna(out["item_code"])
    out["base_name"] = out["item_code"].map(vmap["base_name"]).fillna(out["item_name"])
    base_cat = out.loc[out["item_code"] == out["base_code"]].groupby("item_code")["category"].first()
    out["category"] = out["base_code"].map(base_cat).fillna(out["category"])
    return out


def merge_report(vmap: pd.DataFrame) -> pd.DataFrame:
    """Groups with more than one code, to show what was merged."""
    g = vmap[vmap["n_variants"] > 1].reset_index()
    return (g.groupby(["kind", "base_code", "base_name"])
             .agg(n_codes=("item_code", "size"), paid_lines=("n_paid", "sum"),
                  variants=("item_name", lambda s: " | ".join(sorted(set(s)))))
             .reset_index().sort_values(["kind", "paid_lines"], ascending=[True, False]))
