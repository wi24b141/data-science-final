"""Client segmentation in two layers: RFM tiers and KMeans on behavior features."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .categories import SERVICE_GROUP
from .config import RANDOM_STATE

N_PERSONAS = 8  # the choice is explained in notebook 02, section B4
SHARE_GROUPS = sorted(set(SERVICE_GROUP.values()))
SHARE_COLS = ["Share_" + g.replace(" & ", "_").replace(" ", "_") for g in SHARE_GROUPS]
LOG_COLS = ["Avg_Ticket"]
RATIO_COLS = ["Retail_Spend_Ratio", "Package_FOC_Ratio", "Discount_Sensitivity"]
FEATURE_COLS = LOG_COLS + RATIO_COLS + SHARE_COLS


def rfm_table(lines: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Recency in days, Frequency in paid visit days and Monetary in MYR."""
    money = lines[lines["line_class"].isin(["paid_service", "paid_retail", "package_purchase", "package_component"])
                  & (lines["line_total"] > 0)]
    as_of = pd.Timestamp(as_of) if as_of is not None else lines["day"].max()
    g = money.groupby("customer_code")
    rfm = pd.DataFrame({
        "Recency": (as_of - g["day"].max()).dt.days,
        "Frequency": g["day"].nunique(),
        "Monetary": g["line_total"].sum().astype(float),
    })
    return rfm


def _qscore(s: pd.Series, q: int = 4, reverse: bool = False) -> pd.Series:
    labels = list(range(q, 0, -1)) if reverse else list(range(1, q + 1))
    return pd.qcut(s.rank(method="first"), q=q, labels=labels).astype(int)


def rfm_tiers(rfm: pd.DataFrame) -> pd.DataFrame:
    out = rfm.copy()
    out["R"] = _qscore(out["Recency"], reverse=True)
    out["F"] = _qscore(out["Frequency"])
    out["M"] = _qscore(out["Monetary"])
    out["RFM_Score"] = out["R"].astype(str) + out["F"].astype(str) + out["M"].astype(str)

    def tier(r):
        if r.Frequency == 1:
            return "New Walk-In" if r.R == 4 else "One-Time Walk-In"
        if r.R >= 3 and r.F >= 3 and r.M >= 3:
            return "Champion"
        if r.R >= 3:
            return "Active Regular"
        if r.F >= 3 or r.M >= 4:
            return "At-Risk Regular"
        return "Lapsed Occasional"

    out["RFM_Tier"] = out.apply(tier, axis=1)
    return out


TIER_ORDER = ["Champion", "Active Regular", "At-Risk Regular", "Lapsed Occasional",
              "New Walk-In", "One-Time Walk-In"]


def behavioural_features(lines: pd.DataFrame) -> pd.DataFrame:
    """Ratio and preference features per client, all between 0 and 1 except Avg_Ticket."""
    df = lines[lines["customer_code"].notna()].copy()
    df["svc_paid"] = np.where(df["line_class"] == "paid_service", df["line_total"], 0.0)
    df["ret_paid"] = np.where(df["line_class"] == "paid_retail", df["line_total"], 0.0)
    df["paid"] = df["svc_paid"] + df["ret_paid"]

    g = df.groupby("customer_code")
    svc, ret = g["svc_paid"].sum(), g["ret_paid"].sum()
    paid_total = svc + ret

    visits = df.groupby(["customer_code", "day"]).agg(pkg=("is_package_or_foc", "any"),
                                                     paid=("paid", "sum"))
    vg = visits.groupby(level=0)
    n_visits = vg.size()
    pkg_ratio = vg["pkg"].mean()
    paid_visits = visits[visits["paid"] > 0].groupby(level=0)
    avg_ticket = (paid_visits["paid"].sum() / paid_visits.size()).reindex(n_visits.index).fillna(0.0)

    priced = df[df["is_paid_item"] & (df["price"] * df["qty"] > 0)].copy()
    priced["disc_rate"] = (priced["line_discount"] / (priced["price"] * priced["qty"])).clip(0, 1)
    disc = priced.groupby("customer_code")["disc_rate"].mean()

    shares = (df[df["line_class"] == "paid_service"]
              .pivot_table(index="customer_code", columns="service_group",
                           values="line_total", aggfunc="sum", fill_value=0.0))
    shares = shares.reindex(columns=SHARE_GROUPS, fill_value=0.0)
    shares = shares.div(shares.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    shares.columns = SHARE_COLS

    feats = pd.DataFrame({
        "Avg_Ticket": avg_ticket,
        "Retail_Spend_Ratio": (ret / paid_total.replace(0, np.nan)).fillna(0.0),
        "Package_FOC_Ratio": pkg_ratio,
        "Discount_Sensitivity": disc.reindex(n_visits.index).fillna(0.0),
        "N_Visits": n_visits,
        "Paid_Spend": paid_total,
    }).join(shares).fillna({c: 0.0 for c in SHARE_COLS})
    feats["Log_Avg_Ticket"] = np.log1p(feats["Avg_Ticket"])
    return feats.astype(float)


def build_pipeline(k: int) -> Pipeline:
    """log1p on the ticket value, then StandardScaler, then KMeans, in one Pipeline."""
    pre = ColumnTransformer([
        ("log_ticket", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), LOG_COLS),
        ("ratios", "passthrough", RATIO_COLS + SHARE_COLS),
    ])
    return Pipeline([("pre", pre), ("scale", StandardScaler()),
                     ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE))])


def k_sweep(X: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    rows = []
    for k in ks:
        pipe = build_pipeline(k).fit(X[FEATURE_COLS])
        Z = pipe[:-1].transform(X[FEATURE_COLS])
        labels = pipe["kmeans"].labels_
        rows.append({"k": k, "inertia": pipe["kmeans"].inertia_,
                     "silhouette": silhouette_score(Z, labels, random_state=RANDOM_STATE)})
    return pd.DataFrame(rows)


CATEGORY_LABEL = {
    "Share_Classic_Facials": "Classic Facial",
    "Share_Machine_Luxe_Facials": "Machine & Luxe Facial",
    "Share_Laser_Energy_Devices": "Laser & Device",
    "Share_Slimming_Body": "Slimming & Body",
    "Share_TCM_Wellness": "TCM & Wellness",
    "Share_Eye_Other": "Eye & Specialty Treatment",
}


def name_cluster(profile: pd.Series) -> str:
    """Persona name from the mean features of a cluster."""
    if profile["Avg_Ticket"] < 1 and profile["Package_FOC_Ratio"] >= 0.9:
        return "Prepaid Package Redeemers"
    if profile["Retail_Spend_Ratio"] >= 0.5:
        return "Skincare Retail Buyers"
    top = CATEGORY_LABEL[profile[SHARE_COLS].astype(float).idxmax()]
    if profile["Package_FOC_Ratio"] >= 0.7:
        return f"{top} Package Regulars"
    if profile["Discount_Sensitivity"] >= 0.15:
        return f"Promo-Driven {top} Clients"
    return f"{top} Clients"
