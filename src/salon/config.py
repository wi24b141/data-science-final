"""Project paths and global constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Salon"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "figures"

TICKET_FILE = DATA_DIR / "Sale Ticket Detail.anonymized.csv"
RETAIL_FILE = DATA_DIR / "Retail Product List.csv"
SERVICE_FILE = DATA_DIR / "Service List.csv"
SALON_PRODUCT_FILE = DATA_DIR / "Salon Product List.csv"

RANDOM_STATE = 42
MIN_LIFT = 1.2

TYPE_TO_KIND = {
    "S": "service",
    "P": "retail",
    "L": "retail",
    "C": "package",
    "G": "package",
    "T": "credit",
    "CP(R)": "credit",
    "U": "credit",
    "CP": "credit",
    "SP(R)": "credit",
}


def ensure_dirs() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
