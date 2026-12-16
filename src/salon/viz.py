"""Chart style for the notebooks and the report. Service is always blue, retail is always orange."""
import matplotlib.pyplot as plt
import seaborn as sns

from .config import FIGURES_DIR

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
KIND_COLOR = {"service": CATEGORICAL[0], "retail": CATEGORICAL[1], "package": CATEGORICAL[2],
              "credit": CATEGORICAL[3]}
SEQUENTIAL = "Blues"
DIVERGING = "RdBu_r"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def setup() -> None:
    sns.set_theme(style="whitegrid", palette=CATEGORICAL)
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "figure.figsize": (9, 4.5),
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlesize": 12,
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False,
    })


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
