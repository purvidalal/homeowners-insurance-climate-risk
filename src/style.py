"""Shared figure style for the term-paper notebooks (validated palette; see dataviz method)."""
import matplotlib as mpl
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_COMP, C_PA = "#257de0", "#f47230"          # competitive (blue)  /  prior approval (orange)
REGIME_COLORS = {"Competitive": C_COMP, "Prior approval": C_PA}
REGIME_MARKERS = {"Competitive": "o", "Prior approval": "s"}
# diverging: red = pays LESS than own losses (subsidized) ... gray ... blue = pays MORE (subsidizer)
DIVERGING = LinearSegmentedColormap.from_list(
    "subsidy", ["#b3261e", "#ec4647", "#f4a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
SEQ_BLUE = LinearSegmentedColormap.from_list("seqblue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    })

def source(fig, text):
    fig.text(0.0, -0.02, text, fontsize=7.5, color=TEXT2, ha="left", va="top")

def save(fig, name, figdir):
    fig.savefig(figdir / f"{name}.png")
    fig.savefig(figdir / f"{name}.pdf")
