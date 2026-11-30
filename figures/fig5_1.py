"""Figure 5.1: recall of the knowledge-based baseline (KBRD) in the original report,
in the deduplicated re-evaluation and in the study.

Run:  python fig5_1.py        (needs matplotlib: pip install matplotlib)
Out:  fig5_1.png              (300 dpi, about 5.7 inches wide)
Text is set in a serif font at 10.5 pt, the same as the body text of the thesis.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

OUT = "fig5_1.png"
W, FS = 5.84, 10.5                      # page text width in inches; font size in points
KBRD = "#2a78d6"                        # one colour for KBRD, as in the Chapter 4 figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.edgecolor": INK2, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "savefig.facecolor": "white", "legend.frameon": False,
})


def darken(colour, f=0.35):
    r, g, b = to_rgb(colour)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def lighten(colour, f):
    r, g, b = to_rgb(colour)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


# ---- data: Recall@1, Recall@10, Recall@50 of KBRD on ReDial ---------------------------
# Original report: Chen et al. (2019). Deduplicated re-evaluation: Kostric and Balog (2026).
# The study: Table 4.2 (Recall@1 and Recall@10) and Table 4.4 (Recall@50), 500-instance sample.
DATA = [
    ("Original report\nChen $\\mathit{et\\ al.}$\n(2019)",        (0.030, 0.163, 0.338)),
    ("Deduplicated\nre-evaluation\nKostric and Balog (2026)",     (0.017, 0.148, 0.300)),
    ("The study\n500 instances",                                  (0.030, 0.127, 0.247)),
]
CUTS = ["Recall@1", "Recall@10", "Recall@50"]
SHADE = [lighten(KBRD, 0.62), lighten(KBRD, 0.30), KBRD]    # light to dark = rank 1 to rank 50

# ---- figure ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W, 3.5),
                       gridspec_kw=dict(left=0.11, right=0.99, top=0.99, bottom=0.30))
ax.grid(axis="y")
ax.set_axisbelow(True)

w = 0.26                                                    # bar width
for g, (_, vals) in enumerate(DATA):
    for i, v in enumerate(vals):
        x = g + (i - 1) * (w + 0.02)
        ax.bar(x, v, w, zorder=3, facecolor=SHADE[i], edgecolor=darken(KBRD), linewidth=0.6)
        ax.text(x, v + 0.006, f"{v:.3f}", ha="center", va="bottom", color=INK2, zorder=6)

ax.set_xticks(range(len(DATA)))
ax.set_xticklabels([d[0] for d in DATA])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.55, 2.55)
ax.set_ylim(0, 0.40)
ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_ylabel("Recall")

fig.legend(handles=[Patch(label=c, facecolor=s, edgecolor=darken(KBRD), linewidth=0.6)
                    for c, s in zip(CUTS, SHADE)],
           loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.01),
           columnspacing=1.6, handletextpad=0.5)

fig.savefig(OUT)
print("saved", OUT)
plt.show()
