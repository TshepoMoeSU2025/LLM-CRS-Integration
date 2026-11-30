"""Figures 3.1 (phases of CRISP-DM as applied) and 3.2 (data flow of the study).
Usage: python ch3_figures.py [OUT_DIR]   (default: the current folder). Writes fig3_1_crispdm.png and fig3_2_dataflow.png.
The font is Liberation Serif; matplotlib falls back to its default serif font when the font is missing."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT_DIR, exist_ok=True)

INK = "#1f2933"; EDGE = "#52606d"
COL = {"emb": "#fbf0cf", "attn": "#cfe0f4", "ffn": "#d7ecd4", "norm": "#ececec", "out": "#f4d9d9", "kb": "#e6dff3", "io": "#ffffff"}
plt.rcParams["font.family"] = "Liberation Serif"
plt.rcParams["mathtext.fontset"] = "stix"
FS = 10.5

def box(ax, cx, cy, w, h, text, kind, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=COL[kind], ec=EDGE, lw=1.0, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4, fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(ax, p, q, lw=1.0, color=EDGE):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, color=color, zorder=2, shrinkA=0, shrinkB=0))

def line(ax, p, q, lw=1.0, color=EDGE):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=2, solid_capstyle="butt")

def enclose(ax, x0, y0, x1, y1, label):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec="#9aa5b1", lw=1.0, ls=(0, (4, 3)), zorder=1))
    ax.text(x0 + 0.1, y1 + 0.12, label, ha="left", va="bottom", fontsize=FS, color=INK, fontweight="bold")


# ------------------------------------------------------------------ Figure 3.1: phases of the cross-industry standard process
from matplotlib.patches import Ellipse
def phase_box(ax, cx, cy, title, detail, kind, w=4.3, h=2.3):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.14", fc=COL[kind], ec=EDGE, lw=1.0, zorder=3))
    ax.text(cx, cy + 0.42, title, ha="center", va="center", fontsize=FS, color=INK, zorder=4, fontweight="bold", linespacing=1.15)
    ax.text(cx, cy - 0.5, detail, ha="center", va="center", fontsize=FS, color=INK, zorder=4, linespacing=1.15)

def crisp_figure(path):
    fig, ax = plt.subplots(figsize=(6.3, 4.6), dpi=220)
    ax.set_xlim(-7.4, 7.4); ax.set_ylim(-4.9, 4.9); ax.axis("off")
    P = {"bu": (-2.6, 3.25), "du": (2.6, 3.25), "dp": (4.95, 0.0), "mo": (2.6, -3.25), "ev": (-2.6, -3.25), "de": (-4.95, 0.0)}
    phase_box(ax, *P["bu"], "Business\nunderstanding", "Research questions\nand one-GPU limit", "kb")
    phase_box(ax, *P["du"], "Data\nunderstanding", "Two public datasets,\nstructure and labels", "emb")
    phase_box(ax, *P["dp"], "Data\npreparation", "Instances, pools,\ncleaned input, index", "attn", w=3.9)
    phase_box(ax, *P["mo"], "Modelling", "Architectures A to D\nand parallel branch", "ffn")
    phase_box(ax, *P["ev"], "Evaluation", "Metrics, grounding,\ncost and statistics", "out")
    phase_box(ax, *P["de"], "Deployment", "Research prototype\non one GPU", "norm", w=3.9)
    # centre
    ax.add_patch(Ellipse((0, 0), 2.6, 1.5, fc="white", ec=EDGE, lw=1.0, zorder=3))
    ax.text(0, 0, "Data", ha="center", va="center", fontsize=FS, color=INK, zorder=4, fontweight="bold")
    # arrows between phases
    def dbl(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>", mutation_scale=9, lw=1.0, color=EDGE, zorder=2, shrinkA=0, shrinkB=0))
    dbl((-0.35, 3.25), (0.35, 3.25))                      # business <-> data understanding
    arrow(ax, (4.55, 2.15), (5.1, 1.15))                # data understanding -> data preparation
    dbl((4.7, -1.15), (4.0, -2.1))                    # data preparation <-> modelling
    arrow(ax, (0.35, -3.25), (-0.35, -3.25))              # modelling -> evaluation
    arrow(ax, (-4.55, -2.15), (-5.1, -1.15))            # evaluation -> deployment
    ax.add_patch(FancyArrowPatch((-5.1, 1.15), (-4.55, 2.15), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=EDGE, ls=(0, (4, 3)), zorder=2, shrinkA=0, shrinkB=0))  # deployment -> new cycle
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

crisp_figure(os.path.join(OUT_DIR, "fig3_1_crispdm.png"))

# ------------------------------------------------------------------ Figure 3.2: data flow of the study
fig, ax = plt.subplots(figsize=(6.0, 7.8), dpi=220)
ax.set_xlim(0, 12); ax.set_ylim(-1.0, 17.6); ax.axis("off")
H1 = 1.25
# layer 1 and 2
box(ax, 6, 16.7, 7.4, 1.2, "Datasets\nReDial, OpenDialKG and the Freebase graph", "kb")
arrow(ax, (6, 16.1), (6, 15.2))
box(ax, 6, 14.35, 11.0, 1.7, "Shared preprocessing\nDialogue processing, features and targets, turn-level instances,\ncleaned input and an index of graph triples", "emb")
# systems group
enclose(ax, 0.1, 5.05, 11.9, 12.45, "Systems")
line(ax, (6, 13.5), (6, 12.0))
line(ax, (6, 12.0), (6, 11.75))
ya = 10.75
xa, xb, xc = 2.0, 6.0, 10.0
line(ax, (xa, 11.75), (xc, 11.75))
for x in (xa, xb, xc):
    arrow(ax, (x, 11.75), (x, ya + 0.65))
box(ax, xa, ya, 3.4, 1.3, "A\nPopularity", "norm")
box(ax, xb, ya, 3.4, 1.3, "B\nKBRD", "norm")
box(ax, xc, ya, 3.4, 1.3, "Parallel\ngenerative branch", "attn")
yp = 8.65
arrow(ax, (xb, ya - 0.65), (xb, yp + 0.6))
box(ax, xb, yp, 4.0, 1.2, "Candidate pool\nup to 50 candidates", "io")
yc = 6.35
xc1, xd1 = 3.6, 8.4
line(ax, (xb, yp - 0.6), (xb, 7.55))
line(ax, (xc1, 7.55), (xd1, 7.55))
for x in (xc1, xd1):
    arrow(ax, (x, 7.55), (x, yc + 0.8))
box(ax, xc1, yc, 4.0, 1.6, "C\nMemory-LLM\nper-candidate scoring", "attn")
box(ax, xd1, yc, 4.0, 1.6, "D\nRAG-LLM\nper-candidate scoring", "attn")
# evaluation group
arrow(ax, (6, 5.05), (6, 4.2))
enclose(ax, 0.1, 0.85, 11.9, 4.2, "Evaluation")
cells = [(3.1, 3.3, "Recommendation\nRecall, MRR and NDCG"), (8.9, 3.3, "Reply quality\nBLEU, Distinct-n, rubric scores"),
         (3.1, 1.8, "Grounding\nFour diagnostics"), (8.9, 1.8, "Cost\nTime, tokens and memory")]
for x, y, t in cells:
    box(ax, x, y, 5.3, 1.25, t, "ffn")
arrow(ax, (6, 0.85), (6, 0.35))
box(ax, 6, -0.25, 8.6, 1.2, "Paired statistics with rules fixed before testing", "out")
fig.savefig(os.path.join(OUT_DIR, "fig3_2_dataflow.png"), bbox_inches="tight", pad_inches=0.08, facecolor="white")
plt.close(fig)
