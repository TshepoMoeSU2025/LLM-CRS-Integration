"""Chapter 2 figures (Figures 2.1 to 2.7) in the house style of the thesis.

Style rules applied (supervisor writing rules 25a to 25i and 22c):
  * Liberation Serif at 10.5 pt, the type of the body text, at the printed width (5.84 in);
  * no title inside the picture and no acronym in the picture;
  * sub-figures carry a sub-caption (a), (b), (c) below the panel and no heading;
  * the figure caption (with the cited sources) is set below the picture in the document;
  * all diagrams are redrawn, none is copied from the literature.
One drawing unit equals one inch, so box sizes and text sizes can be checked against the page.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Wedge, Polygon
import numpy as np

import sys
OUT = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else "./"   # output folder, first argument
INK = "#1f2933"; EDGE = "#52606d"; MUTE = "#7b8794"; BLUE = "#1f4e8c"
COL = {"emb": "#fbf0cf", "attn": "#cfe0f4", "ffn": "#d7ecd4", "norm": "#ececec",
       "out": "#f4d9d9", "kb": "#e6dff3", "io": "#ffffff", "frame": "#f7f9fb", "user": "#b9d3ee"}
plt.rcParams["font.family"] = "Liberation Serif"
plt.rcParams["mathtext.fontset"] = "stix"
FS = 10.5
W = 5.84


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, cx, cy, w, h, text, kind="io", bold=False, italic=False, ls="-", lw=1.0, fs=FS, ec=EDGE, z=3):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=COL[kind], ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=z + 1,
                fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal", linespacing=1.15)


def frame(ax, x0, y0, x1, y1, fc=None, ec="#cbd2d9", ls="-", lw=1.0, z=0):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc if fc else "none", ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, p, q, style="-|>", lw=1.0, ls="-", color=EDGE, z=2, ms=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, ls=ls, color=color,
                                 zorder=z, shrinkA=0, shrinkB=0))


def poly(ax, pts, color=EDGE, lw=1.0, ls="-", head=True, z=2):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    a, b = pts[-2], pts[-1]
    if head:
        arrow(ax, a, b, lw=lw, ls=ls, color=color, z=z)
    else:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z)


def label(ax, x, y, text, ha="center", va="center", italic=True, bg=True, fs=FS, bold=False, color=INK):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, fontstyle="italic" if italic else "normal",
            fontweight="bold" if bold else "normal", linespacing=1.15, zorder=6,
            bbox=dict(fc="white", ec="none", pad=1.2) if bg else None)


def subcap(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, color=INK, zorder=6)


def user(ax, cx, cy, s=1.0):
    ax.add_patch(Circle((cx, cy + 0.17 * s), 0.13 * s, fc=COL["user"], ec=EDGE, lw=1.0, zorder=3))
    ax.add_patch(Wedge((cx, cy - 0.17 * s), 0.27 * s, 0, 180, fc=COL["user"], ec=EDGE, lw=1.0, zorder=3))
    ax.text(cx, cy - 0.40 * s, "User", ha="center", va="center", fontsize=FS, color=INK, fontweight="bold")


def save(fig, name):
    fig.savefig(OUT + name, facecolor="white")
    plt.close(fig)


# =============================================================================================== Figure 2.1
def fig_2_1():
    fig, ax = canvas(W, 4.85)
    # ---- (a) traditional recommendation
    yA = 3.85; hA = 0.78
    user(ax, 0.5, yA)
    box(ax, 2.05, yA, 1.10, hA, "Interaction\nhistory", "norm")
    box(ax, 3.55, yA, 1.55, hA, "Recommendation\nengine", "attn")
    box(ax, 5.17, yA, 1.25, hA, "Ranked list\nof items", "out")
    arrow(ax, (0.85, yA), (1.50, yA))
    arrow(ax, (2.60, yA), (2.775, yA))
    arrow(ax, (4.325, yA), (4.545, yA))
    label(ax, 1.175, yA + 0.30, "past\nbehaviour", bg=False)
    poly(ax, [(5.17, yA + hA / 2), (5.17, 4.70), (0.5, 4.70), (0.5, yA + 0.38)])
    label(ax, 2.85, 4.70, "one list, presented once")
    label(ax, 3.55, 3.22, "collaborative, content-based\nor hybrid", bg=False)
    subcap(ax, W / 2, 2.80, "(a) Traditional recommendation")
    ax.plot([0.1, W - 0.1], [2.55, 2.55], color="#9aa5b1", lw=0.9, ls=(0, (4, 3)))
    # ---- (b) conversational recommendation
    yB = 1.50; hB = 0.95
    user(ax, 0.5, yB)
    box(ax, 2.45, yB, 1.85, hB, "Recommender\nmodule", "attn")
    box(ax, 4.90, yB, 1.70, hB, "Response generation\nmodule", "ffn")
    arrow(ax, (3.375, yB), (4.05, yB), style="<|-|>")
    label(ax, 3.71, yB + 0.30, "mutually\ninformed", bg=False)
    poly(ax, [(0.5, yB + 0.38), (0.5, 2.28), (2.45, 2.28), (2.45, yB + hB / 2)])
    label(ax, 1.47, 2.28, "feedback and history")
    poly(ax, [(4.90, yB - hB / 2), (4.90, 0.62), (0.5, 0.62), (0.5, yB - 0.50)])
    label(ax, 2.70, 0.62, "question or recommendation")
    subcap(ax, W / 2, 0.22, "(b) Conversational recommendation")
    save(fig, "fig2_1_traditional_vs_conversational.png")


# =============================================================================================== Figure 2.2
def fig_2_2():
    fig, ax = canvas(W, 4.2)
    xs = [0.04, 2.04, 4.04]; fw = 1.76
    cx = [x + fw / 2 for x in xs]
    for x in xs:
        frame(ax, x, 0.62, x + fw, 4.12, fc=COL["frame"])
    # (a) modular pipeline
    names = ["Language\nunderstanding", "Dialogue state\ntracking", "Policy\nselection", "Response\ngeneration"]
    ys = [3.62, 2.84, 2.06, 1.28]
    for t, y in zip(names, ys):
        box(ax, cx[0], y, 1.52, 0.60, t, "norm")
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(ax, (cx[0], a - 0.30), (cx[0], b + 0.30))
    # (b) end-to-end neural model
    box(ax, cx[1], 3.68, 1.52, 0.55, "Dialogue\nhistory", "io")
    frame(ax, cx[1] - 0.80, 1.50, cx[1] + 0.80, 3.14, fc=COL["attn"], ec=BLUE, ls=(0, (4, 3)), lw=1.1, z=1)
    box(ax, cx[1], 2.82, 1.38, 0.40, "Utterance encoder", "io", z=3)
    box(ax, cx[1], 2.30, 1.38, 0.55, "Sentiment classifier\nand recommender", "io")
    box(ax, cx[1], 1.78, 1.38, 0.40, "Switching decoder", "io")
    box(ax, cx[1], 1.05, 1.52, 0.55, "Response\nwith item", "out")
    arrow(ax, (cx[1], 3.405), (cx[1], 3.14))
    arrow(ax, (cx[1], 1.50), (cx[1], 1.325))
    # (c) language model manager
    box(ax, cx[2], 3.68, 1.52, 0.55, "Dialogue\ncontext", "io")
    box(ax, cx[2], 2.42, 1.62, 1.28, "", "ffn")
    ax.text(cx[2], 2.80, "Language model\nmanager", ha="center", va="center", fontsize=FS, fontweight="bold", color=INK,
            linespacing=1.12, zorder=5)
    items = ["1  Sub-task detection", "2  Model matching", "3  Sub-task execution", "4  Response generation"]
    for k, t in enumerate(items):
        ax.text(cx[2] - 0.74, 2.40 - 0.175 * k, t, ha="left", va="center", fontsize=FS - 0.5, color=INK, zorder=5)
    box(ax, cx[2] - 0.42, 1.10, 0.74, 0.55, "Expert\nmodels", "kb")
    box(ax, cx[2] + 0.42, 1.10, 0.74, 0.55, "Response", "out")
    arrow(ax, (cx[2], 3.405), (cx[2], 3.06))
    arrow(ax, (cx[2] - 0.42, 1.78), (cx[2] - 0.42, 1.375), style="<|-|>")
    arrow(ax, (cx[2] + 0.42, 1.78), (cx[2] + 0.42, 1.375))
    for x in (xs[0] + fw + 0.11, xs[1] + fw + 0.11):
        ax.add_patch(Polygon([(x - 0.06, 2.35), (x - 0.06, 2.65), (x + 0.07, 2.50)], fc=MUTE, ec=MUTE, zorder=5))
    subcap(ax, cx[0], 0.30, "(a) Modular pipeline")
    subcap(ax, cx[1], 0.30, "(b) End-to-end neural model")
    subcap(ax, cx[2], 0.30, "(c) Language model manager")
    save(fig, "fig2_2_evolution.png")


# =============================================================================================== Figure 2.3
def fig_2_3():
    fig, ax = canvas(W, 5.2)
    # ---- (a) loosely coupled
    y1, y2 = 4.72, 3.80
    box(ax, 0.80, y1, 1.35, 0.62, "Mentioned\nitems", "io")
    box(ax, 2.92, y1, 1.50, 0.62, "Recommender", "attn")
    box(ax, 5.00, y1, 1.50, 0.62, "Recommended\nitems", "out")
    box(ax, 0.80, y2, 1.35, 0.62, "Dialogue\nhistory", "io")
    box(ax, 2.92, y2, 1.50, 0.62, "Dialogue\nsystem", "ffn")
    box(ax, 5.00, y2, 1.50, 0.62, "Response", "out")
    for y in (y1, y2):
        arrow(ax, (1.475, y), (2.17, y))
        arrow(ax, (3.67, y), (4.25, y))
    ax.plot([2.92, 2.92], [y1 - 0.31, y2 + 0.31], color=MUTE, lw=1.0, ls=(0, (3, 2)), zorder=2)
    label(ax, 3.07, (y1 + y2) / 2, "weak link", ha="left", bg=False)
    subcap(ax, W / 2, 3.28, "(a) Loosely coupled recommender and dialogue system")
    ax.plot([0.1, W - 0.1], [3.06, 3.06], color="#9aa5b1", lw=0.9, ls=(0, (4, 3)))
    # ---- (b) knowledge graph as bridge
    yA = 2.15; hA = 0.70
    cxs = [0.56, 1.74, 2.92, 4.10, 5.28]
    kinds = ["io", "emb", "kb", "attn", "out"]
    texts = ["Dialogue\nhistory", "Entity\nlinking", "Knowledge\ngraph", "Recommender", "Recommended\nitems"]
    for x, k, t in zip(cxs, kinds, texts):
        box(ax, x, yA, 0.98, hA, t, k)
    for a, b in zip(cxs[:-1], cxs[1:]):
        arrow(ax, (a + 0.49, yA), (b - 0.49, yA))
    label(ax, cxs[1], yA + 0.62, "items, actors,\ndirectors, genres", bg=False)
    label(ax, cxs[2], yA + 0.62, "relational graph\nconvolution", bg=False)
    label(ax, cxs[3], yA + 0.62, "attention-based\nuser vector", bg=False)
    yD = 0.95
    box(ax, 2.80, yD, 3.40, 0.62, "Transformer dialogue module", "ffn")
    box(ax, 5.28, yD, 0.98, 0.62, "Response", "out")
    poly(ax, [(cxs[0], yA - hA / 2), (cxs[0], yD), (1.10, yD)])
    arrow(ax, (cxs[3], yA - hA / 2), (cxs[3], yD + 0.31))
    label(ax, cxs[3] - 0.08, 1.50, "vocabulary bias", ha="right")
    arrow(ax, (4.50, yD), (4.79, yD))
    subcap(ax, W / 2, 0.30, "(b) Knowledge graph linking recommendation and dialogue")
    save(fig, "fig2_3_kbrd.png")


# =============================================================================================== Figure 2.4
def fig_2_4():
    Wd, Hd = W, 7.40
    fig, ax = canvas(Wd, Hd)
    bw, bh, step = 2.02, 0.44, 0.60
    xe, xd = 1.46, 4.34
    y0 = 1.62
    enc = [("Input embedding\n+ positional encoding", "emb"), ("Multi-head\nself-attention", "attn"), ("Add & norm", "norm"),
           ("Feed-forward\nnetwork", "ffn"), ("Add & norm", "norm")]
    dec = [("Output embedding\n+ positional encoding", "emb"), ("Masked multi-head\nself-attention", "attn"), ("Add & norm", "norm"),
           ("Multi-head\ncross-attention", "attn"), ("Add & norm", "norm"), ("Feed-forward\nnetwork", "ffn"), ("Add & norm", "norm"),
           ("Linear layer\nand softmax", "out")]
    ye = [y0 + i * step for i in range(len(enc))]
    yd = [y0 + i * step + (0.25 if i == 7 else 0) for i in range(len(dec))]
    for (t, k), y in zip(enc, ye):
        box(ax, xe, y, bw, bh, t, k)
    for (t, k), y in zip(dec, yd):
        box(ax, xd, y, bw, bh, t, k)
    for ys, x in ((ye, xe), (yd, xd)):
        for a, b in zip(ys[:-1], ys[1:]):
            arrow(ax, (x, a + bh / 2), (x, b - bh / 2))

    def residual(ys, i, x, side):
        xs = x + side * (bw / 2 + 0.17)
        yb = ys[i] - bh / 2 - (step - bh) / 2
        poly(ax, [(x, yb), (xs, yb), (xs, ys[i + 1]), (x + side * bw / 2, ys[i + 1])], lw=0.9, color=MUTE)
    for i in (1, 3):
        residual(ye, i, xe, -1)
    for i in (1, 3, 5):
        residual(yd, i, xd, +1)
    xr = xe + bw / 2; xl = xd - bw / 2; xm = (xr + xl) / 2
    poly(ax, [(xr, ye[-1]), (xm, ye[-1]), (xm, yd[3]), (xl, yd[3])], lw=1.2, color=BLUE)

    def enclose(ys, x, i0, i1, text):
        top = ys[i1] + bh / 2 + 0.12; bot = ys[i0] - bh / 2 - 0.12
        ax.add_patch(Rectangle((x - bw / 2 - 0.30, bot), bw + 0.60, top - bot, fc="none", ec="#9aa5b1", lw=1.0,
                               ls=(0, (4, 3)), zorder=1))
        ax.text(x - bw / 2 - 0.26, top + 0.05, text, ha="left", va="bottom", fontsize=FS, color=INK, fontweight="bold")
    enclose(ye, xe, 1, 4, "Encoder stack, $N\\times$")
    enclose(yd, xd, 1, 6, "Decoder stack, $N\\times$")
    ax.text(xe, y0 - bh / 2 - 0.40, "Input tokens", ha="center", va="top", fontsize=FS, color=INK, fontweight="bold")
    arrow(ax, (xe, y0 - bh / 2 - 0.36), (xe, y0 - bh / 2))
    ax.text(xd, y0 - bh / 2 - 0.40, "Output tokens so far", ha="center", va="top", fontsize=FS, color=INK, fontweight="bold")
    arrow(ax, (xd, y0 - bh / 2 - 0.36), (xd, y0 - bh / 2))
    ax.text(xd, yd[-1] + bh / 2 + 0.60, "Next-token\nprobabilities", ha="center", va="bottom", fontsize=FS, color=INK,
            fontweight="bold", linespacing=1.15)
    arrow(ax, (xd, yd[-1] + bh / 2), (xd, yd[-1] + bh / 2 + 0.58))
    # legend, two rows below the picture
    items = [("emb", "Embedding"), ("attn", "Attention"), ("ffn", "Feed-forward"), ("norm", "Normalisation"), ("out", "Output")]
    for (k, t), x in zip(items, [0.25, 1.30, 2.30, 3.50, 4.80]):
        ax.add_patch(Rectangle((x, 0.50), 0.17, 0.13, fc=COL[k], ec=EDGE, lw=0.8, zorder=3))
        ax.text(x + 0.24, 0.565, t, ha="left", va="center", fontsize=FS, color=INK)
    ax.plot([0.25, 0.42], [0.20, 0.20], color=MUTE, lw=0.9); ax.text(0.49, 0.20, "residual connection", fontsize=FS, va="center", color=INK)
    ax.plot([2.55, 2.72], [0.20, 0.20], color=BLUE, lw=1.2); ax.text(2.79, 0.20, "encoder output to cross-attention", fontsize=FS, va="center", color=INK)
    save(fig, "fig2_4_transformer.png")


# =============================================================================================== Figure 2.5
def fig_2_5():
    fig, ax = canvas(W, 5.15)
    # ---------- (a) scaled dot-product attention
    cx = 1.42
    yq = 4.70
    box(ax, 0.60, yq, 0.66, 0.62, "$\\mathbf{Q}$\n$n\\times d$", "attn")
    box(ax, 1.42, yq, 0.66, 0.62, "$\\mathbf{K}$\n$n\\times d$", "attn")
    box(ax, 2.46, yq, 0.66, 0.62, "$\\mathbf{V}$\n$n\\times d$", "attn")
    ys = [3.80, 3.05, 2.30, 1.55, 0.80]
    labels = ["Matrix product\n$\\mathbf{QK}^{\\top}$", "Scale by\n$1/\\sqrt{d}$", "Mask (decoder only)",
              "Softmax\n$n\\times n$", "Matrix product\nwith $\\mathbf{V}$"]
    kinds = ["norm", "norm", "norm", "ffn", "out"]
    for y, t, k in zip(ys, labels, kinds):
        box(ax, cx, y, 1.60, 0.52, t, k, ls=(0, (3, 2)) if "Mask" in t else "-")
    arrow(ax, (0.60, yq - 0.31), (0.95, ys[0] + 0.26))
    arrow(ax, (1.42, yq - 0.31), (1.20, ys[0] + 0.26))
    for a_, b_ in zip(ys[:-1], ys[1:]):
        arrow(ax, (cx, a_ - 0.26), (cx, b_ + 0.26))
    poly(ax, [(2.46, yq - 0.31), (2.46, ys[4]), (cx + 0.80, ys[4])])
    subcap(ax, cx + 0.05, 0.25, "(a) Scaled dot-product attention")
    ax.plot([2.93, 2.93], [0.12, 5.05], color="#9aa5b1", lw=0.9, ls=(0, (4, 3)))
    # ---------- (b) multi-head attention
    cb = 4.38
    box(ax, cb, yq, 1.30, 0.62, "Input $\\mathbf{X}$\n$n\\times m$", "io")
    for x, nme, s_ in ((3.50, "Head 1", "1"), (5.26, "Head $h$", "h")):
        frame(ax, x - 0.50, 1.45, x + 0.50, 4.12, fc=COL["frame"], z=0)
        box(ax, x, 3.62, 0.86, 0.52, "Linear\nprojections", "emb")
        box(ax, x, 2.86, 0.86, 0.40, "Attention", "attn")
        box(ax, x, 2.10, 0.86, 0.60, f"$\\mathbf{{O}}_{{{s_}}}$\n$n\\times d$", "ffn")
        ax.text(x, 1.64, nme, ha="center", va="center", fontsize=FS, color=INK, fontweight="bold")
        arrow(ax, (x, 3.36), (x, 3.06))
        arrow(ax, (x, 2.66), (x, 2.40))
        poly(ax, [(cb, yq - 0.31), (cb, 4.30), (x, 4.30), (x, 3.88)])
        poly(ax, [(x, 1.45), (x, 1.13)])
    ax.text(cb, 2.86, "$\\cdots$", ha="center", va="center", fontsize=FS + 2, color=INK)
    box(ax, cb, 0.85, 2.30, 0.55, "Concatenate and\nproject, $n\\times m$", "out")
    subcap(ax, cb, 0.25, "(b) Multi-head attention")
    save(fig, "fig2_5_attention.png")


# =============================================================================================== Figure 2.6
def fig_2_6():
    fig = plt.figure(figsize=(W, 3.15), dpi=300)
    ax = fig.add_axes([0.105, 0.235, 0.875, 0.715])
    x = np.linspace(0, 1, 400)
    y = 0.40 + 1.95 * (x - 0.5) ** 2
    ax.fill_between(x, 0, y, color="#cfe0f4", alpha=0.55, lw=0)
    ax.plot(x, y, color=BLUE, lw=2.0)
    ax.axhline(0.56, color=MUTE, lw=1.0, ls=(0, (4, 3)))
    ax.text(0.5, 0.585, "performance without any document", ha="center", va="bottom", fontsize=FS, color=INK, fontstyle="italic")
    for xp, yp, t, dy in ((0.0, y[0], "higher performance", 0.10), (1.0, y[-1], "higher performance", 0.10),
                          (0.5, y[200], "lower performance", -0.13)):
        ax.plot([xp], [yp], marker="o", ms=7, mfc="white", mec=BLUE, mew=1.6, zorder=5)
        ha = "left" if xp == 0 else ("right" if xp == 1 else "center")
        ax.text(xp + (0.025 if xp == 0 else (-0.025 if xp == 1 else 0)), yp + dy, t, ha=ha, va="center", fontsize=FS, color=INK)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, 1.12)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["Beginning", "Middle", "End"], fontsize=FS)
    ax.set_yticks([0.0, 1.0]); ax.set_yticklabels(["low", "high"], fontsize=FS)
    ax.set_xlabel("Position of the relevant information in the input context", fontsize=FS, labelpad=5)
    ax.set_ylabel("Task performance", fontsize=FS, labelpad=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(EDGE)
    ax.tick_params(colors=INK, length=3)
    save(fig, "fig2_6_lost_in_the_middle.png")


# =============================================================================================== Figure 2.7
def fig_2_7():
    fig, ax = canvas(W, 4.0)
    xs = [0.04, 2.04, 4.04]; fw = 1.76
    cx = [x + fw / 2 for x in xs]
    for x in xs:
        frame(ax, x, 0.60, x + fw, 3.94, fc=COL["frame"])
    bw = 1.52
    yt, ym, yb = 3.20, 2.10, 1.05
    box(ax, cx[0], yt, bw, 0.62, "Query $x$", "io")
    box(ax, cx[0], ym, bw, 0.62, "Retriever", "attn")
    box(ax, cx[0], yb, bw, 0.62, "Knowledge\nbase", "kb")
    box(ax, cx[1], yt, bw, 0.92, "Prompt with\nquery $x$ and\npassages $Z$", "emb")
    box(ax, cx[1], ym, bw, 0.62, "Retrieved\npassages $Z$", "ffn")
    box(ax, cx[2], yt, bw, 0.80, "Generator\n$\\Pr_g(y\\mid x,Z)$", "attn")
    box(ax, cx[2], ym, bw, 0.62, "Response $y$", "out")
    arrow(ax, (cx[0], yt - 0.31), (cx[0], ym + 0.31))
    arrow(ax, (cx[0], yb + 0.31), (cx[0], ym - 0.31), style="<|-|>")
    arrow(ax, (cx[0] + bw / 2, ym), (cx[1] - bw / 2, ym))
    arrow(ax, (cx[0] + bw / 2, yt), (cx[1] - bw / 2, yt), color=MUTE)
    arrow(ax, (cx[1], ym + 0.31), (cx[1], yt - 0.46))
    arrow(ax, (cx[1] + bw / 2, yt), (cx[2] - bw / 2, yt))
    arrow(ax, (cx[2], yt - 0.40), (cx[2], ym + 0.31))
    subcap(ax, cx[0], 0.30, "(a) Retrieval")
    subcap(ax, cx[1], 0.30, "(b) Augmentation")
    subcap(ax, cx[2], 0.30, "(c) Generation")
    save(fig, "fig2_7_rag.png")


if __name__ == "__main__":
    fig_2_1(); fig_2_2(); fig_2_3(); fig_2_4(); fig_2_5(); fig_2_6(); fig_2_7()
    print("ok")
