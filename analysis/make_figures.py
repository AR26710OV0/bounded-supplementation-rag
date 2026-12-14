# -*- coding: utf-8 -*-
"""English versions of the two figures (framework, pipeline) for the JIS submission (source of the two figures used in the manuscript).
Standalone: only matplotlib, no Chinese fonts. Drop-in replacement for analysis/make_figures.py; output figures/*.pdf."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
})
C = {"sky": "#56B4E9", "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
     "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}


def tint(hexcolor, a=0.16):
    h = hexcolor.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def edge_point(cx, cy, hw, hh, tx, ty, pad=0.06):
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return cx, cy
    sx = hw / abs(dx) if dx else 1e9
    sy = hh / abs(dy) if dy else 1e9
    k = min(sx, sy)
    return cx + dx * k * 1.0, cy + dy * k * 1.0


def draw(nodes, arrows, fname, figsize, xlim, ylim, note=None, loopnote=None, fs=6.6):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    cen = {}
    W, H = nodes["_w"], nodes["_h"]
    for key, (x, y, label, color) in [(k, v) for k, v in nodes.items() if not k.startswith("_")]:
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.03",
                                    fc=tint(C[color]), ec=C[color], lw=0.9, zorder=3))
        ax.text(x + W / 2, y + H / 2, label, ha="center", va="center", fontsize=fs, zorder=4,
                linespacing=1.35)
        cen[key] = (x + W / 2, y + H / 2, W / 2, H / 2)
    for a, b, col, rad in arrows:
        ca, cb = cen[a], cen[b]
        s = edge_point(ca[0], ca[1], ca[2], ca[3], cb[0], cb[1])
        e = edge_point(cb[0], cb[1], cb[2], cb[3], ca[0], ca[1])
        ax.annotate("", xy=e, xytext=s, zorder=2, arrowprops=dict(
            arrowstyle="-|>", mutation_scale=9, color=col, lw=0.9,
            connectionstyle="arc3,rad=%s" % rad))
    if note:
        ax.add_patch(FancyBboxPatch((note[0], note[1]), note[2], note[3], boxstyle="round,pad=0.03",
                                    fc="0.96", ec="0.65", lw=0.6, zorder=3))
        ax.text(note[0] + 0.16, note[1] + note[3] * 0.66, note[4], fontsize=6.8, zorder=4, va="center")
        ax.text(note[0] + 0.16, note[1] + note[3] * 0.30, note[5], fontsize=6.6, zorder=4, va="center",
                color="0.30")
    if loopnote:
        ax.text(loopnote[0], loopnote[1], loopnote[2], ha="right", va="top", fontsize=6.8,
                color=C["orange"], zorder=4)
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", os.path.join(OUT, fname))


# ---------- Figure 1: overall framework ----------
nodes = {"_w": 2.05, "_h": 1.15,
         "input": (0.25, 4.55, "Input\nenterprise, time,\ndocuments, graph", "sky"),
         "plan": (2.60, 4.55, "Identity resolution\nseven-dimension\nquestion planning", "blue"),
         "retr": (4.95, 4.55, "Multi-source retrieval\nkeyword + vector\nfusion ranking", "blue"),
         "ctx": (7.30, 4.55, "Context organization\ndeduplication\nand budget", "blue"),
         "judge": (4.95, 2.60, "Sufficiency check\nregister gaps", "orange"),
         "supp": (7.30, 2.60, "Bounded\nsupplementation\nbudgeted queries", "orange"),
         "gen": (2.60, 2.60, "Candidate findings\ncitation binding", "green"),
         "check": (0.25, 2.60, "Citation constraint\nchecking", "verm"),
         "out": (0.25, 0.55, "Output\nfindings, advice,\ngaps, trace", "green"),
         "human": (4.95, 0.55, "Human decision\nrelation approval,\ngovernance", "purple")}
arrows = [("input", "plan", "0.25", 0), ("plan", "retr", "0.25", 0), ("retr", "ctx", "0.25", 0),
          ("ctx", "judge", "0.25", 0), ("judge", "supp", "0.25", 0),
          ("supp", "retr", C["orange"], -0.22), ("judge", "gen", "0.25", 0),
          ("gen", "check", "0.25", 0), ("check", "out", "0.25", 0),
          ("human", "check", C["purple"], 0)]
draw(nodes, arrows, "fig_framework_en.pdf", (7.0, 4.2), (0, 10), (0, 6.1),
     loopnote=(9.7, 5.95, "orange loop: gap-driven supplementation"))

# ---------- Figure 2: bounded supplementation and citation control ----------
nodes2 = {"_w": 1.95, "_h": 1.06,
          "q": (0.25, 4.55, "Question", "sky"),
          "retr": (2.45, 4.55, "Joint retrieval\nfusion ranking", "blue"),
          "ctx": (4.65, 4.55, "Context\n8 passages", "blue"),
          "judge": (6.85, 4.55, "Sufficiency check\nregister gaps", "orange"),
          "supp": (6.85, 2.90, "Bounded\nsupplementation\nbudgeted queries", "orange"),
          "gen": (4.65, 2.90, "Candidate findings\ncitation binding", "green"),
          "chk": (2.45, 2.90, "Citation constraint\nchecking", "verm"),
          "out": (0.25, 2.90, "Retained findings\n1", "green"),
          "rej": (2.45, 1.20, "Downgraded or\nre-cited\n0", "grey")}
arrows2 = [("q", "retr", "0.25", 0), ("retr", "ctx", "0.25", 0), ("ctx", "judge", "0.25", 0),
           ("judge", "supp", C["orange"], 0), ("supp", "retr", C["orange"], -0.15),
           ("judge", "gen", "0.25", 0), ("gen", "chk", "0.25", 0), ("chk", "out", "0.25", 0),
           ("chk", "rej", "0.50", 0.15)]
draw(nodes2, arrows2, "fig_pipeline_en.pdf", (7.0, 4.3), (0, 10), (0, 6.2),
     note=(0.25, 0.30, 5.9, 0.62, "Real run sample (development set)",
           "question, 8 passages, 2 rounds, 1 retained finding"),
     loopnote=(9.7, 5.95, "orange loop: gap-driven supplementation"))