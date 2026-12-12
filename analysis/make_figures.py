"""Regenerate the two English main figures of the JIS manuscript.

    python analysis/make_figures.py

Outputs (figures/):
    fig_framework_en.pdf / .png   system architecture
    fig_pipeline_en.pdf / .png    simplified gap-driven supplementation loop

Both figures are drawn with matplotlib primitives only, so the layout is fully
reproducible from this file.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = {"fc": "#DCE9F7", "ec": "#2E75B6"}
TEAL = {"fc": "#D7F0E4", "ec": "#2E8B57"}
YELLOW = {"fc": "#FDF2D1", "ec": "#D9A400"}
ORANGE = {"fc": "#FBE5D6", "ec": "#C55A11"}
PURPLE = {"fc": "#F3E1F0", "ec": "#B04A8B"}
GREY = {"fc": "#EFEFEF", "ec": "#7F7F7F"}


def box(ax, x, y, w, h, text, colors, fs=6.4, lw=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.35",
                       linewidth=lw, facecolor=colors["fc"], edgecolor=colors["ec"],
                       mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="#1a1a1a", linespacing=1.25)


def arrow(ax, p0, p1, color="#333333", rad=0.0, lw=0.9):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8,
                        linewidth=lw, color=color,
                        connectionstyle="arc3,rad=%s" % rad,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def new_canvas(w=5.53, h=3.34):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def framework():
    fig, ax = new_canvas()
    ax.text(56, 57.2, "orange loop: gap-driven supplementation", color="#C55A11",
            fontsize=6.0, ha="left", va="center")

    # row 1
    box(ax, 1.5, 41.5, 21.5, 13.0, "Input\nenterprise, time,\ndocuments, graph", BLUE)
    box(ax, 25.0, 41.5, 21.5, 13.0, "Identity resolution\nseven-dimension\nquestion planning", BLUE)
    box(ax, 48.5, 41.5, 23.5, 13.0, "Multi-source retrieval\nkeyword + vector\nfusion ranking", BLUE)
    box(ax, 74.0, 41.5, 24.0, 13.0, "Context organization\ndeduplication\nand budget", BLUE)

    # row 2
    box(ax, 1.5, 24.0, 21.5, 13.0, "Citation constraint\nchecking", ORANGE)
    box(ax, 25.0, 24.0, 21.5, 13.0, "Candidate findings\ncitation binding", TEAL)
    box(ax, 48.5, 24.0, 23.5, 13.0, "Sufficiency check\nregister gaps", YELLOW)
    box(ax, 74.0, 24.0, 24.0, 13.0, "Bounded\nsupplementation\nbudgeted queries", YELLOW)

    # row 3
    box(ax, 1.5, 6.5, 21.5, 13.0, "Output\nfindings, advice,\ngaps, trace", TEAL)
    box(ax, 48.5, 6.5, 23.5, 12.0, "Human decision\nrelation approval,\ngovernance", PURPLE)

    # row-1 arrows
    arrow(ax, (23.0, 48.0), (25.0, 48.0))
    arrow(ax, (46.5, 48.0), (48.5, 48.0))
    arrow(ax, (72.0, 48.0), (74.0, 48.0))
    # D -> G and D -> H
    arrow(ax, (80.0, 41.5), (62.0, 37.0), rad=0.12)
    arrow(ax, (86.0, 41.5), (86.0, 37.0))
    # G -> H (rightwards)
    arrow(ax, (72.0, 30.5), (74.0, 30.5))
    # H -> C (orange loop, up)
    arrow(ax, (78.0, 37.0), (62.0, 41.5), color="#C55A11", rad=-0.28)
    # G -> F -> E (leftwards)
    arrow(ax, (48.5, 30.5), (46.5, 30.5))
    arrow(ax, (25.0, 30.5), (23.0, 30.5))
    # E -> I
    arrow(ax, (12.25, 24.0), (12.25, 19.5))
    # J -> F (human decision feeds citation binding)
    arrow(ax, (55.0, 18.5), (36.0, 24.0), color="#B04A8B", rad=-0.12)

    fig.savefig(os.path.join(OUT, "fig_framework_en.pdf"))
    fig.savefig(os.path.join(OUT, "fig_framework_en.png"), dpi=300)
    plt.close(fig)


def pipeline():
    fig, ax = new_canvas()
    ax.text(58, 55.0, "orange loop: gap-driven supplementation", color="#C55A11",
            fontsize=6.0, ha="left", va="center")

    # row 1
    box(ax, 1.5, 38.0, 20.0, 13.5, "Question", BLUE)
    box(ax, 25.0, 38.0, 20.0, 13.5, "Joint retrieval\nfusion ranking", BLUE)
    box(ax, 48.5, 38.0, 19.0, 13.5, "Context\n8 passages", BLUE)
    box(ax, 71.0, 38.0, 24.0, 13.5, "Sufficiency check\nregister gaps", YELLOW)

    # row 2
    box(ax, 71.0, 20.5, 24.0, 13.5, "Bounded\nsupplementation\nbudgeted queries", YELLOW)
    box(ax, 48.5, 20.5, 19.0, 13.5, "Candidate findings\ncitation binding", TEAL)
    box(ax, 25.0, 20.5, 20.0, 13.5, "Citation constraint\nchecking", ORANGE)
    box(ax, 1.5, 20.5, 20.0, 13.5, "Retained findings\n1", TEAL)

    # row 3
    box(ax, 25.0, 6.0, 20.0, 10.5, "Downgraded or\nre-cited\n0", GREY)

    # row-1 arrows
    arrow(ax, (21.5, 44.75), (25.0, 44.75))
    arrow(ax, (45.0, 44.75), (48.5, 44.75))
    arrow(ax, (67.5, 44.75), (71.0, 44.75))
    # sufficiency down to supplementation
    arrow(ax, (83.0, 38.0), (83.0, 34.0))
    # supplementation back to context (orange loop)
    arrow(ax, (76.0, 34.0), (57.0, 38.0), color="#C55A11", rad=0.25)
    # supplementation -> binding
    arrow(ax, (71.0, 27.25), (67.5, 27.25))
    # binding -> citation checking
    arrow(ax, (48.5, 27.25), (45.0, 27.25))
    # citation checking -> retained
    arrow(ax, (25.0, 27.25), (21.5, 27.25))
    # citation checking -> downgraded
    arrow(ax, (35.0, 20.5), (35.0, 16.5), color="#7F7F7F")

    # run-sample note
    p = FancyBboxPatch((3.0, 0.4), 62.0, 3.6, boxstyle="round,pad=0.02,rounding_size=0.2",
                       linewidth=0.6, facecolor="#F2F2F2", edgecolor="#BFBFBF")
    ax.add_patch(p)
    ax.text(4.2, 2.65, "Real run sample (development set)", fontsize=6.4, ha="left")
    ax.text(4.2, 1.15, "question, 8 passages, 2 rounds, 1 retained finding",
            fontsize=5.6, ha="left", color="#555555")

    fig.savefig(os.path.join(OUT, "fig_pipeline_en.pdf"))
    fig.savefig(os.path.join(OUT, "fig_pipeline_en.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    framework()
    pipeline()
    print("wrote", OUT)

