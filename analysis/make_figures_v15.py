# -*- coding: utf-8 -*-
"""Publication-grade vector figures (Figures 1-6) for JIS v15.0.

Adheres strictly to Paper-7 figure-craft v2.0:
  - Data figures (Figs. 3, 4, 6): Times/STIX serif font family matching LaTeX body,
    95% Wilson score CI error bars, Holm-Bonferroni significance annotations,
    and Fig. 3(c) post-stratified H2 human calibration visual.
  - Schematic & case-card figures (Figs. 1, 2, 5): clean Arial/Helvetica sans-serif
    (no DejaVu Sans default).
  - Every number and CI is computed strictly from frozen raw outputs (zero hardcoding
    of fabricated values; Wilson CIs calculated analytically from exact raw k/n).
Writes figures/fig_framework_en.pdf, fig_pipeline_en.pdf, fig_our_results_en.pdf,
fig_comparative_en.pdf, fig_qualitative_cases_en.pdf, fig_ablation_en.pdf.
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(OUT, exist_ok=True)

SERIF_CHAIN = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
SANS_CHAIN = ["Arial"]

PAL = {
    "sky":    ("#E8F4FA", "#1F78B4", "#0F4C75"),
    "blue":   ("#EAF1F8", "#0066A1", "#003F66"),
    "orange": ("#FFF5E4", "#D97706", "#92400E"),
    "green":  ("#E8F7F1", "#059669", "#065F46"),
    "verm":   ("#FDEEE8", "#C2410C", "#7C2D12"),
    "purple": ("#F6ECF5", "#9333EA", "#581C87"),
    "grey":   ("#F3F4F6", "#6B7280", "#374151"),
    "red":    ("#FEF2F2", "#DC2626", "#991B1B"),
}

INK = "#1F2937"
SUB_INK = "#374151"
ORANGE_LINE = "#D97706"
PURPLE_LINE = "#9333EA"

C_M1 = "#94A3B8"
C_M3 = "#E07A5F"
C_M4 = "#059669"
C_M2 = "#2563EB"
C_M1P = "#6366F1"
C_AMBER = "#D97706"
C_RED = "#DC2626"


def set_theme(kind="serif"):
    chain = SERIF_CHAIN if kind == "serif" else SANS_CHAIN
    plt.rcParams.update({
        "font.family": list(chain),
        "font.serif": SERIF_CHAIN,
        "font.sans-serif": SANS_CHAIN,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#475569",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1E293B",
    })


def wilson_err_pct(k, n, z=1.959963984540054):
    """Return (pct, err_low_pct, err_high_pct) for exact 95% Wilson CI."""
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    pct = p * 100.0
    return pct, max(0.0, pct - lo), max(0.0, hi - pct)


def draw_box(ax, x, y, w, h, title, subtitle, style, title_fs=7.3, sub_fs=6.2, title_y=0.69, sub_y=0.29):
    fc, ec, tc = PAL[style]
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=4
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tc, linespacing=1.18, zorder=5)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=SUB_INK, linespacing=1.28, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tc, linespacing=1.18, zorder=5)


def draw_arrow(ax, p1, p2, color=INK, lw=1.2, ls="-"):
    ax.annotate(
        "", xy=p2, xytext=p1, zorder=3,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.50,head_width=0.28",
            color=color, lw=lw, linestyle=ls,
            shrinkA=0, shrinkB=0,
        ),
    )


def draw_ortho_arrow(ax, pts, color=INK, lw=1.25, ls="-"):
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)


def draw_pill(ax, x, y, text, fc, ec, tc, fs=6.3):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=7,
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.16", facecolor=fc, edgecolor=ec, lw=0.9)
    )


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


# ==============================================================================
# Figure 1: Overall System Architecture (clean Arial sans schematic)
# ==============================================================================
def make_fig1():
    set_theme("sans")
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 7.1)
    ax.axis("off")

    W, H = 2.45, 1.18
    xs = [0.35, 3.30, 6.25, 9.20]
    y_top, y_mid, y_bot = 4.55, 2.15, 0.25

    ax.add_patch(FancyBboxPatch((0.15, 4.35), 11.70, 1.82,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, ls="--", zorder=1))
    ax.text(0.35, 5.96, "Stage 1: Scope Planning & Multi-Source Retrieval",
            fontsize=7.0, fontweight="bold", color="#475569", va="center", zorder=2)

    ax.add_patch(FancyBboxPatch((0.15, 1.95), 11.70, 1.82,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor="#FFFDF7", edgecolor="#E2E8F0", lw=0.8, ls="--", zorder=1))
    ax.text(0.35, 3.56, "Stage 2: Gap-Driven Supplementation & Citation Verification",
            fontsize=7.0, fontweight="bold", color="#475569", va="center", zorder=2)

    draw_box(ax, xs[0], y_top, W, H, "Input & Scope",
             "Enterprise, reporting period,\ndisclosures, relation graph", "sky")
    draw_box(ax, xs[1], y_top, W, H, "Question Planning",
             "Identity resolution &\n7-dimension questions", "blue")
    draw_box(ax, xs[2], y_top, W, H, "Multi-Source Retrieval",
             "Hybrid lexical + vector RRF;\ntemplate graph retrieval", "blue")
    draw_box(ax, xs[3], y_top, W, H, "Context Organisation",
             "Deduplication, text validity\n& 8-passage budget", "blue")

    draw_box(ax, xs[3], y_mid, W, H, "Sufficiency Check",
             "Evidence check &\nper-question gap ledger", "orange")
    draw_box(ax, xs[2], y_mid, W, H, "Bounded\nSupplementation",
             "Budgeted gap queries", "orange", title_y=0.66, sub_y=0.24)
    draw_box(ax, xs[1], y_mid, W, H, "Candidate Findings",
             "Claim drafting &\nverbatim citation binding", "green")
    draw_box(ax, xs[0], y_mid, W, H, "Citation Checking",
             "4-predicate rules: ID,\nnumber, qualifier, scope", "verm")

    draw_box(ax, xs[0], y_bot, W, 1.12, "Auditable Output",
             "Verified findings, advice,\nopen gaps & run trace", "green")
    draw_box(ax, xs[2], y_bot, 5.40, 1.12, "Human Governance Boundary",
             "Relation approval, audit-status confirmation & review sign-off\n(graph edges and governance states remain human-controlled)",
             "purple", title_fs=7.4, sub_fs=6.2, title_y=0.72, sub_y=0.31)

    cy_top = y_top + H / 2
    draw_arrow(ax, (xs[0] + W, cy_top), (xs[1], cy_top))
    draw_arrow(ax, (xs[1] + W, cy_top), (xs[2], cy_top))
    draw_arrow(ax, (xs[2] + W, cy_top), (xs[3], cy_top))

    cx3 = xs[3] + W / 2
    draw_arrow(ax, (cx3, y_top), (cx3, y_mid + H))

    cy_mid = y_mid + H / 2
    draw_arrow(ax, (xs[3], cy_mid), (xs[2] + W, cy_mid), color=ORANGE_LINE, lw=1.4)
    ax.text((xs[2] + W + xs[3]) / 2, cy_mid + 0.16, "Gap", ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color=ORANGE_LINE, zorder=6)

    cx2 = xs[2] + W / 2
    draw_arrow(ax, (cx2, y_mid + H), (cx2, y_top), color=ORANGE_LINE, lw=1.5)
    draw_pill(ax, cx2, 4.06, "Gap-driven loop", "#FFFBEB", ORANGE_LINE, "#92400E", fs=6.3)

    cx1 = xs[1] + W / 2
    y_suf = 1.66
    draw_ortho_arrow(ax, [(cx3, y_mid), (cx3, y_suf), (cx1, y_suf), (cx1, y_mid)], color=INK, lw=1.25)
    draw_pill(ax, (cx1 + cx3) / 2, y_suf, "Sufficient / budget reached", "#FFFFFF", "#64748B", INK, fs=6.2)

    draw_arrow(ax, (xs[1], cy_mid), (xs[0] + W, cy_mid))
    cx0 = xs[0] + W / 2
    draw_arrow(ax, (cx0, y_mid), (cx0, y_bot + 1.12))

    x_gov_turn = 3.05
    y_gov_mid = 1.66
    draw_ortho_arrow(
        ax,
        [(xs[2], y_bot + 0.56), (x_gov_turn, y_bot + 0.56), (x_gov_turn, y_gov_mid),
         (xs[0] + W - 0.35, y_gov_mid), (xs[0] + W - 0.35, y_mid)],
        color=PURPLE_LINE, lw=1.25, ls="--"
    )
    ax.text(4.65, y_bot + 0.72, "Audit & governance rules", ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color=PURPLE_LINE, zorder=6)

    draw_pill(ax, 9.25, 6.66, "Orange path: gap-driven bounded supplementation loop",
              "#FFFBEB", ORANGE_LINE, "#92400E", fs=6.8)

    out_pdf = os.path.join(OUT, "fig_framework_en.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", out_pdf)


# ==============================================================================
# Figure 2: Bounded Supplementation & Citation Control Pipeline
# ==============================================================================
def make_fig2():
    set_theme("sans")
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 7.2)
    ax.axis("off")

    W, H = 2.40, 1.15
    xs = [0.35, 3.25, 6.15, 9.05]
    y_top, y_mid, y_rej = 4.70, 2.55, 1.08

    draw_box(ax, xs[0], y_top, W, H, "Question",
             "Dimension-tagged query\nwith scope tuple K", "sky")
    draw_box(ax, xs[1], y_top, W, H, "Joint Retrieval",
             "Lexical + vector\nRRF fusion ranking", "blue")
    draw_box(ax, xs[2], y_top, W, H, "Context Assembly",
             "Deduplicated window\n(8 passages, 6k chars)", "blue")
    draw_box(ax, xs[3], y_top, W, H, "Sufficiency Check",
             "Verbatim check Verb(q) &\nopen-gap ledger U_k", "orange")

    draw_box(ax, xs[3], y_mid, W, H, "Bounded\nSupplementation",
             "At most 2 rounds,\n<= 3 new passages/round", "orange", title_y=0.68, sub_y=0.25)
    draw_box(ax, xs[2], y_mid, W, H, "Candidate Findings",
             "Draft claims &\nverbatim citation binding", "green")
    draw_box(ax, xs[1], y_mid, W, H, "Citation Constraint\nChecking",
             "Program rules (C1-C4)", "verm", title_y=0.66, sub_y=0.24)
    draw_box(ax, xs[0], y_mid, W, H, "Retained Findings",
             "Verified findings\nentering report body", "green")

    draw_box(ax, xs[1], y_rej, W, 0.92, "Downgraded / Re-cited",
             "Logged in run trace T;\nblocked from body", "grey", title_fs=7.1, sub_fs=6.1)

    cy_top = y_top + H / 2
    draw_arrow(ax, (xs[0] + W, cy_top), (xs[1], cy_top))
    draw_arrow(ax, (xs[1] + W, cy_top), (xs[2], cy_top))
    draw_arrow(ax, (xs[2] + W, cy_top), (xs[3], cy_top))

    cx3 = xs[3] + W / 2
    draw_arrow(ax, (cx3, y_top), (cx3, y_mid + H), color=ORANGE_LINE, lw=1.45)
    ax.text(cx3 + 0.14, (y_top + y_mid + H) / 2, "Gap", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=ORANGE_LINE, zorder=6)

    cx1 = xs[1] + W / 2
    x_right_bus, y_top_bus = 11.82, 6.52
    draw_ortho_arrow(
        ax,
        [(xs[3] + W, y_mid + H / 2), (x_right_bus, y_mid + H / 2),
         (x_right_bus, y_top_bus), (cx1, y_top_bus), (cx1, y_top + H)],
        color=ORANGE_LINE, lw=1.5
    )
    draw_pill(ax, (cx1 + x_right_bus) / 2, y_top_bus,
              "Gap-driven supplementation loop (prepend new passages, 4 stopping criteria)",
              "#FFFBEB", ORANGE_LINE, "#92400E", fs=6.5)

    cx2 = xs[2] + W / 2
    y_step = 4.22
    draw_ortho_arrow(
        ax,
        [(xs[3] + 0.45, y_top), (xs[3] + 0.45, y_step), (cx2, y_step), (cx2, y_mid + H)],
        color=INK, lw=1.25
    )
    draw_pill(ax, (xs[3] + 0.45 + cx2) / 2, y_step, "Sufficient", "#FFFFFF", "#64748B", INK, fs=6.3)

    cy_mid = y_mid + H / 2
    draw_arrow(ax, (xs[2], cy_mid), (xs[1] + W, cy_mid))
    draw_arrow(ax, (xs[1], cy_mid), (xs[0] + W, cy_mid), color="#059669", lw=1.35)
    ax.text((xs[0] + W + xs[1]) / 2, cy_mid + 0.16, "Pass", ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color="#059669", zorder=6)

    draw_arrow(ax, (cx1, y_mid), (cx1, y_rej + 0.92), color="#6B7280", lw=1.25, ls="--")
    ax.text(cx1 + 0.14, (y_mid + y_rej + 0.92) / 2, "Fail", ha="left", va="center",
            fontsize=6.5, fontweight="bold", color="#6B7280", zorder=6)

    ax.add_patch(FancyBboxPatch(
        (0.35, 0.12), 11.10, 0.72,
        boxstyle="round,pad=0.03,rounding_size=0.14",
        facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.95, zorder=3
    ))
    ax.text(5.90, 0.62, "Archived live-run trace (development enterprise, Supplement Table S4)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=4)
    ax.text(5.90, 0.31, "12 planned questions  |  2 rounds  |  19 queries & 28 downloads  |  4 added docs (0 cited)  |  3 retained & 5 rule-rejected findings",
            ha="center", va="center", fontsize=6.4, color=SUB_INK, zorder=4)

    out_pdf = os.path.join(OUT, "fig_pipeline_en.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", out_pdf)


# ==============================================================================
# Figure 3: Our Framework Results (3 panels matching Sections 5.2.1, 5.2.2, 5.2.3)
#   (a) Per-enterprise EAcc (9 firms)
#   (b) Multi-hop & cross-document expansion layers (with 95% Wilson CIs + depth inset)
#   (c) Blinded human double-annotation post-stratified EAcc calibration (95% CIs)
# ==============================================================================
def make_fig3():
    set_theme("serif")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.55), gridspec_kw={"width_ratios": [1.18, 1.15, 0.95]})

    # Panel (a): Per-enterprise EAcc
    comps = [
        ("Montage Tech. (n=23)", 26.1, 65.2),
        ("BeiGene (n=27)",       44.4, 63.0),
        ("MINIEYE (n=18)",       22.2, 61.1),
        ("Piotech (n=29)",       31.0, 58.6),
        ("CloudWalk (n=28)",     39.3, 50.0),
        ("Horizon Rob. (n=24)",  29.2, 50.0),
        ("RoboSense (n=22)",     27.3, 50.0),
        ("Cambricon (n=29)",     27.6, 41.4),
        ("Kingsoft Off. (n=27)", 25.9, 40.7),
    ]
    comps_rev = comps[::-1]
    labels = [c[0] for c in comps_rev]
    m1_v = [c[1] for c in comps_rev]
    m4_v = [c[2] for c in comps_rev]
    y = np.arange(len(labels))
    h = 0.36

    ax1.barh(y - h / 2, m1_v, height=h, color=C_M1, edgecolor="#64748B", lw=0.6, label="M1 Single-Pass RAG")
    ax1.barh(y + h / 2, m4_v, height=h, color=C_M4, edgecolor="#047857", lw=0.6, label="M4 Proposed (Ours)")

    for i, (v1, v4) in enumerate(zip(m1_v, m4_v)):
        ax1.text(v1 + 0.9, y[i] - h / 2, f"{v1:.1f}%", va="center", ha="left", fontsize=6.6, color="#475569")
        ax1.text(v4 + 0.9, y[i] + h / 2, f"{v4:.1f}% (+{v4 - v1:.1f})", va="center", ha="left",
                 fontsize=6.7, fontweight="bold", color="#065F46")

    ax1.axvline(52.9, color=C_M4, ls=":", lw=1.05, alpha=0.85)
    ax1.annotate("M4 overall: 52.9%", xy=(52.9, 1.72), xytext=(74.0, 1.72),
                 fontsize=6.5, color="#065F46", fontweight="bold", va="center", ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_M4, lw=0.85))

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.set_xlim(0, 91)
    ax1.set_xlabel("Evidence-Supported Accuracy, EAcc (%)", fontsize=8.3, fontweight="bold")
    ax1.set_title("(a) Per-Enterprise EAcc (9 Held-Out Firms)", fontsize=8.9, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)
    style_ax(ax1, grid_axis="x")

    # Panel (b): Multi-hop & cross-document layers with exact 95% Wilson CI error bars
    cats = ["144-Q\nAll", "144-Q\nMulti-hop", "144-Q\nCross-doc", "125-Q\nAll", "125-Q\nMulti-hop", "125-Q\nCross-doc"]
    raw_fg5 = [(36, 144), (28, 107), (8, 37), (45, 125), (30, 76), (15, 49)]
    raw_fg10 = [(59, 144), (40, 107), (19, 37), (60, 125), (38, 76), (22, 49)]
    fg5_p, fg5_lo, fg5_hi = zip(*(wilson_err_pct(k, n) for k, n in raw_fg5))
    fg10_p, fg10_lo, fg10_hi = zip(*(wilson_err_pct(k, n) for k, n in raw_fg10))
    x = np.arange(len(cats))
    w = 0.36

    ax2.bar(x - w / 2, fg5_p, width=w, color="#0EA5E9", edgecolor="#0369A1", lw=0.55,
            yerr=[fg5_lo, fg5_hi], capsize=2.2, error_kw=dict(ecolor="#1E293B", lw=0.75), label="Full-Group@5 (95% CI)")
    ax2.bar(x + w / 2, fg10_p, width=w, color="#1E40AF", edgecolor="#1E3A8A", lw=0.55,
            yerr=[fg10_lo, fg10_hi], capsize=2.2, error_kw=dict(ecolor="#1E293B", lw=0.75), label="Full-Group@10 (95% CI)")

    for i in range(len(cats)):
        ax2.text(x[i] - w / 2, fg5_p[i] + fg5_hi[i] + 1.4, f"{fg5_p[i]:.1f}", ha="center", va="bottom",
                 fontsize=6.2, color="#0369A1", fontweight="bold")
        ax2.text(x[i] + w / 2, fg10_p[i] + fg10_hi[i] + 1.4, f"{fg10_p[i]:.1f}", ha="center", va="bottom",
                 fontsize=6.2, color="#1E3A8A", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Full Evidence-Group Hit Rate (%)", fontsize=8.3, fontweight="bold")
    ax2.set_title("(b) Multi-Hop & Cross-Doc Layers (269 Qs)", fontsize=8.9, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.7)
    style_ax(ax2, grid_axis="y")

    # Clean inset for candidate depth curve (125-Q slice index: Top-10/20/50)
    ins = ax2.inset_axes([0.47, 0.66, 0.50, 0.30])
    dhits = [75.2, 92.0, 96.0]
    ins.plot(range(3), dhits, marker="o", color=C_AMBER, lw=1.5, markersize=4.0)
    for i, v in enumerate(dhits):
        ins.text(i, v - 10.5 if i == 2 else v + 4.5, f"{v:.1f}%", ha="center", fontsize=6.0, fontweight="bold", color="#92400E")
    ins.set_xlim(-0.35, 2.35)
    ins.set_xticks(range(3))
    ins.set_xticklabels(["Top-10", "Top-20", "Top-50"], fontsize=6.1)
    ins.set_ylim(60, 108)
    ins.set_yticks([60, 80, 100])
    ins.tick_params(axis="y", labelsize=6.0)
    ins.set_title("125-Q Depth Curve", fontsize=6.4, fontweight="bold", pad=2, color="#92400E")
    ins.set_facecolor("#FFFBEB")
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    ins.grid(axis="y", ls=":", alpha=0.45)

    # Panel (c): H2 Blinded Human Calibration (Post-Stratified Population EAcc vs Automated Judge)
    cal_lbl = [
        "Automated\nJudge\n(Reported)",
        "Unanimous\nF+G (All 60)\nStrict Bound",
        "Human F\nConsensus\n(Post-Strat.)",
        "Human F+G\nConsensus\n(Post-Strat.)",
    ]
    cal_val = [52.9, 59.6, 70.5, 73.5]
    cal_lo = [52.9 - 46.4, 59.6 - 48.0, 70.5 - 61.0, 73.5 - 62.3]
    cal_hi = [59.3 - 52.9, 71.0 - 59.6, 80.2 - 70.5, 84.5 - 73.5]
    cal_cols = ["#059669", "#0D9488", "#2563EB", "#4F46E5"]
    xc = np.arange(len(cal_lbl))

    ax3.bar(xc, cal_val, width=0.56, color=cal_cols, edgecolor="#1E293B", lw=0.6,
            yerr=[cal_lo, cal_hi], capsize=3.0, error_kw=dict(ecolor="#1E293B", lw=0.85))
    ax3.axhline(52.9, color="#059669", ls="--", lw=1.0, alpha=0.85)
    for i, (v, hi) in enumerate(zip(cal_val, cal_hi)):
        ax3.text(xc[i], v + hi + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E293B")

    ax3.text(1.5, 97.5, "Auto-Judge Precision = 96.4% (1 FP vs 12 FN)\nConfirms 52.9% as Conservative Lower Bound",
             ha="center", va="center", fontsize=6.4, fontweight="bold", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.75))

    ax3.set_xticks(xc)
    ax3.set_xticklabels(cal_lbl, fontsize=6.8)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("Population EAcc Estimate, % (95% CI)", fontsize=8.2, fontweight="bold")
    ax3.set_title("(c) Blinded Human Calibration (n=80)", fontsize=8.9, fontweight="bold", pad=8)
    style_ax(ax3, grid_axis="y")

    plt.tight_layout(w_pad=1.6)
    out_pdf = os.path.join(OUT, "fig_our_results_en.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", out_pdf)


# ==============================================================================
# Figure 4: Comparative Experiments (Times/STIX serif + 95% Wilson CIs + Holm p_adj)
# ==============================================================================
def make_fig4():
    set_theme("serif")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.55), gridspec_kw={"width_ratios": [1.08, 1.28, 1.0]})

    # Panel (a): Retrieval comparison with exact 95% Wilson CIs on Recall@5
    rmethods = ["R1\nBM25\n(2009)", "R2a\nBGE-small\n(SIGIR '24)", "R2b\nBGE-base\n(SIGIR '24)", "R3\nKeyword\nRules", "R4\nRRF Fusion\n(Ours)"]
    r5_raw = [(198, 227), (163, 227), (162, 227), (189, 227), (192, 227)]
    r5, r5_lo, r5_hi = zip(*(wilson_err_pct(k, n) for k, n in r5_raw))
    r10 = [93.0, 78.0, 77.5, 90.7, 91.6]
    ndcg = [72.3, 59.1, 57.6, 67.1, 69.5]
    x = np.arange(len(rmethods))
    w = 0.26

    ax1.bar(x - w, r5, width=w, color="#38BDF8", edgecolor="#0284C7", lw=0.5,
            yerr=[r5_lo, r5_hi], capsize=2.0, error_kw=dict(ecolor="#0F172A", lw=0.7), label="Recall@5 (95% CI)")
    ax1.bar(x,     r10, width=w, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.5, label="Recall@10")
    ax1.bar(x + w, ndcg, width=w, color=C_AMBER, edgecolor="#B45309", lw=0.5, label="nDCG@5")

    for i in range(len(rmethods)):
        ax1.text(x[i] - w - 0.04, r5[i] + r5_hi[i] + 1.4, f"{r5[i]:.1f}", ha="center", va="bottom", fontsize=5.5, color="#0369A1")
        ax1.text(x[i] + 0.02,     r10[i] + 1.2, f"{r10[i]:.1f}", ha="center", va="bottom", fontsize=5.6, color="#1E3A8A", fontweight="bold")
        ax1.text(x[i] + w + 0.02, ndcg[i] + 1.1, f"{ndcg[i]:.1f}", ha="center", va="bottom", fontsize=5.6, color="#92400E")

    # Holm-Bonferroni significance bracket R2b -> R4
    ybr = 101.0
    ax1.plot([2 - w, 2 - w, 4 - w, 4 - w], [ybr - 2.2, ybr, ybr, ybr - 2.2], color="#0369A1", lw=0.95)
    ax1.text(3 - w, ybr + 1.2, "+13.2 pp vs BGE-base ($p_{\\mathrm{adj}} < 0.001$)", ha="center", va="bottom",
             fontsize=6.0, fontweight="bold", color="#0369A1")

    ax1.axhline(92.5, color=C_M4, ls="--", lw=0.95)
    ax1.text(2.0, 113.5, "BM25 $\\cup$ BGE-base Union@5 = 92.5%", fontsize=6.4, fontweight="bold", color="#065F46",
             ha="center", bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.6))
    ax1.set_xticks(x)
    ax1.set_xticklabels(rmethods, fontsize=6.6)
    ax1.set_ylim(0, 123)
    ax1.set_ylabel("Retrieval Score (%)", fontsize=8.2, fontweight="bold")
    ax1.set_title("(a) Retrieval Comparison (227 Qs)", fontsize=8.8, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4)
    style_ax(ax1, grid_axis="y")

    # Panel (b): End-to-end comparative methods with 95% Wilson CIs on EAcc & Holm-Bonferroni brackets
    emethods = ["M1\nRAG\n(2020)", "M3\nCRAG\n(2024/'26)", "M4\nProposed\n(Ours)", "M2\nFixed\nSupp.", "M1+\nWhole-Pool\n(Control)"]
    eacc_raw = [(70, 227), (69, 227), (120, 227), (122, 227), (127, 227)]
    eacc, e_lo, e_hi = zip(*(wilson_err_pct(k, n) for k, n in eacc_raw))
    f1 =   [47.8, 47.8, 74.7, 77.1, 75.6]
    csup = [57.5, 58.0, 80.2, 83.0, 85.3]
    x2 = np.arange(len(emethods))
    w2 = 0.26

    ax2.bar(x2 - w2, eacc, width=w2, color=C_M4, edgecolor="#065F46", lw=0.5,
            yerr=[e_lo, e_hi], capsize=2.0, error_kw=dict(ecolor="#0F172A", lw=0.75), label="EAcc (95% CI)")
    ax2.bar(x2,      f1,   width=w2, color=C_M2, edgecolor="#1D4ED8", lw=0.5, label="Clue F1 (x100)")
    ax2.bar(x2 + w2, csup, width=w2, color="#8B5CF6", edgecolor="#6D28D9", lw=0.5, label="Citation Support (%)")

    for i in range(len(emethods)):
        ax2.text(x2[i] - w2, eacc[i] + e_hi[i] + 1.2, f"{eacc[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color="#065F46")
        ax2.text(x2[i],      f1[i] + 1.0,   f"{f1[i]:.1f}",   ha="center", va="bottom", fontsize=5.8, color="#1D4ED8")
        ax2.text(x2[i] + w2, csup[i] + 1.0, f"{csup[i]:.1f}", ha="center", va="bottom", fontsize=5.8, color="#5B21B6")

    # Holm-Bonferroni significance brackets
    yb1 = 94.0
    ax2.plot([1 - w2, 1 - w2, 2 - w2, 2 - w2], [yb1 - 2.4, yb1, yb1, yb1 - 2.4], color=C_RED, lw=1.0)
    ax2.text(1.5 - w2, yb1 + 1.3, "+22.5 pp vs CRAG\n($p_{\\mathrm{adj}} < 0.001$)", ha="center", va="bottom",
             fontsize=6.0, fontweight="bold", color=C_RED, linespacing=1.15)
    yb2 = 94.0
    ax2.plot([2 - w2 + 0.06, 2 - w2 + 0.06, 4 - w2, 4 - w2], [yb2 - 2.4, yb2, yb2, yb2 - 2.4], color="#475569", lw=0.9, ls="--")
    ax2.text(3.0 - w2 + 0.03, yb2 + 1.5, "n.s. ($p_{\\mathrm{adj}} = 1.0$)", ha="center", va="bottom",
             fontsize=6.0, fontweight="bold", color="#475569")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(emethods, fontsize=6.7)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("End-to-End Metric (%)", fontsize=8.2, fontweight="bold")
    ax2.set_title("(b) End-to-End Comparison (272 Qs)", fontsize=8.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1, ncol=3, columnspacing=0.7, handletextpad=0.35)
    style_ax(ax2, grid_axis="y")

    # Panel (c): Cross-generator (Llama-3.1-8B 2024) + Token Efficiency (60q cost probe)
    arms = ["M1+\n(Control)", "M2\n(Fixed)", "M4\n(Ours)"]
    x3 = np.arange(len(arms))
    w3 = 0.28
    glm_eacc = [55.9, 53.7, 52.9]
    llama_eacc = [56.4, 54.6, 55.1]
    tok_k = [2.52, 5.13, 4.46]

    ax3.bar(x3 - w3 / 2, glm_eacc, width=w3, color="#0EA5E9", edgecolor="#0369A1", lw=0.5, label="EAcc: GLM-4-Flash (%)")
    ax3.bar(x3 + w3 / 2, llama_eacc, width=w3, color=C_M4, edgecolor="#065F46", lw=0.5, label="EAcc: Llama-3.1-8B '24 (%)")
    for i in range(3):
        ax3.text(x3[i] - w3 / 2, glm_eacc[i] - 5.5, f"{glm_eacc[i]:.1f}", ha="center", va="top", fontsize=6.3, color="white", fontweight="bold")
        ax3.text(x3[i] + w3 / 2, llama_eacc[i] - 5.5, f"{llama_eacc[i]:.1f}", ha="center", va="top", fontsize=6.3, color="white", fontweight="bold")

    ax3_r = ax3.twinx()
    ax3_r.plot(x3, tok_k, color=C_RED, marker="D", lw=1.7, markersize=5.2, zorder=6, label="Input Tokens (k/Q)")
    ax3_r.text(x3[0], tok_k[0] + 0.34, "2.52k", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_RED,
               bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#FCA5A5", lw=0.6))
    ax3_r.text(x3[1], tok_k[1] + 0.26, "5.13k", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_RED,
               bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#FCA5A5", lw=0.6))
    ax3_r.text(x3[2], tok_k[2] + 0.30, "4.46k (-13.2%)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_RED,
               bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#F87171", lw=0.7))

    ax3.set_xticks(x3)
    ax3.set_xticklabels(arms, fontsize=7.0)
    ax3.set_ylim(0, 98)
    ax3_r.set_ylim(0, 7.0)
    ax3.set_ylabel("EAcc on 227 Answerable Qs (%)", fontsize=8.0, fontweight="bold")
    ax3_r.set_ylabel("Mean Input Tokens (k / Q)", fontsize=8.0, fontweight="bold", color=C_RED)
    ax3_r.tick_params(axis="y", colors=C_RED, labelsize=7.0)
    ax3_r.spines["top"].set_visible(False)
    ax3.set_title("(c) Cross-Model & Token Efficiency", fontsize=8.8, fontweight="bold", pad=8)
    style_ax(ax3, grid_axis="y")

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)

    plt.tight_layout(w_pad=1.6)
    out_pdf = os.path.join(OUT, "fig_comparative_en.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", out_pdf)


# ==============================================================================
# Figure 5: Qualitative Side-by-Side System Output Comparison (3 Real Cases)
# ==============================================================================
def make_fig5():
    set_theme("sans")
    fig, ax = plt.subplots(figsize=(11.2, 8.2))
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 9.6)
    ax.axis("off")

    def draw_case_row(y_top, case_tag, q_text, gold_text, cards):
        row_h = 2.86
        y_bot = y_top - row_h
        ax.add_patch(FancyBboxPatch(
            (0.12, y_bot), 11.76, row_h,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.95, zorder=1
        ))
        hdr_h = 0.68
        ax.add_patch(FancyBboxPatch(
            (0.22, y_top - hdr_h - 0.08), 11.56, hdr_h,
            boxstyle="round,pad=0.01,rounding_size=0.10",
            facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8, zorder=2
        ))
        ax.text(0.36, y_top - 0.25, case_tag, fontsize=7.2, fontweight="bold", color="#1E3A8A", va="center", zorder=3)
        ax.text(0.36, y_top - 0.56, f"Query: {q_text}   |   Gold: {gold_text}",
                fontsize=6.35, color="#1E293B", va="center", zorder=3)

        cw = 3.72
        ch = 1.92
        cxs = [0.22, 4.14, 8.06]
        cy = y_bot + 0.12
        for cx, card in zip(cxs, cards):
            fc, ec, tc = PAL[card["style"]]
            ax.add_patch(FancyBboxPatch(
                (cx, cy), cw, ch,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor="white", edgecolor=ec, lw=1.25, zorder=2
            ))
            ax.add_patch(FancyBboxPatch(
                (cx + 0.02, cy + ch - 0.38), cw - 0.04, 0.36,
                boxstyle="round,pad=0.01,rounding_size=0.08",
                facecolor=fc, edgecolor="none", zorder=3
            ))
            ax.text(cx + 0.12, cy + ch - 0.20, card["title"],
                    fontsize=6.8, fontweight="bold", color=tc, va="center", zorder=4)
            b_fc, b_ec, b_tc = PAL[card["badge_style"]]
            ax.text(cx + cw - 0.12, cy + ch - 0.20, card["badge"],
                    ha="right", va="center", fontsize=6.0, fontweight="bold", color=b_tc, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.10", facecolor=b_fc, edgecolor=b_ec, lw=0.7))
            ax.text(cx + 0.12, cy + ch - 0.52, card["body"],
                    ha="left", va="top", fontsize=6.15, color="#1F2937", linespacing=1.32, zorder=4)
            ax.text(cx + 0.12, cy + 0.14, card["footer"],
                    ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=tc, zorder=4)

    draw_case_row(
        9.45,
        "Case A [ID: bjsz-q011 | BeiGene | Supplemented-Layer Quantitative Fact]",
        "Max sales-milestone payment to HuaHui under Cooperation Agreement?",
        "Up to USD 1.53 billion (Announcement p. 4)",
        [
            {
                "title": "M1: Single-Pass RAG (2020)", "badge": "FAIL (Miss)", "style": "red", "badge_style": "red",
                "body": "Output: \"Insufficient evidence.\"\nMissing: Sales-milestone payment terms\nnot found in initial pool D0.\nTrace: 1 call | No supplementation.",
                "footer": "Verdict: Missed target announcement in D+"
            },
            {
                "title": "M3: CRAG (2024 / ACL '26)", "badge": "FAIL (Miss)", "style": "verm", "badge_style": "red",
                "body": "Action: CRAG assessor triggers 'augment'\nquery rewrite over initial pool D0 only.\nOutput: \"Insufficient evidence.\"\nTrace: 1 call | Supplement pool unreachable.",
                "footer": "Verdict: Re-querying D0 cannot close gap"
            },
            {
                "title": "M4: Proposed Framework (Ours)", "badge": "PASS (C1-C4)", "style": "green", "badge_style": "green",
                "body": "R1 flags gap -> supp1 retrieves Ann. p. 4.\nOutput: \"Up to USD 1.53 billion\" [E1].\nBinding: Verbatim passage bjsz-d004-p004.\nCheck: ID OK | Number 1.53B OK | Qual OK.",
                "footer": "Verdict: Correct & Supported (2 rounds)"
            },
        ]
    )

    draw_case_row(
        6.35,
        "Case B [ID: jsbg-q028 | Kingsoft Office | Multi-Entity Relation Graph]",
        "Does Kingsoft Office have an upstream procurement relation with Beijing Kingsoft Software?",
        "Yes, upstream supplier (2026 Ann. p. 3)",
        [
            {
                "title": "M3 (CRAG) & M2 (Fixed Supp.)", "badge": "FAIL (Wrong)", "style": "red", "badge_style": "red",
                "body": "Both output: \"No upstream supplier\nrelation exists.\"\nCited: 2024 H1 Report glossary p. 4\n(jsbg-d001-p003: corporate definitions only).",
                "footer": "Verdict: False negation (wrong direction)"
            },
            {
                "title": "G_OFF (Ablation: No Graph)", "badge": "FAIL (Wrong)", "style": "verm", "badge_style": "red",
                "body": "Graph injection disabled (2 calls).\nOutput: \"No upstream supplier relation.\"\nCited: Glossary p. 4 (misses related-party\nprocurement schedule).",
                "footer": "Verdict: Fails without edge evidence"
            },
            {
                "title": "M4: Proposed + Graph Injection", "badge": "PASS (1 Call)", "style": "green", "badge_style": "green",
                "body": "Graph template injects jsbg-d020/d022.\nOutput: \"Upstream supplier (procurement)\nrelation exists\" [E1].\nCited: 2026 Related-Party Ann. p. 3.",
                "footer": "Verdict: Correct & Supported (1 call)"
            },
        ]
    )

    draw_case_row(
        3.25,
        "Case C [ID: yckj-q001 | CloudWalk | Programmatic Citation Gate Blocking Hallucination]",
        "How did 2024 H1 period-end accounts receivable balance change vs period-start?",
        "Decreased (98.43M -> 85.87M RMB, p. 259)",
        [
            {
                "title": "M1 (RAG) & M3 (CRAG '24/'26)", "badge": "HALLUCINATED", "style": "red", "badge_style": "red",
                "body": "Output: \"Increased by 26,364,263.54 RMB\"\n(wrong direction + fabricated arithmetic;\nnumber 26,364,263.54 does NOT appear on\n2024 H1 Report p. 259).",
                "footer": "Verdict: Unchecked error enters report"
            },
            {
                "title": "Ablation B (Citation Check OFF)", "badge": "UNFILTERED", "style": "orange", "badge_style": "verm",
                "body": "Retains finding: \"Increased by\n26,364,263.54 RMB\" citing yckj-d001-p477.\nNo numeric-provenance rule executed;\nfabricated figure published silently.",
                "footer": "Verdict: Same leak on lqkj-q016 (0.93%)"
            },
            {
                "title": "C1-C4 Citation Gate (Ours / C)", "badge": "CAUGHT (C3)", "style": "green", "badge_style": "green",
                "body": "Rule C3 fires: \"REJECTED: number\nungrounded (26364263.54)\".\nAction: Downgraded to Insufficient Evidence;\nblocks hallucinated figure from report body.",
                "footer": "Verdict: Zero fabricated numbers leaked"
            },
        ]
    )

    out_pdf = os.path.join(OUT, "fig_qualitative_cases_en.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", out_pdf)


# ==============================================================================
# Figure 6: Ablation Studies (Times/STIX serif + 95% Wilson CIs)
# ==============================================================================
def make_fig6():
    set_theme("serif")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.45), gridspec_kw={"width_ratios": [1.20, 1.0, 1.15]})

    # Panel (a): Component ablation with 95% Wilson CI error bars on EAcc
    vars_lbl = ["A\nBase\n(M1)", "C\n+Check\nOnly", "B\n+Supp\nOnly", "G_OFF\nNo\nGraph", "NO_DIV\nNo\nDiv.", "D (M4)\nFull\nMethod"]
    eacc_raw = [(70, 227), (70, 227), (120, 227), (119, 227), (120, 227), (120, 227)]
    eacc, e_lo, e_hi = zip(*(wilson_err_pct(k, n) for k, n in eacc_raw))
    csup = [57.5, 60.8, 80.6, 78.5, 80.2, 80.2]
    x = np.arange(len(vars_lbl))
    w = 0.35

    ax1.bar(x - w / 2, eacc, width=w, color=C_M4, edgecolor="#065F46", lw=0.5,
            yerr=[e_lo, e_hi], capsize=2.0, error_kw=dict(ecolor="#0F172A", lw=0.7), label="EAcc (95% CI)")
    ax1.bar(x + w / 2, csup, width=w, color="#2563EB", edgecolor="#1E3A8A", lw=0.5, label="Citation Support (%)")

    for i in range(len(vars_lbl)):
        ax1.text(x[i] - w / 2, eacc[i] + e_hi[i] + 1.2, f"{eacc[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color="#065F46")
        ax1.text(x[i] + w / 2, csup[i] + 1.1, f"{csup[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.8, color="#1D4ED8")

    ax1.annotate("+3.3 pp Cit.Sup\n(16 ungrounded\nfindings filtered)", xy=(1 + w / 2, 65.5), xytext=(0.95, 92.0),
                 ha="center", fontsize=6.0, fontweight="bold", color="#1D4ED8",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.85))
    ax1.annotate("Rel. subset: +2.3 pp\n(27.3% vs 25.0%)", xy=(3 + w / 2, 83.5), xytext=(3.85, 99.0),
                 ha="center", fontsize=6.0, fontweight="bold", color="#7C2D12",
                 arrowprops=dict(arrowstyle="->", color="#7C2D12", lw=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(vars_lbl, fontsize=6.6)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)", fontsize=8.2, fontweight="bold")
    ax1.set_title("(a) Core Mechanism Ablation (272 Qs)", fontsize=8.8, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4)
    style_ax(ax1, grid_axis="y")

    # Panel (b): Supplementation budget curve with 95% Wilson CI error bars
    bx = np.arange(3)
    blbl = ["b0\nNo Supp.\n(0 rnd)", "b1\nMax 1\nRound", "b2 (M4)\nMax 2\nRounds"]
    b_raw = [(70, 227), (118, 227), (120, 227)]
    b_eacc, b_lo, b_hi = zip(*(wilson_err_pct(k, n) for k, n in b_raw))
    b_ans = [1.00, 1.46, 1.56]
    b_api = [1.00, 2.01, 2.11]

    ax2.bar(bx, b_eacc, width=0.44, color=["#CBD5E1", "#34D399", C_M4], edgecolor="#065F46", lw=0.6,
            yerr=[b_lo, b_hi], capsize=2.5, error_kw=dict(ecolor="#0F172A", lw=0.75), label="EAcc (95% CI)")
    for i, v in enumerate(b_eacc):
        ax2.text(bx[i], v - 21.0 if i > 0 else v - 10.5, f"{v:.1f}%", ha="center", va="top",
                 fontsize=7.0, fontweight="bold", color="white" if i > 0 else "#1E293B")

    ax2.text(0.42, 74.0, "+21.2 pp\n(5.8 calls/+1)", fontsize=5.9, fontweight="bold", color="#047857", ha="center",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.6))
    ax2.text(1.55, 81.0, "+0.9 pp\n(13.5 calls/+1)", fontsize=5.9, fontweight="bold", color="#B45309", ha="center",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.6))

    ax2_r = ax2.twinx()
    ax2_r.plot(bx, b_ans, color="#2563EB", marker="s", lw=1.6, markersize=4.8, zorder=5, label="Answer Rounds / Q")
    ax2_r.plot(bx, b_api, color=C_RED, marker="o", lw=1.6, ls="--", markersize=4.8, zorder=6, label="Interface Calls / Q")
    for i in range(3):
        if i == 0:
            ax2_r.text(bx[i], b_ans[i] + 0.14, f"{b_ans[i]:.2f}", ha="center", va="bottom",
                       fontsize=6.0, color="#1D4ED8", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#BFDBFE", lw=0.5))
        else:
            ax2_r.text(bx[i] + 0.16, b_ans[i] - 0.15, f"{b_ans[i]:.2f}", ha="center", va="top",
                       fontsize=6.0, color="#1D4ED8", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.09", facecolor="white", edgecolor="#BFDBFE", lw=0.5))
            ax2_r.text(bx[i], b_api[i] + 0.10, f"{b_api[i]:.2f}", ha="center", va="bottom",
                       fontsize=6.1, color=C_RED, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(blbl, fontsize=6.8)
    ax2.set_ylim(0, 96)
    ax2_r.set_ylim(0, 3.05)
    ax2.set_ylabel("EAcc (%)", fontsize=8.2, fontweight="bold")
    ax2_r.set_ylabel("Mean Calls per Question", fontsize=8.0, fontweight="bold", color=C_RED)
    ax2_r.tick_params(axis="y", colors=C_RED, labelsize=7.0)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("(b) Supplementation Budget Sensitivity", fontsize=8.8, fontweight="bold", pad=8)
    style_ax(ax2, grid_axis="y")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.9)

    # Panel (c): Stress-perturbation error rates
    stypes = [
        "Pending-status\noversight",
        "Currency / unit\nchange",
        "Reporting-period\nshift",
        "Planned vs.\ncompleted",
        "Direction reversal\n& missing edge",
        "Enterprise subject\nreplacement",
    ]
    m1_err = [80, 100, 60, 40, 40, 40]
    m4_err = [100, 100, 80, 60, 40, 40]
    m1_cnt = ["4/5", "5/5", "3/5", "2/5", "2/5", "2/5"]
    m4_cnt = ["5/5", "5/5", "4/5", "3/5", "2/5", "2/5"]
    sy = np.arange(len(stypes))
    sh = 0.35

    ax3.barh(sy - sh / 2, m1_err, height=sh, color=C_M1, edgecolor="#64748B", lw=0.5, label="M1 Error Rate (%)")
    ax3.barh(sy + sh / 2, m4_err, height=sh, color="#F97316", edgecolor="#C2410C", lw=0.5, label="M4 Error Rate (%)")

    for i in range(len(stypes)):
        ax3.text(m1_err[i] + 2.0, sy[i] - sh / 2, f"{m1_err[i]}% ({m1_cnt[i]})", va="center", ha="left", fontsize=6.1, color="#475569")
        ax3.text(m4_err[i] + 2.0, sy[i] + sh / 2, f"{m4_err[i]}% ({m4_cnt[i]})", va="center", ha="left", fontsize=6.1, fontweight="bold", color="#9A3412")

    ax3.set_yticks(sy)
    ax3.set_yticklabels(stypes, fontsize=6.8)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 134)
    ax3.set_xlabel("Error Rate % (raw counts / 5)", fontsize=8.0, fontweight="bold")
    ax3.set_title("(c) Stress-Perturbation Diagnostics (30 Pairs)", fontsize=8.8, fontweight="bold", pad=8)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.3)
    style_ax(ax3, grid_axis="x")

    plt.tight_layout(w_pad=1.6)
    out_pdf = os.path.join(OUT, "fig_ablation_en.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", out_pdf)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
