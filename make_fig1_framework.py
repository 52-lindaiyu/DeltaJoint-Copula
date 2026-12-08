"""Generate publication-grade editable vector Figure 1 (DeltaJoint-Copula System Architecture)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

WORKSPACE = Path(__file__).resolve().parent
FIG_DIR = WORKSPACE / "figures"
SUB_FIG_DIR = WORKSPACE / "outputs" / "figures"


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def box(ax, x, y, w, h, *, fc="#F7F9FC", ec="#2B4C7E", lw=1.2, rad=0.012, ls="-", alpha=1.0, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, *, color="#334155", lw=1.35, style="-|>", rad=0.0, ls="-", zorder=5):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=11,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def pill(ax, x, y, w, h, text, *, fc="#1E3A5F", tc="white", fs=7.8, bold=True, zorder=4):
    box(ax, x, y, w, h, fc=fc, ec=fc, lw=0.6, rad=0.008, zorder=zorder)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color=tc,
        fontsize=fs, fontweight="bold" if bold else "normal", zorder=zorder + 1,
    )


def make_fig1():
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SUB_FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Full-width Nature/RESS two-column vector figure (7.4 x 4.65 in)
    fig, ax = plt.subplots(figsize=(13.2, 7.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Color palette (muted academic Okabe-Ito + slate)
    NAVY = "#1B365D"
    BLUE = "#2563EB"
    BLUE_BG = "#EFF6FF"
    TEAL = "#0F766E"
    TEAL_BG = "#F0FDFA"
    AMBER = "#B45309"
    AMBER_BG = "#FFFBEB"
    PURPLE = "#6D28D9"
    PURPLE_BG = "#F5F3FF"
    CRIMSON = "#B91C1C"
    CRIMSON_BG = "#FEF2F2"
    SLATE = "#334155"
    SLATE_BG = "#F8FAFC"
    BORDER = "#94A3B8"

    # =========================================================================
    # TOP BANNER: Four-Way Unit-Disjoint Partition Isolation (Zero Leakage)
    # =========================================================================
    box(ax, 0.012, 0.855, 0.976, 0.130, fc="#F1F5F9", ec=NAVY, lw=1.35, rad=0.010, zorder=1)
    pill(ax, 0.022, 0.946, 0.315, 0.030, "A. Four-Way Unit-Disjoint Isolation (Zero Unit Overlap)", fc=NAVY, fs=8.4)
    ax.text(
        0.978, 0.961,
        "Independent units: Cells (CV / LOLO) or Verified Protocols (GroupKFold, 160 groups)   |   5 Fixed Seeds",
        ha="right", va="center", fontsize=7.6, color=SLATE, style="italic", zorder=4,
    )

    parts = [
        (0.024, 0.220, BLUE_BG, BLUE, r"$\mathcal{D}_{\mathrm{train}}$ (~60% units)",
         "Point backbones $\\hat{\\mu}$ & z-scalers\nCovariate OOD fit (76-dim, label-free)"),
        (0.264, 0.240, TEAL_BG, TEAL, r"$\mathcal{D}_{\mathrm{val\_es}}$ (~15% units)",
         "Early stopping + 3-fold unit-OOF scale $\\hat{\\sigma}$\nMarginal CDFs $\\hat{F}_j$ & covariance $\\hat{\\Sigma}$"),
        (0.524, 0.215, AMBER_BG, AMBER, r"$\mathcal{D}_{\mathrm{cal\_cp}}$ (~25%, $n_{\mathrm{cal}}$)",
         "1 blind anchor/unit (strictly unseen)\nSplit-conformal cutoff $q_{1-\\alpha}$"),
        (0.759, 0.218, CRIMSON_BG, CRIMSON, r"$\mathcal{D}_{\mathrm{outer\_test}}$ (Held-Out)",
         "1 blind anchor/unit + all_windows\nZero-contact external: MICH + XJTU"),
    ]
    for x, w, bg, ec, title, desc in parts:
        box(ax, x, 0.867, w, 0.070, fc=bg, ec=ec, lw=1.1, rad=0.008, zorder=3)
        ax.text(x + w / 2, 0.920, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=ec, zorder=4)
        ax.text(x + w / 2, 0.888, desc, ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.22, zorder=4)

    for x_sep in (0.254, 0.514, 0.749):
        ax.text(x_sep, 0.902, r"$\perp$", ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY, zorder=5)

    # =========================================================================
    # STAGE 1 (Left): BOL-Free Partial-Segment Inputs & 4-Target Labels
    # =========================================================================
    box(ax, 0.012, 0.165, 0.205, 0.665, fc=SLATE_BG, ec=BLUE, lw=1.3, rad=0.010, zorder=1)
    pill(ax, 0.020, 0.792, 0.189, 0.030, "B. BOL-Free Blind Inputs", fc=BLUE, fs=8.3)

    box(ax, 0.022, 0.610, 0.185, 0.168, fc="white", ec=BORDER, lw=0.95, rad=0.008, zorder=2)
    ax.text(0.1145, 0.760, "Arbitrary-Entry Window", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        0.1145, 0.684,
        "• $W \\in \\{5, 10, 15, 20\\}$ consec. cycles\n"
        "• Zero BOL lookback, zero cycle ID\n"
        "• Fixed 32-pt grid on partial chg/dch:\n"
        "   $u = Q / Q_{\\mathrm{nom}} \\in [0.15, 0.55]$\n"
        "• Covariates $\\mathbf{c}_w = (\\log Q_{\\mathrm{nom}}, V_{\\min}, V_{\\max}, W/20)$",
        ha="center", va="center", fontsize=6.6, color="#1E293B", linespacing=1.34, zorder=4,
    )

    box(ax, 0.022, 0.425, 0.185, 0.162, fc=BLUE_BG, ec=BLUE, lw=0.95, rad=0.008, zorder=2)
    ax.text(0.1145, 0.570, "Dual Representations", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE, zorder=4)
    ax.text(
        0.1145, 0.495,
        "1. Sequence $\\mathbf{X}_w \\in \\mathbb{R}^{W \\times 32 \\times 12}$\n"
        "   8 base ($v_{\\mathrm{norm}}, dv/ds_{\\mathrm{grid}}, i_c, t, m_t$)\n"
        "   + 4 within-window deltas vs. cycle 0\n"
        "2. Tabular $\\mathbf{x}_{\\mathrm{tab}} \\in \\mathbb{R}^{76}$\n"
        "   48 moments + 16 temporal + 8 half + $\\mathbf{c}_w$",
        ha="center", va="center", fontsize=6.85, color="#1E293B", linespacing=1.30, zorder=4,
    )

    box(ax, 0.022, 0.180, 0.185, 0.222, fc="#F8FAFC", ec=TEAL, lw=1.0, rad=0.008, zorder=2)
    ax.text(0.1145, 0.384, "4 Coupled Targets (HWM)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL, zorder=4)
    ax.text(
        0.1145, 0.278,
        "Charge-separated high-water-mark\n"
        "energy integration ($E_{\\mathrm{seg}}$):\n"
        "1. $\\mathrm{SOH}_Q = Q_{\\max} / Q_{\\mathrm{nom}}$\n"
        "2. $\\mathrm{SOH}_E^{\\mathrm{mid}} = E_{\\mathrm{seg}} / (Q_{\\mathrm{nom}} V_{\\mathrm{mid}})$\n"
        "3. $\\Delta\\mathrm{SOH}_{50} = \\mathrm{SOH}_Q(t) - \\mathrm{SOH}_Q(t+50)$\n"
        "    with availability mask $M_{\\mathrm{vel}} \\in \\{0,1\\}$\n"
        "4. $y_4 = \\log(1 + \\mathrm{RUL}_t)$",
        ha="center", va="center", fontsize=6.75, color="#1E293B", linespacing=1.28, zorder=4,
    )

    arrow(ax, 0.1145, 0.610, 0.1145, 0.589, color=BLUE, lw=1.2)

    # =========================================================================
    # STAGE 2 (Center-Left): Backbones & Controlled 2x2 Scale Factorial
    # =========================================================================
    box(ax, 0.236, 0.165, 0.274, 0.665, fc=SLATE_BG, ec=TEAL, lw=1.3, rad=0.010, zorder=1)
    pill(ax, 0.244, 0.792, 0.258, 0.030, "C. Backbones & 2x2 Scale Factorial", fc=TEAL, fs=8.3)

    # Top block: Frozen GBDT + 2x2 Scale Factorial
    box(ax, 0.246, 0.455, 0.254, 0.323, fc="white", ec=TEAL, lw=1.05, rad=0.008, zorder=2)
    ax.text(0.373, 0.761, "Tabular Branch: Frozen Point Anchors", ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL, zorder=4)
    ax.text(
        0.373, 0.728,
        "LGBM (Huber) & XGB (Pseudo-Huber) on $\\mathbf{x}_{\\mathrm{tab}}$\n"
        "Identical frozen $\\hat{\\mu}$ shared across 4 scale heads (3-fold unit-OOF):",
        ha="center", va="center", fontsize=6.75, color=SLATE, linespacing=1.22, zorder=4,
    )

    # 2x2 mini matrix inside box
    m_x0, m_y0, cw, ch = 0.255, 0.468, 0.114, 0.100
    # Headers
    ax.text(m_x0 + cw / 2, m_y0 + 2 * ch + 0.022, "LogAbs MSE", ha="center", va="center", fontsize=7.0, fontweight="bold", color=SLATE, zorder=4)
    ax.text(m_x0 + 1.5 * cw + 0.008, m_y0 + 2 * ch + 0.022, "Gaussian NLL", ha="center", va="center", fontsize=7.0, fontweight="bold", color=TEAL, zorder=4)

    cells_2x2 = [
        (m_x0, m_y0 + ch + 0.008, "#F1F5F9", "#475569", "Tree + LogAbs", "Baseline spread\n(exp + 0.635 corr.)"),
        (m_x0 + cw + 0.008, m_y0 + ch + 0.008, TEAL_BG, TEAL, "Tree + Fisher-NLL", "Const. curvature $h=2$\nLowest in-dist. W90/ES"),
        (m_x0, m_y0, "#F5F3FF", PURPLE, "MLP + LogAbs", "4th factorial cell\n(17.2k-param MLP)"),
        (m_x0 + cw + 0.008, m_y0, AMBER_BG, AMBER, "MLP + Gauss-NLL", "NeuralScale (17.2k)\nLifts SNL +20.7–29.3 pp"),
    ]
    for cx, cy, cbg, cec, ctitle, cdesc in cells_2x2:
        box(ax, cx, cy, cw, ch, fc=cbg, ec=cec, lw=0.95, rad=0.006, zorder=3)
        ax.text(cx + cw / 2, cy + ch * 0.72, ctitle, ha="center", va="center", fontsize=6.9, fontweight="bold", color=cec, zorder=4)
        ax.text(cx + cw / 2, cy + ch * 0.30, cdesc, ha="center", va="center", fontsize=6.3, color="#1E293B", linespacing=1.18, zorder=4)

    # Bottom block: Neural Sequence & Tabular Comparators
    box(ax, 0.246, 0.180, 0.254, 0.255, fc=PURPLE_BG, ec=PURPLE, lw=1.05, rad=0.008, zorder=2)
    ax.text(0.373, 0.417, "Neural Comparators (IEEE FP32)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PURPLE, zorder=4)
    ax.text(
        0.373, 0.357,
        "Shared LocalCurveEncoder (3 dilated DS-Conv1d, RF=35)\n"
        "+ Static FiLM + Temporal Summary Residual",
        ha="center", va="center", fontsize=6.7, color=SLATE, linespacing=1.24, zorder=4,
    )
    seq_models = [
        (0.255, 0.255, 0.115, 0.056, "GatedDeltaNet", "6-head delta rule (230k)\nLowest Macro LOLO"),
        (0.376, 0.255, 0.115, 0.056, "BiGRU (2-layer)", "285k params\nLowest Micro RUL"),
        (0.255, 0.190, 0.115, 0.056, "Transformer", "2-layer pre-LN (351k)\nRel. pos. encoding"),
        (0.376, 0.190, 0.115, 0.056, "ResMLP (76-d)", "Tabular NN (203k)\nShared heads"),
    ]
    for sx, sy, sw, sh, stitle, sdesc in seq_models:
        box(ax, sx, sy, sw, sh, fc="white", ec=PURPLE, lw=0.85, rad=0.006, zorder=3)
        ax.text(sx + sw / 2, sy + sh * 0.70, stitle, ha="center", va="center", fontsize=6.9, fontweight="bold", color=PURPLE, zorder=4)
        ax.text(sx + sw / 2, sy + sh * 0.27, sdesc, ha="center", va="center", fontsize=6.15, color="#1E293B", linespacing=1.12, zorder=4)

    # Arrows Stage 1 -> Stage 2
    arrow(ax, 0.209, 0.535, 0.244, 0.615, color=TEAL, lw=1.35)
    arrow(ax, 0.209, 0.475, 0.244, 0.340, color=PURPLE, lw=1.35)

    # =========================================================================
    # STAGE 3 (Center-Right): Mask-Aware Marginal-Rank Calibration & OOD Gate
    # =========================================================================
    box(ax, 0.529, 0.165, 0.244, 0.665, fc=SLATE_BG, ec=AMBER, lw=1.3, rad=0.010, zorder=1)
    pill(ax, 0.537, 0.792, 0.228, 0.030, "D. Conformal Calibration & Gates", fc=AMBER, fs=8.2)

    # Standardized residuals & Unit-Weighted Empirical Margins
    box(ax, 0.539, 0.585, 0.224, 0.193, fc="white", ec=AMBER, lw=1.0, rad=0.008, zorder=2)
    ax.text(0.651, 0.761, "Unit-Weighted Marginal CDFs", ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER, zorder=4)
    ax.text(
        0.651, 0.672,
        "OOF residuals $e_{ij} = (y_{ij}-\\hat{\\mu}_{ij})/\\hat{\\sigma}_{ij}$\n"
        "• Inverse unit weights $w_{ij} = 1 / n_{u(i),j}$\n"
        "• Shared right cap $p_{\\mathrm{cap}} = N_{\\mathrm{val}}/(N_{\\mathrm{val}}+1)$\n"
        "• Monotone right tail ($s_{\\mathrm{tail}} = x_{\\max}$)\n"
        "• Mask-aware copula-diagonal score:\n"
        "   $S_i = \\max_{j \\in \\mathcal{J}_i}\\, \\hat{F}_j(|e_{ij}|)$ on $\\mathcal{D}_{\\mathrm{cal\\_cp}}$",
        ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.28, zorder=4,
    )

    # Finite-sample quantile & comparator set
    box(ax, 0.539, 0.415, 0.224, 0.152, fc=AMBER_BG, ec=AMBER, lw=1.0, rad=0.008, zorder=2)
    ax.text(0.651, 0.550, "Finite-Sample Order Statistic", ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER, zorder=4)
    ax.text(
        0.651, 0.478,
        "$q_{1-\\alpha} = S_{(\\lceil (n_{\\mathrm{cal}}+1)(1-\\alpha)\\rceil)}$  ($\\alpha=0.10$)\n"
        "Obs.-projection guarantee $\\geq 1-\\alpha$ (Thm. 1)\n"
        "Benchmarked vs.: Marginal, Bonferroni,\n"
        "MaxAbsNorm, Homosced., GE, RobE, CG",
        ha="center", va="center", fontsize=6.65, color="#1E293B", linespacing=1.27, zorder=4,
    )

    # Two-layer OOD & Abstention Gate
    box(ax, 0.539, 0.180, 0.224, 0.216, fc=CRIMSON_BG, ec=CRIMSON, lw=1.05, rad=0.008, zorder=2)
    ax.text(0.651, 0.379, "Two-Layer Shift & Abstention Gate", ha="center", va="center", fontsize=7.7, fontweight="bold", color=CRIMSON, zorder=4)
    ax.text(
        0.651, 0.278,
        "1. Cohort-Registry Gate (Deterministic):\n"
        "   If $\\ell \\notin \\mathcal{L}_{\\mathrm{reg}}$ or $n_{\\mathrm{cal},\\ell} < 9 \\Rightarrow [-\\infty,+\\infty]^4$\n"
        "   Triggers few-shot recal. ($n_{\\mathrm{cal}} \\in [9, 39]$)\n"
        "2. Covariate-Only OOD Gate (Label-Free):\n"
        "   Ledoit–Wolf Mahalanobis & 10-NN on\n"
        "   train-standardized $\\mathbf{x}_{\\mathrm{tab}}$ ($\\tau_{95}$ on $\\mathcal{D}_{\\mathrm{cal\\_cp}}$)",
        ha="center", va="center", fontsize=6.6, color="#1E293B", linespacing=1.26, zorder=4,
    )

    # Arrows Stage 2 -> Stage 3 & internal Stage 3 (routed cleanly through gutter)
    arrow(ax, 0.502, 0.655, 0.537, 0.695, color=TEAL, lw=1.35)
    ax.plot([0.502, 0.519, 0.519], [0.320, 0.320, 0.640], color=PURPLE, lw=1.25, zorder=5)
    arrow(ax, 0.519, 0.640, 0.537, 0.640, color=PURPLE, lw=1.25)
    arrow(ax, 0.651, 0.585, 0.651, 0.569, color=AMBER, lw=1.2)
    arrow(ax, 0.651, 0.415, 0.651, 0.398, color=CRIMSON, lw=1.2)

    # =========================================================================
    # STAGE 4 (Right): 4D Prediction Intervals & Reliability Screening Action
    # =========================================================================
    box(ax, 0.792, 0.165, 0.196, 0.665, fc=SLATE_BG, ec=NAVY, lw=1.3, rad=0.010, zorder=1)
    pill(ax, 0.800, 0.792, 0.180, 0.030, "E. 4D Regions & Screening", fc=NAVY, fs=8.2)

    box(ax, 0.802, 0.530, 0.176, 0.248, fc="white", ec=NAVY, lw=1.0, rad=0.008, zorder=2)
    ax.text(0.890, 0.760, "Simultaneous 4D Intervals", ha="center", va="center", fontsize=7.8, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        0.890, 0.640,
        "$[L_{ij}, U_{ij}] = \\hat{\\mu}_{ij} \\pm \\hat{\\sigma}_{ij}\\hat{F}_j^{-1}(q_{1-\\alpha})$\n\n"
        "• $\\mathrm{SOH}_Q \\in [L_Q, U_Q]$\n"
        "• $\\mathrm{SOH}_E^{\\mathrm{mid}} \\in [L_E, U_E]$\n"
        "• $\\Delta\\mathrm{SOH}_{50} \\in [L_{\\Delta}, U_{\\Delta}]$\n"
        "• $\\mathrm{RUL} \\in [\\mathrm{expm1}(L_4)_+, \\mathrm{expm1}(U_4)]$",
        ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.30, zorder=4,
    )

    box(ax, 0.802, 0.310, 0.176, 0.200, fc="#ECFDF5", ec=TEAL, lw=1.0, rad=0.008, zorder=2)
    ax.text(0.890, 0.492, "Screening Decision Rule", ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEAL, zorder=4)
    ax.text(
        0.890, 0.400,
        "Auto-Pass Healthy iff Gate Passes\n"
        "AND Lower Bounds Clear:\n"
        "$L_Q \\geq 0.85,\\; L_E \\geq 0.85,$\n"
        "$\\mathrm{expm1}(L_4)_+ \\geq 150$ cyc\n\n"
        "Else $\\rightarrow$ Manual Bench Check",
        ha="center", va="center", fontsize=6.65, color="#1E293B", linespacing=1.25, zorder=4,
    )

    box(ax, 0.802, 0.180, 0.176, 0.112, fc=BLUE_BG, ec=BLUE, lw=0.95, rad=0.008, zorder=2)
    ax.text(0.890, 0.274, "Zero-Retrain Recovery", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE, zorder=4)
    ax.text(
        0.890, 0.222,
        "Onboard $n_{\\mathrm{cal}} \\in \\{9,12,20,39\\}$\n"
        "target cells $\\rightarrow$ update $q_{1-\\alpha}$\n"
        "only (weights & $\\hat{F}_j$ frozen)",
        ha="center", va="center", fontsize=6.55, color="#1E293B", linespacing=1.22, zorder=4,
    )

    arrow(ax, 0.765, 0.490, 0.800, 0.620, color=NAVY, lw=1.35)
    arrow(ax, 0.765, 0.290, 0.800, 0.390, color=CRIMSON, lw=1.25)
    arrow(ax, 0.890, 0.530, 0.890, 0.512, color=TEAL, lw=1.2)
    arrow(ax, 0.765, 0.235, 0.800, 0.235, color=BLUE, lw=1.15, ls="--")

    # =========================================================================
    # BOTTOM STRIP: Four Progressive Evaluation Regimes
    # =========================================================================
    box(ax, 0.012, 0.015, 0.976, 0.128, fc="#F8FAFC", ec=SLATE, lw=1.2, rad=0.010, zorder=1)
    pill(ax, 0.022, 0.106, 0.290, 0.028, "F. Four Progressive Deployment Regimes", fc=SLATE, fs=8.2)
    ax.text(
        0.978, 0.120,
        "752 catalogued cells (721 eligible at $W\\geq 5$, 477,945 retained cycles)   |   880 configuration fits + 275 external runs",
        ha="right", va="center", fontsize=7.5, color=SLATE, style="italic", zorder=4,
    )

    regimes = [
        (0.024, 0.220, BLUE_BG, BLUE, "Regime 1: 6-Lab Cell CV",
         "626 cells, 5 folds $\\times$ 5 seeds\nExchangeable cells (outer_cell)"),
        (0.264, 0.230, TEAL_BG, TEAL, "Regime 2: 4-Lab Protocol Holdout",
         "160 verified groups ($n_{\\mathrm{cal}}=46$/fold)\nUnseen charge/dch schedules"),
        (0.514, 0.220, AMBER_BG, AMBER, "Regime 3: 6-Lab 5-Seed LOLO",
         "330 fits (5 seeds $\\times$ 6 labs)\nWhole-laboratory transfer"),
        (0.754, 0.224, CRIMSON_BG, CRIMSON, "Regime 4: External + Recalibration",
         "MICH (40) + XJTU (47 FullDOD / 8 Sat.)\nOOD gating & few-shot $q_{1-\\alpha}$"),
    ]
    for rx, rw, rbg, rec, rtitle, rdesc in regimes:
        box(ax, rx, 0.026, rw, 0.070, fc=rbg, ec=rec, lw=1.0, rad=0.008, zorder=3)
        ax.text(rx + rw / 2, 0.079, rtitle, ha="center", va="center", fontsize=7.7, fontweight="bold", color=rec, zorder=4)
        ax.text(rx + rw / 2, 0.047, rdesc, ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.22, zorder=4)

    for xa, xb in ((0.246, 0.262), (0.496, 0.512), (0.736, 0.752)):
        arrow(ax, xa, 0.061, xb, 0.061, color=SLATE, lw=1.2)

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    for ext in ("pdf", "svg", "png"):
        out = FIG_DIR / f"fig1_framework.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved {out}", flush=True)
    plt.close(fig)

    shutil.copy2(FIG_DIR / "fig1_framework.pdf", SUB_FIG_DIR / "fig1_framework.pdf")
    print(f"Copied -> {SUB_FIG_DIR / 'fig1_framework.pdf'}", flush=True)


if __name__ == "__main__":
    make_fig1()
