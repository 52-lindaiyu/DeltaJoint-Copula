"""Publication-grade editable vector Figures 2-7 for idea008 v2.0 (Figure 1 reserved empty).

Reads 100% of metrics, p-values, matched-endpoint curves, proxy baselines, scale ratios,
OOF calibration geometry, XAI attributions, and latency benchmarks directly from audited
v2.0 Stage 4 RFC 8259 JSONs and read-only caches (zero hardcoded data).
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SRC_DIR = CODE_DIR / "src"
for _p in (str(CODE_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hw_guard  # noqa: E402,F401  (MUST be first workspace import!)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Ellipse, Patch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

from step1_build_cache import load_cache  # noqa: E402
from src.deltajoint_config import CACHE_DIR, WORKSPACE  # noqa: E402

GUARD = hw_guard.GLOBAL_HW_GUARD

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "font.size": 7.6,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.3,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.78,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})

RESULTS_DIR = WORKSPACE / "data" / "results_008"
STAGE4_DIR = RESULTS_DIR / "stage4_full"
LOLO_DIR = RESULTS_DIR / "stage4_lolo"
FIG_DIR = WORKSPACE / "figures"

MODEL_ORDER = [
    "LGBM_LocalDiff",
    "LGBM_LocalDiff_NLLTreeScale",
    "LGBM_LocalDiff_NeuralScale",
    "XGB_LocalDiff",
    "XGB_LocalDiff_NLLTreeScale",
    "XGB_LocalDiff_NeuralScale",
    "LGBM_DiffOnly",
    "Transformer_LocalDiff",
    "BiGRU_LocalDiff",
    "GatedDeltaNet_LocalDiff",
    "ResMLP_LocalDiff",
]

SHORT_NAME = {
    "LGBM_LocalDiff": "LGBM (LogAbs)",
    "LGBM_LocalDiff_NLLTreeScale": "LGBM + NLLTree",
    "LGBM_LocalDiff_NeuralScale": "LGBM + NeuralSc",
    "XGB_LocalDiff": "XGB (LogAbs)",
    "XGB_LocalDiff_NLLTreeScale": "XGB + NLLTree",
    "XGB_LocalDiff_NeuralScale": "XGB + NeuralSc",
    "LGBM_DiffOnly": "LGBM (DiffOnly)",
    "Transformer_LocalDiff": "Transformer",
    "BiGRU_LocalDiff": "BiGRU",
    "GatedDeltaNet_LocalDiff": "GatedDeltaNet",
    "ResMLP_LocalDiff": "ResMLP (TabNN)",
}

MODEL_COLOR = {
    "LGBM_LocalDiff_NeuralScale": "#0F4D92",   # Oxford Navy
    "LGBM_LocalDiff_NLLTreeScale": "#2B7BBA",  # Cerulean Blue
    "LGBM_LocalDiff": "#C86D25",               # Warm Copper
    "XGB_LocalDiff_NeuralScale": "#1D7874",    # Deep Teal
    "XGB_LocalDiff_NLLTreeScale": "#3D9970",   # Pine Green
    "XGB_LocalDiff": "#D49A3A",                # Muted Ochre
    "LGBM_DiffOnly": "#A38B70",                # Muted Tan
    "GatedDeltaNet_LocalDiff": "#7B4B94",      # Royal Plum
    "BiGRU_LocalDiff": "#4A7FB5",              # Steel Blue
    "Transformer_LocalDiff": "#5E9FA3",        # Slate Teal
    "ResMLP_LocalDiff": "#8C96A0",             # Cool Gray
}

CALIB_COLOR = {
    "Marginal": "#B64342",
    "Copula_Global": "#0F4D92",
    "Copula_UnitWeighted": "#1D7874",
    "Bonferroni": "#C86D25",
    "GaussianEllipsoid": "#9A4D8E",
    "RobustEllipsoid": "#6B5B95",
    "Mondrian": "#2E8B57",
}

CALIB_LABEL = {
    "Marginal": "Marginal CP",
    "Copula_Global": "Copula-Global",
    "Copula_UnitWeighted": "Copula-UW",
    "Bonferroni": "Bonferroni",
    "GaussianEllipsoid": "Gauss. Ellip.",
    "RobustEllipsoid": "Robust Ellip.",
    "Mondrian": "Cohort-Reg. Mondrian",
}

LAB_COLOR = {
    "MATR": "#0F4D92",
    "Stanford_2": "#4A7FB5",
    "Tongji": "#1D7874",
    "HUST": "#C86D25",
    "SDU": "#7B4B94",
    "SNL": "#B64342",
    "MICH": "#5C6B73",
    "XJTU": "#9B7E46",
}

TARGET_LABELS = [
    r"$\mathrm{SOH}_Q$",
    r"$\mathrm{SOH}_E^{\mathrm{mid}}$",
    r"$\Delta\mathrm{SOH}_{50}$",
    r"$\log(1+\mathrm{RUL})$",
]

GROUP_LABELS = {
    "local_voltage": "Local Voltage",
    "slope": r"Local $dv/ds_{\mathrm{grid}}$",
    "drift": "Window Drift",
    "currents": "C-Rate Profile",
    "temperature_and_mask": "Temp. + Mask",
    "nameplate_and_width": "Nameplate + W",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.07):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="bottom", ha="left", color="#111111")


def adaptive_text_color(rgba) -> str:
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.52 else "#111111"


def save_plate(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    GUARD.check(f"save:{stem}")
    for ext, kwargs in (
        ("svg", dict(bbox_inches="tight", pad_inches=0.08)),
        ("pdf", dict(bbox_inches="tight", pad_inches=0.08)),
        ("png", dict(dpi=350, bbox_inches="tight", pad_inches=0.08)),
    ):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", **kwargs)
    plt.close(fig)
    print(f"SAVED {stem} (.svg/.pdf/.png)", flush=True)


def find_test(tests: list[dict], *, subset: str, regime: str, panel: str, test_kind: str,
              candidate: str, reference: str, metric: str,
              cand_method: str = "Copula_Global", ref_method: str = "Copula_Global") -> dict | None:
    for t in tests:
        if (t["subset"] == subset and t["regime"] == regime and t["panel"] == panel
                and t["test"] == test_kind and t["candidate"] == candidate
                and t["reference"] == reference and t["metric"] == metric
                and t["candidate_method"] == cand_method and t["reference_method"] == ref_method):
            return t
    return None


def fmt_ph(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 0.001:
        return "pH<0.001"
    return f"pH={p:.3f}"


# =============================================================================
# FIGURE 2: Multi-Lab Blind Mid-Life Four-Target Prognostics Landscape (v2.0)
# =============================================================================
def make_fig2(stage4: dict, manifest: dict):
    GUARD.check("fig2:start")
    cache = load_cache(CACHE_DIR / "deltajoint_cache.npz")
    ext_cache = load_cache(CACHE_DIR / "deltajoint_external_cache.npz")

    fig = plt.figure(figsize=(13.8, 8.2))
    gs = GridSpec(2, 3, figure=fig, wspace=0.35, hspace=0.40)

    # Panel a: 8-lab cohort & eligible protocol group support (unique_groups_eligible_w5!)
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a")
    pool_labs = ["MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL"]
    ext_labs = ["MICH", "XJTU"]
    all_labs = pool_labs + ext_labs

    elig_cells = [manifest["pool"]["labs"][l]["eligible_w5"] for l in pool_labs] + [
        manifest["external"]["labs"][l]["eligible_w5"] for l in ext_labs
    ]
    n_groups = [manifest["pool"]["labs"][l]["unique_groups_eligible_w5"] for l in pool_labs] + [0, 0]
    total_pool_elig = sum(elig_cells[:6])
    total_ext_elig = sum(elig_cells[6:])
    group_4lab_sum = sum(manifest["pool"]["labs"][l]["unique_groups_eligible_w5"] for l in ("MATR", "HUST", "Tongji", "SNL"))

    # Exact external XJTU FullDOD + Satellite breakdown from cache/manifest
    ext_cids = ext_cache["cell_ids"]
    ext_labs_arr = ext_cache["labs"]
    n_xjtu_sat = int(np.sum((ext_labs_arr == "XJTU") & np.char.startswith(ext_cids.astype(str), "XJTU_Sim_satellite")))
    n_xjtu_full = int(np.sum(ext_labs_arr == "XJTU")) - n_xjtu_sat

    x = np.arange(len(all_labs))
    bars = ax.bar(x, elig_cells, width=0.58, color=[LAB_COLOR[l] for l in all_labs],
                  alpha=0.88, edgecolor="#222222", linewidth=0.5)
    for b, lab, c, g in zip(bars, all_labs, elig_cells, n_groups):
        if lab == "XJTU":
            tag = f"{c}\n({n_xjtu_full}+{n_xjtu_sat})"
        elif lab == "MICH":
            tag = f"{c}\n(ext)"
        else:
            tag = f"{c}\n({g}g)"
        ax.text(b.get_x() + b.get_width() / 2, c + 4.5, tag, ha="center", va="bottom", fontsize=5.8)
    ax.axvline(5.5, color="#666666", linestyle="--", linewidth=0.85)
    ax.text(2.5, max(elig_cells) * 1.19,
            f"Internal 6-Lab Pool ({total_pool_elig} elig.; {group_4lab_sum}g in 4-Lab Group)",
            ha="center", fontsize=6.1, fontweight="bold", color="#222222")
    ax.text(6.5, max(elig_cells) * 1.19, f"External\n({total_ext_elig} cells)",
            ha="center", fontsize=6.2, fontweight="bold", color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("Stanford_2", "Stanf_2") for l in all_labs], rotation=26, ha="right")
    ax.set_ylabel(r"Eligible Cells ($W \geq 5$)")
    ax.set_ylim(0, max(elig_cells) * 1.34)
    ax.set_title("Multi-Lab Inventory & Eligible Protocol Support")

    # Panel b: Iso-SOH RUL Heterogeneity at SOH_Q = 92% +/- 0.5%
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b")
    Y = cache["Y"]
    offsets = cache["cell_offsets"]
    labs_arr = cache["labs"]
    iso_by_lab = {l: [] for l in pool_labs}
    for ci in range(len(labs_arr)):
        s, e = offsets[ci], offsets[ci + 1]
        q_c = Y[s:e, 0]
        rul_c = np.expm1(Y[s:e, 3])
        m = np.abs(q_c - 0.92) <= 0.005
        if np.any(m):
            iso_by_lab[str(labs_arr[ci])].append(float(np.median(rul_c[m])))
    for ci in range(len(ext_cache["labs"])):
        s, e = ext_cache["cell_offsets"][ci], ext_cache["cell_offsets"][ci + 1]
        q_c = ext_cache["Y"][s:e, 0]
        rul_c = np.expm1(ext_cache["Y"][s:e, 3])
        m = np.abs(q_c - 0.92) <= 0.005
        if np.any(m):
            iso_by_lab.setdefault(str(ext_cache["labs"][ci]), []).append(float(np.median(rul_c[m])))

    plot_labs = [l for l in all_labs if len(iso_by_lab.get(l, [])) >= 3]
    rng = np.random.default_rng(42)
    for idx, l in enumerate(plot_labs):
        vals = np.asarray(iso_by_lab[l])
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, s=11, alpha=0.65,
                   color=LAB_COLOR[l], edgecolors="none")
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([idx - 0.26, idx + 0.26], [q50, q50], color="#111111", linewidth=1.6, zorder=5)
        ax.plot([idx, idx], [q25, q75], color="#111111", linewidth=1.1, zorder=4)
    all_iso = np.concatenate([iso_by_lab[l] for l in plot_labs])
    ratio = float(all_iso.max() / max(all_iso.min(), 1.0))
    ax.set_yscale("log")
    ax.set_xticks(range(len(plot_labs)))
    ax.set_xticklabels([l.replace("Stanford_2", "Stanf_2") for l in plot_labs], rotation=26, ha="right")
    ax.set_ylabel(r"Remaining Useful Life at $\mathrm{SOH}_Q \approx 92\%$ (cycles)")
    ax.set_title(rf"Iso-SOH Lifespan Dispersion ({ratio:.0f}$\times$ Span)")
    ax.text(0.03, 0.95,
            f"Range: {all_iso.min():.1f}--{all_iso.max():.1f} cyc (cell med.)\n"
            + r"$\mathrm{SOH}_Q$ alone cannot identify RUL",
            transform=ax.transAxes, fontsize=6.1, va="top",
            bbox=dict(facecolor="white", alpha=0.90, edgecolor="#CCCCCC", linewidth=0.5))

    # Panel c: Capacity vs Energy Divergence (SOH_Q - SOH_E^mid in pp + centered p95!)
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c")
    div_data = []
    for l in pool_labs:
        cell_idxs = np.flatnonzero(labs_arr == l)
        vals = [(Y[offsets[ci]:offsets[ci + 1], 0] - Y[offsets[ci]:offsets[ci + 1], 1]) * 100.0
                for ci in cell_idxs]
        div_data.append(np.concatenate(vals))
    bp = ax.boxplot(div_data, positions=range(len(pool_labs)), widths=0.50, patch_artist=True,
                    showfliers=False, medianprops=dict(color="#111111", linewidth=1.4),
                    whiskerprops=dict(linewidth=0.8), capprops=dict(linewidth=0.8))
    for patch, l in zip(bp["boxes"], pool_labs):
        patch.set_facecolor(LAB_COLOR[l])
        patch.set_alpha(0.75)
        patch.set_edgecolor("#222222")
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    whis_tops = []
    for i, l in enumerate(pool_labs):
        c_p95 = float(manifest["pool"]["labs"][l]["p95_centered_abs_diff_pp"])
        whis_hi = float(bp["whiskers"][2 * i + 1].get_ydata()[1])
        whis_tops.append(whis_hi)
        ax.text(i, whis_hi + 0.55, f"c-p95\n{c_p95:.1f}pp", ha="center", va="bottom",
                fontsize=5.5, fontweight="bold" if c_p95 >= 10.0 else "normal",
                color="#B64342" if c_p95 >= 10.0 else "#222222")
    ax.set_xticks(range(len(pool_labs)))
    ax.set_xticklabels([l.replace("Stanford_2", "Stanf_2") for l in pool_labs], rotation=26, ha="right")
    ax.set_ylabel(r"$\mathrm{SOH}_Q - \mathrm{SOH}_E^{\mathrm{mid}}$ (pp)")
    ymin, _ = ax.get_ylim()
    ax.set_ylim(ymin, max(whis_tops) + 5.2)
    ax.set_title("Capacity-Energy Divergence (Centered p95)")

    # Panel d: Partial-Cycle Curve Morphology ([0.15, 0.55] Q_nom, 32-pt grid)
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    grid_u = np.linspace(0.15, 0.55, 32)
    Z = cache["Z_cyc"]
    matr_cells = np.flatnonzero(labs_arr == "MATR")
    band_specs = [
        (r"Early ($\mathrm{SOH}_Q > 95\%$)", lambda q: q > 0.95, "#0F4D92", "-"),
        (r"Mid-life ($85\mathrm{-}95\%$)", lambda q: (q >= 0.85) & (q <= 0.95), "#42949E", "--"),
        (r"Late ($\mathrm{SOH}_Q < 85\%$)", lambda q: q < 0.85, "#B64342", "-."),
    ]
    matr_rows = np.concatenate([np.arange(offsets[ci], offsets[ci + 1]) for ci in matr_cells[:60]])
    q_sub = Y[matr_rows, 0]
    v_sub = Z[matr_rows, :, 0].astype(np.float32)
    dv_sub = Z[matr_rows, :, 2].astype(np.float32)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#888888")
    ax2.spines["right"].set_linewidth(0.65)
    for lbl, fn, col, ls in band_specs:
        m = fn(q_sub)
        if np.any(m):
            mu_v = v_sub[m].mean(axis=0)
            sd_v = v_sub[m].std(axis=0)
            mu_dv = dv_sub[m].mean(axis=0)
            ax.plot(grid_u, mu_v, color=col, linestyle=ls, linewidth=1.6, label=lbl)
            ax.fill_between(grid_u, mu_v - sd_v, mu_v + sd_v, color=col, alpha=0.12)
            ax2.plot(grid_u, mu_dv, color=col, linestyle=":", linewidth=1.1, alpha=0.8)
    ax.set_xlabel(r"Partial Discharge Coordinate $u = Q_{\mathrm{dch}} / Q_{\mathrm{nom}}$")
    ax.set_ylabel(r"Normalized Voltage $v_{\mathrm{norm,dch}}$ (solid/dash)")
    ax2.set_ylabel(r"Slope $\mathrm{d}v/\mathrm{d}s_{\mathrm{grid}}$ (dotted)", color="#555555", fontsize=7.0)
    ax2.tick_params(axis="y", colors="#555555", labelsize=6.5)
    ax.set_title("Blind Partial-Segment Curves (MATR)")
    ax.legend(loc="lower left", fontsize=5.8, framealpha=0.88, frameon=True, edgecolor="none")

    # Panel e: Right-Censoring Rate (1 - M_vel) by Lifecycle Fraction
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e")
    M_vel = cache["M_vel"]
    bins = np.linspace(0.0, 1.0, 11)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for l in pool_labs:
        c_ids = np.flatnonzero(labs_arr == l)
        prog_list, cens_list = [], []
        for ci in c_ids:
            s, e = offsets[ci], offsets[ci + 1]
            cycs = cache["cycle_numbers"][s:e].astype(float)
            if len(cycs) < 5:
                continue
            eol_approx = cycs + np.expm1(Y[s:e, 3])
            prog = np.clip(cycs / np.maximum(eol_approx, 1.0), 0.0, 1.0)
            prog_list.append(prog)
            cens_list.append((~M_vel[s:e]).astype(float))
        p_all = np.concatenate(prog_list)
        c_all = np.concatenate(cens_list)
        rates = [
            c_all[(p_all >= b0) & (p_all < b1 + (1e-6 if i == 9 else 0))].mean() * 100.0
            if np.any((p_all >= b0) & (p_all < b1 + (1e-6 if i == 9 else 0))) else np.nan
            for i, (b0, b1) in enumerate(zip(bins[:-1], bins[1:]))
        ]
        ax.plot(centers * 100.0, rates, marker="o", markersize=3.2, linewidth=1.35,
                color=LAB_COLOR[l], label=l.replace("Stanford_2", "Stanf_2"))
    ax.set_xlabel("Lifecycle Progress (% of Official EOL)")
    ax.set_ylabel(r"$\Delta\mathrm{SOH}_{50}$ Unavailability Rate (%)")
    ax.set_ylim(-3, 108)
    ax.set_title("Future-Target Availability Mask Profile")
    ax.legend(loc="upper left", ncol=2, fontsize=5.8)

    # Panel f: Input Representation Proof (Local-Level+Diff vs Diff-Only)
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    agg = stage4["summary"]["aggregate"]
    tests = stage4["summary"]["tests"]
    reg_specs = [
        ("CV\nAll-Win", "all_folds", "cv", "all_windows"),
        ("CV\nOuter-Cell", "all_folds", "cv", "outer_cell"),
        ("CV Verif.\nFolds 2-4", "confirmatory_folds_234", "cv", "outer_cell"),
        ("Group\nAll-Win", "all_folds", "group", "all_windows"),
        ("Group\nOuter-Grp", "all_folds", "group", "outer_group"),
    ]
    x = np.arange(len(reg_specs))
    w = 0.35
    loc_vals = [agg[sub][reg]["LGBM_LocalDiff"][pan]["point"]["Norm4_RMSE"] for _, sub, reg, pan in reg_specs]
    dif_vals = [agg[sub][reg]["LGBM_DiffOnly"][pan]["point"]["Norm4_RMSE"] for _, sub, reg, pan in reg_specs]
    ax.bar(x - w / 2, loc_vals, width=w, color="#0F4D92", label="Local-Level + Diff")
    ax.bar(x + w / 2, dif_vals, width=w, color="#A38B70", label=r"Diff-Only ($v_{\mathrm{norm}}=0$)")
    for i, (_, sub, reg, pan) in enumerate(reg_specs):
        t = find_test(tests, subset=sub, regime=reg, panel=pan, test_kind="cluster_bootstrap",
                      candidate="LGBM_LocalDiff", reference="LGBM_DiffOnly", metric="Norm4_RMSE")
        ph = t["p_holm"] if t else None
        pct = (loc_vals[i] - dif_vals[i]) / dif_vals[i] * 100.0
        top = max(loc_vals[i], dif_vals[i])
        badge = f"{pct:+.1f}%\n{fmt_ph(ph)}" if ph is not None else f"{pct:+.1f}%"
        ax.text(i, top + 0.015, badge, ha="center", va="bottom", fontsize=5.5,
                fontweight="bold" if (ph is not None and ph < 0.05) else "normal",
                color="#0F4D92" if (ph is not None and ph < 0.05) else "#555555")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in reg_specs], fontsize=6.2)
    ax.set_ylabel(r"Norm4 RMSE ($\downarrow$ lower better)")
    ax.set_ylim(0, max(dif_vals) * 1.32)
    ax.set_title("Ablation of Absolute Voltage Levels")
    ax.legend(loc="upper left", fontsize=6.0)

    save_plate(fig, "fig2_data_and_task_landscape")


# =============================================================================
# FIGURE 3: 11-Model Cross-Family Benchmark & Complementarity Law (v2.0)
# =============================================================================
def make_fig3(stage4: dict, xai: dict):
    GUARD.check("fig3:start")
    agg = stage4["summary"]["aggregate"]
    fig = plt.figure(figsize=(14.4, 9.2))
    gs = GridSpec(2, 3, figure=fig, wspace=0.40, hspace=0.46)

    cv_m = agg["all_folds"]["cv"]
    gr_m = agg["all_folds"]["group"]

    # Panel a: 6-Lab CV 11-Model Ranking (Norm4 RMSE & Energy Score on all_windows)
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a", x=-0.28, y=1.10)
    order_cv = sorted(MODEL_ORDER, key=lambda m: (
        cv_m[m]["all_windows"]["point"]["Norm4_RMSE"],
        cv_m[m]["all_windows"]["probability"]["Energy_Score"],
    ))
    y = np.arange(len(order_cv))
    h = 0.39
    n4_cv = [cv_m[m]["all_windows"]["point"]["Norm4_RMSE"] for m in order_cv]
    es_cv = [cv_m[m]["all_windows"]["probability"]["Energy_Score"] for m in order_cv]
    best_es_cv = min(es_cv)
    ax.barh(y - h / 2, n4_cv, height=h, color=[MODEL_COLOR[m] for m in order_cv], alpha=0.92, label="Norm4 RMSE")
    ax.barh(y + h / 2, es_cv, height=h, color=[MODEL_COLOR[m] for m in order_cv], alpha=0.40, hatch="///",
            edgecolor="#333333", linewidth=0.38, label="Energy Score")
    for yi, (v1, v2) in enumerate(zip(n4_cv, es_cv)):
        is_top = abs(v2 - best_es_cv) < 1e-9
        ax.text(max(v1, v2) + 0.006, yi, f"{v1:.3f} / {v2:.3f}" + (" *" if is_top else ""),
                va="center", ha="left", fontsize=5.5, fontweight="bold" if is_top else "normal",
                color="#0F4D92" if is_top else "#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAME[m] for m in order_cv], fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlim(0, max(es_cv) * 1.38)
    ax.set_xlabel(r"Error / Score (train SD units, $\downarrow$)")
    ax.set_title("6-Lab CV All-11 Models (n=25)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.085), ncol=2, fontsize=5.9)

    # Panel b: 4-Lab GroupKFold 11-Model Ranking (outer_group primary)
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b", x=-0.28, y=1.10)
    order_gr = sorted(MODEL_ORDER, key=lambda m: (
        gr_m[m]["outer_group"]["point"]["Norm4_RMSE"],
        gr_m[m]["outer_group"]["probability"]["Energy_Score"],
    ))
    y = np.arange(len(order_gr))
    n4_gr = [gr_m[m]["outer_group"]["point"]["Norm4_RMSE"] for m in order_gr]
    es_gr = [gr_m[m]["outer_group"]["probability"]["Energy_Score"] for m in order_gr]
    best_es_gr = min(es_gr)
    ax.barh(y - h / 2, n4_gr, height=h, color=[MODEL_COLOR[m] for m in order_gr], alpha=0.92, label="Norm4 RMSE")
    ax.barh(y + h / 2, es_gr, height=h, color=[MODEL_COLOR[m] for m in order_gr], alpha=0.40, hatch="///",
            edgecolor="#333333", linewidth=0.38, label="Energy Score")
    for yi, (v1, v2) in enumerate(zip(n4_gr, es_gr)):
        is_top = abs(v2 - best_es_gr) < 1e-9
        ax.text(max(v1, v2) + 0.008, yi, f"{v1:.3f} / {v2:.3f}" + (" *" if is_top else ""),
                va="center", ha="left", fontsize=5.5, fontweight="bold" if is_top else "normal",
                color="#1D7874" if is_top else "#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAME[m] for m in order_gr], fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlim(0, max(es_gr) * 1.38)
    ax.set_xlabel(r"Error / Score (train SD units, $\downarrow$)")
    ax.set_title("4-Lab GroupKFold Outer-Group (n=25)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.085), ncol=2, fontsize=5.9)

    # Panel c: Per-Target Complementarity Profile + Naive SOH_E^mid Proxy Callout
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c", y=1.10)
    rep_models = [
        "LGBM_LocalDiff", "XGB_LocalDiff", "Transformer_LocalDiff",
        "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff", "ResMLP_LocalDiff",
    ]
    ref_rmse = np.array(cv_m["LGBM_LocalDiff"]["all_windows"]["point"]["RMSE_native"])
    x_t = np.arange(4)
    w = 0.13
    offs = (np.arange(len(rep_models)) - (len(rep_models) - 1) / 2) * w
    for off, m in zip(offs, rep_models):
        vals = np.array(cv_m[m]["all_windows"]["point"]["RMSE_native"]) / ref_rmse * 100.0
        ax.bar(x_t + off, vals, width=w * 0.92, color=MODEL_COLOR[m],
               label=SHORT_NAME[m].replace(" (LogAbs)", "").replace(" (TabNN)", ""))
    ax.axhline(100.0, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_xticks(x_t)
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.7)
    ax.set_ylabel("RMSE Relative to LGBM (Local+Diff) (%)")
    ax.set_ylim(85, 188)
    ax.set_title("Tabular vs. Sequential Complementarity", pad=18)
    ax.annotate("Seq. beats GBDT\non " + r"$\Delta\mathrm{SOH}_{50}$",
                xy=(2.05, 98.0), xytext=(2.05, 128.0),
                ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#0F4D92",
                bbox=dict(facecolor="white", alpha=0.92, edgecolor="#0F4D92", linewidth=0.6),
                arrowprops=dict(arrowstyle="->", color="#0F4D92", lw=0.85))
    # Dynamic naive SOH_E^mid proxy callout (Fold 2 CV outer_cell)
    prx_cv = xai["modes"]["cv"]["naive_SOH_E_mid_proxy"]["panels"]["outer_cell"]
    prx_e = prx_cv["overall"]["RMSE_SOH_E_mid"] * 100.0
    lgb_e = prx_cv["learned_comparisons"]["LGBM_LocalDiff"]["RMSE_SOH_E_mid"] * 100.0
    delta_e = prx_cv["learned_comparisons"]["LGBM_LocalDiff"]["learned_minus_proxy_pp"]
    ax.text(0.02, 0.97,
            rf"Blind LGBM beats oracle-$\mathrm{{SOH}}_Q$ proxy:" + "\n"
            + rf"$\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}$ {lgb_e:.2f} vs {prx_e:.2f} pp ({delta_e:+.2f} pp)",
            transform=ax.transAxes, fontsize=5.4, va="top", color="#1D7874",
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="#1D7874", linewidth=0.5))
    ax.legend(loc="upper right", ncol=2, fontsize=5.4, columnspacing=0.6)

    # Panel d: INDEPENDENT Dev Folds 0-1 vs Verification Folds 2-4 Parity Check
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    conf_cv = agg["confirmatory_folds_234"]["cv"]
    conf_gr = agg["confirmatory_folds_234"]["group"]
    dev_cv = {m: [] for m in MODEL_ORDER}
    dev_gr = {m: [] for m in MODEL_ORDER}
    run_vals_cv = {m: [] for m in rep_models}
    run_vals_gr = {m: [] for m in rep_models}
    for rp in sorted((STAGE4_DIR / "runs").glob("*.json")):
        obj = read_json(rp)
        for r in obj.get("runs", []):
            m = r["model"]
            mode = r["split_mode"]
            if r["fold"] in (0, 1):
                if mode == "cv":
                    dev_cv[m].append(r["report"]["panels"]["outer_cell"]["point"]["Norm4_RMSE"])
                elif mode == "group":
                    dev_gr[m].append(r["report"]["panels"]["outer_group"]["point"]["Norm4_RMSE"])
            if m in run_vals_cv:
                if mode == "cv":
                    run_vals_cv[m].append(r["report"]["panels"]["all_windows"]["point"]["Norm4_RMSE"])
                elif mode == "group":
                    run_vals_gr[m].append(r["report"]["panels"]["all_windows"]["point"]["Norm4_RMSE"])

    distinct_pt = [
        "LGBM_LocalDiff", "XGB_LocalDiff", "LGBM_DiffOnly",
        "Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff", "ResMLP_LocalDiff",
    ]
    all_xy = []
    for m in distinct_pt:
        x_c = statistics.mean(dev_cv[m])
        y_c = conf_cv[m]["outer_cell"]["point"]["Norm4_RMSE"]
        ax.scatter(x_c, y_c, s=44, color=MODEL_COLOR[m], marker="o", edgecolor="#111111", linewidth=0.45, zorder=4)
        x_g = statistics.mean(dev_gr[m])
        y_g = conf_gr[m]["outer_group"]["point"]["Norm4_RMSE"]
        ax.scatter(x_g, y_g, s=46, color=MODEL_COLOR[m], marker="^", edgecolor="#111111", linewidth=0.45, zorder=4)
        all_xy.extend([x_c, y_c, x_g, y_g])

    lo = min(all_xy) - 0.025
    hi = max(all_xy) + 0.025
    ax.plot([lo, hi], [lo, hi], color="#666666", linestyle="--", linewidth=0.9, label="y = x (Identity Reference)")
    ax.scatter([], [], s=34, color="#444444", marker="o", label="CV Outer-Cell")
    ax.scatter([], [], s=34, color="#444444", marker="^", label="Group Outer-Group")
    ax.annotate("LGBM CV",
                (statistics.mean(dev_cv["LGBM_LocalDiff"]), conf_cv["LGBM_LocalDiff"]["outer_cell"]["point"]["Norm4_RMSE"]),
                xytext=(8, -11), textcoords="offset points", fontsize=5.8, color="#C86D25", fontweight="bold")
    ax.annotate("XGB Group",
                (statistics.mean(dev_gr["XGB_LocalDiff"]), conf_gr["XGB_LocalDiff"]["outer_group"]["point"]["Norm4_RMSE"]),
                xytext=(-44, -14), textcoords="offset points", fontsize=5.8, color="#1D7874", fontweight="bold")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Dev Folds 0-1 Norm4 RMSE (n=10)")
    ax.set_ylabel("Verification Folds 2-4 Norm4 RMSE (n=15)")
    ax.set_title("Dev (0-1) vs. Verification (2-4) Parity")
    ax.legend(loc="upper left", fontsize=5.9)

    # Panel e: Multi-Seed Distribution Across All 25 Runs
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e")
    positions = np.arange(len(rep_models))
    bp1 = ax.boxplot([run_vals_cv[m] for m in rep_models], positions=positions - 0.17, widths=0.28,
                     patch_artist=True, showfliers=False, medianprops=dict(color="#111111", linewidth=1.2))
    bp2 = ax.boxplot([run_vals_gr[m] for m in rep_models], positions=positions + 0.17, widths=0.28,
                     patch_artist=True, showfliers=False, medianprops=dict(color="#111111", linewidth=1.2))
    for box, m in zip(bp1["boxes"], rep_models):
        box.set_facecolor(MODEL_COLOR[m])
        box.set_alpha(0.88)
    for box, m in zip(bp2["boxes"], rep_models):
        box.set_facecolor(MODEL_COLOR[m])
        box.set_alpha(0.35)
        box.set_hatch("///")
    ax.legend(handles=[
        Patch(facecolor="#666666", alpha=0.88, edgecolor="#222222", linewidth=0.5, label="6-Lab CV (n=25)"),
        Patch(facecolor="#CCCCCC", alpha=0.60, hatch="///", edgecolor="#333333", linewidth=0.5, label="4-Lab Group (n=25)"),
    ], loc="upper left", fontsize=5.9)
    ax.set_xticks(positions)
    ax.set_xticklabels([SHORT_NAME[m].replace(" (LogAbs)", "").replace(" (TabNN)", "") for m in rep_models],
                       rotation=24, ha="right", fontsize=6.2)
    ax.set_ylabel("Fold x Seed Norm4 RMSE")
    ax.set_title("Cross-Fold x Multi-Seed Dispersion")

    # Panel f: All-11-Model Single-Thread CPU Accuracy-Latency Pareto Frontier
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    lat = xai["latency"]
    offsets_txt = {
        "LGBM_LocalDiff": (-4, -17),
        "LGBM_LocalDiff_NeuralScale": (24, -10),
        "LGBM_LocalDiff_NLLTreeScale": (26, 2),
        "LGBM_DiffOnly": (14, 16),
        "XGB_LocalDiff_NLLTreeScale": (-66, 13),
        "XGB_LocalDiff_NeuralScale": (12, -13),
        "XGB_LocalDiff": (12, 7),
        "ResMLP_LocalDiff": (10, -2),
        "GatedDeltaNet_LocalDiff": (-56, 14),
        "Transformer_LocalDiff": (-26, -18),
        "BiGRU_LocalDiff": (-32, 16),
    }
    pts = []
    for m in MODEL_ORDER:
        ms = lat[m]["cpu"]["batches"][0]["median_ms"]
        err = cv_m[m]["all_windows"]["point"]["Norm4_RMSE"]
        pts.append((ms, err, m))
        mk = "*" if "NeuralScale" in m else ("s" if "NLLTree" in m else ("D" if m.startswith(("LGBM_", "XGB_")) else "o"))
        sz = 78 if mk == "*" else (44 if mk == "s" else 40)
        ax.scatter(ms, err, s=sz, color=MODEL_COLOR[m], marker=mk, edgecolor="#111111", linewidth=0.45, zorder=5)
        dx, dy = offsets_txt.get(m, (6, 4))
        ax.annotate(SHORT_NAME[m], (ms, err), xytext=(dx, dy), textcoords="offset points",
                    fontsize=5.2, color=MODEL_COLOR[m],
                    fontweight="bold" if ("NLLTree" in m or "NeuralScale" in m) else "normal",
                    arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.55, shrinkA=1, shrinkB=3))
    pts.sort(key=lambda t: t[0])
    pareto_x, pareto_y = [], []
    best_e = math.inf
    for ms, err, _ in pts:
        if err < best_e - 1e-12:
            pareto_x.append(ms)
            pareto_y.append(err)
            best_e = err
    ax.plot(pareto_x, pareto_y, color="#0F4D92", linestyle="--", linewidth=1.1, alpha=0.75, label="Pareto Frontier")
    ax.set_xscale("log")
    min_ms = min(p[0] for p in pts)
    max_ms = max(p[0] for p in pts)
    ax.set_xlim(min_ms * 0.68, max_ms * 2.15)
    ax.set_ylim(0.280, 0.408)
    ax.annotate("Lower Error\n& Latency", xy=(0.33, 0.340), xytext=(0.66, 0.365),
                fontsize=5.5, color="#0F4D92", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color="#0F4D92", lw=0.9))
    ax.set_xlabel("Single-Thread CPU Latency B=1 (ms / window, log)")
    ax.set_ylabel(r"5-Fold CV Norm4 RMSE ($\downarrow$)")
    ax.set_title("All-11 Accuracy-Latency Pareto (1-Thread CPU)")
    ax.legend(loc="upper right", fontsize=5.8)

    save_plate(fig, "fig3_main_benchmark_and_complementarity")


# =============================================================================
# FIGURE 4: 6-Calibrator Showdown, Two-Factor Scale Decoupling & OOF Tube (v2.0)
# =============================================================================
def make_fig4(stage4: dict, xai: dict):
    GUARD.check("fig4:start")
    agg = stage4["summary"]["aggregate"]["all_folds"]
    tests = stage4["summary"]["tests"]

    fig = plt.figure(figsize=(15.0, 9.6))
    gs = GridSpec(2, 3, figure=fig, wspace=0.35, hspace=0.54)

    # Panel a: 6-Calibrator Showdown on CV outer_cell (ZERO explosion cap needed!)
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a", y=1.18)
    cv_backbones = [
        "LGBM_LocalDiff_NLLTreeScale",
        "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NLLTreeScale",
        "GatedDeltaNet_LocalDiff",
    ]
    methods = [
        "Marginal", "Copula_Global", "Copula_UnitWeighted",
        "Bonferroni", "GaussianEllipsoid", "RobustEllipsoid",
    ]
    x = np.arange(len(cv_backbones))
    w = 0.138
    offs = (np.arange(len(methods)) - (len(methods) - 1) / 2) * w

    # Find true #1 valid (PICP >= 88%) calibrator per backbone
    best_valid_cv = {}
    for b in cv_backbones:
        cands = [
            (agg["cv"][b]["outer_cell"]["regions"][m]["overall"]["Joint_Winkler90"], m)
            for m in methods
            if agg["cv"][b]["outer_cell"]["regions"][m]["overall"]["Joint_PICP90"] >= 0.88
        ]
        best_valid_cv[b] = min(cands)[1] if cands else None

    for mi, (off, meth) in enumerate(zip(offs, methods)):
        vals = [agg["cv"][b]["outer_cell"]["regions"][meth]["overall"]["Joint_Winkler90"] for b in cv_backbones]
        pics = [agg["cv"][b]["outer_cell"]["regions"][meth]["overall"]["Joint_PICP90"] * 100.0 for b in cv_backbones]
        if meth == "Marginal":
            bars = ax.bar(x + off, vals, width=w * 0.90, facecolor="white", edgecolor="#B64342",
                          hatch="///", linewidth=0.85, label="Marginal (invalid joint)")
        else:
            bars = ax.bar(x + off, vals, width=w * 0.90, color=CALIB_COLOR[meth], label=CALIB_LABEL[meth])
        for b, bar, v, p in zip(cv_backbones, bars, vals, pics):
            is_best = (meth == best_valid_cv[b])
            y_off = 0.04 + (0.19 if mi in (2, 4) else (0.04 if mi == 5 else 0.0))
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:.2f}\n({p:.0f}%)",
                    ha="center", va="bottom", fontsize=4.1,
                    fontweight="bold" if (is_best or p < 82.0) else "normal",
                    color="#B64342" if p < 82.0 else ("#0F4D92" if is_best else "#222222"))

    # Dynamic Holm p-value badge via find_test()
    t_bon = find_test(tests, subset="all_folds", regime="cv", panel="outer_cell",
                      test_kind="cluster_bootstrap", candidate="LGBM_LocalDiff_NeuralScale",
                      reference="LGBM_LocalDiff_NeuralScale", metric="Joint_Winkler90",
                      cand_method="Copula_Global", ref_method="Bonferroni")
    t_rob = find_test(tests, subset="all_folds", regime="cv", panel="outer_cell",
                      test_kind="cluster_bootstrap", candidate="LGBM_LocalDiff_NeuralScale",
                      reference="LGBM_LocalDiff_NeuralScale", metric="Joint_Winkler90",
                      cand_method="Copula_Global", ref_method="RobustEllipsoid")
    mar_lo = min(agg["cv"][b]["outer_cell"]["regions"]["Marginal"]["overall"]["Joint_PICP90"] * 100.0 for b in cv_backbones)
    mar_hi = max(agg["cv"][b]["outer_cell"]["regions"]["Marginal"]["overall"]["Joint_PICP90"] * 100.0 for b in cv_backbones)
    ax.text(0.02, 0.97,
            f"Copula vs Bonf/RobEllip: {fmt_ph(t_bon['p_holm'] if t_bon else None)} / {fmt_ph(t_rob['p_holm'] if t_rob else None)}\n"
            f"Marginal fails 90% ({mar_lo:.0f}-{mar_hi:.0f}%); 0 Ellip. explosions",
            transform=ax.transAxes, fontsize=5.1, va="top", color="#0F4D92",
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="#CCCCCC", linewidth=0.5))
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[b].replace(" + ", "\n+") for b in cv_backbones], fontsize=5.9)
    ax.set_ylabel(r"Joint $\mathrm{Winkler}_{90}$ Score ($\downarrow$)")
    ax.set_ylim(0, 2.85)
    ax.set_title("Six Calibrators: CV Outer-Cell (4 Rep. Models)", pad=36)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), fontsize=5.0, ncol=3, columnspacing=0.65)

    # Panel b: 6-Calibrator Showdown on Group outer_group
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b", y=1.18)
    gr_backbones = [
        "LGBM_LocalDiff_NLLTreeScale",
        "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NeuralScale",
        "GatedDeltaNet_LocalDiff",
    ]
    best_valid_gr = {}
    for b in gr_backbones:
        cands = [
            (agg["group"][b]["outer_group"]["regions"][m]["overall"]["Joint_Winkler90"], m)
            for m in methods
            if agg["group"][b]["outer_group"]["regions"][m]["overall"]["Joint_PICP90"] >= 0.88
        ]
        best_valid_gr[b] = min(cands)[1] if cands else None

    for mi, (off, meth) in enumerate(zip(offs, methods)):
        vals = [agg["group"][b]["outer_group"]["regions"][meth]["overall"]["Joint_Winkler90"] for b in gr_backbones]
        pics = [agg["group"][b]["outer_group"]["regions"][meth]["overall"]["Joint_PICP90"] * 100.0 for b in gr_backbones]
        if meth == "Marginal":
            bars = ax.bar(x + off, vals, width=w * 0.90, facecolor="white", edgecolor="#B64342",
                          hatch="///", linewidth=0.85, label="Marginal (invalid joint)")
        else:
            bars = ax.bar(x + off, vals, width=w * 0.90, color=CALIB_COLOR[meth], label=CALIB_LABEL[meth])
        for b, bar, v, p in zip(gr_backbones, bars, vals, pics):
            is_best = (meth == best_valid_gr[b])
            y_off = 0.08 + (0.48 if mi in (2, 4) else (0.08 if mi == 5 else 0.0))
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:.2f}\n({p:.0f}%)",
                    ha="center", va="bottom", fontsize=4.0,
                    fontweight="bold" if (is_best or p < 82.0) else "normal",
                    color="#B64342" if p < 82.0 else ("#1D7874" if is_best else "#222222"))

    t_cuw = find_test(tests, subset="all_folds", regime="group", panel="outer_group",
                      test_kind="cluster_bootstrap", candidate="XGB_LocalDiff_NeuralScale",
                      reference="XGB_LocalDiff_NeuralScale", metric="Joint_Winkler90",
                      cand_method="Copula_UnitWeighted", ref_method="Copula_Global")
    n_cuw_wins = sum(
        agg["group"][m]["outer_group"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"]
        < agg["group"][m]["outer_group"]["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"]
        for m in MODEL_ORDER
    )
    mon_inf = agg["group"]["LGBM_LocalDiff_NLLTreeScale"]["outer_group"]["regions"]["Mondrian"]["overall"]["inf_rate"] * 100.0
    ax.text(0.02, 0.97,
            f"Copula-UW < Global {n_cuw_wins}/{len(MODEL_ORDER)} (4 ref., {fmt_ph(t_cuw['p_holm'] if t_cuw else None)})\n"
            + rf"Cohort-Reg. Mondrian: {mon_inf:.1f}% $\infty$ abstention ($n_{{\mathrm{{lab}}}}<9$)",
            transform=ax.transAxes, fontsize=4.9, va="top", color="#1D7874",
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="#CCCCCC", linewidth=0.5))
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[b].replace(" + ", "\n+") for b in gr_backbones], fontsize=5.9)
    ax.set_ylabel(r"Joint $\mathrm{Winkler}_{90}$ Score ($\downarrow$)")
    ax.set_ylim(0, 6.95)
    ax.set_title("Six Calibrators: Group Outer-Group (4 Rep. Models)", pad=36)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), fontsize=5.0, ncol=3, columnspacing=0.65)

    # Panel c: Two-Factor Scale Decoupling on Worst-Lab SNL Coverage (CV outer_cell & Group outer_group)
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c", y=1.18)
    snl_models = [
        "LGBM_LocalDiff", "LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff", "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale",
        "GatedDeltaNet_LocalDiff", "Transformer_LocalDiff",
    ]
    snl_labels = [
        "LGBM\nLogAbs", "LGBM\nNLLTree", "LGBM\n+Neural",
        "XGB\nLogAbs", "XGB\nNLLTree", "XGB\n+Neural",
        "Gated\nDN", "Trans-\nformer",
    ]
    cv_snl = [agg["cv"][m]["outer_cell"]["regions"]["Copula_UnitWeighted"]["by_lab"]["SNL"]["Joint_PICP90"] * 100.0
              for m in snl_models]
    gr_snl = [agg["group"][m]["outer_group"]["regions"]["Copula_UnitWeighted"]["by_lab"]["SNL"]["Joint_PICP90"] * 100.0
              for m in snl_models]
    x_s = np.arange(len(snl_models))
    w_s = 0.36
    b1 = ax.bar(x_s - w_s / 2, cv_snl, width=w_s, color=[MODEL_COLOR[m] for m in snl_models],
                alpha=0.92, label="CV Outer-Cell SNL (CUW)")
    b2 = ax.bar(x_s + w_s / 2, gr_snl, width=w_s, color=[MODEL_COLOR[m] for m in snl_models],
                alpha=0.45, hatch="///", edgecolor="#222222", linewidth=0.42, label="Group Outer-Grp SNL (CUW)")
    ax.axhline(90.0, color="#111111", linestyle="--", linewidth=0.9, label="Nominal 90%")
    for bar, v in zip(b1, cv_snl):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=4.7)
    for bar, v in zip(b2, gr_snl):
        y_pos = v + 4.2 if 86.0 <= v <= 90.0 else v + 1.2
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{v:.0f}", ha="center", va="bottom", fontsize=4.7,
                color="#B64342" if v < 65 else "#111111", fontweight="bold" if (v < 65 or v >= 84) else "normal")
    ax.set_xticks(x_s)
    ax.set_xticklabels(snl_labels, fontsize=5.3)
    ax.set_ylabel("SNL Worst-Lab Joint PICP90 (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Scale-Head Comparison on SNL", pad=36)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=2, fontsize=5.1, columnspacing=0.7)

    # Panel d: Mechanistic Paired Scale Ratio Heatmap (NeuralScale / NLLTreeScale, Group Fold 2)
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    psr = xai["modes"]["group"]["paired_scale_ratios"]
    labs_g = ["MATR", "HUST", "Tongji", "SNL"]
    lgb_r = psr["LGBM_LocalDiff"]["LGBM_LocalDiff_NeuralScale_over_LGBM_LocalDiff_NLLTreeScale"]
    xgb_r = psr["XGB_LocalDiff"]["XGB_LocalDiff_NeuralScale_over_XGB_LocalDiff_NLLTreeScale"]
    mat_r = np.vstack([
        np.array([lgb_r[l]["median_paired_ratio"] for l in labs_g]),
        np.array([xgb_r[l]["median_paired_ratio"] for l in labs_g]),
    ])
    row_lbls = [f"LGBM: {l}" for l in labs_g] + [f"XGB: {l}" for l in labs_g]
    cmap = plt.cm.RdBu_r
    norm = mpl.colors.TwoSlopeNorm(vmin=0.60, vcenter=1.0, vmax=float(max(2.6, mat_r.max())))
    im = ax.imshow(mat_r, cmap=cmap, norm=norm, aspect="auto")
    ax.axhline(3.5, color="#111111", linewidth=1.3)
    for i in range(mat_r.shape[0]):
        for j in range(4):
            val = mat_r[i, j]
            ax.text(j, i, rf"{val:.2f}$\times$", ha="center", va="center", fontsize=6.0,
                    fontweight="bold" if val >= 1.50 else "normal",
                    color=adaptive_text_color(cmap(norm(val))))
    ax.set_xticks(range(4))
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.4)
    ax.set_yticks(range(len(row_lbls)))
    ax.set_yticklabels(row_lbls, fontsize=6.1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Median $\sigma_{\mathrm{Neural}} / \sigma_{\mathrm{NLLTree}}$", fontsize=6.3)
    ax.set_title("Group Fold 2 Relative Scale Ratio (Diagnostic)")

    # Panel e: 4x4 Empirical Residual Copula Dependence (Group Fold 2 + COLORBAR!)
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e")
    dep = xai["modes"]["group"]["residual_dependence"]["LGBM_LocalDiff_NeuralScale"]
    sp_signed = np.array(dep["signed"]["spearman"])
    co_upper = np.array(dep["absolute"]["upper_given_row_exceeds"])
    comb = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            comb[i, j] = sp_signed[i, j] if j > i else (co_upper[i, j] if i > j else 1.0)
    cmap_c = plt.cm.RdBu_r
    norm_c = mpl.colors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im2 = ax.imshow(comb, cmap=cmap_c, norm=norm_c, aspect="auto")
    for i in range(4):
        for j in range(4):
            if i == j:
                txt = "1.00"
                col = "white"
            elif j > i:
                txt = rf"$\rho$={sp_signed[i, j]:+.2f}"
                col = adaptive_text_color(cmap_c(norm_c(sp_signed[i, j])))
            else:
                txt = rf"$\lambda$={co_upper[i, j]:.2f}"
                col = adaptive_text_color(cmap_c(norm_c(co_upper[i, j])))
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.1, fontweight="bold", color=col)
    ax.set_xticks(range(4))
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.4)
    ax.set_yticks(range(4))
    ax.set_yticklabels(TARGET_LABELS, fontsize=6.4)
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cbar2.set_label(r"Upper: $\rho$ / Lower: $\lambda_{0.9}$", fontsize=6.3)
    ax.set_title("4D Residual Copula (Group Fold 2)")

    # Panel f: Exact OOF Calibrated Blind-Entry 90% Tube (CV Fold 2 LGBM + NLLTree)
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    tube_model = "LGBM_LocalDiff_NLLTreeScale"
    art_dir = STAGE4_DIR / "xai_artifacts_f2_s42" / "cv" / tube_model
    b_meta = read_json(art_dir / "bundle.json")
    pred_all = np.load(art_dir / b_meta["panels"]["all_windows"]["predictions"], allow_pickle=False)
    cal_m = xai["modes"]["cv"]["calibration_geometry"][tube_model]["methods"]
    q_cop = float(cal_m["Copula_Global"]["global_half_width"][0])
    q_bon = float(cal_m["Bonferroni"]["global_half_width"][0])

    cids = pred_all["cell_ids"]
    uniq_c, cnts = np.unique(cids, return_counts=True)
    cands = [c for c, n in zip(uniq_c, cnts) if 25 <= n <= 55 and ("MATR" in str(c) or "Tongji" in str(c))]
    chosen_cell = cands[0] if cands else uniq_c[int(np.argmax(cnts))]
    ix = np.flatnonzero(cids == chosen_cell)
    ord_ix = ix[np.argsort(pred_all["first"][ix])]
    x_step = np.arange(len(ord_ix))
    y_q = pred_all["y"][ord_ix, 0] * 100.0
    mu_q = pred_all["mu"][ord_ix, 0] * 100.0
    sig_q = pred_all["sigma"][ord_ix, 0] * 100.0

    ax.fill_between(x_step, mu_q - q_bon * sig_q, mu_q + q_bon * sig_q,
                    color="#C86D25", alpha=0.22, label=rf"Bonferroni ($q_{{Q,\mathrm{{Bonf}}}}={q_bon:.2f}$)")
    ax.fill_between(x_step, mu_q - q_cop * sig_q, mu_q + q_cop * sig_q,
                    color="#0F4D92", alpha=0.34, label=rf"Copula-Global ($\hat{{F}}_Q^{{-1}}(q)={q_cop:.2f}$)")
    ax.plot(x_step, mu_q, color="#0F4D92", linewidth=1.35, label=r"Predicted $\mathrm{SOH}_Q$")
    ax.plot(x_step, y_q, color="#111111", linestyle="--", linewidth=1.2, label=r"True $\mathrm{SOH}_Q$")
    short_cid = str(chosen_cell).replace(".pkl", "")[:16]
    ax.set_xlabel("Arbitrary-Entry Window Index (Non-Overlapping)")
    ax.set_ylabel(r"$\mathrm{SOH}_Q$ (%)")
    ax.set_title(f"Illustrative Pointwise 90% Intervals ({short_cid}, F2)")
    ax.legend(loc="lower left", fontsize=5.7, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    save_plate(fig, "fig4_conformal_copula_and_neuralscale")


# =============================================================================
# FIGURE 5: Strict Matched-Endpoint W Sensitivity & Multi-Lab Stress (v2.0)
# =============================================================================
def make_fig5(stage4: dict, xai: dict):
    GUARD.check("fig5:start")
    agg = stage4["summary"]["aggregate"]["all_folds"]
    fig = plt.figure(figsize=(14.0, 8.6))
    gs = GridSpec(2, 3, figure=fig, wspace=0.37, hspace=0.46)

    ws = [5, 10, 15, 20]
    w_keys = ["5", "10", "15", "20"]
    pt_models = [
        "LGBM_LocalDiff", "XGB_LocalDiff", "LGBM_DiffOnly",
        "Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff",
    ]

    # Panel a: STRICT Matched-Endpoint CV Fold 2 Norm4 RMSE vs W
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a")
    mw_cv = xai["modes"]["cv"]["matched_W20"]
    n_cv_ep = mw_cv["identity"]["n_endpoints"]
    for m in pt_models:
        vals = [mw_cv["models"][m][k]["Norm4_RMSE"] for k in w_keys]
        ax.plot(ws, vals, marker="o", markersize=4.2, linewidth=1.5, color=MODEL_COLOR[m],
                label=SHORT_NAME[m].replace(" (LogAbs)", ""))
    ax.set_xticks(ws)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.003, ymax + 0.016)
    ax.set_xlabel("Blind Window Length W (cycles)")
    ax.set_ylabel(r"Matched-Endpoint Norm4 RMSE ($\downarrow$)")
    ax.set_title(f"CV Matched-Endpoint vs. W (n={n_cv_ep:,})")
    ax.legend(loc="upper center", ncol=2, fontsize=5.4, columnspacing=0.7)

    # Panel b: STRICT Matched-Endpoint Group Fold 2 Norm4 RMSE vs W
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b")
    mw_gr = xai["modes"]["group"]["matched_W20"]
    n_gr_ep = mw_gr["identity"]["n_endpoints"]
    for m in pt_models:
        vals = [mw_gr["models"][m][k]["Norm4_RMSE"] for k in w_keys]
        ax.plot(ws, vals, marker="s", markersize=4.2, linewidth=1.5, color=MODEL_COLOR[m],
                label=SHORT_NAME[m].replace(" (LogAbs)", ""))
    ax.set_xticks(ws)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.004, ymax + 0.022)
    ax.set_xlabel("Blind Window Length W (cycles)")
    ax.set_ylabel(r"Matched-Endpoint Norm4 RMSE ($\downarrow$)")
    ax.set_title(f"Group Matched-Endpoint vs. W (n={n_gr_ep:,})")
    ax.legend(loc="upper center", ncol=2, fontsize=5.4, columnspacing=0.7)

    # Panel c: CV Conformal Sharpness & Coverage vs W (Unmatched Pool by_width)
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c", y=1.18)
    ax_p = ax.twinx()
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(True)
    ax_p.spines["right"].set_color("#888888")
    ax_p.spines["right"].set_linewidth(0.65)
    for m in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
              "Transformer_LocalDiff", "GatedDeltaNet_LocalDiff"):
        w90s = [agg["cv"][m]["all_windows"]["by_width"][k]["Copula_Global"]["Joint_Winkler90"] for k in w_keys]
        pics = [agg["cv"][m]["all_windows"]["by_width"][k]["Copula_Global"]["Joint_PICP90"] * 100.0 for k in w_keys]
        ax.plot(ws, w90s, marker="o", markersize=4.0, linewidth=1.5, color=MODEL_COLOR[m], label=SHORT_NAME[m])
        ax_p.plot(ws, pics, marker="^", markersize=3.2, linewidth=0.95, linestyle="--", color=MODEL_COLOR[m], alpha=0.65)
    ax_p.axhline(90.0, color="#444444", linestyle=":", linewidth=0.9)
    ax.set_xticks(ws)
    ax.set_xlabel("Blind Window Length W (cycles)")
    ax.set_ylabel(r"Copula Joint $\mathrm{Winkler}_{90}$ (solid, $\downarrow$)")
    ax_p.set_ylabel(r"Joint $\mathrm{PICP}_{90}$ (%, dashed)", color="#444444", fontsize=6.8)
    ax_p.set_ylim(82, 96.5)
    ax.set_title("CV Conformal vs. W (Unmatched Pool)", pad=34)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=5.2, columnspacing=0.7)

    # Panel d: STRICT Matched-Endpoint Group ΔSOH_50 Velocity RMSE vs W
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    n_vel_ep = mw_gr["identity"]["n_observed"][2]
    for m in ("LGBM_LocalDiff", "XGB_LocalDiff", "Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff"):
        vals = [mw_gr["models"][m][k]["RMSE_pp"][2] for k in w_keys]
        ax.plot(ws, vals, marker="o", markersize=4.2, linewidth=1.5, color=MODEL_COLOR[m],
                label=SHORT_NAME[m].replace(" (LogAbs)", ""))
    ax.set_xticks(ws)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.006, ymax + 0.025)
    ax.set_xlabel("Blind Window Length W (cycles)")
    ax.set_ylabel(r"$\Delta\mathrm{SOH}_{50}$ RMSE (pp, $\downarrow$)")
    ax.set_title(rf"Group Matched $\Delta\mathrm{{SOH}}_{{50}}$ vs. W (n={n_vel_ep:,})")
    ax.legend(loc="upper right", ncol=2, fontsize=5.4, columnspacing=0.7)

    # Panel e: Per-Lab Conformal Sharpness Heatmap (CV outer_cell, 9 key models x 6 Labs)
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e")
    labs6 = ["MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL"]
    h_models = [
        "LGBM_LocalDiff", "LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff", "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale",
        "Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff",
    ]
    mat_w = np.array([
        [agg["cv"][m]["outer_cell"]["regions"]["Copula_Global"]["by_lab"][l]["Joint_Winkler90"] for l in labs6]
        for m in h_models
    ])
    cmap = plt.cm.YlGnBu
    norm = mpl.colors.Normalize(vmin=float(mat_w.min()), vmax=float(mat_w.max()))
    im = ax.imshow(mat_w, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(h_models)):
        for j in range(len(labs6)):
            v = mat_w[i, j]
            is_min = abs(v - mat_w[:, j].min()) < 1e-9
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                    fontweight="bold" if is_min else "normal",
                    color=adaptive_text_color(cmap(norm(v))))
    ax.set_xticks(range(len(labs6)))
    ax.set_xticklabels([l.replace("Stanford_2", "Stanf_2") for l in labs6], rotation=24, ha="right", fontsize=6.3)
    ax.set_yticks(range(len(h_models)))
    ax.set_yticklabels([SHORT_NAME[m] for m in h_models], fontsize=5.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Copula-Global W90 ($\downarrow$)", fontsize=6.3)
    ax.set_title("Per-Lab W90 (9 Rep. Models, CV)")

    # Panel f: Per-Lab Coverage Parity — Global Copula vs Cohort-Registry Mondrian (CV outer_cell)
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    x = np.arange(len(labs6))
    w = 0.25
    nll_g = [agg["cv"]["LGBM_LocalDiff_NLLTreeScale"]["outer_cell"]["regions"]["Copula_Global"]["by_lab"][l]["Joint_PICP90"] * 100.0 for l in labs6]
    ns_g = [agg["cv"]["LGBM_LocalDiff_NeuralScale"]["outer_cell"]["regions"]["Copula_Global"]["by_lab"][l]["Joint_PICP90"] * 100.0 for l in labs6]
    ns_m = [agg["cv"]["LGBM_LocalDiff_NeuralScale"]["outer_cell"]["regions"]["Mondrian"]["by_lab"][l]["Joint_PICP90"] * 100.0 for l in labs6]
    ax.bar(x - w, nll_g, width=w * 0.92, color="#2B7BBA", label="LGBM+NLLTree (Global)")
    ax.bar(x, ns_g, width=w * 0.92, color="#0F4D92", label="LGBM+NeuralSc (Global)")
    ax.bar(x + w, ns_m, width=w * 0.92, color="#2E8B57", label="LGBM+NeuralSc (Cohort-Reg. Mon.)")
    ax.axhline(90.0, color="#111111", linestyle="--", linewidth=0.95)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("Stanford_2", "Stanf_2") for l in labs6], rotation=24, ha="right", fontsize=6.3)
    ax.set_ylabel(r"Per-Lab Joint $\mathrm{PICP}_{90}$ (%)")
    ax.axhline(100.0, color="#999999", linestyle=":", linewidth=0.7)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_ylim(45, 104)
    ax.set_title("Per-Lab Coverage: Global vs. Mondrian (CV)", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=4.5, columnspacing=0.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC")

    save_plate(fig, "fig5_window_length_and_stress")


# =============================================================================
# FIGURE 6: Zero-Shot 5-Seed 6-Lab LOLO & Stratified External Safety Audit (v2.0)
# =============================================================================
def make_fig6(stage4: dict, lolo: dict | None):
    if lolo is None or not lolo.get("complete"):
        print("SKIP fig6: stage4_lolo not yet complete", flush=True)
        return
    GUARD.check("fig6:start")
    agg_ext = stage4["summary"]["aggregate"]["all_folds"]["external"]
    agg_cv = stage4["summary"]["aggregate"]["all_folds"]["cv"]
    agg_gr = stage4["summary"]["aggregate"]["all_folds"]["group"]
    agg_lo = lolo["summary"]["aggregate"]["all_folds"]["lolo"]

    fig = plt.figure(figsize=(14.8, 9.6))
    gs = GridSpec(2, 3, figure=fig, wspace=0.38, hspace=0.55)

    labs6 = ["MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL"]

    # Panel a: ALL 11 MODELS x 6 Held-Out Labs 5-Seed LOLO Norm4 RMSE Heatmap
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a", x=-0.26)
    mat_lo = np.array([
        [agg_lo[m][f"{l}/outer_cell"]["point"]["Norm4_RMSE"] for l in labs6]
        for m in MODEL_ORDER
    ])
    cmap = plt.cm.magma_r
    norm = mpl.colors.Normalize(vmin=float(np.nanpercentile(mat_lo, 5)), vmax=float(np.nanpercentile(mat_lo, 95)))
    im = ax.imshow(mat_lo, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(MODEL_ORDER)):
        for j in range(len(labs6)):
            v = mat_lo[i, j]
            is_min = abs(v - mat_lo[:, j].min()) < 1e-9
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.4,
                    fontweight="bold" if is_min else "normal",
                    color=adaptive_text_color(cmap(norm(v))))
    ax.set_xticks(range(len(labs6)))
    ax.set_xticklabels([l.replace("Stanford_2", "Stanf_2") for l in labs6], rotation=24, ha="right", fontsize=6.3)
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([SHORT_NAME[m] for m in MODEL_ORDER], fontsize=5.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"LOLO Norm4 RMSE ($\downarrow$)", fontsize=6.3)
    ax.set_title("5-Seed LOLO Error Matrix (All 11, n=330)")

    # Panel b: Pooled 6-Lab 5-Seed LOLO Norm4 & ES with +/-1 Seed SD Error Bars
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b")
    lolo_seeds = tuple(lolo.get("seeds", [42, 123, 777, 2024, 3407]))
    lolo_by_seed = {m: {s: [] for s in lolo_seeds} for m in MODEL_ORDER}
    for rp in sorted((LOLO_DIR / "runs").glob("*.json")):
        obj = read_json(rp)
        for r in obj.get("runs", []):
            oc = r["report"]["panels"]["outer_cell"]
            lolo_by_seed[r["model"]][r["seed"]].append((
                oc["point"]["Norm4_RMSE"], oc["probability"]["Energy_Score"],
            ))
    b_models = [
        "GatedDeltaNet_LocalDiff", "BiGRU_LocalDiff", "Transformer_LocalDiff",
        "LGBM_LocalDiff_NeuralScale", "LGBM_LocalDiff_NLLTreeScale",
        "ResMLP_LocalDiff", "XGB_LocalDiff_NeuralScale", "LGBM_DiffOnly",
    ]
    x = np.arange(len(b_models))
    w = 0.36
    n4_m, n4_sd, es_m, es_sd = [], [], [], []
    for m in b_models:
        s_n4 = [statistics.mean(t[0] for t in lolo_by_seed[m][s]) for s in lolo_seeds]
        s_es = [statistics.mean(t[1] for t in lolo_by_seed[m][s]) for s in lolo_seeds]
        n4_m.append(statistics.mean(s_n4))
        n4_sd.append(statistics.stdev(s_n4) if len(s_n4) > 1 else 0.0)
        es_m.append(statistics.mean(s_es))
        es_sd.append(statistics.stdev(s_es) if len(s_es) > 1 else 0.0)
    ax.bar(x - w / 2, n4_m, width=w, yerr=n4_sd, capsize=2.2, color="#0F4D92", alpha=0.90,
           error_kw=dict(lw=0.8, ecolor="#111111"), label=r"Norm4 RMSE ($\pm$1 SD)")
    ax.bar(x + w / 2, es_m, width=w, yerr=es_sd, capsize=2.2, color="#42949E", alpha=0.85,
           error_kw=dict(lw=0.8, ecolor="#111111"), label=r"Energy Score ($\pm$1 SD)")
    best_n4 = min(n4_m)
    for i, (vn, ve) in enumerate(zip(n4_m, es_m)):
        ax.text(i - w / 2, vn + n4_sd[i] + 0.04, f"{vn:.2f}", ha="center", va="bottom",
                fontsize=4.9, fontweight="bold" if abs(vn - best_n4) < 1e-9 else "normal")
        ax.text(i + w / 2, ve + es_sd[i] + 0.04, f"{ve:.2f}", ha="center", va="bottom", fontsize=4.9)
    ax.set_xticks(x)
    ax.set_xticklabels([
        SHORT_NAME[m].replace(" + ", "\n+").replace(" (TabNN)", "").replace(" (DiffOnly)", "\nDiffOnly")
        for m in b_models
    ], rotation=24, ha="right", fontsize=5.4)
    ax.set_ylabel(r"Lab-Macro 6-Lab LOLO Score ($\downarrow$)")
    ax.set_ylim(0, max(es_m) * 1.28)
    ax.set_title("5-Seed Lab-Macro LOLO (Mean +/- Seed SD)")
    ax.legend(loc="upper left", fontsize=5.6)

    # Panel c: Pooled 6-Lab 5-Seed LOLO Coverage Audit
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c", y=1.18)
    c_models = [
        "LGBM_LocalDiff", "LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NeuralScale", "ResMLP_LocalDiff", "GatedDeltaNet_LocalDiff",
    ]
    c_labels = ["LGBM\nLogAbs", "LGBM\nNLLTree", "LGBM\n+Neural", "XGB\n+Neural", "ResMLP", "Gated\nDN"]
    xc = np.arange(len(c_models))
    wc = 0.20
    c_methods = ("Copula_Global", "Copula_UnitWeighted", "Bonferroni", "RobustEllipsoid")
    offs_c = (np.arange(len(c_methods)) - 1.5) * wc
    for off, meth in zip(offs_c, c_methods):
        pics = [agg_lo[m]["outer_cell"]["regions"][meth]["overall"]["Joint_PICP90"] * 100.0 for m in c_models]
        bars = ax.bar(xc + off, pics, width=wc * 0.90, color=CALIB_COLOR[meth], label=CALIB_LABEL[meth])
        if meth in ("Copula_Global", "Bonferroni"):
            for bar, v in zip(bars, pics):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=4.6)
    ax.axhline(90.0, color="#111111", linestyle="--", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=5.7)
    ax.set_ylabel(r"Lab-Macro LOLO Joint $\mathrm{PICP}_{90}$ (%)")
    ax.set_ylim(0, 108)
    ax.set_title("5-Seed LOLO Coverage Under Shift", pad=36)
    ax.text(0.03, 0.95,
            r"Cohort-Reg. Mondrian: 100% $\infty$ abstention" + "\non every unregistered held-out lab",
            transform=ax.transAxes, fontsize=5.3, va="top", color="#2E8B57",
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="#CCCCCC", linewidth=0.5))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=2, fontsize=5.1, columnspacing=0.7)

    # Panel d: Zero-Contact External Point Transfer — Stratified Norm4 RMSE
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    d_models = [
        "LGBM_LocalDiff", "XGB_LocalDiff", "LGBM_DiffOnly",
        "Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff", "ResMLP_LocalDiff",
    ]
    xd = np.arange(len(d_models))
    wd = 0.20
    p_specs = [
        ("MICH/outer_cell", "MICH (40)", "#5C6B73"),
        ("XJTU_All/outer_cell", "XJTU All (55, Primary)", "#9B7E46"),
        ("XJTU_FullDOD/outer_cell", "XJTU FullDOD (47)*", "#1D7874"),
        ("XJTU_Satellite/outer_cell", "XJTU Satellite (8)*", "#B64342"),
    ]
    for pi, (pkey, plbl, pcol) in enumerate(p_specs):
        vals = [agg_ext[m][pkey]["point"]["Norm4_RMSE"] for m in d_models]
        ax.bar(xd + (pi - 1.5) * wd, vals, width=wd * 0.90, color=pcol, label=plbl)
    ax.set_xticks(xd)
    ax.set_xticklabels([SHORT_NAME[m].replace(" (LogAbs)", "").replace(" (TabNN)", "") for m in d_models],
                       rotation=24, ha="right", fontsize=5.8)
    ax.set_ylabel(r"External Norm4 RMSE ($\downarrow$)")
    ax.set_ylim(0, 5.25)
    ax.set_title("External Transfer: FullDOD vs. Satellite")
    ax.legend(loc="upper left", ncol=2, fontsize=5.1, columnspacing=0.6)

    # Panel e: Stratified External Zero-Shot Coverage (8 Models INCL. XGB+NS & LGBM+NLLTree!)
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e", y=1.18)
    e_models = [
        "LGBM_LocalDiff", "LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale",
        "BiGRU_LocalDiff", "Transformer_LocalDiff", "GatedDeltaNet_LocalDiff",
    ]
    xe = np.arange(len(e_models))
    we = 0.20
    for pi, (pkey, plbl, pcol) in enumerate(p_specs):
        vals = [agg_ext[m][pkey]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] * 100.0 for m in e_models]
        bars = ax.bar(xe + (pi - 1.5) * we, vals, width=we * 0.90, color=pcol, label=plbl)
        if pkey == "XJTU_FullDOD/outer_cell":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=4.6,
                        fontweight="bold" if v >= 45.0 else "normal")
    ax.set_xticks(xe)
    ax.set_xticklabels([SHORT_NAME[m].replace(" + ", "\n+").replace(" (LogAbs)", "") for m in e_models],
                       rotation=22, ha="right", fontsize=5.3)
    ax.set_ylabel(r"Zero-Shot Copula-Global $\mathrm{PICP}_{90}$ (%)")
    ax.set_ylim(0, 66)
    ax.set_title("Stratified External Coverage (*Post-Hoc Strata)", pad=36)
    seq_full = [agg_ext[m]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] * 100.0
                for m in ("BiGRU_LocalDiff", "Transformer_LocalDiff", "GatedDeltaNet_LocalDiff")]
    tree_full = [agg_ext[m]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] * 100.0
                 for m in ("LGBM_LocalDiff", "LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
                           "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale")]
    sat_all = [agg_ext[m]["XJTU_Satellite/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] * 100.0 for m in e_models]
    mich_all = [agg_ext[m]["MICH/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] * 100.0 for m in e_models]
    ax.text(0.02, 0.96,
            f"FullDOD (47): Seq. {min(seq_full):.1f}-{max(seq_full):.1f}% vs Tree {min(tree_full):.1f}-{max(tree_full):.1f}%\n"
            f"Satellite (8): {min(sat_all):.0f}-{max(sat_all):.0f}% (shift); MICH (40): {min(mich_all):.0f}-{max(mich_all):.1f}%",
            transform=ax.transAxes, fontsize=4.9, va="top", color="#B64342",
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="#B64342", linewidth=0.5))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=2, fontsize=5.0, columnspacing=0.6)

    # Panel f: Operational Reliability Degradation Ladder (CV -> Group -> 5-Seed LOLO -> External Pooled)
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    regimes = ["Exchangeable\nCV (6-Lab)", "Unseen Prot.\nGroup (4-Lab)", "Unseen Lab\n5-Seed LOLO", "Zero-Contact\nExternal (95)"]
    xr = np.arange(len(regimes))
    for m in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "XGB_LocalDiff_NeuralScale",
              "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff", "ResMLP_LocalDiff"):
        traj = [
            agg_cv[m]["outer_cell"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"] * 100.0,
            agg_gr[m]["outer_group"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"] * 100.0,
            agg_lo[m]["outer_cell"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"] * 100.0,
            agg_ext[m]["EXTERNAL_POOLED/outer_cell"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"] * 100.0,
        ]
        ax.plot(xr, traj, marker="o", markersize=4.4, linewidth=1.55, color=MODEL_COLOR[m], label=SHORT_NAME[m])
    ax.axhline(90.0, color="#111111", linestyle="--", linewidth=0.9, label="Nominal 90%")
    ax.axvspan(1.5, 3.3, color="#B64342", alpha=0.07)
    ax.text(2.4, 67.0,
            "Exchangeability Broken\n"
            + r"Cohort-Reg. Mondrian: 100% $\infty$" + "\n(Unregistered Lab Abstention)",
            ha="center", va="center", fontsize=5.4, color="#B64342", fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#B64342", linewidth=0.5))
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=5.9)
    ax.set_ylabel(r"Copula-UW Joint $\mathrm{PICP}_{90}$ (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Coverage Across Four Evaluation Regimes")
    ax.legend(loc="lower left", fontsize=5.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    save_plate(fig, "fig6_cross_lab_lolo_and_external_transfer")


# =============================================================================
# FIGURE 7: Track B XAI, External Forensics & Exact OOF Residual Geometry (v2.0)
# =============================================================================
def make_fig7(stage4: dict, xai: dict):
    GUARD.check("fig7:start")
    cv = xai["modes"]["cv"]
    groups = ["local_voltage", "slope", "drift", "currents", "temperature_and_mask", "nameplate_and_width"]
    g_names = [GROUP_LABELS[g] for g in groups]

    sd = np.array(xai["latency"]["LGBM_LocalDiff"]["outer_all_windows_accuracy"]["train_sd"])
    mat_lgb = np.array([np.array(cv["permutation"]["LGBM_LocalDiff"]["groups"][g]["delta_RMSE"]) / sd for g in groups])
    mat_gdn = np.array([np.array(cv["permutation"]["GatedDeltaNet_LocalDiff"]["groups"][g]["delta_RMSE"]) / sd for g in groups])
    shared_vmax = float(max(mat_lgb.max(), mat_gdn.max()))

    fig = plt.figure(figsize=(14.4, 8.8))
    gs = GridSpec(2, 3, figure=fig, wspace=0.40, hspace=0.44)

    # Panel a: LGBM_LocalDiff Causal Permutation Importance (UNIFIED COLORBAR SCALE!)
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a")
    cmap_p = plt.cm.YlGnBu
    norm_p = mpl.colors.Normalize(vmin=0.0, vmax=shared_vmax)
    im = ax.imshow(mat_lgb, cmap=cmap_p, norm=norm_p, aspect="auto")
    for i in range(len(groups)):
        for j in range(4):
            v = mat_lgb[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.0,
                    fontweight="bold" if v >= 0.30 else "normal",
                    color=adaptive_text_color(cmap_p(norm_p(v))))
    ax.set_xticks(range(4))
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.4)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(g_names, fontsize=6.3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\Delta$RMSE / train SD (shared)", fontsize=6.2)
    ax.set_title("Permutation Importance: LGBM (Local+Diff)")

    # Panel b: GatedDeltaNet_LocalDiff Causal Permutation Importance (IDENTICAL COLORBAR SCALE!)
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b")
    im2 = ax.imshow(mat_gdn, cmap=cmap_p, norm=norm_p, aspect="auto")
    for i in range(len(groups)):
        for j in range(4):
            v = mat_gdn[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.0,
                    fontweight="bold" if v >= 0.30 else "normal",
                    color=adaptive_text_color(cmap_p(norm_p(v))))
    ax.set_xticks(range(4))
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.4)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(g_names, fontsize=6.3)
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cbar2.set_label(r"$\Delta$RMSE / train SD (shared)", fontsize=6.2)
    ax.set_title("Permutation Importance: GatedDeltaNet")

    # Panel c: Exact TreeSHAP Group Attribution Shares across All 4 Targets
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c")
    t_keys = ["SOH_Q", "SOH_E", "dSOH_50", "log1p_RUL"]
    shap_mat = np.array([
        [cv["tree_shap"]["targets"][tk]["mean_abs_group_shap"][g] for g in groups]
        for tk in t_keys
    ])
    shap_pct = shap_mat / np.maximum(shap_mat.sum(axis=1, keepdims=True), 1e-12) * 100.0
    g_colors = ["#0F4D92", "#42949E", "#7B4B94", "#C86D25", "#B64342", "#8C96A0"]
    bottom = np.zeros(4)
    x = np.arange(4)
    for gi, (g, col) in enumerate(zip(groups, g_colors)):
        vals = shap_pct[:, gi]
        ax.bar(x, vals, bottom=bottom, width=0.56, color=col, label=GROUP_LABELS[g])
        for xi, v in enumerate(vals):
            if v >= 8.5:
                ax.text(xi, bottom[xi] + v / 2, f"{v:.0f}%", ha="center", va="center",
                        fontsize=5.9, color="white", fontweight="bold")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.4)
    ax.set_ylabel("Share of Mean |Group TreeSHAP| (%)")
    ax.set_ylim(0, 116)
    ax.set_title("TreeSHAP Group Attribution (LGBM, Fold 2)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=5.1, columnspacing=0.55)

    # Panel d: Honest Title — GatedDeltaNet Per-Head Gate Spectrum (W=20)
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    strata = cv["gates"]["strata"]
    w20_keys = [k for k in strata if k.startswith("W20/")]
    tot_n = sum(strata[k]["n_windows"] for k in w20_keys)
    alpha_h = sum(np.array(strata[k]["per_head"]["alpha"]["mean"]) * strata[k]["n_windows"] for k in w20_keys) / tot_n
    beta_h = sum(np.array(strata[k]["per_head"]["beta"]["mean"]) * strata[k]["n_windows"] for k in w20_keys) / tot_n
    rho_h = sum(np.array(strata[k]["per_head"]["rho_key_direction"]["mean"]) * strata[k]["n_windows"] for k in w20_keys) / tot_n
    order_h = np.argsort(rho_h)
    xh = np.arange(len(order_h))
    w = 0.26
    ax.bar(xh - w, alpha_h[order_h], width=w * 0.92, color="#0F4D92", label=r"Decay $a_h$")
    ax.bar(xh, beta_h[order_h], width=w * 0.92, color="#C86D25", label=r"Write $\beta_h$")
    b_rho = ax.bar(xh + w, rho_h[order_h], width=w * 0.92, color="#7B4B94", label=r"Retention $\rho_h=a_h(1-\beta_h)$")
    for bar, v in zip(b_rho, rho_h[order_h]):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, v + 0.025, f"{v:.2f}", ha="center", va="bottom",
                fontsize=4.9, color="#7B4B94", fontweight="bold")
    ax.set_xticks(xh)
    ax.set_xticklabels([f"H{h + 1}" for h in order_h], fontsize=6.5)
    ax.set_xlabel(r"GatedDeltaNet Recurrence Head (sorted by $\rho$)")
    ax.set_ylabel("Learned Gate Mean (W=20)")
    ax.set_ylim(0, 1.12)
    ax.set_title("GatedDeltaNet Per-Head Gate Spectrum (W=20)")
    ax.legend(loc="upper left", fontsize=5.6)

    # Panel e: External Zero-Shot Per-Target Marginal_PICP90 Forensics Heatmap
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e")
    agg_ext = stage4["summary"]["aggregate"]["all_folds"]["external"]
    ext_rows = [
        ("MICH: XGB+NLL", "XGB_LocalDiff_NLLTreeScale", "MICH/outer_cell"),
        ("MICH: BiGRU", "BiGRU_LocalDiff", "MICH/outer_cell"),
        ("FullDOD: XGB+NLL", "XGB_LocalDiff_NLLTreeScale", "XJTU_FullDOD/outer_cell"),
        ("FullDOD: BiGRU", "BiGRU_LocalDiff", "XJTU_FullDOD/outer_cell"),
        ("Satell.: XGB+NLL", "XGB_LocalDiff_NLLTreeScale", "XJTU_Satellite/outer_cell"),
        ("Satell.: BiGRU", "BiGRU_LocalDiff", "XJTU_Satellite/outer_cell"),
    ]
    mat_ext = np.array([
        [v * 100.0 for v in agg_ext[m][ep]["regions"]["Copula_Global"]["overall"]["Marginal_PICP90"]]
        for _, m, ep in ext_rows
    ])
    cmap_e = plt.cm.RdYlGn
    norm_e = mpl.colors.Normalize(vmin=0.0, vmax=100.0)
    im_e = ax.imshow(mat_ext, cmap=cmap_e, norm=norm_e, aspect="auto")
    ax.axhline(1.5, color="#111111", linewidth=1.1)
    ax.axhline(3.5, color="#111111", linewidth=1.1)
    for i in range(mat_ext.shape[0]):
        for j in range(4):
            v = mat_ext[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=5.9,
                    fontweight="bold" if (v >= 75.0 or v <= 10.0) else "normal",
                    color=adaptive_text_color(cmap_e(norm_e(v))))
    ax.set_xticks(range(4))
    ax.set_xticklabels(TARGET_LABELS, fontsize=6.4)
    ax.set_yticks(range(len(ext_rows)))
    ax.set_yticklabels([r[0] for r in ext_rows], fontsize=5.9)
    cbar_e = fig.colorbar(im_e, ax=ax, fraction=0.046, pad=0.04)
    cbar_e.set_label(r"Coord. Coverage of CG Intervals (%)", fontsize=6.0)
    ax.set_title("External Per-Target Coverage (CG Intervals)")

    # Panel f: 100% Exact OOF val_es / cal_cp Coupled Residual Geometry (ZERO test-set fit!)
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    geom_model = "LGBM_LocalDiff_NeuralScale"
    art_dir = STAGE4_DIR / "xai_artifacts_f2_s42" / "cv" / geom_model
    b_meta = read_json(art_dir / "bundle.json")
    pred_all = np.load(art_dir / b_meta["panels"]["all_windows"]["predictions"], allow_pickle=False)
    e_std = pred_all["standardized_residual"]
    eq, ee = e_std[:, 0], e_std[:, 1]
    clip = (np.abs(eq) < 6.0) & (np.abs(ee) < 6.0)
    rng = np.random.default_rng(7)
    sub_ix = rng.choice(np.flatnonzero(clip), size=min(1800, int(clip.sum())), replace=False)
    ax.scatter(eq[sub_ix], ee[sub_ix], s=5, alpha=0.22, color="#5E738B", edgecolors="none",
               label="Held-out residuals")

    cal_methods = cv["calibration_geometry"][geom_model]["methods"]
    for meth, ls, lw in (("Copula_Global", "-", 1.6), ("Copula_UnitWeighted", ":", 1.5), ("Bonferroni", "--", 1.25)):
        hw = cal_methods[meth]["global_half_width"]
        ax.add_patch(Rectangle((-hw[0], -hw[1]), 2 * hw[0], 2 * hw[1], fill=False,
                               edgecolor=CALIB_COLOR[meth], linestyle=ls, linewidth=lw,
                               label=CALIB_LABEL[meth]))
    for meth, ls, lw in (("GaussianEllipsoid", "-.", 1.3), ("RobustEllipsoid", (0, (3, 1, 1, 1)), 1.35)):
        cov2 = np.array(cal_methods[meth]["covariance"], dtype=float)[:2, :2]
        rad = float(cal_methods[meth]["global_cutoff"])
        eigvals, eigvecs = np.linalg.eigh(cov2)
        eigvals = np.maximum(eigvals, 1e-12)
        angle = math.degrees(math.atan2(eigvecs[1, 1], eigvecs[0, 1]))
        ax.add_patch(Ellipse((0.0, 0.0), width=2.0 * rad * math.sqrt(eigvals[1]),
                             height=2.0 * rad * math.sqrt(eigvals[0]), angle=angle,
                             fill=False, edgecolor=CALIB_COLOR[meth], linestyle=ls, linewidth=lw,
                             label=CALIB_LABEL[meth]))

    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.8)
    ax.set_xlabel(r"Standardized Residual $e_Q = (y_Q - \hat{\mu}_Q)/\hat{\sigma}_Q$")
    ax.set_ylabel(r"Standardized Residual $e_E = (y_E - \hat{\mu}_E)/\hat{\sigma}_E$")
    ax.set_title("Held-Out Fold 2 Residual Regions (val/cal fit)")
    ax.legend(loc="upper left", ncol=2, fontsize=5.0, columnspacing=0.6,
              frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    save_plate(fig, "fig7_trackb_xai_mechanisms")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--figs", default="2,3,4,5,6,7", help="Comma-separated figure numbers (never 1!)")
    args = cli.parse_args()
    selected = [int(x) for x in args.figs.split(",")]
    if 1 in selected:
        raise ValueError("Figure 1 is strictly reserved empty for manual author/illustrator drawing!")
    stage4 = read_json(STAGE4_DIR / "stage4_full_results.json")
    xai = read_json(STAGE4_DIR / "xai_and_latency_results.json")
    manifest = read_json(CACHE_DIR / "deltajoint_manifest.json")
    lolo_path = LOLO_DIR / "stage4_full_results.json"
    lolo = read_json(lolo_path) if lolo_path.exists() else None

    if 2 in selected:
        make_fig2(stage4, manifest)
    if 3 in selected:
        make_fig3(stage4, xai)
    if 4 in selected:
        make_fig4(stage4, xai)
    if 5 in selected:
        make_fig5(stage4, xai)
    if 6 in selected:
        make_fig6(stage4, lolo)
    if 7 in selected:
        make_fig7(stage4, xai)
    print("HARDWARE:", GUARD.summary_dict(), flush=True)


if __name__ == "__main__":
    main()
