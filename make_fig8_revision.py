"""Generate Figure 8: Major Revision 2x2 Scale Factorial, 5-Way CUW Ablation,
Few-Shot Target Recalibration, Covariate OOD Risk-Coverage, Stronger SOH_E Proxies,
and Maintenance Screening Decision Cost.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

WORKSPACE = Path(__file__).resolve().parent
REV_JSON = WORKSPACE / "data" / "results_008" / "stage4_full" / "revision_experiments_results.json"
FIG_DIR = WORKSPACE / "figures"
SUB_FIG_DIR = WORKSPACE / "outputs" / "figures"


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def add_panel_label(ax, label, x=-0.12, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left")


def make_fig8():
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SUB_FIG_DIR.mkdir(parents=True, exist_ok=True)
    rev = json.loads(REV_JSON.read_text(encoding="utf-8"))

    e1 = rev["exp1_factorial_and_cuw_ablation"]
    e2 = rev["exp2_fewshot_recalibration"]
    e3 = rev["exp3_covariate_ood_gating"]
    e4 = rev["exp4_energy_proxies_and_decision_rule"]

    fig = plt.figure(figsize=(14.4, 8.9))
    gs = GridSpec(2, 3, figure=fig, wspace=0.36, hspace=0.44)

    # -------------------------------------------------------------------------
    # Panel a: Complete 2x2 Scale Factorial (Group outer_group, n=25)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a", y=1.14)
    cells = ("Tree_LogAbs", "Tree_FisherNLL", "MLP_LogAbs", "MLP_GaussianNLL")
    cell_lbl = ("Tree +\nLogAbs", "Tree +\nFisher-NLL", "MLP +\nLogAbs", "MLP +\nGauss-NLL")
    cell_col = ("#94A3B8", "#0F766E", "#7C3AED", "#D97706")
    x = np.arange(2)  # LGBM, XGB
    w = 0.19
    y_cap = 5.0
    for ci, (sc, lbl, col) in enumerate(zip(cells, cell_lbl, cell_col)):
        vals = [e1["factorial_2x2"]["group"][b]["cells"][sc]["CUW"]["Joint_Winkler90"] for b in ("LGBM_LocalDiff", "XGB_LocalDiff")]
        snls = [e1["factorial_2x2"]["group"][b]["cells"][sc]["CUW"]["SNL_Joint_PICP90"] * 100.0 for b in ("LGBM_LocalDiff", "XGB_LocalDiff")]
        disp_vals = [min(v, y_cap) for v in vals]
        bars = ax.bar(x + (ci - 1.5) * w, disp_vals, width=w * 0.90, color=col, label=lbl.replace("\n", " "))
        for bar, v, dv, s in zip(bars, vals, disp_vals, snls):
            bx = bar.get_x() + bar.get_width() / 2
            if v > y_cap:
                bar.set_hatch("///")
                bar.set_edgecolor("#4C1D95")
                ax.plot([bar.get_x() + 0.01, bar.get_x() + bar.get_width() - 0.01], [y_cap - 0.35, y_cap - 0.15], color="white", lw=1.8, zorder=5)
                ax.plot([bar.get_x() + 0.01, bar.get_x() + bar.get_width() - 0.01], [y_cap - 0.55, y_cap - 0.35], color="white", lw=1.8, zorder=5)
                lbl_txt = f"{v:.1f}*\n({s:.0f}%)"
            else:
                lbl_txt = f"{v:.2f}\n({s:.0f}%)"
            ax.text(
                bx, dv + 0.09,
                lbl_txt,
                ha="center", va="bottom", fontsize=5.2,
                fontweight="bold" if (s >= 80.0 or v > y_cap) else "normal",
                color="#7C2D12" if v > y_cap else ("#B91C1C" if s < 65.0 else "#1E293B"),
            )
    ax.set_xticks(x)
    ax.set_xticklabels(["Frozen LGBM Anchor\n(Group outer_group)", "Frozen XGB Anchor\n(Group outer_group)"], fontsize=6.6)
    ax.set_ylabel(r"CUW Normalized Interval Score W90 ($\downarrow$)")
    ax.set_ylim(0, 6.55)
    ax.text(0.98, 0.98, "*capped at 5.0 (true 11.8)", transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color="#7C2D12", style="italic")
    ax.set_title("2x2 Scale Factorial (Labels: W90 & SNL PICP)", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=5.3, columnspacing=0.7)

    # -------------------------------------------------------------------------
    # Panel b: 5-Way CUW Factor Ablation + Statistical Baselines (Group, n=25)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b", y=1.14)
    ab_keys = (
        ("CUW_WeightOnly_minus_CG", "Unit Weights Only"),
        ("CUW_CapOnly_minus_CG", "Shared Cap Only"),
        ("CUW_TailOnly_minus_CG", "Relative Tail Only"),
        ("CUW_WeightAndCap_minus_CG", "Weights + Cap"),
        ("Copula_UnitWeighted_minus_CG", "Full CUW (All 3)"),
        ("MaxAbsNorm_minus_CG", "MaxAbsNorm (No CDF)"),
        ("Homoscedastic_Copula_minus_CG", "Homoscedastic Copula"),
    )
    y_pos = np.arange(len(ab_keys))
    h = 0.34
    for bi, (base, sc, col, lbl, dy) in enumerate((
        ("LGBM_LocalDiff", "Tree_FisherNLL", "#0F766E", "LGBM + Fisher-NLL", -h / 2),
        ("XGB_LocalDiff", "MLP_GaussianNLL", "#D97706", "XGB + NeuralScale", +h / 2),
    )):
        d_sub = e1["cuw_ablation"]["group"][base][sc]["paired_vs_CG"]
        diffs = [d_sub[k]["W90"]["diff"] for k, _ in ab_keys]
        err_lo = [max(0.0, d_sub[k]["W90"]["diff"] - d_sub[k]["W90"]["ci_lo"]) for k, _ in ab_keys]
        err_hi = [max(0.0, d_sub[k]["W90"]["ci_hi"] - d_sub[k]["W90"]["diff"]) for k, _ in ab_keys]
        ax.barh(y_pos + dy, diffs, height=h * 0.88, color=col, alpha=0.88, label=lbl,
                xerr=[err_lo, err_hi], error_kw=dict(ecolor="#1E293B", lw=0.75, capsize=1.8))
    ax.axvline(0.0, color="#111111", lw=0.9, ls="--")
    for z_idx in (1, 2):
        ax.text(0.025, z_idx, "0.000 (null effect)", va="center", ha="left", fontsize=5.2, color="#64748B", style="italic")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in ab_keys], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$W90 vs. Copula-Global (95% Cluster CI; $<0$ better)")
    ax.set_title("5-Way CUW Ablation & Simple Baselines (Group)", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=5.3)

    # -------------------------------------------------------------------------
    # Panel c: Target-Cohort Few-Shot Zero-Retrain Recalibration (100 Splits)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    add_panel_label(ax, "c", y=1.14)
    n_grid_ext = [0, 9, 12, 20, 30]

    def extract_curve(d_node, grid):
        means, p05, p95 = [], [], []
        for n in grid:
            if n == 0:
                v = d_node["n_cal_0_zeroshot"]["CUW"]["Joint_PICP90"] * 100.0
                means.append(v); p05.append(v); p95.append(v)
            else:
                k = f"n_cal_{n}"
                if k in d_node and d_node[k]["CUW"]["Joint_PICP90"] is not None:
                    s = d_node[k]["CUW"]["Joint_PICP90"]
                    means.append(s["mean"] * 100.0)
                    p05.append(s["p05"] * 100.0)
                    p95.append(s["p95"] * 100.0)
                else:
                    means.append(np.nan); p05.append(np.nan); p95.append(np.nan)
        return np.array(means), np.array(p05), np.array(p95)

    m_mich, lo_mich, hi_mich = extract_curve(e2["external_fold2_cv"]["LGBM_LocalDiff_NLLTreeScale"]["MICH"], n_grid_ext)
    m_xjtu, lo_xjtu, hi_xjtu = extract_curve(e2["external_fold2_cv"]["GatedDeltaNet_LocalDiff"]["XJTU_FullDOD"], n_grid_ext)

    # 6-lab LOLO macro-mean curve for LGBM_NeuralScale (n=0,9,12,20,30)
    lolo_curves = [extract_curve(e2["lolo_seed42"][lab]["LGBM_LocalDiff_NeuralScale"], n_grid_ext)[0] for lab in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")]
    m_lolo = np.nanmean(np.vstack(lolo_curves), axis=0)

    ax.fill_between(n_grid_ext, lo_mich, hi_mich, color="#0F4D92", alpha=0.14)
    ax.plot(n_grid_ext, m_mich, marker="o", ms=4.2, lw=1.6, color="#0F4D92", label="Ext. MICH (LGBM+NLLTree)")
    ax.fill_between(n_grid_ext, lo_xjtu, hi_xjtu, color="#7C3AED", alpha=0.14)
    ax.plot(n_grid_ext, m_xjtu, marker="s", ms=4.0, lw=1.6, color="#7C3AED", label="Ext. XJTU FullDOD (GDN)")
    ax.plot(n_grid_ext, m_lolo, marker="^", ms=4.2, lw=1.5, ls="-.", color="#0F766E", label="6-Lab LOLO Mean (LGBM+NS)")
    ax.axhline(90.0, color="#111111", lw=0.95, ls="--", label="Nominal 90%")
    ax.axvline(9, color="#B91C1C", lw=0.8, ls=":")
    ax.text(9.6, 18.0, "Min. finite $n_{\\mathrm{cal}}=9$\n(XJTU Sat. $n=8$: abstain)", fontsize=5.2, color="#B91C1C",
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="#FCA5A5", lw=0.5))
    ax.set_xticks(n_grid_ext)
    ax.set_xlabel(r"Target-Cohort Calibration Cells $n_{\mathrm{cal}}$ (Zero Retrain)")
    ax.set_ylabel(r"Held-Out Target Joint $\mathrm{PICP}_{90}$ (%)")
    ax.set_ylim(-3, 108)
    ax.set_title("Few-Shot Target Recalibration (100 Disjoint Splits)", pad=24)
    ax.legend(loc="lower right", fontsize=5.2)

    # -------------------------------------------------------------------------
    # Panel d: Unsupervised Covariate-Only OOD Risk-Coverage Curve (Mixed ID+Ext)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "d")
    rc = e3["risk_coverage_mixed_id_plus_external"]["LGBM_LocalDiff_NeuralScale"]
    qs = ("keep_100pct", "keep_90pct", "keep_80pct", "keep_70pct", "keep_60pct", "keep_50pct")
    acc_m = [rc["mahalanobis_curve"][q]["accept_rate"] * 100.0 for q in qs]
    pic_m = [rc["mahalanobis_curve"][q]["Joint_PICP90"] * 100.0 for q in qs]
    w90_m = [rc["mahalanobis_curve"][q]["W90"] for q in qs]
    acc_k = [rc["knn10_curve"][q]["accept_rate"] * 100.0 for q in qs]
    pic_k = [rc["knn10_curve"][q]["Joint_PICP90"] * 100.0 for q in qs]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1, = ax.plot(acc_m, pic_m, marker="o", ms=4.2, lw=1.6, color="#0F4D92", label="Mahalanobis PICP (left)")
    l2, = ax.plot(acc_k, pic_k, marker="s", ms=3.8, lw=1.4, ls="--", color="#0F766E", label="10-NN PICP (left)")
    l3, = ax2.plot(acc_m, w90_m, marker="^", ms=4.0, lw=1.4, ls=":", color="#D97706", label="Mahalanobis W90 (right)")
    reg_pt = rc["gates"]["registry_only"]
    l4 = ax.scatter([reg_pt["accept_rate"] * 100.0], [reg_pt["Joint_PICP90"] * 100.0],
                    s=68, marker="*", color="#B91C1C", zorder=6, label="Registry-Only Gate")
    ax.axhline(90.0, color="#111111", lw=0.8, ls="--")
    au_ext = e3["external_ood_detection"]["EXTERNAL_POOLED"]["mahalanobis"]["auroc"]
    au_sat = e3["external_ood_detection"]["XJTU_Satellite"]["knn10"]["auroc"]
    au_snl = e3["intra_lab_group_snl_detection"]["mahalanobis"]["auroc"]
    ax.text(
        0.97, 0.04,
        f"Covariate OOD AUROC (label-free):\n"
        f"Ext. Pooled: {au_ext:.3f} | Sat.: {au_sat:.3f}\n"
        f"Intra-lab SNL shift: {au_snl:.3f}",
        transform=ax.transAxes, fontsize=5.2, va="bottom", ha="right", color="#1E293B",
        bbox=dict(facecolor="white", alpha=0.94, edgecolor="#CBD5E1", lw=0.5),
    )
    ax.set_xlabel("Acceptance Rate on Mixed ID + External Stream (%)")
    ax.set_ylabel(r"Accepted-Only Joint $\mathrm{PICP}_{90}$ (%)", color="#0F4D92")
    ax2.set_ylabel(r"Accepted-Only W90 ($\downarrow$)", color="#D97706")
    ax.set_ylim(48, 104)
    ax2.set_ylim(1.2, 5.65)
    ax.set_xlim(46, 104)
    ax.set_title("Unsupervised Covariate OOD Risk-Coverage")
    ax.legend(handles=[l1, l2, l3, l4], loc="upper right", fontsize=4.9, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel e: Stronger Conditional-Oracle SOH_E Proxies vs Blind Models (Fold 2)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "e")
    p_keys = (
        ("OracleQ_LabMedian", "Oracle-Q +\nLab Median"),
        ("OracleQ_Ridge_Nameplate", "Oracle-Q +\nRidge(NP)"),
        ("OracleQ_GBDT_Operating_NoVoltage", "Oracle-Q +\nGBDT(I,T,NP)"),
        ("Blind_LGBM_LocalDiff", "Blind LGBM\n(No SOH_Q)"),
        ("Blind_GatedDeltaNet_LocalDiff", "Blind GDN\n(No SOH_Q)"),
    )
    xp = np.arange(len(p_keys))
    wp = 0.36
    cv_vals = [e4["stronger_soh_e_proxies"]["cv"][k]["RMSE_pp"] for k, _ in p_keys]
    gr_vals = [e4["stronger_soh_e_proxies"]["group"][k]["RMSE_pp"] for k, _ in p_keys]
    b1 = ax.bar(xp - wp / 2, cv_vals, width=wp * 0.92, color="#0F4D92", label="CV Fold 2 (all_windows)")
    b2 = ax.bar(xp + wp / 2, gr_vals, width=wp * 0.92, color="#0F766E", alpha=0.72, hatch="///", edgecolor="#1E293B", lw=0.4, label="Group Fold 2 (all_windows)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3)
    ax.axvline(2.5, color="#64748B", lw=0.8, ls=":")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in p_keys], fontsize=5.6)
    ax.set_ylabel(r"$\mathrm{SOH}_E^{\mathrm{mid}}$ RMSE (pp, $\downarrow$)")
    ax.set_ylim(0, max(max(cv_vals), max(gr_vals)) * 1.25)
    ax.set_title(r"Conditional-Oracle $\mathrm{SOH}_E^{\mathrm{mid}}$ Proxies vs. Blind")
    ax.legend(loc="upper right", fontsize=5.3)

    # -------------------------------------------------------------------------
    # Panel f: Maintenance / Second-Life Screening Decision Cost (Mixed ID+Ext)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    add_panel_label(ax, "f")
    dec = e4["maintenance_screening_decision"]["Mixed_ID_plus_External"]["standard_85_150"]
    d_keys = (
        ("Point_Only", "Point\nOnly"),
        ("Marginal", "Marginal\n(90%)"),
        ("Bonferroni", "Bonf.\n(90%)"),
        ("Copula_Global", "Copula\nGlobal"),
        ("Copula_UnitWeighted", "Copula\nUW"),
        ("Registry_plus_CUW", "Registry\n+ CUW"),
        ("Hybrid_Registry_OOD_plus_CUW", "Hybrid\nOOD+CUW"),
    )
    xd = np.arange(len(d_keys))
    costs = [dec[k]["cost_ratio_10"] for k, _ in d_keys]
    fars = [dec[k]["FAR_of_hazardous"] * 100.0 for k, _ in d_keys]
    cols_d = ["#B91C1C", "#D97706", "#64748B", "#2563EB", "#0F766E", "#15803D", "#1E3A5F"]
    bars = ax.bar(xd, costs, width=0.62, color=cols_d, alpha=0.90)
    for bar, c, f in zip(bars, costs, fars):
        ax.text(
            bar.get_x() + bar.get_width() / 2, c + 0.022,
            f"{c:.2f}\nFAR\n{f:.1f}%",
            ha="center", va="bottom", fontsize=4.5,
            linespacing=1.05,
            fontweight="bold" if f == 0.0 else "normal",
            color="#15803D" if f == 0.0 else ("#B91C1C" if f > 10.0 else "#1E293B"),
        )
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in d_keys], fontsize=5.6)
    ax.set_ylabel(r"Asymmetric Screening Cost ($C_{\mathrm{FA}}=10, C_{\mathrm{FR}}=1$, $\downarrow$)")
    ax.set_ylim(0, max(costs) * 1.32)
    ax.set_title("Second-Life Screening Cost (Mixed ID + External)")

    for ext in ("pdf", "svg", "png"):
        out = FIG_DIR / f"fig8_revision_ablations_and_recalibration.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}", flush=True)
    plt.close(fig)

    shutil.copy2(
        FIG_DIR / "fig8_revision_ablations_and_recalibration.pdf",
        SUB_FIG_DIR / "fig8_revision_ablations_and_recalibration.pdf",
    )
    print(f"Copied -> {SUB_FIG_DIR / 'fig8_revision_ablations_and_recalibration.pdf'}", flush=True)


if __name__ == "__main__":
    make_fig8()
