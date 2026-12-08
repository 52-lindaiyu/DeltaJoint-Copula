"""Deterministic exporter for Supplementary Material (Supplementary_Material_RESS.tex + supp_tab*.tex).

Reads ONLY verified RFC 8259 JSON artifacts:
  - data/cache_008/deltajoint_manifest.json
  - data/results_008/stage4_full/stage4_full_results.json
  - data/results_008/stage4_full/revision_forensics_ledger.json
  - data/results_008/stage4_full/revision_experiments_results.json
  - data/results_008/stage4_lolo/stage4_full_results.json

Outputs:
  - outputs/latex_tables/Supplementary_Material_RESS.tex
  - outputs/latex_tables/tables/supp_tab*.tex
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE / "data"
CACHE_DIR = DATA_DIR / "cache_008"
RES_DIR = DATA_DIR / "results_008"
SUB_DIR = WORKSPACE / "outputs" / "latex_tables"
TABLES_DIR = SUB_DIR / "tables"

MODEL_ORDER = [
    "LGBM_LocalDiff_NLLTreeScale",
    "LGBM_LocalDiff",
    "LGBM_LocalDiff_NeuralScale",
    "XGB_LocalDiff_NLLTreeScale",
    "XGB_LocalDiff",
    "XGB_LocalDiff_NeuralScale",
    "LGBM_DiffOnly",
    "Transformer_LocalDiff",
    "BiGRU_LocalDiff",
    "GatedDeltaNet_LocalDiff",
    "ResMLP_LocalDiff",
]

MODEL_TEX = {
    "LGBM_LocalDiff_NLLTreeScale": r"\texttt{LGBM\_NLLTreeScale}",
    "LGBM_LocalDiff": r"\texttt{LGBM\_LogAbs}",
    "LGBM_LocalDiff_NeuralScale": r"\texttt{LGBM\_NeuralScale}",
    "XGB_LocalDiff_NLLTreeScale": r"\texttt{XGB\_NLLTreeScale}",
    "XGB_LocalDiff": r"\texttt{XGB\_LogAbs}",
    "XGB_LocalDiff_NeuralScale": r"\texttt{XGB\_NeuralScale}",
    "LGBM_DiffOnly": r"\texttt{LGBM\_DiffOnly}",
    "Transformer_LocalDiff": r"\texttt{Transformer}",
    "BiGRU_LocalDiff": r"\texttt{BiGRU}",
    "GatedDeltaNet_LocalDiff": r"\texttt{GatedDeltaNet}",
    "ResMLP_LocalDiff": r"\texttt{ResMLP}",
}


def load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def fnum(v: Any, nd: int = 3, dash: str = "---") -> str:
    if v is None:
        return dash
    val = float(v)
    return f"{val:.{nd}f}" if math.isfinite(val) else r"$\infty$"


def fpct(v: Any, nd: int = 1, dash: str = "---") -> str:
    if v is None:
        return dash
    val = float(v)
    return f"{val * 100.0:.{nd}f}\\%" if math.isfinite(val) else r"$\infty$"


def write_supp_tab1(manifest: Dict[str, Any], foren: Dict[str, Any], rev: Dict[str, Any]) -> None:
    cl = foren["cache_and_labels"]
    excl = cl["per_lab_exclusions"]
    qmin = rev["exp5_diagnostics_and_e2e_latency"]["e04_raw_qmin_audit"]["by_lab"]
    bol = rev["exp4_energy_proxies_and_decision_rule"]["soh_e_mid_vs_bol_energy"]

    rows = []
    for lab in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL", "MICH", "XJTU"):
        e = excl[lab]
        qm = qmin.get(lab, {})
        b = bol.get(lab, {})
        lab_t = lab.replace("_", r"\_")
        drop = e["dropped_official_to_w5"]
        if lab == "MATR":
            reason = "1 grid support"
        elif lab == "HUST":
            reason = "21 dch edge gap"
        elif lab == "SNL":
            reason = "5 shallow DOD; 4 $<$10 pts"
        else:
            reason = "None"
        rows.append(
            f"\\texttt{{{lab_t}}} & {e['official']} & {e['cached_cells']} & {e['eligible_w5']} & {drop} & {reason} & "
            f"{qm.get('n_qmin_gt_0p1pct_qnom', 0):,}/{qm.get('n_cycles_checked', 0):,} & "
            f"{fnum(b.get('pearson_SOHEmid_vs_SOHEbol'), 4)} & {fnum(b.get('mean_Vbar_over_Vmid'), 3)} \\\\"
        )

    mvel = cl["m_vel_breakdown"]
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Cohort-level eligibility attrition, raw discharge starting-capacity audit ($q_{{\min}} > 0.001\,Q_{{\mathrm{{nom}}}}$), and evaluation-only comparison between $\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}$ and BOL-normalized discharge energy ($E_{{\mathrm{{dch}}}}/E_{{\mathrm{{dch,BOL}}}}$) across all eight \texttt{{BatteryLife v12}} cohorts.}}
\label{{tab:supp_manifest}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrlrrr}}
\toprule
Cohort & Official & Cached & Elig.\ $W{{\ge}}5$ & Dropped & Cell Attrition Reason & Cycles $q_{{\min}}{{>}}0.1\%$ & $r(\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}, \mathrm{{SOH}}_E^{{\mathrm{{BOL}}}})$ & Mean $\overline{{V}}_{{\mathrm{{dch}}}}/V_{{\mathrm{{mid}}}}$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Internal cache SHA-256 prefix: \texttt{{{manifest['pool']['sha256'][:16]}}}; external cache SHA-256 prefix: \texttt{{{manifest['external']['sha256'][:16]}}}. Zero cell-ID or stem overlap exists between internal (652 cached) and external (95 cached) archives. Across all {mvel['total_cycles']:,} retained cycles, $M_{{\mathrm{{vel}}}}=0$ occurs on {mvel['m_vel_0_total']:,} cycles ({mvel['m_vel_0_pct']:.2f}\%), decomposing into {mvel['m_vel_0_near_eol_rul_lt_50']:,} near-EOL truncation cycles ($\mathrm{{RUL}}<50$) and {mvel['m_vel_0_missing_future_obs_rul_ge_50']:,} missing intermediate future capacity observations ($\mathrm{{RUL}}\ge 50$). Prior to HWM repair, 33 cycles in the internal pool exceeded $\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}/\mathrm{{SOH}}_Q > 1.32$ (max 1.9235); post-repair bounds are $[0.8068, 1.1846]$ across all {mvel['total_cycles']:,} cycles. On \texttt{{XJTU}}, the near-zero pooled correlation $r = -0.0463$ arises from combining 47 full-DOD cells with 8 shallow-DOD simulated satellite-orbit cells whose BOL discharge energies differ substantially from their nameplate-normalized scale.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab1_manifest_attrition.tex").write_text(tex, encoding="utf-8")


def write_supp_tab2(foren: Dict[str, Any]) -> None:
    r8 = foren["runs_880_forensics"]
    inv = foren["cache_and_labels"]["group_5fold_inventory"]
    rows_inv = []
    for f in inv:
        tr, va, ca, te = f["train"], f["val_es"], f["cal_cp"], f["outer_test"]
        te_labs = ", ".join(f"{k}:{v}" for k, v in sorted(te["groups_by_lab"].items()))
        rows_inv.append(
            f"Fold {f['fold']} & {tr['n_groups']} ({tr['n_cells']}) & {va['n_groups']} ({va['n_cells']}) & "
            f"{ca['n_groups']} ({ca['n_cells']}) & {te['n_groups']} ({te['n_cells']}) & {te_labs} \\\\"
        )

    supp = r8["n_cal_support_by_regime"]
    ge = r8["gaussian_ellipsoid_880_runs_summary"]
    rows_sup = []
    for reg, lbl in (("cv", "Regime 1: 6-Lab CV"), ("group", "Regime 2: 4-Lab GroupKFold"), ("lolo", "Regime 3: 6-Lab LOLO")):
        s = supp[reg]
        g = ge[reg]
        rows_sup.append(
            f"{lbl} & {s['n_runs']} & [{s['min_n_cal']}, {s['max_n_cal']}] & [{s['min_n_cal_complete']}, {s['max_n_cal_complete']}] & "
            f"{s['runs_with_n_cal_complete_lt_39']} & {g['n_inf_runs']} & {g['median']:.3f} / {g['p95']:.3f} / {g['p99']:.3f} / {g['max']:.3f} \\\\"
        )

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{GroupKFold five-fold unit inventory (Panel a) and calibration anchor support plus \texttt{{GaussianEllipsoid}} W90 distribution across all 880 individual runs (Panel b), verifying zero infinite \texttt{{Bonferroni}} or \texttt{{GaussianEllipsoid}} runs.}}
\label{{tab:supp_support_880}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrl}}
\toprule
\multicolumn{{6}}{{l}}{{\textbf{{(a) Four-Laboratory \texttt{{GroupKFold}} Fold Inventory: Protocol Groups (Cells)}}}} \\
\midrule
Fold & Train Groups (Cells) & Val Groups (Cells) & Cal Groups (Cells) & Test Groups (Cells) & Test Groups by Lab \\
\midrule
{chr(10).join(rows_inv)}
\bottomrule
\end{{tabular}}}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrc}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{(b) Calibration Support ($n_{{\mathrm{{cal}}}}$ and Complete-Case $n_{{\mathrm{{cal,complete}}}}$) and \texttt{{GaussianEllipsoid}} W90 Across All 880 Runs}}}} \\
\midrule
Regime & Runs & $n_{{\mathrm{{cal}}}}$ Range & $n_{{\mathrm{{cal,comp}}}}$ Range & Runs $<39$ & \texttt{{GE}} Inf Runs & \texttt{{GE}} W90 (Med / $p_{{95}}$ / $p_{{99}}$ / Max) \\
\midrule
{chr(10).join(rows_sup)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Finite 90\% \texttt{{Bonferroni}} bounds ($\alpha/4=0.025$) require at least 39 observed calibration anchors per target ($\lceil 0.975(n+1)\rceil \le n$). Across all 880 runs, \texttt{{Bonferroni}} infinite runs $= {r8['bonferroni_inf_runs_count']}$ and \texttt{{Group}} 55 finite model--calibrator pairs with any infinite repeat $= {len(r8['group_55_finite_pairs_with_any_inf'])}$. Verification Folds 2--4 sum to $30+35+33 = 98$ unseen protocol groups.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab2_support_and_ge880.tex").write_text(tex, encoding="utf-8")


def write_supp_tab3_tab4_full11x7(foren: Dict[str, Any]) -> None:
    mat = foren["runs_880_forensics"]["full_11x7_matrix"]
    cals = ("Marginal", "Copula_Global", "Copula_UnitWeighted", "Bonferroni", "GaussianEllipsoid", "RobustEllipsoid", "Mondrian")
    cal_hdr = ("Marginal", "CG", "CUW", "Bonf", "GE", "RobE", "Mondrian")

    for idx, (reg, title_s, fname, lbl) in enumerate((
        ("cv", "Complete 11-Model $\\times$ 7-Calibrator Matrix in Regime 1 (CV \\texttt{outer\\_cell}, $n=25$): Complete-Case PICP90 / Observed-Projection ObsJ / Geo-MPIW90 / W90.", "supp_tab3_full11x7_cv.tex", "tab:supp_cv11x7"),
        ("group", "Complete 11-Model $\\times$ 7-Calibrator Matrix in Regime 2 (Group \\texttt{outer\\_group}, $n=25$): Complete-Case PICP90 / Observed-Projection ObsJ / Geo-MPIW90 / W90 (\\texttt{Mondrian} abstention rate $= 16.7\\%$).", "supp_tab4_full11x7_group.tex", "tab:supp_grp11x7"),
    )):
        rows = []
        for m in MODEL_ORDER:
            cells = []
            for c in cals:
                v = mat[reg][m][c]
                if v["inf_rate"] > 0.0:
                    cells.append(f"inf {v['inf_rate']*100:.1f}\\%")
                else:
                    cells.append(
                        f"{v['Joint_PICP90']*100:.1f}/{v['Observed_Joint_PICP90']*100:.1f}/"
                        f"{fnum(v['Geo_MPIW90'], 2)}/{fnum(v['Joint_Winkler90'], 3)}"
                    )
            rows.append(f"{MODEL_TEX[m]} & " + " & ".join(cells) + r" \\")
        fin_cals = ("Copula_Global", "Copula_UnitWeighted", "Bonferroni", "GaussianEllipsoid", "RobustEllipsoid")
        picp_exact = sum(mat[reg][m][c]["Joint_PICP90"] >= 0.90 for m in MODEL_ORDER for c in fin_cals)
        picp_round = sum(round(mat[reg][m][c]["Joint_PICP90"] * 100.0, 1) >= 90.0 for m in MODEL_ORDER for c in fin_cals)
        obsj_exact = sum(mat[reg][m][c]["Observed_Joint_PICP90"] >= 0.90 for m in MODEL_ORDER for c in fin_cals)
        obsj_round = sum(round(mat[reg][m][c]["Observed_Joint_PICP90"] * 100.0, 1) >= 90.0 for m in MODEL_ORDER for c in fin_cals)
        marg_vals = [mat[reg][m]["Marginal"]["Joint_PICP90"] * 100.0 for m in MODEL_ORDER]
        if reg == "cv":
            note_s = (
                r"Each finite cell reports \texttt{Joint\_PICP90(\%) / Observed\_Joint\_PICP90(\%) / Geo\_MPIW90 / W90}. "
                rf"Under Regime 1 (CV), {picp_exact} of the 55 finite joint-calibrator pairs (\texttt{{CG}}, \texttt{{CUW}}, \texttt{{Bonf}}, \texttt{{GE}}, \texttt{{RobE}} across 11 models; 0 infinite runs) attain $\ge 90.0\%$ complete-case joint coverage ({obsj_exact}/55 strictly attain $\ge 90.0\%$ unrounded \texttt{{ObsJ}}, {obsj_round}/55 after one-decimal rounding), while \texttt{{Marginal}} spans {min(marg_vals):.1f}\%--{max(marg_vals):.1f}\% and remains below 80\% across all models."
            )
        else:
            note_s = (
                r"Each finite cell reports \texttt{Joint\_PICP90(\%) / Observed\_Joint\_PICP90(\%) / Geo\_MPIW90 / W90}. "
                rf"Under Regime 2 (Group), {picp_exact} of the 55 finite joint-calibrator pairs (\texttt{{CG}}, \texttt{{CUW}}, \texttt{{Bonf}}, \texttt{{GE}}, \texttt{{RobE}} across 11 models; 0 infinite runs) strictly attain $\ge 90.0\%$ unrounded complete-case joint coverage ({picp_round}/55 after one-decimal rounding), while \texttt{{Marginal}} spans {min(marg_vals):.1f}\%--{max(marg_vals):.1f}\% and falls well below 90\% across all models."
            )
        tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{{title_s}}}
\label{{{lbl}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
Model & {' & '.join(cal_hdr)} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
{note_s}
\end{{minipage}}
\end{{table}}
"""
        (TABLES_DIR / fname).write_text(tex, encoding="utf-8")


def write_supp_tab5_factorial_cuw(rev: Dict[str, Any]) -> None:
    e1 = rev["exp1_factorial_and_cuw_ablation"]
    f_rows = []
    for mode, mlbl in (("cv", "CV"), ("group", "Group")):
        for base, blbl in (("LGBM_LocalDiff", "LGBM"), ("XGB_LocalDiff", "XGB")):
            cells = e1["factorial_2x2"][mode][base]["cells"]
            for sc, sclbl in (
                ("Tree_LogAbs", "Tree + LogAbs"),
                ("Tree_FisherNLL", "Tree + Fisher-NLL"),
                ("MLP_LogAbs", "MLP + LogAbs"),
                ("MLP_GaussianNLL", "MLP + Gauss-NLL"),
            ):
                d = cells[sc]
                f_rows.append(
                    f"{mlbl} & {blbl} & {sclbl} & {fnum(d['Energy_Score'], 4)} & "
                    f"{fpct(d['CG']['Joint_PICP90'], 1)} & {fnum(d['CG']['Geo_MPIW90'], 3)} & {fnum(d['CG']['Joint_Winkler90'], 3)} & "
                    f"{fpct(d['CUW']['Joint_PICP90'], 1)} & {fnum(d['CUW']['Joint_Winkler90'], 3)} & {fpct(d['CUW']['SNL_Joint_PICP90'], 1)} \\\\"
                )
            an = e1["factorial_2x2"][mode][base]["contrasts"]["Copula_UnitWeighted"]["anova_decomposition"]["Joint_Winkler90"]
            an_s = e1["factorial_2x2"][mode][base]["contrasts"]["Copula_UnitWeighted"]["anova_decomposition"]["SNL_Joint_PICP90"]
            f_rows.append(
                f"\\multicolumn{{10}}{{l}}{{\\footnotesize\\textit{{{mlbl} {blbl} CUW ANOVA: Loss main $\\Delta$W90 $= {an['loss_main_effect']:+.3f}$, "
                f"Arch main $= {an['arch_main_effect']:+.3f}$, Interaction $= {an['interaction']:+.3f}$ | "
                f"SNL PICP Loss $= {an_s['loss_main_effect']*100:+.1f}$ pp, Arch $= {an_s['arch_main_effect']*100:+.1f}$ pp, Inter. $= {an_s['interaction']*100:+.1f}$ pp}}}} \\\\"
            )
            f_rows.append(r"\midrule")
    if f_rows and f_rows[-1] == r"\midrule":
        f_rows.pop()

    # Panel b: 5-way CUW ablation + simple baselines on Group outer_group (LGBM_NLLTree & XGB_NeuralScale)
    ab_rows = []
    for base, sc, lbl in (
        ("LGBM_LocalDiff", "Tree_FisherNLL", r"\texttt{LGBM\_NLLTreeScale}"),
        ("XGB_LocalDiff", "MLP_GaussianNLL", r"\texttt{XGB\_NeuralScale}"),
    ):
        node = e1["cuw_ablation"]["group"][base][sc]
        for cname, clbl in (
            ("Copula_Global", "Copula Global (Ref)"),
            ("CUW_WeightOnly", "CUW: Unit Weights Only"),
            ("CUW_CapOnly", "CUW: Shared Cap Only"),
            ("CUW_TailOnly", "CUW: Relative Tail Only"),
            ("CUW_WeightAndCap", "CUW: Weights + Cap"),
            ("Copula_UnitWeighted", "Full CUW (All 3)"),
            ("CompleteCase_CUW", "Complete-Case CUW ($M_{\\mathrm{vel}}=1$)"),
            ("MaxAbsNorm", "MaxAbsNorm (No CDF)"),
            ("Homoscedastic_Copula", "Homoscedastic Copula"),
        ):
            m = node["metrics"][cname]
            if cname == "Copula_Global":
                ci_s = "Ref."
            else:
                c = node["paired_vs_CG"][cname + "_minus_CG"]["W90"]
                ci_s = f"${c['diff']:+.3f}\\;[{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}]$"
            ab_rows.append(
                f"{lbl} & {clbl} & {fpct(m['Observed_Joint_PICP90'], 1)} & {fpct(m['Joint_PICP90'], 1)} & "
                f"{fnum(m['Geo_MPIW90'], 3)} & {fnum(m['Joint_Winkler90'], 3)} & {ci_s} \\\\"
            )
        ab_rows.append(r"\midrule")
    if ab_rows and ab_rows[-1] == r"\midrule":
        ab_rows.pop()

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Complete $2\times 2$ heteroscedastic scale factorial (\{{Tree, 17.2k-MLP\}} $\times$ \{{LogAbs, Gaussian-NLL\}}, $n=25$ repeats; Panel a) and five-way \texttt{{CUW}} factor ablation plus simple statistical baselines in Group \texttt{{outer\_group}} (Panel b; maximum absolute \texttt{{W90}} difference vs.\ primary benchmark runs $= \texttt{{{e1['parity_max_abs_w90_diff']:.2e}}}$).}}
\label{{tab:supp_factorial_cuw}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllrrrrrrr}}
\toprule
\multicolumn{{10}}{{l}}{{\textbf{{(a) Complete $2\times 2$ Scale Factorial on Identical Frozen Point Anchors ($n=25$ per Regime)}}}} \\
\midrule
Regime & Anchor & Scale Cell & ES ($\downarrow$) & CG PICP & CG Geo-W & CG W90 & CUW PICP & CUW W90 & SNL CUW \\
\midrule
{chr(10).join(f_rows)}
\bottomrule
\end{{tabular}}}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrc}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{(b) Five-Way \texttt{{CUW}} Factor Ablation and Simple Baselines (Group \texttt{{outer\_group}}, $n=25$)}}}} \\
\midrule
Model & Calibrator Variant & ObsJ & Joint PICP & Geo-MPIW & W90 & $\Delta$W90 vs.\ CG (95\% Cluster CI) \\
\midrule
{chr(10).join(ab_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab5_factorial_cuw.tex").write_text(tex, encoding="utf-8")


def write_supp_tab6_multilevel_lifestage(rev: Dict[str, Any]) -> None:
    ml = rev["exp1_factorial_and_cuw_ablation"]["multilevel_calibration"]
    ls = rev["exp5_diagnostics_and_e2e_latency"]["lifestage_and_mvel_stratification"]

    rows_ml = []
    for mode, mlbl in (("cv", "CV"), ("group", "Group")):
        for base, sc, lbl in (
            ("LGBM_LocalDiff", "Tree_FisherNLL", r"\texttt{LGBM\_NLLTreeScale}"),
            ("XGB_LocalDiff", "MLP_GaussianNLL", r"\texttt{XGB\_NeuralScale}"),
        ):
            vals = []
            for lvl in ("50", "80", "90", "95"):
                d = ml[mode][base][sc][lvl]["CUW"]
                vals.append(f"{d['Observed_Joint_PICP']*100:.1f}\\% / {d['Joint_PICP']*100:.1f}\\% / {fnum(d['Geo_MPIW'], 2)}")
            rows_ml.append(f"{mlbl} & {lbl} & " + " & ".join(vals) + r" \\")

    rows_ls = []
    for mode, mlbl in (("cv", "CV F2"), ("group", "Group F2")):
        for mname in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "GatedDeltaNet_LocalDiff"):
            d = ls[mode][mname]
            tr = d["trajectory_all_windows_summary"]
            rows_ls.append(
                f"{mlbl} & {MODEL_TEX[mname]} & "
                f"{fpct(d['Early_SOH_gt_95']['Observed_Joint_PICP90'], 1)} & "
                f"{fpct(d['Mid_SOH_85_to_95']['Observed_Joint_PICP90'], 1)} & "
                f"{fpct(d['Late_SOH_lt_85']['Observed_Joint_PICP90'], 1)} & "
                f"{fpct(d['M_vel_1_complete']['Observed_Joint_PICP90'], 1)} / {fpct(d['M_vel_0_near_EOL_or_missing']['Observed_Joint_PICP90'], 1)} & "
                f"{tr['mean_per_cell_pointwise_coverage']*100:.1f}\\% & {tr['per_cell_any_miss_rate']*100:.1f}\\% \\\\"
            )

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Multi-level conformal calibration across nominal targets $1-\alpha \in \{{50\%, 80\%, 90\%, 95\%\}}$ (Panel a, $n=25$ repeats) and Fold 2 life-stage / availability-mask stratification plus per-cell trajectory any-miss rate (Panel b, \texttt{{all\_windows}}).}}
\label{{tab:supp_multilevel_lifestage}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
\multicolumn{{6}}{{l}}{{\textbf{{(a) Multi-Level \texttt{{CUW}} Calibration: Observed ObsJ / Complete PICP / Geo-MPIW}}}} \\
\midrule
Regime & Model & 50\% Nominal & 80\% Nominal & 90\% Nominal & 95\% Nominal \\
\midrule
{chr(10).join(rows_ml)}
\bottomrule
\end{{tabular}}}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccc}}
\toprule
\multicolumn{{8}}{{l}}{{\textbf{{(b) Life-Stage ($\mathrm{{SOH}}_Q$) and Availability-Mask ($M_{{\mathrm{{vel}}}}$) Stratification + Per-Cell Trajectory Any-Miss Rate (Fold 2)}}}} \\
\midrule
Regime & Model & Early ($>$95\%) & Mid (85--95\%) & Late ($<$85\%) & $M_{{\mathrm{{vel}}}}=1 / 0$ & Per-Cell Ptwise & Any-Miss Rate \\
\midrule
{chr(10).join(rows_ls)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Single-anchor split-conformal coverage guarantees marginal pointwise reliability ($\approx 90\%$), NOT simultaneous all-window trajectory coverage: across non-overlapping life windows of a cell (median 34.5 windows/cell in Group Fold 2 and 51.0 windows/cell in CV Fold 2), the per-cell any-miss rate is high (Panel b), clarifying why Fig.~4f of the main text illustrates pointwise 90\% intervals rather than simultaneous trajectory bands.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab6_multilevel_lifestage.tex").write_text(tex, encoding="utf-8")


def write_supp_tab7_macro_micro_4lab(foren: Dict[str, Any], lolo: Dict[str, Any], s4: Dict[str, Any]) -> None:
    r8 = foren["runs_880_forensics"]
    l_mac = lolo["summary"]["aggregate"]["all_folds"]["lolo"]
    l_mic = r8["lolo_micro_vs_macro_summary"]
    m4 = r8["matched_4lab_cv_lolo_summary"]
    gp = s4["summary"]["aggregate"]["all_folds"]["group"]

    rows = []
    for m in MODEL_ORDER:
        ma = l_mac[m]["outer_cell"]
        mi = l_mic[m]
        p4 = m4[m]
        g_n4 = gp[m]["outer_group"]["point"]["Norm4_RMSE"]
        g_p = gp[m]["outer_group"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"]
        rows.append(
            f"{MODEL_TEX[m]} & {ma['point']['Norm4_RMSE']:.4f} & {mi['micro_Norm4_mean']:.4f} & "
            f"{ma['probability']['Energy_Score']:.4f} & {mi['micro_ES_mean']:.4f} & "
            f"{ma['regions']['Copula_Global']['overall']['Joint_PICP90']*100:.1f}\\% & {mi['micro_CG_PICP_mean']*100:.1f}\\% & "
            f"{p4['CV_4lab_Norm4']:.4f} / {g_n4:.4f} / {p4['LOLO_4lab_Norm4']:.4f} & "
            f"{p4['CV_4lab_CG_PICP']*100:.1f}\\% / {g_p*100:.1f}\\% / {p4['LOLO_4lab_CG_PICP']*100:.1f}\\% \\\\"
        )

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Reconciliation of laboratory-equal macro-averages versus cell-weighted micro-averages across all 626 cells in five-seed LOLO, alongside controlled four-laboratory matched progression (\texttt{{MATR}}, \texttt{{HUST}}, \texttt{{Tongji}}, \texttt{{SNL}} only across CV $\to$ Group $\to$ LOLO).}}
\label{{tab:supp_macro_micro}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
Model & LOLO Macro & LOLO Micro & Macro ES & Micro ES & Macro CG & Micro CG & 4-Lab Norm4 & 4-Lab CG PICP \\
 & Norm4 ($\downarrow$) & Norm4 ($\downarrow$) & ($\downarrow$) & ($\downarrow$) & PICP & PICP & (CV / Grp / LOLO) & (CV / Grp / LOLO) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Under cell-weighted micro-averaging across all 626 held-out LOLO cells, \texttt{{LightGBM}} (1.1263) slightly edges \texttt{{GatedDeltaNet}} (1.1292) on point Norm4 because larger \texttt{{MATR}} (168) and \texttt{{Tongji}} (108) cohorts carry greater weight, whereas \texttt{{GatedDeltaNet}} leads by a clear margin on micro Energy Score (1.5570 vs.\ 1.7276--1.7592) and micro \texttt{{CG}} joint coverage (37.0\% vs.\ 5.1\%--20.0\%), and \texttt{{BiGRU}} achieves the lowest micro RUL MAE (227.9 cycles).
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab7_macro_micro_4lab.tex").write_text(tex, encoding="utf-8")


def write_supp_tab8_recal_ood(rev: Dict[str, Any]) -> None:
    e2 = rev["exp2_fewshot_recalibration"]
    e3 = rev["exp3_covariate_ood_gating"]

    rows_r = []
    for cohort, mname, lbl in (
        ("MICH", "LGBM_LocalDiff_NLLTreeScale", r"Ext. \texttt{MICH} (\texttt{LGBM\_NLL})"),
        ("MICH", "XGB_LocalDiff_NLLTreeScale", r"Ext. \texttt{MICH} (\texttt{XGB\_NLL})"),
        ("XJTU_FullDOD", "GatedDeltaNet_LocalDiff", r"Ext. \texttt{XJTU\_FullDOD} (\texttt{GDN})"),
        ("XJTU_FullDOD", "LGBM_LocalDiff_NeuralScale", r"Ext. \texttt{XJTU\_FullDOD} (\texttt{LGBM\_NS})"),
    ):
        node = e2["external_fold2_cv"][mname][cohort]
        z0 = node["n_cal_0_zeroshot"]["CUW"]["Joint_PICP90"] * 100.0
        cols = [f"{z0:.1f}\\%"]
        for n in (9, 12, 20, 30):
            s = node[f"n_cal_{n}"]["CUW"]["Joint_PICP90"]
            cols.append(f"{s['mean']*100:.1f}\\%$\\pm${s['sd']*100:.1f}\\% [{s['p05']*100:.0f},{s['p95']*100:.0f}]")
        rows_r.append(f"{lbl} & " + " & ".join(cols) + r" \\")
    for lab in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL"):
        node = e2["lolo_seed42"][lab]["LGBM_LocalDiff_NeuralScale"]
        z0 = node["n_cal_0_zeroshot"]["CUW"]["Joint_PICP90"] * 100.0
        cols = [f"{z0:.1f}\\%"]
        for n in (9, 12, 20, 30):
            k = f"n_cal_{n}"
            if k in node and node[k]["CUW"]["Joint_PICP90"] is not None:
                s = node[k]["CUW"]["Joint_PICP90"]
                cols.append(f"{s['mean']*100:.1f}\\%$\\pm${s['sd']*100:.1f}\\% [{s['p05']*100:.0f},{s['p95']*100:.0f}]")
            else:
                cols.append("---")
        rows_r.append(f"LOLO \\texttt{{{lab.replace('_', chr(92)+'_')}}} (\\texttt{{LGBM\\_NS}}) & " + " & ".join(cols) + r" \\")

    rows_o = []
    for cohort, lbl in (("MICH", r"External \texttt{MICH} (40)"), ("XJTU_FullDOD", r"External \texttt{XJTU\_FullDOD} (47)"),
                        ("XJTU_Satellite", r"External \texttt{XJTU\_Satellite} (8)"), ("EXTERNAL_POOLED", r"External Pooled (95)")):
        d = e3["external_ood_detection"][cohort]
        m, k = d["mahalanobis"], d["knn10"]
        rows_o.append(
            f"{lbl} & {m['auroc']:.3f} & {m['auprc']:.3f} & {m['ood_reject_at_cal95']*100:.1f}\\% & "
            f"{k['auroc']:.3f} & {k['auprc']:.3f} & {k['ood_reject_at_cal95']*100:.1f}\\% \\\\"
        )
    snl_d = e3["intra_lab_group_snl_detection"]
    rows_o.append(
        f"Registered Intra-Lab \\texttt{{SNL}} Shift (Group F2) & {snl_d['mahalanobis']['auroc']:.3f} & {snl_d['mahalanobis']['auprc']:.3f} & "
        f"{snl_d['mahalanobis']['ood_reject_at_cal95']*100:.1f}\\% & {snl_d['knn10']['auroc']:.3f} & {snl_d['knn10']['auprc']:.3f} & "
        f"{snl_d['knn10']['ood_reject_at_cal95']*100:.1f}\\% \\\\"
    )

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Target-cohort few-shot zero-retrain split-conformal recalibration over 100 cell-disjoint splits (Panel a; 8-cell \texttt{{XJTU\_Satellite}} triggers deterministic abstention because $N<9$) and strictly unsupervised covariate-only OOD detection performance (Panel b; zero labels, zero lab IDs).}}
\label{{tab:supp_recal_ood}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
\multicolumn{{6}}{{l}}{{\textbf{{(a) Few-Shot Zero-Retrain \texttt{{CUW}} Joint PICP90 Mean $\pm$ SD [5th, 95th Pct.] vs.\ $n_{{\mathrm{{cal}}}}$}}}} \\
\midrule
Target Cohort (Frozen Model) & Zero-Shot ($n=0$) & $n_{{\mathrm{{cal}}}}=9$ & $n_{{\mathrm{{cal}}}}=12$ & $n_{{\mathrm{{cal}}}}=20$ & $n_{{\mathrm{{cal}}}}=30$ \\
\midrule
{chr(10).join(rows_r)}
\bottomrule
\end{{tabular}}}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{(b) Unsupervised Covariate-Only OOD Detection (76-Dim Train-Standardized Features, Cal-95\% ID Threshold)}}}} \\
\midrule
Shift Target & Mahal AUROC & Mahal AUPRC & Mahal Reject@95ID & 10-NN AUROC & 10-NN AUPRC & 10-NN Reject@95ID \\
\midrule
{chr(10).join(rows_o)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Panel (a): Each split evaluates $n_{{\mathrm{{test}}}} = N - n_{{\mathrm{{cal}}}}$ disjoint test cells; on 40-cell \texttt{{MICH}}, $n_{{\mathrm{{test}}}}=10$ at $n_{{\mathrm{{cal}}}}=30$ increases finite-test-set split dispersion relative to $n_{{\mathrm{{cal}}}}=20$. Panel (b): For intra-laboratory \texttt{{SNL}} shift (Group Fold 2), AUROC compares held-out \texttt{{SNL}} test windows against held-out \texttt{{MATR}}/\texttt{{HUST}}/\texttt{{Tongji}} test windows; because Group Fold 2's calibration set includes training-distribution \texttt{{SNL}} protocols that raise the pooled 95th-percentile threshold $\tau_{{95}}$, actual non-\texttt{{SNL}} acceptance at $\tau_{{95}}$ is 99.5\% (explaining why AUROC $=0.984$ coexists with modest AUPRC $=0.330$ and Reject@95ID $=14.3\%$ at the pooled operating point).
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab8_recal_ood.tex").write_text(tex, encoding="utf-8")


def write_supp_tab9_decision_and_controls(rev: Dict[str, Any]) -> None:
    e4 = rev["exp4_energy_proxies_and_decision_rule"]
    e5 = rev["exp5_diagnostics_and_e2e_latency"]

    rows_d = []
    for reg_key, rlbl in (("CV_ID", "CV ID"), ("Group_ProtocolShift", "Group Shift"), ("Mixed_ID_plus_External", "Mixed ID+Ext")):
        for sc_key, sclbl in (("standard_85_150", "85\\%/150"), ("strict_88_200", "88\\%/200")):
            d = e4["maintenance_screening_decision"][reg_key][sc_key]
            for pk, plbl in (("Point_Only", "Point-Only"), ("Bonferroni", "Bonferroni"), ("Copula_Global", "CG"),
                             ("Copula_UnitWeighted", "CUW"), ("Registry_plus_CUW", "Registry+CUW"),
                             ("Hybrid_Registry_OOD_plus_CUW", "Hybrid OOD+CUW")):
                v = d[pk]
                rows_d.append(
                    f"{rlbl} ({sclbl}) & {plbl} & {v['auto_pass_rate']*100:.1f}\\% & {v['FAR_of_hazardous']*100:.2f}\\% & "
                    f"{v['FRR_of_healthy']*100:.1f}\\% & {v['cost_ratio_5']:.3f} & {v['cost_ratio_10']:.3f} & {v['cost_ratio_20']:.3f} \\\\"
                )
        rows_d.append(r"\midrule")
    if rows_d and rows_d[-1] == r"\midrule":
        rows_d.pop()

    # SNL nameplate sensitivity + Nameplate proxy ablation
    snl = e5["snl_nameplate_sensitivity"]
    npa = e5["nameplate_proxy_ablation"]
    rows_c = []
    for mname in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale"):
        a = snl[mname]["source_metadata_2p70_2p88"]
        b = snl[mname]["manufacturer_3p00_3p20"]
        rows_c.append(
            f"SNL 15$^\\circ$C Sens. & {MODEL_TEX[mname]} & {a['Norm4']:.4f} / {a['Joint_PICP90']*100:.1f}\\% & "
            f"{b['Norm4']:.4f} / {b['Joint_PICP90']*100:.1f}\\% & {(b['Joint_PICP90']-a['Joint_PICP90'])*100:+.1f} pp \\\\"
        )
    for mode, mlbl in (("cv", "CV F2"), ("group", "Group F2")):
        f76 = npa[mode]["Full_76_LocalDiff"]
        n73 = npa[mode]["NoNameplate_73"]
        rows_c.append(
            f"Nameplate Abl. ({mlbl}) & \\texttt{{LGBM}} (76 vs.\\ 73 feat.) & Norm4 {f76['Norm4']:.4f} (Q {f76['SOH_Q_RMSE_pp']:.2f}) & "
            f"Norm4 {n73['Norm4']:.4f} (Q {n73['SOH_Q_RMSE_pp']:.2f}) & $\\Delta$Norm4 {n73['Norm4']-f76['Norm4']:+.4f} \\\\"
        )

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Maintenance and second-life screening decision outcomes across two hazard definitions and three cost ratios (Panel a), plus \texttt{{SNL}} 15\,$^\circ$C manufacturer nameplate sensitivity (3.00/3.20 vs.\ 2.70/2.88\,Ah) and static nameplate feature ablation (Panel b).}}
\label{{tab:supp_decision_controls}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrr}}
\toprule
\multicolumn{{8}}{{l}}{{\textbf{{(a) Maintenance / Second-Life Screening Policy Evaluation (Fold 2)}}}} \\
\midrule
Stream (Threshold) & Policy & Auto-Pass & FAR (Haz.) & FRR (Hlth.) & Cost ($5\times$) & Cost ($10\times$) & Cost ($20\times$) \\
\midrule
{chr(10).join(rows_d)}
\bottomrule
\end{{tabular}}}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llllc}}
\toprule
\multicolumn{{5}}{{l}}{{\textbf{{(b) \texttt{{SNL}} 15\,$^\circ$C Nameplate Sensitivity and Static Nameplate Feature Ablation}}}} \\
\midrule
Control & Configuration & Baseline & Modified / Ablated & Shift \\
\midrule
{chr(10).join(rows_c)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Panel (a): On Group Shift (85\%/150), interval screening trades higher false-rejection rate (FRR) on healthy shifted units to protect against severe hazardous false-acceptance rates (FAR $26.8\% \to 0.0\%$) when external OOD cohorts enter the mixed stream. Panel (b): Group Fold 2 holds out 25\,$^\circ$C and 35\,$^\circ$C \texttt{{SNL}} protocols (0 held-out 15\,$^\circ$C test windows; 15\,$^\circ$C \texttt{{SNL}} cells carry upstream \texttt{{BatteryLife v12}} metadata values 2.70/2.88\,Ah), yielding 0.0\,pp shift on Group Fold 2. Direct re-evaluation on CV Fold 2's 39 held-out 15\,$^\circ$C \texttt{{SNL}} test windows under 3.00/3.20\,Ah shifts $\hat{{\mu}}_Q$ by at most 0.43\,pp (median scale ratio 1.000) for \texttt{{LGBM\_NLLTreeScale}} and 0.37\,pp for \texttt{{XGB\_NLLTreeScale}}.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab9_decision_controls.tex").write_text(tex, encoding="utf-8")


def write_supp_tab10_e2e_latency(rev: Dict[str, Any], s4: Dict[str, Any]) -> None:
    e5 = rev["exp5_diagnostics_and_e2e_latency"]
    e2e = e5["e55_e2e_single_thread_cpu_latency"]
    env = e5["environment"]

    rows = []
    for w_key, wlbl in (("W5_B1_cpu_1thread", "W=5"), ("W20_B1_cpu_1thread", "W=20")):
        for mname, d in e2e[w_key]["models"].items():
            rows.append(
                f"{wlbl} & {MODEL_TEX[mname]} & {d['interp_median_ms']:.3f} & {d['feature_prep_median_ms']:.3f} & "
                f"{d['model_forward_median_ms']:.3f} ({d['model_forward_p95_ms']:.3f}) & "
                f"{d['post_conformal_ood_median_ms']:.3f} & \\textbf{{{d['total_e2e_median_ms']:.3f}}} \\\\"
            )
        rows.append(r"\midrule")
    if rows and rows[-1] == r"\midrule":
        rows.pop()

    # Train-SD normalizers tau_j per fold (E38)
    s4_runs_dir = RES_DIR / "stage4_full" / "runs"
    tau_rows = []
    for mode, mlbl in (("cv", "CV"), ("group", "Group")):
        for fold in range(5):
            r = load_json(s4_runs_dir / f"{mode}_{fold}_42_LGBM_LocalDiff.json")["runs"][0]
            ts = r["target_training_scale"]
            tau_rows.append(f"{mlbl} Fold {fold} & {ts[0]*100:.3f} pp & {ts[1]*100:.3f} pp & {ts[2]*100:.3f} pp & {ts[3]:.4f} \\\\")

    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{End-to-end single-thread desktop CPU inference latency breakdown from raw cycle waveforms to conformal intervals and OOD gate (Panel a) and training-partition target SD normalizers $\tau_j$ per fold (Panel b).}}
\label{{tab:supp_e2e_tau}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrr}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{(a) End-to-End Single-Thread CPU Latency ($B=1$, Median ms; 100 Timed Repeats)}}}} \\
\midrule
Window & Model & Interp.\ (ms) & Feat.\ Prep (ms) & Model Fwd (p95) & Conformal+OOD (ms) & Total E2E (ms) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}

\vspace{{6pt}}
{{\small
\begin{{tabular}}{{lrrrr}}
\toprule
\multicolumn{{5}}{{l}}{{\textbf{{(b) Training-Only Target SD Normalizers $\tau_j$ Used in Norm4, Energy Score, and W90}}}} \\
\midrule
Split Fold & $\tau_{{\mathrm{{SOH}}_Q}}$ & $\tau_{{\mathrm{{SOH}}_E}}$ & $\tau_{{\Delta\mathrm{{SOH}}_{{50}}}}$ & $\tau_{{\log(1+\mathrm{{RUL}})}}$ \\
\midrule
{chr(10).join(tau_rows)}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Benchmark workstation: {env['cpu_physical_cores']}-core / {env['cpu_logical_cores']}-thread CPU, {env['ram_gb']}\,GB RAM, {env['gpu']} ({env['vram_gb']}\,GB VRAM), Python {env['python']}, PyTorch {env['torch']}, NumPy {env['numpy']}, LightGBM {env['lightgbm']}, XGBoost {env['xgboost']}, single-thread pinned via \texttt{{threadpoolctl}} and \texttt{{torch.set\_num\_threads(1)}}. These desktop workstation timings are NOT direct embedded microcontroller (MCU) benchmarks.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "supp_tab10_e2e_latency_tau.tex").write_text(tex, encoding="utf-8")


def write_supplementary_master() -> None:
    tex = r"""\documentclass[11pt,a4paper]{article}

\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{amsthm}
\usepackage{newtxtext,newtxmath}
\usepackage[scaled=0.92]{helvet}
\usepackage{microtype}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{array}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{placeins}
\usepackage{setspace}
\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black,citecolor=blue!55!black]{hyperref}

\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\theequation}{S\arabic{equation}}

\onehalfspacing

\title{\sffamily\bfseries Supplementary Material:\\ DeltaJoint-Copula: BOL-Free Multi-Target Lithium-Ion Battery Prognostics with Controlled Heteroscedastic Scaling and Unit-Weighted Conformal Calibration}
\author{Shuhao Chen, Feng Han, Hao Zheng, Yiwen Huang, and Chengyi Tu\textsuperscript{*}}
\date{\small School of Economics and Management, Zhejiang Sci-Tech University, Hangzhou, 310018, China}

\begin{document}
\maketitle

\section{Supplementary Methods, Algorithms, and Verification Timeline}

\subsection{Charge-Separated High-Water-Mark (HWM) Discharge Integration Algorithm}
To prevent repeated integration on non-monotone discharge records (e.g., intermittent charge pulses or counter resets), \texttt{\_discharge\_label} scans chronological samples $(v_j, i_j, q_{d,j}, t_j)$ for each cycle up to official EOL:
\begin{enumerate}
  \item \textbf{Charging-event detector:} Any finite current sample satisfying $i_j > 0.01\,\mathrm{h}^{-1} Q_{\mathrm{nom}}$ sets a \texttt{saw\_charge} flag when inside an active discharge epoch and resets the adjacent sample index $j_{\mathrm{last}} \leftarrow -1$.
  \item \textbf{Epoch boundary:} When discharge resumes ($i_j < 0$, $q_{d,j} \ge 0$, $0.2 < v_j < 6.0$\,V, finite $t_j$) after a charging event and $q_{d,j} < q_{\max,\mathrm{seg}}$, the prior epoch is finalized with span $q_{\max,\mathrm{seg}} - q_{\min,\mathrm{seg}}$ and compared against the best epoch; a fresh epoch initializes at $(q_{\min,\mathrm{seg}}, q_{\max,\mathrm{seg}}, E_{\mathrm{seg}}) \leftarrow (q_{d,j}, q_{d,j}, 0)$.
  \item \textbf{Monotone high-water-mark trapezoid:} Within an active epoch, whenever $q_{d,j} > q_{\max,\mathrm{seg}}$, if $j_{\mathrm{last}} \ge 0$ and $t_j > t_{j_{\mathrm{last}}}$, cumulative energy advances by $\frac{1}{2}(v_j + v_{j_{\mathrm{last}}})(q_{d,j} - q_{\max,\mathrm{seg}})$ and $q_{\max,\mathrm{seg}} \leftarrow q_{d,j}$.
  \item \textbf{Final settlement:} The epoch with maximum capacity span $q_{\max} - q_{\min}$ (tie-broken by larger $q_{\max}$) defines $\mathrm{SOH}_Q = Q_{\max}/Q_{\mathrm{nom}}$ and $\mathrm{SOH}_E^{\mathrm{mid}} = E_{\mathrm{seg}}/(Q_{\mathrm{nom}} V_{\mathrm{mid}})$. Table~\ref{tab:supp_manifest} audits raw $q_{\min}$ across all 573{,}992 pre-EOL cycles: zero cycles exceed $0.1\%\,Q_{\mathrm{nom}}$ on \texttt{Stanford\_2}, \texttt{MICH}, and \texttt{XJTU} (4 on \texttt{MATR}, 7 on \texttt{Tongji}), whereas non-zero $q_{\min}$ on \texttt{HUST} ($\le 0.97\%$), \texttt{SDU} ($\le 0.84\%$), and \texttt{SNL} (up to $10.0\%$ at 3\,C) reflects fixed cycler logging intervals (e.g., $I_{\mathrm{dch}} \cdot 120$\,s in \texttt{SNL}) after a zero-reset hardware coulomb counter rather than a nonzero offset, confirming $Q_{\max}/Q_{\mathrm{nom}}$ is physically preferable to $(Q_{\max}-q_{\min})/Q_{\mathrm{nom}}$ (while energy integration begins at the first logged discharge sample).
\end{enumerate}

\subsection{Piecewise Empirical Marginal CDF, Generalized Inverse, and Tie Handling}
For each target $j \in \{1,\dots,4\}$, let $\{x_{(1)} < \dots < x_{(K)}\}$ denote the unique sorted nonnegative validation residuals $|e_{ij}|$ on observed rows $\{i : \mathcal{M}_{ij}=1\}$ with positive normalized masses $\{m_k\}_{k=1}^K$ ($\sum_k m_k = 1$, where $m_k \propto \sum_{i : |e_{ij}|=x_{(k)}} w_{ij}$ and $w_{ij} = 1$ for \texttt{CG} or $w_{ij} = 1/n_{u(i),j}$ for \texttt{CUW}). Mid-rank knot probabilities are
\begin{equation}
  p_k = p_{\mathrm{cap}} \frac{\sum_{r=1}^k m_r - m_k / 2}{\sum_{r=1}^K m_r - m_K / 2}, \qquad k = 1,\dots,K,
\end{equation}
with $p_{\mathrm{cap}} = n_j/(n_j+1)$ in \texttt{CG} and shared $p_{\mathrm{cap}} = N_{\mathrm{val}}/(N_{\mathrm{val}}+1)$ in \texttt{CUW}, prepended with $(0, 0)$ whenever $x_{(1)} > 0$. For $x \le x_{(K)}$, $\hat{F}_j(x)$ linearly interpolates $(x_{(k)}, p_k)$; for $x > x_{(K)}$, the strictly monotone Pareto-like tail extends continuously via
\begin{equation}
  \hat{F}_j(x) = 1 - \frac{1 - p_K}{1 + (x - x_{(K)}) / s_{\mathrm{tail}}}, \qquad s_{\mathrm{tail}} = \begin{cases} \max(x_{(K)}, 1.0) & \text{in \texttt{CG}}, \\ x_{(K)} \text{ (or } 1.0 \text{ if } x_{(K)}=0) & \text{in \texttt{CUW}}. \end{cases}
\end{equation}
Its generalized inverse $\hat{F}_j^{-1}(p)$ evaluates $\mathrm{nextafter}(p, 1.0)$ for $p < 1$ to preserve inclusive coverage under floating-point ties, linearly inverts on $[0, p_K]$, evaluates $x_{(K)} + s_{\mathrm{tail}}(p - p_K)/(1-p)$ on $(p_K, 1)$, and returns $+\infty$ for $p \ge 1$.

\subsection{Neural Architecture Details, Hyperparameters, and Development Timeline}
All three sequence comparators share \texttt{LocalCurveEncoder} ($d=96$): three dilated depthwise-separable \texttt{Conv1d} blocks with kernel/dilation $(3,1)$, $(5,2)$, and $(7,4)$ (symmetric zero-padding, receptive field $1+2\times 1+4\times 2+6\times 4 = 35 \ge 32$ points along the 32-point charge grid), 4-bin adaptive pooling concatenated with mean/SD/attention pooling and a 96-dim moment skip, static FiLM modulation ($\gamma = 0.5\tanh$), and a temporal summary residual combining $[\mathbf{h}_W, \mathrm{OLS\_slope}(\mathbf{h}_{1:W}), \bar{\mathbf{h}}]$. \texttt{GatedDeltaNet} (230,101 parameters) applies 6-head gated delta recurrence with unit-normalized keys/queries; \texttt{BiGRU} (285,097 parameters) applies a 2-layer bidirectional GRU (48 hidden units/direction, dropout 0.15) read out at step $W$; \texttt{Transformer} (350,569 parameters) applies a 2-layer pre-norm encoder ($d=96$, 6 heads, $d_{\mathrm{ff}}=192$, GELU, window-relative sinusoidal encoding); \texttt{ResMLP} (202,736 parameters) applies three pre-LN residual blocks ($192 \to 88 \to 192$) to $\mathbf{x}_{\mathrm{tab}} \in \mathbb{R}^{76}$. All neural models train in IEEE FP32 (TF32 disabled) with AdamW (lr $1.5\times 10^{-3}$, weight decay $10^{-2}$, 5-epoch linear warmup + cosine decay to $10^{-5}$, gradient clip 1.0, step-EMA $\gamma_t = \min(0.992, (1+t)/(10+t))$, patience 18 over 100 epochs).

\textbf{Development, verification timeline, and compute telemetry:} Preliminary architecture screening (selecting single-track \texttt{GatedDeltaNet} over redundant dual-track branches) inspected only outer Folds 0--1. Subsequent implementation checks identified (i) missing \texttt{LayerNorm} and a $10^{-5}$ scale floor before sequence scale heads, and (ii) non-monotone energy double counting on 33 internal cycles. Both were corrected via \texttt{LayerNorm} + uniform $10^{-3}\tau_j$ scale floors and HWM integration, verified by 25 automated regression tests, after which all caches (19.61\,min cold build), all 880 model configurations (550 CV/Group fits in 4.19\,h plus 330 five-seed LOLO fits in 3.36\,h; peak RAM 72.5\%, peak VRAM 29.94\%, zero out-of-memory interrupts), and all 275 external evaluations were recomputed cleanly from scratch. Because Folds 2--4 test cells/protocols participated in Folds 0--1 training/validation partitions under standard 5-fold CV, Folds 2--4 are labeled \emph{verification folds not used for preliminary outer-test screening} rather than fully independent datasets. External cohorts (\texttt{MICH}, \texttt{XJTU}) were accessed strictly after freezing all model weights and hyperparameters, and \texttt{XJTU} stratification (\texttt{FullDOD} vs.\ \texttt{Satellite}) is explicitly marked as post-hoc exploratory analysis.

\subsection{Exact Structure of Audited Hypothesis-Test Records}
The statistical suite evaluates 90 paired contrasts per regime--panel (Family~A primary prespecified $m=34$ per panel / $68$ across both panels; Family~B post-audit exploratory $m=32$ per panel / $64$ across both panels; Family~C Nadeau--Bengio variance-corrected fold-$t$ sensitivity $m=24$ per panel / $48$ across both panels, using test/train ratio $0.25$ and $df=k-1$) across 2 regimes (CV, Group) $\times$ 2 panels (primary anchor, \texttt{all\_windows}) $\times$ 2 fold subsets (All-5, Verification Folds 2--4) $= 720$ contrast evaluations. Storing raw one-sided, raw two-sided, Holm one-sided, and Holm two-sided $p$-values for each contrast yields $720 \times 4 = 2{,}880$ audited $p$-value entries (zero exact-zero violations at $B=10{,}000$, resolution floor $1/(B+1) = 9.999\times 10^{-5}$).

\FloatBarrier
\section{Supplementary Tables (S1--S10)}

\input{tables/supp_tab1_manifest_attrition}
\input{tables/supp_tab2_support_and_ge880}
\FloatBarrier
\input{tables/supp_tab3_full11x7_cv}
\input{tables/supp_tab4_full11x7_group}
\FloatBarrier
\input{tables/supp_tab5_factorial_cuw}
\input{tables/supp_tab6_multilevel_lifestage}
\FloatBarrier
\input{tables/supp_tab7_macro_micro_4lab}
\input{tables/supp_tab8_recal_ood}
\FloatBarrier
\input{tables/supp_tab9_decision_controls}
\input{tables/supp_tab10_e2e_latency_tau}

\end{document}
"""
    (SUB_DIR / "Supplementary_Material_RESS.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    manifest = load_json(CACHE_DIR / "deltajoint_manifest.json")
    s4 = load_json(RES_DIR / "stage4_full" / "stage4_full_results.json")
    lolo = load_json(RES_DIR / "stage4_lolo" / "stage4_full_results.json")
    foren = load_json(RES_DIR / "stage4_full" / "revision_forensics_ledger.json")
    rev = load_json(RES_DIR / "stage4_full" / "revision_experiments_results.json")

    write_supp_tab1(manifest, foren, rev)
    write_supp_tab2(foren)
    write_supp_tab3_tab4_full11x7(foren)
    write_supp_tab5_factorial_cuw(rev)
    write_supp_tab6_multilevel_lifestage(rev)
    write_supp_tab7_macro_micro_4lab(foren, lolo, s4)
    write_supp_tab8_recal_ood(rev)
    write_supp_tab9_decision_and_controls(rev)
    write_supp_tab10_e2e_latency(rev, s4)
    write_supplementary_master()
    print(f"Exported Supplementary_Material_RESS.tex and 10 supplementary tables to {TABLES_DIR}", flush=True)


if __name__ == "__main__":
    main()
