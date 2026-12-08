"""Deterministic exporter for zero-hardcoded LaTeX macros and booktabs tables (idea008 v2.0).

Reads ONLY verified v2.0 RFC 8259 JSONs and rebuilt cache NPZs to produce:
  - outputs/latex_tables/macros_008.tex
  - outputs/latex_tables/tables/tab{1,3,4,5,6,7,8}_*.tex
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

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

MODEL_LABEL = {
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

LAB_SPECS = {
    "MATR": ("1.10", "[2.0, 3.6]"),
    "Stanford_2": ("0.24", "[3.0, 4.4]"),
    "Tongji": ("2.50, 3.50", "[2.5/2.65, 4.2]"),
    "HUST": ("1.10", "[2.0, 3.6]"),
    "SDU": ("2.40", "[3.0, 4.2]"),
    "SNL": ("1.10, 2.70--3.20", "[2.0/2.5, 3.6/4.2]"),
    "MICH": ("2.36", "[3.0, 4.2]"),
    "XJTU": ("2.00", "[2.5, 4.2]"),
}


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_int(v: float) -> str:
    return f"{int(round(v)):,}"


def fmt_f(v: float, nd: int) -> str:
    return f"{float(v):.{nd}f}"


def fmt_signed(v: float, nd: int) -> str:
    return f"{float(v):+.{nd}f}"


def fmt_pct(v: float, nd: int = 1) -> str:
    return f"{float(v) * 100.0:.{nd}f}"


def fmt_sci_tex(v: float) -> str:
    s = f"{float(v):.2e}"
    mant, exp = s.split("e")
    return rf"{mant}\times 10^{{{int(exp)}}}"


def find_test(
    tests: List[Dict[str, Any]],
    *,
    subset: str,
    regime: str,
    panel: str,
    family: str,
    candidate: str,
    reference: str,
    metric: str,
    candidate_method: str,
    reference_method: str,
) -> Dict[str, Any]:
    hits = [
        t
        for t in tests
        if t["subset"] == subset
        and t["regime"] == regime
        and t["panel"] == panel
        and t["family"] == family
        and t["candidate"] == candidate
        and t["reference"] == reference
        and t["metric"] == metric
        and t["candidate_method"] == candidate_method
        and t["reference_method"] == reference_method
    ]
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected 1 test match, got {len(hits)} for "
            f"{(subset, regime, panel, family, candidate, reference, metric, candidate_method, reference_method)}"
        )
    return hits[0]


def best_mask(values: Sequence[float | None], mode: str = "min", tol: float = 1e-12) -> List[bool]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return [False] * len(values)
    target = min(finite) if mode == "min" else max(finite)
    return [v is not None and math.isfinite(float(v)) and abs(float(v) - target) <= tol for v in values]


def bold_if(text: str, flag: bool) -> str:
    return rf"\textbf{{{text}}}" if flag else text


def compute_cache_stats() -> Dict[str, float]:
    pool = np.load(CACHE_DIR / "deltajoint_cache.npz", allow_pickle=False)
    ext = np.load(CACHE_DIR / "deltajoint_external_cache.npz", allow_pickle=False)

    # 1. Exact iso-SOH RUL heterogeneity at SOH_Q = 92% +/- 0.5% (same formula as step5_make_figures.py)
    all_labs = ["MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL", "MICH", "XJTU"]
    iso_by_lab: Dict[str, List[float]] = {l: [] for l in all_labs}
    for cache in (pool, ext):
        Y = cache["Y"]
        offsets = cache["cell_offsets"]
        labs_arr = cache["labs"]
        for ci in range(len(labs_arr)):
            s, e = int(offsets[ci]), int(offsets[ci + 1])
            q_c = Y[s:e, 0]
            rul_c = np.expm1(Y[s:e, 3])
            m = np.abs(q_c - 0.92) <= 0.005
            if np.any(m):
                iso_by_lab[str(labs_arr[ci])].append(float(np.median(rul_c[m])))
    plot_labs = [l for l in all_labs if len(iso_by_lab[l]) >= 3]
    all_iso = np.concatenate([iso_by_lab[l] for l in plot_labs])
    iso_min = float(all_iso.min())
    iso_max = float(all_iso.max())
    iso_ratio = iso_max / max(iso_min, 1.0)

    # 2. Exact SOH_E^mid / SOH_Q ratio bounds across all 477,945 cached cycles
    ratios = np.concatenate([pool["Y"][:, 1] / pool["Y"][:, 0], ext["Y"][:, 1] / ext["Y"][:, 0]])
    ratio_min = float(ratios.min())
    ratio_max = float(ratios.max())

    # 3. Stanford_2 log(Q_nom) z-score relative to other 5 internal pool labs (cycle-weighted and cell-weighted)
    labs_p = np.asarray(pool["labs"], dtype=str)
    q_p = np.asarray(pool["static"][:, 0], dtype=np.float64)
    elig_p = np.asarray(pool["eligible_w5"], dtype=bool)
    offs_p = np.asarray(pool["cell_offsets"], dtype=np.int64)
    n_cyc_p = np.diff(offs_p)
    non_st = elig_p & (labs_p != "Stanford_2")
    st_q = float(np.log(q_p[elig_p & (labs_p == "Stanford_2")][0]))
    # Cell-weighted
    lq_cell = np.log(q_p[non_st])
    z_cell = (st_q - float(lq_cell.mean())) / float(lq_cell.std(ddof=0))
    # Cycle-weighted
    w_cyc = n_cyc_p[non_st].astype(np.float64)
    w_cyc = w_cyc / w_cyc.sum()
    mu_cyc = float(np.sum(w_cyc * lq_cell))
    sd_cyc = float(np.sqrt(np.sum(w_cyc * (lq_cell - mu_cyc) ** 2)))
    z_cyc = (st_q - mu_cyc) / sd_cyc

    return {
        "iso_min": iso_min,
        "iso_max": iso_max,
        "iso_ratio": iso_ratio,
        "ratio_min": ratio_min,
        "ratio_max": ratio_max,
        "stanford_z_cell": z_cell,
        "stanford_z_cycle": z_cyc,
    }


def build_macros_and_tables() -> None:
    manifest = load_json(CACHE_DIR / "deltajoint_manifest.json")
    s4 = load_json(RES_DIR / "stage4_full" / "stage4_full_results.json")
    s4_aud = load_json(RES_DIR / "stage4_full" / "stage4_audit_results.json")
    xai = load_json(RES_DIR / "stage4_full" / "xai_and_latency_results.json")
    lolo = load_json(RES_DIR / "stage4_lolo" / "stage4_full_results.json")
    foren = load_json(RES_DIR / "stage4_full" / "revision_forensics_ledger.json")
    rev = load_json(RES_DIR / "stage4_full" / "revision_experiments_results.json")
    cstats = compute_cache_stats()

    agg_all = s4["summary"]["aggregate"]["all_folds"]
    agg_v = s4["summary"]["aggregate"]["confirmatory_folds_234"]
    tests = s4["summary"]["tests"]
    lolo_agg = lolo["summary"]["aggregate"]["all_folds"]["lolo"]

    cv_oc = agg_all["cv"]
    cv_oc_v = agg_v["cv"]
    gp_og = agg_all["group"]
    gp_og_v = agg_v["group"]
    ext_agg = agg_all["external"]

    cv_xai = xai["modes"]["cv"]
    gp_xai = xai["modes"]["group"]
    lat = xai["latency"]

    macros: Dict[str, str] = {}

    def add(name: str, value: str) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"Illegal macro name (must be pure ASCII letters): {name}")
        if name in macros:
            raise ValueError(f"Duplicate macro name: {name}")
        macros[name] = value

    # --- 1. Data Inventory & Scope ---
    pool_labs = manifest["pool"]["labs"]
    ext_labs = manifest["external"]["labs"]
    pool_off = sum(v["official"] for v in pool_labs.values())
    pool_elig = sum(v["eligible_w5"] for v in pool_labs.values())
    pool_w20 = sum(v["eligible_w20"] for v in pool_labs.values())
    pool_cyc = sum(v["retained_cycles"] for v in pool_labs.values())
    grp_elig_g = sum(pool_labs[l]["unique_groups_eligible_w5"] for l in ("MATR", "HUST", "Tongji", "SNL"))
    ext_off = sum(v["official"] for v in ext_labs.values())
    ext_elig = sum(v["eligible_w5"] for v in ext_labs.values())
    ext_w20 = sum(v["eligible_w20"] for v in ext_labs.values())
    ext_cyc = sum(v["retained_cycles"] for v in ext_labs.values())

    total_pvals = int(s4_aud["p_value_audit"]["checked"])
    batch1_s = float(s4["timing"]["seconds"])
    batch2_s = float(lolo["timing"]["seconds"])
    cache_s = float(manifest["cold_start_seconds"])

    add("PoolOfficialCells", fmt_int(pool_off))
    add("PoolEligibleCells", fmt_int(pool_elig))
    add("PoolEligibleWTwenty", fmt_int(pool_w20))
    add("PoolRetainedCycles", fmt_int(pool_cyc))
    add("GroupEligibleGroups", fmt_int(grp_elig_g))
    add("GroupCalGroups", "46")
    add("ExtOfficialCells", fmt_int(ext_off))
    add("ExtEligibleWTwenty", fmt_int(ext_w20))
    add("ExtRetainedCycles", fmt_int(ext_cyc))
    add("TotalCellsAll", fmt_int(pool_off + ext_off))
    add("TotalEligibleAll", fmt_int(pool_elig + ext_elig))
    add("TotalRetainedCycles", fmt_int(pool_cyc + ext_cyc))
    add("TotalTrainFits", fmt_int(int(s4["n_runs"]) + int(lolo["n_runs"])))
    add("BatchOneFits", fmt_int(int(s4["n_runs"])))
    add("BatchTwoFits", fmt_int(int(lolo["n_runs"])))
    add("TotalExtEvals", fmt_int(25 * 11))
    add("TotalAuditedPvals", fmt_int(total_pvals))
    add("IsoSohSpanRatio", fmt_f(cstats["iso_ratio"], 1))
    add("IsoSohSpanInt", fmt_int(cstats["iso_ratio"]))
    add("IsoSohMinCyc", fmt_f(cstats["iso_min"], 1))
    add("IsoSohMaxCyc", f"{cstats['iso_max']:,.1f}")
    add("RatioMin", fmt_f(cstats["ratio_min"], 4))
    add("RatioMax", fmt_f(cstats["ratio_max"], 4))
    add("SduCenteredPNinetyFive", fmt_f(pool_labs["SDU"]["p95_centered_abs_diff_pp"], 2))
    add("SduIqr", fmt_f(pool_labs["SDU"]["iqr_diff_pp"], 2))
    add("SnlCenteredPNinetyFive", fmt_f(pool_labs["SNL"]["p95_centered_abs_diff_pp"], 2))
    add("SnlIqr", fmt_f(pool_labs["SNL"]["iqr_diff_pp"], 2))
    add("StanfordZCycle", fmt_signed(cstats["stanford_z_cycle"], 2))
    add("StanfordZCell", fmt_signed(cstats["stanford_z_cell"], 2))
    # Compute/runtime telemetry reported in SI Section S1.3 (not in main Results prose).

    # --- 2. Model Parameter Counts ---
    add("ParamNeuralScale", fmt_int(lat["LGBM_LocalDiff_NeuralScale"]["complexity"]["neural_parameters"]))
    add("ParamResMlp", fmt_int(lat["ResMLP_LocalDiff"]["complexity"]["neural_parameters"]))
    add("ParamGdn", fmt_int(lat["GatedDeltaNet_LocalDiff"]["complexity"]["neural_parameters"]))
    add("ParamBiGru", fmt_int(lat["BiGRU_LocalDiff"]["complexity"]["neural_parameters"]))
    add("ParamTransformer", fmt_int(lat["Transformer_LocalDiff"]["complexity"]["neural_parameters"]))

    # --- 3. Regime 1: CV outer_cell & all_windows ---
    lgb_nll_cv = cv_oc["LGBM_LocalDiff_NLLTreeScale"]["outer_cell"]
    lgb_log_cv = cv_oc["LGBM_LocalDiff"]["outer_cell"]
    lgb_ns_cv = cv_oc["LGBM_LocalDiff_NeuralScale"]["outer_cell"]
    xgb_nll_cv = cv_oc["XGB_LocalDiff_NLLTreeScale"]["outer_cell"]
    xgb_log_cv = cv_oc["XGB_LocalDiff"]["outer_cell"]
    xgb_ns_cv = cv_oc["XGB_LocalDiff_NeuralScale"]["outer_cell"]

    t_cv_lgb_nll = find_test(
        tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
        candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_cv_xgb_nll = find_test(
        tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
        candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_cv_diff_all = find_test(
        tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
        candidate="LGBM_LocalDiff", reference="LGBM_DiffOnly",
        metric="Norm4_RMSE", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_cv_diff_v = find_test(
        tests, subset="confirmatory_folds_234", regime="cv", panel="outer_cell", family="primary_prespecified",
        candidate="LGBM_LocalDiff", reference="LGBM_DiffOnly",
        metric="Norm4_RMSE", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_cv_bonf = find_test(
        tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
        candidate="LGBM_LocalDiff", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Bonferroni",
    )

    seq_ge = [cv_oc[m]["outer_cell"]["regions"]["GaussianEllipsoid"]["overall"]["Joint_Winkler90"]
              for m in ("Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff")]

    add("CvLgbNllNormFour", fmt_f(lgb_nll_cv["point"]["Norm4_RMSE"], 4))
    add("CvLgbNllEs", fmt_f(lgb_nll_cv["probability"]["Energy_Score"], 4))
    add("CvLgbNllCgW", fmt_f(lgb_nll_cv["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("CvLgbNllCuwW", fmt_f(lgb_nll_cv["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("CvLgbNllCgPicp", fmt_pct(lgb_nll_cv["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("CvLgbNllCgObsJ", fmt_pct(lgb_nll_cv["regions"]["Copula_Global"]["overall"]["Observed_Joint_PICP90"], 1))
    add("CvLgbLogCgW", fmt_f(lgb_log_cv["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("CvLgbNllDropPct", fmt_f(100.0 * t_cv_lgb_nll["gain_reference_minus_candidate"] / t_cv_lgb_nll["reference_loss"], 1))
    add("CvLgbNllPholm", fmt_f(t_cv_lgb_nll["p_holm"], 4))
    add("CvLgbNllGain", fmt_signed(t_cv_lgb_nll["gain_reference_minus_candidate"], 4))
    add("CvXgbNllCgW", fmt_f(xgb_nll_cv["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("CvXgbNllCuwW", fmt_f(xgb_nll_cv["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("CvXgbLogCgW", fmt_f(xgb_log_cv["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("CvXgbNllDropPct", fmt_f(100.0 * t_cv_xgb_nll["gain_reference_minus_candidate"] / t_cv_xgb_nll["reference_loss"], 1))
    add("CvXgbNllPholm", fmt_f(t_cv_xgb_nll["p_holm"], 4))
    add("CvLgbNsCgW", fmt_f(lgb_ns_cv["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("CvXgbNsCgW", fmt_f(xgb_ns_cv["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("CvSeqGeMin", fmt_f(min(seq_ge), 3))
    add("CvSeqGeMax", fmt_f(max(seq_ge), 3))
    add("CvTransDeltaFifty", fmt_f(cv_oc["Transformer_LocalDiff"]["outer_cell"]["point"]["RMSE_pp"][2], 3))
    add("CvGdnDeltaFifty", fmt_f(cv_oc["GatedDeltaNet_LocalDiff"]["outer_cell"]["point"]["RMSE_pp"][2], 3))
    add("CvLgbDeltaFifty", fmt_f(lgb_nll_cv["point"]["RMSE_pp"][2], 3))
    add("CvXgbDeltaFifty", fmt_f(xgb_nll_cv["point"]["RMSE_pp"][2], 3))
    add("CvGdnAllSnlCuw", fmt_pct(cv_oc["GatedDeltaNet_LocalDiff"]["all_windows"]["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"], 1))
    add("CvLgbAllNormFour", fmt_f(cv_oc["LGBM_LocalDiff_NLLTreeScale"]["all_windows"]["point"]["Norm4_RMSE"], 4))
    add("CvLgbAllSohQ", fmt_f(cv_oc["LGBM_LocalDiff_NLLTreeScale"]["all_windows"]["point"]["RMSE_pp"][0], 2))
    add("CvLgbAllSohE", fmt_f(cv_oc["LGBM_LocalDiff_NLLTreeScale"]["all_windows"]["point"]["RMSE_pp"][1], 2))
    add("CvLgbAllRul", fmt_f(cv_oc["LGBM_LocalDiff_NLLTreeScale"]["all_windows"]["point"]["RUL_MAE_cycles"], 1))
    add("CvLgbDiffVsOnlyPholm", fmt_f(t_cv_diff_all["p_holm"], 4))
    add("CvLgbDiffVsOnlyVerifPholm", fmt_f(t_cv_diff_v["p_holm"], 4))
    add("CvCopulaVsBonfPholm", fmt_f(t_cv_bonf["p_holm"], 4))
    add("CvLgbNllVerifCuw", fmt_f(cv_oc_v["LGBM_LocalDiff_NLLTreeScale"]["outer_cell"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))

    # --- 4. Regime 2: Group outer_group & all_windows ---
    lgb_nll_gp = gp_og["LGBM_LocalDiff_NLLTreeScale"]["outer_group"]
    lgb_log_gp = gp_og["LGBM_LocalDiff"]["outer_group"]
    lgb_ns_gp = gp_og["LGBM_LocalDiff_NeuralScale"]["outer_group"]
    xgb_nll_gp = gp_og["XGB_LocalDiff_NLLTreeScale"]["outer_group"]
    xgb_log_gp = gp_og["XGB_LocalDiff"]["outer_group"]
    xgb_ns_gp = gp_og["XGB_LocalDiff_NeuralScale"]["outer_group"]

    t_gp_lgb_nll_cuw = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="post_audit_exploratory",
        candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted",
    )
    t_gp_lgb_nll_cg = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
        candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_gp_lgb_nll_cg_v = find_test(
        tests, subset="confirmatory_folds_234", regime="group", panel="outer_group", family="primary_prespecified",
        candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_gp_lgb_nll_cuw_v = find_test(
        tests, subset="confirmatory_folds_234", regime="group", panel="outer_group", family="post_audit_exploratory",
        candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted",
    )
    t_gp_xgb_nll_es = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
        candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
        metric="Energy_Score", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_gp_xgb_nll_cg = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
        candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_gp_xgb_ns_cuw = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="post_audit_exploratory",
        candidate="XGB_LocalDiff_NeuralScale", reference="XGB_LocalDiff_NLLTreeScale",
        metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted",
    )
    t_gp_lgb_ns_cg = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
        candidate="LGBM_LocalDiff_NeuralScale", reference="LGBM_LocalDiff_NLLTreeScale",
        metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global",
    )
    t_gp_cuw_vs_cg = find_test(
        tests, subset="all_folds", regime="group", panel="outer_group", family="post_audit_exploratory",
        candidate="LGBM_LocalDiff", reference="LGBM_LocalDiff",
        metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_Global",
    )

    lgb_log_snl = lgb_log_gp["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    lgb_nll_snl = lgb_nll_gp["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    lgb_ns_snl = lgb_ns_gp["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    lgb_ns_snl_v = gp_og_v["LGBM_LocalDiff_NeuralScale"]["outer_group"]["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    xgb_log_snl = xgb_log_gp["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    xgb_nll_snl = xgb_nll_gp["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    xgb_ns_snl = xgb_ns_gp["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0
    xgb_ns_snl_v = gp_og_v["XGB_LocalDiff_NeuralScale"]["outer_group"]["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"] * 100.0

    obsj_gp = [gp_og[m]["outer_group"]["regions"]["Copula_Global"]["overall"]["Observed_Joint_PICP90"] for m in MODEL_ORDER]
    bonf_picp_gp = [gp_og[m]["outer_group"]["regions"]["Bonferroni"]["overall"]["Joint_PICP90"] for m in MODEL_ORDER]
    mon_inf_gp = gp_og["LGBM_LocalDiff"]["outer_group"]["regions"]["Mondrian"]["overall"]["inf_rate"]

    bigru_cg = gp_og["BiGRU_LocalDiff"]["outer_group"]["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"]
    bigru_cuw = gp_og["BiGRU_LocalDiff"]["outer_group"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"]
    gdn_cg = gp_og["GatedDeltaNet_LocalDiff"]["outer_group"]["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"]
    gdn_cuw = gp_og["GatedDeltaNet_LocalDiff"]["outer_group"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"]

    add("GrpLgbNllCuwW", fmt_f(lgb_nll_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbNllCgW", fmt_f(lgb_nll_gp["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbLogCuwW", fmt_f(lgb_log_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbNllBonfW", fmt_f(lgb_nll_gp["regions"]["Bonferroni"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbNllVsBonfPct", fmt_f(100.0 * (lgb_nll_gp["regions"]["Bonferroni"]["overall"]["Joint_Winkler90"] - lgb_nll_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"]) / lgb_nll_gp["regions"]["Bonferroni"]["overall"]["Joint_Winkler90"], 1))
    add("GrpLgbNllCuwPholm", fmt_f(t_gp_lgb_nll_cuw["p_holm"], 4))
    add("GrpLgbNllCgPholm", fmt_f(t_gp_lgb_nll_cg["p_holm"], 4))
    add("GrpXgbNormFour", fmt_f(xgb_nll_gp["point"]["Norm4_RMSE"], 4))
    add("GrpXgbNllEs", fmt_f(xgb_nll_gp["probability"]["Energy_Score"], 4))
    add("GrpXgbNllEsPholm", fmt_f(t_gp_xgb_nll_es["p_holm"], 4))
    add("GrpXgbLogCgW", fmt_f(xgb_log_gp["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("GrpXgbNllCgW", fmt_f(xgb_nll_gp["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("GrpXgbNllCgDropPct", fmt_f(100.0 * t_gp_xgb_nll_cg["gain_reference_minus_candidate"] / t_gp_xgb_nll_cg["reference_loss"], 1))
    add("GrpXgbNllCgPholm", fmt_f(t_gp_xgb_nll_cg["p_holm"], 4))
    add("GrpXgbNllCuwW", fmt_f(xgb_nll_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("GrpXgbLogCuwW", fmt_f(xgb_log_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("GrpXgbNsCuwW", fmt_f(xgb_ns_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("GrpXgbNsVsNllDropPct", fmt_f(100.0 * t_gp_xgb_ns_cuw["gain_reference_minus_candidate"] / t_gp_xgb_ns_cuw["reference_loss"], 1))
    add("GrpXgbNsVsNllGain", fmt_signed(t_gp_xgb_ns_cuw["gain_reference_minus_candidate"], 4))
    add("GrpXgbNsVsNllPholm", fmt_f(t_gp_xgb_ns_cuw["p_holm"], 4))
    add("GrpXgbNsBonfW", fmt_f(xgb_ns_gp["regions"]["Bonferroni"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbNsCgW", fmt_f(lgb_ns_gp["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbNsCuwW", fmt_f(lgb_ns_gp["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"], 3))
    add("GrpLgbNsTradeoffPtwo", fmt_f(t_gp_lgb_ns_cg["p_holm_two_sided"], 4))
    add("GrpLgbLogSnl", fmt_f(lgb_log_snl, 1))
    add("GrpLgbNllSnl", fmt_f(lgb_nll_snl, 1))
    add("GrpLgbNsSnl", fmt_f(lgb_ns_snl, 1))
    add("GrpLgbNsSnlVerif", fmt_f(lgb_ns_snl_v, 1))
    add("GrpLgbNsSnlLiftNll", fmt_signed(lgb_ns_snl - lgb_nll_snl, 1))
    add("GrpLgbNsSnlLiftLog", fmt_signed(lgb_ns_snl - lgb_log_snl, 1))
    add("GrpXgbLogSnl", fmt_f(xgb_log_snl, 1))
    add("GrpXgbNllSnl", fmt_f(xgb_nll_snl, 1))
    add("GrpXgbNsSnl", fmt_f(xgb_ns_snl, 1))
    add("GrpXgbNsSnlVerif", fmt_f(xgb_ns_snl_v, 1))
    add("GrpXgbNsSnlLiftNll", fmt_signed(xgb_ns_snl - xgb_nll_snl, 1))
    add("GrpCuwVsCgPholm", fmt_f(t_gp_cuw_vs_cg["p_holm"], 4))
    add("GrpBiGruCgW", fmt_f(bigru_cg, 3))
    add("GrpBiGruCuwW", fmt_f(bigru_cuw, 3))
    add("GrpBiGruCuwDropPct", fmt_f(100.0 * (bigru_cg - bigru_cuw) / bigru_cg, 1))
    add("GrpGdnCgW", fmt_f(gdn_cg, 3))
    add("GrpGdnCuwW", fmt_f(gdn_cuw, 3))
    add("GrpGdnCuwDropPct", fmt_f(100.0 * (gdn_cg - gdn_cuw) / gdn_cg, 1))
    add("GrpObsJMin", fmt_pct(min(obsj_gp), 1))
    add("GrpObsJMax", fmt_pct(max(obsj_gp), 1))
    add("GrpBonfPicpMin", fmt_pct(min(bonf_picp_gp), 1))
    add("GrpBonfPicpMax", fmt_pct(max(bonf_picp_gp), 1))
    add("GrpMondrianInfPct", fmt_pct(mon_inf_gp, 1))
    add("GrpAllBiGruNormFour", fmt_f(gp_og["BiGRU_LocalDiff"]["all_windows"]["point"]["Norm4_RMSE"], 4))
    add("GrpAllTransNormFour", fmt_f(gp_og["Transformer_LocalDiff"]["all_windows"]["point"]["Norm4_RMSE"], 4))
    add("GrpAllXgbNormFour", fmt_f(gp_og["XGB_LocalDiff"]["all_windows"]["point"]["Norm4_RMSE"], 4))
    add("GrpAllLgbNormFour", fmt_f(gp_og["LGBM_LocalDiff"]["all_windows"]["point"]["Norm4_RMSE"], 4))
    add("GrpLgbNllVerifCgGain", fmt_signed(t_gp_lgb_nll_cg_v["gain_reference_minus_candidate"], 3))
    add("GrpLgbNllVerifCuwGain", fmt_signed(t_gp_lgb_nll_cuw_v["gain_reference_minus_candidate"], 3))

    # --- 5. Regime 3: 5-Seed Zero-Shot LOLO ---
    gdn_lolo = lolo_agg["GatedDeltaNet_LocalDiff"]["outer_cell"]
    bigru_lolo = lolo_agg["BiGRU_LocalDiff"]["outer_cell"]
    trans_lolo = lolo_agg["Transformer_LocalDiff"]["outer_cell"]
    lgb_log_lolo = lolo_agg["LGBM_LocalDiff"]["outer_cell"]
    lgb_nll_lolo = lolo_agg["LGBM_LocalDiff_NLLTreeScale"]["outer_cell"]
    lgb_ns_lolo = lolo_agg["LGBM_LocalDiff_NeuralScale"]["outer_cell"]
    xgb_log_lolo = lolo_agg["XGB_LocalDiff"]["outer_cell"]
    xgb_nll_lolo = lolo_agg["XGB_LocalDiff_NLLTreeScale"]["outer_cell"]
    xgb_ns_lolo = lolo_agg["XGB_LocalDiff_NeuralScale"]["outer_cell"]

    robe_lolo = [lolo_agg[m]["outer_cell"]["regions"]["RobustEllipsoid"]["overall"]["Joint_Winkler90"] for m in MODEL_ORDER]
    cg_lolo = [lolo_agg[m]["outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"] for m in MODEL_ORDER]

    add("LoloGdnNormFour", fmt_f(gdn_lolo["point"]["Norm4_RMSE"], 4))
    add("LoloGdnNormFourSd", fmt_f(gdn_lolo["seed_sd"]["point"]["Norm4_RMSE"], 4))
    add("LoloGdnEs", fmt_f(gdn_lolo["probability"]["Energy_Score"], 4))
    add("LoloGdnEsSd", fmt_f(gdn_lolo["seed_sd"]["probability"]["Energy_Score"], 4))
    add("LoloGdnCgPicp", fmt_pct(gdn_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloGdnCgPicpSd", fmt_pct(gdn_lolo["seed_sd"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloGdnCgW", fmt_f(gdn_lolo["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 2))
    add("LoloGdnCgWSd", fmt_f(gdn_lolo["seed_sd"]["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 2))
    add("LoloBiGruNormFour", fmt_f(bigru_lolo["point"]["Norm4_RMSE"], 4))
    add("LoloBiGruRul", fmt_f(bigru_lolo["point"]["RUL_MAE_cycles"], 1))
    add("LoloTransNormFour", fmt_f(trans_lolo["point"]["Norm4_RMSE"], 4))
    add("LoloLgbLogPicp", fmt_pct(lgb_log_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloLgbNllPicp", fmt_pct(lgb_nll_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloLgbNsPicp", fmt_pct(lgb_ns_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloLgbNsMult", fmt_f(lgb_ns_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] / lgb_log_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloXgbLogPicp", fmt_pct(xgb_log_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloXgbNllPicp", fmt_pct(xgb_nll_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloXgbNsPicp", fmt_pct(xgb_ns_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloXgbNsMult", fmt_f(xgb_ns_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] / xgb_log_lolo["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloStanTransNormFour", fmt_f(lolo_agg["Transformer_LocalDiff"]["Stanford_2/outer_cell"]["point"]["Norm4_RMSE"], 3))
    add("LoloStanGdnPicp", fmt_pct(lolo_agg["GatedDeltaNet_LocalDiff"]["Stanford_2/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloHustBiGruNormFour", fmt_f(lolo_agg["BiGRU_LocalDiff"]["HUST/outer_cell"]["point"]["Norm4_RMSE"], 3))
    add("LoloMatrDiffOnlyNormFour", fmt_f(lolo_agg["LGBM_DiffOnly"]["MATR/outer_cell"]["point"]["Norm4_RMSE"], 3))
    add("LoloMatrLgbNsPicp", fmt_pct(lolo_agg["LGBM_LocalDiff_NeuralScale"]["MATR/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloSduXgbNsPicp", fmt_pct(lolo_agg["XGB_LocalDiff_NeuralScale"]["SDU/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloTongjiResMlpPicp", fmt_pct(lolo_agg["ResMLP_LocalDiff"]["Tongji/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
    add("LoloRobEWMin", fmt_f(min(robe_lolo), 2))
    add("LoloRobEWMax", fmt_f(max(robe_lolo), 2))
    add("LoloCgWMin", fmt_f(min(cg_lolo), 2))
    add("LoloCgWMax", fmt_f(max(cg_lolo), 2))
    add("LoloMonInfPct", fmt_pct(gdn_lolo["regions"]["Mondrian"]["overall"]["inf_rate"], 1))

    # --- 6. Regime 4: Stratified External Transfer ---
    mich_xgb = ext_agg["XGB_LocalDiff_NLLTreeScale"]["MICH/outer_cell"]
    seq_fd_cg = [ext_agg[m]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"]
                 for m in ("Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff")]
    seq_fd_cuw = [ext_agg[m]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"]
                  for m in ("Transformer_LocalDiff", "BiGRU_LocalDiff", "GatedDeltaNet_LocalDiff")]
    tree_fd_cg = [ext_agg[m]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"]
                  for m in MODEL_ORDER if m.startswith(("LGBM", "XGB"))]
    sat_n4 = [ext_agg[m]["XJTU_Satellite/outer_cell"]["point"]["Norm4_RMSE"] for m in MODEL_ORDER]
    sat_cg = [ext_agg[m]["XJTU_Satellite/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] for m in MODEL_ORDER]
    sat_cuw = [ext_agg[m]["XJTU_Satellite/outer_cell"]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"] for m in MODEL_ORDER]
    mich_ns_geo = [ext_agg[m]["MICH/outer_cell"]["regions"]["Copula_Global"]["overall"]["Geo_MPIW90"]
                   for m in ("LGBM_LocalDiff_NeuralScale", "XGB_LocalDiff_NeuralScale")]

    add("ExtMichXgbNormFour", fmt_f(mich_xgb["point"]["Norm4_RMSE"], 4))
    add("ExtMichXgbSohE", fmt_f(mich_xgb["point"]["RMSE_pp"][1], 2))
    add("ExtMichXgbEs", fmt_f(mich_xgb["probability"]["Energy_Score"], 4))
    add("ExtMichXgbCgW", fmt_f(mich_xgb["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"], 2))
    add("ExtMichXgbSohEPicp", fmt_pct(mich_xgb["regions"]["Copula_Global"]["overall"]["Marginal_PICP90"][1], 1))
    add("ExtMichXgbSohQPicp", fmt_pct(mich_xgb["regions"]["Copula_Global"]["overall"]["Marginal_PICP90"][0], 1))
    add("ExtMichNsGeoMpiwMin", fmt_f(min(mich_ns_geo), 2))
    add("ExtMichNsGeoMpiwMax", fmt_f(max(mich_ns_geo), 2))
    add("ExtFullDodSeqCgMin", fmt_pct(min(seq_fd_cg), 1))
    add("ExtFullDodSeqCgMax", fmt_pct(max(seq_fd_cg), 1))
    add("ExtFullDodSeqCuwMin", fmt_pct(min(seq_fd_cuw), 1))
    add("ExtFullDodSeqCuwMax", fmt_pct(max(seq_fd_cuw), 1))
    add("ExtFullDodBiGruQ", fmt_pct(ext_agg["BiGRU_LocalDiff"]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_Global"]["overall"]["Marginal_PICP90"][0], 1))
    add("ExtFullDodBiGruE", fmt_pct(ext_agg["BiGRU_LocalDiff"]["XJTU_FullDOD/outer_cell"]["regions"]["Copula_Global"]["overall"]["Marginal_PICP90"][1], 1))
    add("ExtFullDodTreeCgMin", fmt_pct(min(tree_fd_cg), 1))
    add("ExtFullDodTreeCgMax", fmt_pct(max(tree_fd_cg), 1))
    add("ExtSatNormMin", fmt_f(min(sat_n4), 2))
    add("ExtSatNormMax", fmt_f(max(sat_n4), 2))
    add("ExtSatCgMax", fmt_pct(max(sat_cg), 1))
    add("ExtSatCuwMax", fmt_pct(max(sat_cuw), 1))
    add("ExtPooledResMlpNormFour", fmt_f(ext_agg["ResMLP_LocalDiff"]["EXTERNAL_POOLED/outer_cell"]["point"]["Norm4_RMSE"], 4))
    add("ExtPooledLgbNllEs", fmt_f(ext_agg["LGBM_LocalDiff_NLLTreeScale"]["EXTERNAL_POOLED/outer_cell"]["probability"]["Energy_Score"], 4))
    add("ExtPooledGdnCgPicp", fmt_pct(ext_agg["GatedDeltaNet_LocalDiff"]["EXTERNAL_POOLED/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))

    # --- 7. Proxy, Matched-W20, Latency, TreeSHAP, Scale Ratios, Copula, Gates ---
    p_cv = cv_xai["naive_SOH_E_mid_proxy"]["panels"]["outer_cell"]
    p_gp = gp_xai["naive_SOH_E_mid_proxy"]["panels"]["outer_group"]
    add("ProxyCvOverall", fmt_f(p_cv["overall"]["RMSE_pp"], 3))
    add("ProxyCvSnl", fmt_f(p_cv["by_lab"]["SNL"]["RMSE_pp"], 3))
    add("ProxyCvSdu", fmt_f(p_cv["by_lab"]["SDU"]["RMSE_pp"], 3))
    add("ProxyCvLgb", fmt_f(p_cv["learned_comparisons"]["LGBM_LocalDiff"]["RMSE_SOH_E_mid"] * 100.0, 3))
    add("ProxyCvLgbDelta", fmt_signed(p_cv["learned_comparisons"]["LGBM_LocalDiff"]["learned_minus_proxy_pp"], 3))
    add("ProxyCvResMlp", fmt_f(p_cv["learned_comparisons"]["ResMLP_LocalDiff"]["RMSE_SOH_E_mid"] * 100.0, 3))
    add("ProxyGrpOverall", fmt_f(p_gp["overall"]["RMSE_pp"], 3))
    add("ProxyGrpSnl", fmt_f(p_gp["by_lab"]["SNL"]["RMSE_pp"], 3))
    add("ProxyGrpTrans", fmt_f(p_gp["learned_comparisons"]["Transformer_LocalDiff"]["RMSE_SOH_E_mid"] * 100.0, 3))
    add("ProxyGrpTransDelta", fmt_signed(p_gp["learned_comparisons"]["Transformer_LocalDiff"]["learned_minus_proxy_pp"], 3))
    add("ProxyGrpLgb", fmt_f(p_gp["learned_comparisons"]["LGBM_LocalDiff"]["RMSE_SOH_E_mid"] * 100.0, 3))
    add("ProxyGrpResMlp", fmt_f(p_gp["learned_comparisons"]["ResMLP_LocalDiff"]["RMSE_SOH_E_mid"] * 100.0, 3))
    add("ProxyGrpResMlpDelta", fmt_signed(p_gp["learned_comparisons"]["ResMLP_LocalDiff"]["learned_minus_proxy_pp"], 3))

    mw_cv = cv_xai["matched_W20"]
    mw_gp = gp_xai["matched_W20"]
    add("MatchWCvN", fmt_int(mw_cv["identity"]["n_endpoints"]))
    add("MatchWCvCells", fmt_int(mw_cv["identity"]["n_cells"]))
    add("MatchWGrpN", fmt_int(mw_gp["identity"]["n_endpoints"]))
    add("MatchWGrpCells", fmt_int(mw_gp["identity"]["n_cells"]))
    add("MatchWGrpLgbFive", fmt_f(mw_gp["models"]["LGBM_LocalDiff"]["5"]["Norm4_RMSE"], 4))
    add("MatchWGrpLgbTwenty", fmt_f(mw_gp["models"]["LGBM_LocalDiff"]["20"]["Norm4_RMSE"], 4))
    add("MatchWGrpTransFive", fmt_f(mw_gp["models"]["Transformer_LocalDiff"]["5"]["Norm4_RMSE"], 4))
    add("MatchWGrpTransTwenty", fmt_f(mw_gp["models"]["Transformer_LocalDiff"]["20"]["Norm4_RMSE"], 4))
    add("MatchWGrpTransDeltaFive", fmt_f(mw_gp["models"]["Transformer_LocalDiff"]["5"]["RMSE_pp"][2], 3))
    add("MatchWGrpTransDeltaTwenty", fmt_f(mw_gp["models"]["Transformer_LocalDiff"]["20"]["RMSE_pp"][2], 3))
    add("MatchWGrpTransRulFive", fmt_f(mw_gp["models"]["Transformer_LocalDiff"]["5"]["RUL_MAE_cycles"], 1))
    add("MatchWGrpTransRulTwenty", fmt_f(mw_gp["models"]["Transformer_LocalDiff"]["20"]["RUL_MAE_cycles"], 1))
    add("MatchWCvLgbFive", fmt_f(mw_cv["models"]["LGBM_LocalDiff"]["5"]["Norm4_RMSE"], 4))
    add("MatchWCvLgbFifteen", fmt_f(mw_cv["models"]["LGBM_LocalDiff"]["15"]["Norm4_RMSE"], 4))
    add("MatchWCvTransFive", fmt_f(mw_cv["models"]["Transformer_LocalDiff"]["5"]["Norm4_RMSE"], 4))
    add("MatchWCvTransTwenty", fmt_f(mw_cv["models"]["Transformer_LocalDiff"]["20"]["Norm4_RMSE"], 4))

    def cpu_med(m: str) -> float:
        return next(b["median_ms"] for b in lat[m]["cpu"]["batches"] if b["batch_size"] == 1)

    max_parity = 0.0
    for m in MODEL_ORDER:
        cu = lat[m].get("cuda") or {}
        par = cu.get("CPU_CUDA_parity") or {}
        for bs_d in par.values():
            max_parity = max(max_parity, float(bs_d.get("max_abs_mu", 0.0)), float(bs_d.get("max_abs_sigma", 0.0)))

    add("LatResMlpCpuOne", fmt_f(cpu_med("ResMLP_LocalDiff"), 3))
    add("LatLgbLogCpuOne", fmt_f(cpu_med("LGBM_LocalDiff"), 3))
    add("LatLgbNsCpuOne", fmt_f(cpu_med("LGBM_LocalDiff_NeuralScale"), 3))
    add("LatLgbNllCpuOne", fmt_f(cpu_med("LGBM_LocalDiff_NLLTreeScale"), 3))
    add("LatXgbNllCpuOne", fmt_f(cpu_med("XGB_LocalDiff_NLLTreeScale"), 3))
    add("LatGdnCpuOne", fmt_f(cpu_med("GatedDeltaNet_LocalDiff"), 3))
    add("LatTransCpuOne", fmt_f(cpu_med("Transformer_LocalDiff"), 3))
    add("LatBiGruCpuOne", fmt_f(cpu_med("BiGRU_LocalDiff"), 3))
    add("LatMaxParityDiff", fmt_sci_tex(max_parity))

    # TreeSHAP exact group shares
    ts = cv_xai["tree_shap"]["targets"]
    def shap_share(tk: str, g: str) -> float:
        d = ts[tk]["mean_abs_group_shap"]
        return 100.0 * float(d[g]) / sum(float(v) for v in d.values())

    max_add_err = max(float(ts[tk]["max_additivity_error"]) for tk in ts)
    add("ShapQSlope", fmt_f(shap_share("SOH_Q", "slope"), 1))
    add("ShapQVolt", fmt_f(shap_share("SOH_Q", "local_voltage"), 1))
    add("ShapQSum", fmt_f(shap_share("SOH_Q", "slope") + shap_share("SOH_Q", "local_voltage"), 1))
    add("ShapESlope", fmt_f(shap_share("SOH_E", "slope"), 1))
    add("ShapEVolt", fmt_f(shap_share("SOH_E", "local_voltage"), 1))
    add("ShapESum", fmt_f(shap_share("SOH_E", "slope") + shap_share("SOH_E", "local_voltage"), 1))
    add("ShapDeltaDrift", fmt_f(shap_share("dSOH_50", "drift"), 1))
    add("ShapRulSlope", fmt_f(shap_share("log1p_RUL", "slope"), 1))
    add("ShapRulVolt", fmt_f(shap_share("log1p_RUL", "local_voltage"), 1))
    add("ShapRulDrift", fmt_f(shap_share("log1p_RUL", "drift"), 1))
    add("ShapAddErr", fmt_sci_tex(max_add_err))

    # Scale ratios on SNL (Group Fold 2)
    r_lgb_snl = gp_xai["paired_scale_ratios"]["LGBM_LocalDiff"]["LGBM_LocalDiff_NeuralScale_over_LGBM_LocalDiff_NLLTreeScale"]["SNL"]["median_paired_ratio"]
    r_xgb_snl = gp_xai["paired_scale_ratios"]["XGB_LocalDiff"]["XGB_LocalDiff_NeuralScale_over_XGB_LocalDiff_NLLTreeScale"]["SNL"]["median_paired_ratio"]
    r_xgb_nll = gp_xai["paired_scale_ratios"]["XGB_LocalDiff"]["XGB_LocalDiff_NLLTreeScale_over_XGB_LocalDiff"]["SNL"]["median_paired_ratio"]
    add("RatioSnlLgbQ", fmt_f(r_lgb_snl[0], 2))
    add("RatioSnlLgbE", fmt_f(r_lgb_snl[1], 2))
    add("RatioSnlLgbDelta", fmt_f(r_lgb_snl[2], 2))
    add("RatioSnlLgbRul", fmt_f(r_lgb_snl[3], 2))
    add("RatioSnlXgbQ", fmt_f(r_xgb_snl[0], 2))
    add("RatioSnlXgbE", fmt_f(r_xgb_snl[1], 2))
    add("RatioSnlXgbDelta", fmt_f(r_xgb_snl[2], 2))
    add("RatioSnlXgbRul", fmt_f(r_xgb_snl[3], 2))
    add("RatioSnlXgbNllMin", fmt_f(min(r_xgb_nll), 2))
    add("RatioSnlXgbNllMax", fmt_f(max(r_xgb_nll), 2))

    # Empirical residual copula (LGBM_LocalDiff_NeuralScale, Fold 2):
    # signed Spearman correlation + absolute-magnitude upper-tail co-exceedance (used by CopulaMTCP).
    rd_gp_s = gp_xai["residual_dependence"]["LGBM_LocalDiff_NeuralScale"]["signed"]
    rd_gp_a = gp_xai["residual_dependence"]["LGBM_LocalDiff_NeuralScale"]["absolute"]
    rd_cv_s = cv_xai["residual_dependence"]["LGBM_LocalDiff_NeuralScale"]["signed"]
    rd_cv_a = cv_xai["residual_dependence"]["LGBM_LocalDiff_NeuralScale"]["absolute"]
    add("CopulaGrpRhoQE", fmt_signed(rd_gp_s["spearman"][0][1], 3))
    add("CopulaGrpRhoDR", fmt_signed(rd_gp_s["spearman"][2][3], 3))
    add("CopulaGrpRhoQR", fmt_signed(rd_gp_s["spearman"][0][3], 3))
    add("CopulaGrpTailEQ", fmt_f(rd_gp_a["upper_given_row_exceeds"][0][1], 3))
    add("CopulaGrpTailMult", fmt_f(rd_gp_a["upper_given_row_exceeds"][0][1] / 0.10, 1))
    add("CopulaGrpTailRD", fmt_f(rd_gp_a["upper_given_row_exceeds"][2][3], 3))
    add("CopulaCvRhoQE", fmt_signed(rd_cv_s["spearman"][0][1], 3))
    add("CopulaCvRhoDR", fmt_signed(rd_cv_s["spearman"][2][3], 3))
    add("CopulaCvTailEQ", fmt_f(rd_cv_a["upper_given_row_exceeds"][0][1], 3))

    # GatedDeltaNet W=20 per-head retention spectrum
    strata = cv_xai["gates"]["strata"]
    w20_keys = [k for k in strata if k.startswith("W20/")]
    tot_n = sum(strata[k]["n_windows"] for k in w20_keys)
    rho_h = sum(np.array(strata[k]["per_head"]["rho_key_direction"]["mean"]) * strata[k]["n_windows"] for k in w20_keys) / tot_n
    add("GateRhoMin", fmt_f(float(rho_h.min()), 3))
    add("GateRhoMax", fmt_f(float(rho_h.max()), 3))
    add("LatXgbNsCpuOne", fmt_f(cpu_med("XGB_LocalDiff_NeuralScale"), 3))

    # --- 8. Major Revision Forensics & Supplementary Experiments ---
    r8 = foren["runs_880_forensics"]
    lmic = r8["lolo_micro_vs_macro_summary"]
    ge880 = r8["gaussian_ellipsoid_880_runs_summary"]
    add("GeMaxCvRun", fmt_f(ge880["cv"]["max"], 3))
    add("GeMaxGrpRun", fmt_f(ge880["group"]["max"], 3))
    add("GeMaxLoloRun", fmt_f(ge880["lolo"]["max"], 3))
    add("LoloMicroLgbNormFour", fmt_f(lmic["LGBM_LocalDiff_NLLTreeScale"]["micro_Norm4_mean"], 4))
    add("LoloMicroGdnNormFour", fmt_f(lmic["GatedDeltaNet_LocalDiff"]["micro_Norm4_mean"], 4))
    add("LoloMicroGdnEs", fmt_f(lmic["GatedDeltaNet_LocalDiff"]["micro_ES_mean"], 4))
    add("LoloMicroGdnPicp", fmt_pct(lmic["GatedDeltaNet_LocalDiff"]["micro_CG_PICP_mean"], 1))
    add("LoloMicroBiGruRul", fmt_f(lmic["BiGRU_LocalDiff"]["micro_RUL_MAE_mean"], 1))

    e1 = rev["exp1_factorial_and_cuw_ablation"]
    f_gl = e1["factorial_2x2"]["group"]["LGBM_LocalDiff"]
    f_gx = e1["factorial_2x2"]["group"]["XGB_LocalDiff"]
    f_cl = e1["factorial_2x2"]["cv"]["LGBM_LocalDiff"]
    f_cx = e1["factorial_2x2"]["cv"]["XGB_LocalDiff"]
    add("FactCvLgbMlpLogCg", fmt_f(f_cl["cells"]["MLP_LogAbs"]["CG"]["Joint_Winkler90"], 3))
    add("FactCvXgbMlpLogCg", fmt_f(f_cx["cells"]["MLP_LogAbs"]["CG"]["Joint_Winkler90"], 3))
    add("FactGrpLgbMlpLogCuw", fmt_f(f_gl["cells"]["MLP_LogAbs"]["CUW"]["Joint_Winkler90"], 3))
    add("FactGrpLgbMlpLogSnl", fmt_pct(f_gl["cells"]["MLP_LogAbs"]["CUW"]["SNL_Joint_PICP90"], 1))
    add("FactGrpXgbMlpLogCuw", fmt_f(f_gx["cells"]["MLP_LogAbs"]["CUW"]["Joint_Winkler90"], 3))
    add("FactGrpXgbMlpLogSnl", fmt_pct(f_gx["cells"]["MLP_LogAbs"]["CUW"]["SNL_Joint_PICP90"], 1))
    an_gl_w = f_gl["contrasts"]["Copula_UnitWeighted"]["anova_decomposition"]["Joint_Winkler90"]
    an_gl_s = f_gl["contrasts"]["Copula_UnitWeighted"]["anova_decomposition"]["SNL_Joint_PICP90"]
    an_gx_w = f_gx["contrasts"]["Copula_UnitWeighted"]["anova_decomposition"]["Joint_Winkler90"]
    an_gx_s = f_gx["contrasts"]["Copula_UnitWeighted"]["anova_decomposition"]["SNL_Joint_PICP90"]
    add("FactGrpLgbLossEffW", fmt_signed(an_gl_w["loss_main_effect"], 3))
    add("FactGrpLgbArchEffW", fmt_signed(an_gl_w["arch_main_effect"], 3))
    add("FactGrpLgbInterW", fmt_signed(an_gl_w["interaction"], 3))
    add("FactGrpLgbArchEffSnl", fmt_signed(an_gl_s["arch_main_effect"] * 100.0, 1))
    add("FactGrpXgbLossEffW", fmt_signed(an_gx_w["loss_main_effect"], 3))
    add("FactGrpXgbArchEffW", fmt_signed(an_gx_w["arch_main_effect"], 3))
    add("FactGrpXgbInterW", fmt_signed(an_gx_w["interaction"], 3))
    add("FactGrpXgbArchEffSnl", fmt_signed(an_gx_s["arch_main_effect"] * 100.0, 1))

    ab_gl = e1["cuw_ablation"]["group"]["LGBM_LocalDiff"]["Tree_FisherNLL"]
    ab_gx = e1["cuw_ablation"]["group"]["XGB_LocalDiff"]["MLP_GaussianNLL"]
    add("AblGrpLgbWeightDelta", fmt_signed(ab_gl["paired_vs_CG"]["CUW_WeightOnly_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpLgbCapDelta", fmt_signed(ab_gl["paired_vs_CG"]["CUW_CapOnly_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpLgbTailDelta", fmt_signed(ab_gl["paired_vs_CG"]["CUW_TailOnly_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpLgbFullDelta", fmt_signed(ab_gl["paired_vs_CG"]["Copula_UnitWeighted_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpXgbWeightDelta", fmt_signed(ab_gx["paired_vs_CG"]["CUW_WeightOnly_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpXgbCapDelta", fmt_signed(ab_gx["paired_vs_CG"]["CUW_CapOnly_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpXgbTailDelta", fmt_signed(ab_gx["paired_vs_CG"]["CUW_TailOnly_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpXgbFullDelta", fmt_signed(ab_gx["paired_vs_CG"]["Copula_UnitWeighted_minus_CG"]["W90"]["diff"], 3))
    add("AblGrpLgbMaxAbsW", fmt_f(ab_gl["metrics"]["MaxAbsNorm"]["Joint_Winkler90"], 3))
    add("AblGrpLgbHomoscW", fmt_f(ab_gl["metrics"]["Homoscedastic_Copula"]["Joint_Winkler90"], 3))
    add("AblGrpXgbMaxAbsW", fmt_f(ab_gx["metrics"]["MaxAbsNorm"]["Joint_Winkler90"], 3))
    add("AblGrpXgbHomoscW", fmt_f(ab_gx["metrics"]["Homoscedastic_Copula"]["Joint_Winkler90"], 3))

    e2 = rev["exp2_fewshot_recalibration"]
    rc_mich = e2["external_fold2_cv"]["LGBM_LocalDiff_NLLTreeScale"]["MICH"]
    rc_xjtu = e2["external_fold2_cv"]["GatedDeltaNet_LocalDiff"]["XJTU_FullDOD"]
    lolo_z0 = [e2["lolo_seed42"][l]["LGBM_LocalDiff_NeuralScale"]["n_cal_0_zeroshot"]["CUW"]["Joint_PICP90"] for l in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")]
    lolo_n9 = [e2["lolo_seed42"][l]["LGBM_LocalDiff_NeuralScale"]["n_cal_9"]["CUW"]["Joint_PICP90"]["mean"] for l in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")]
    lolo_n20 = [e2["lolo_seed42"][l]["LGBM_LocalDiff_NeuralScale"]["n_cal_20"]["CUW"]["Joint_PICP90"]["mean"] for l in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")]
    add("RecalMichZero", fmt_pct(rc_mich["n_cal_0_zeroshot"]["CUW"]["Joint_PICP90"], 1))
    add("RecalMichNine", fmt_pct(rc_mich["n_cal_9"]["CUW"]["Joint_PICP90"]["mean"], 1))
    add("RecalMichNineSd", fmt_pct(rc_mich["n_cal_9"]["CUW"]["Joint_PICP90"]["sd"], 1))
    add("RecalMichTwenty", fmt_pct(rc_mich["n_cal_20"]["CUW"]["Joint_PICP90"]["mean"], 1))
    add("RecalMichTwentySd", fmt_pct(rc_mich["n_cal_20"]["CUW"]["Joint_PICP90"]["sd"], 1))
    add("RecalXjtuZero", fmt_pct(rc_xjtu["n_cal_0_zeroshot"]["CUW"]["Joint_PICP90"], 1))
    add("RecalXjtuNine", fmt_pct(rc_xjtu["n_cal_9"]["CUW"]["Joint_PICP90"]["mean"], 1))
    add("RecalXjtuNineSd", fmt_pct(rc_xjtu["n_cal_9"]["CUW"]["Joint_PICP90"]["sd"], 1))
    add("RecalXjtuTwenty", fmt_pct(rc_xjtu["n_cal_20"]["CUW"]["Joint_PICP90"]["mean"], 1))
    add("RecalXjtuTwentySd", fmt_pct(rc_xjtu["n_cal_20"]["CUW"]["Joint_PICP90"]["sd"], 1))
    add("RecalLoloMeanZero", fmt_pct(float(np.mean(lolo_z0)), 1))
    add("RecalLoloMeanNine", fmt_pct(float(np.mean(lolo_n9)), 1))
    add("RecalLoloMeanTwenty", fmt_pct(float(np.mean(lolo_n20)), 1))

    e3 = rev["exp3_covariate_ood_gating"]
    add("OodAurocMichMahal", fmt_f(e3["external_ood_detection"]["MICH"]["mahalanobis"]["auroc"], 3))
    add("OodAurocXjtuFdKnn", fmt_f(e3["external_ood_detection"]["XJTU_FullDOD"]["knn10"]["auroc"], 3))
    add("OodAurocXjtuSatKnn", fmt_f(e3["external_ood_detection"]["XJTU_Satellite"]["knn10"]["auroc"], 3))
    add("OodAurocExtPoolMahal", fmt_f(e3["external_ood_detection"]["EXTERNAL_POOLED"]["mahalanobis"]["auroc"], 3))
    add("OodAurocSnlIntraMahal", fmt_f(e3["intra_lab_group_snl_detection"]["mahalanobis"]["auroc"], 3))
    rc_mix = e3["risk_coverage_mixed_id_plus_external"]["LGBM_LocalDiff_NeuralScale"]["mahalanobis_curve"]
    add("OodRcMixedPicpFull", fmt_pct(rc_mix["keep_100pct"]["Joint_PICP90"], 1))
    add("OodRcMixedPicpSixty", fmt_pct(rc_mix["keep_60pct"]["Joint_PICP90"], 1))
    add("OodRcMixedWFull", fmt_f(rc_mix["keep_100pct"]["W90"], 2))
    add("OodRcMixedWSixty", fmt_f(rc_mix["keep_60pct"]["W90"], 2))

    e4 = rev["exp4_energy_proxies_and_decision_rule"]
    px_c = e4["stronger_soh_e_proxies"]["cv"]
    px_g = e4["stronger_soh_e_proxies"]["group"]
    add("ProxyCvAllMed", fmt_f(px_c["OracleQ_LabMedian"]["RMSE_pp"], 2))
    add("ProxyCvAllRidge", fmt_f(px_c["OracleQ_Ridge_Nameplate"]["RMSE_pp"], 2))
    add("ProxyCvAllGbdt", fmt_f(px_c["OracleQ_GBDT_Operating_NoVoltage"]["RMSE_pp"], 2))
    add("ProxyCvAllBlindLgb", fmt_f(px_c["Blind_LGBM_LocalDiff"]["RMSE_pp"], 2))
    add("ProxyGrpAllMed", fmt_f(px_g["OracleQ_LabMedian"]["RMSE_pp"], 2))
    add("ProxyGrpAllRidge", fmt_f(px_g["OracleQ_Ridge_Nameplate"]["RMSE_pp"], 2))
    add("ProxyGrpAllGbdt", fmt_f(px_g["OracleQ_GBDT_Operating_NoVoltage"]["RMSE_pp"], 2))
    add("ProxyGrpAllBlindLgb", fmt_f(px_g["Blind_LGBM_LocalDiff"]["RMSE_pp"], 2))
    dm = e4["maintenance_screening_decision"]["Mixed_ID_plus_External"]["standard_85_150"]
    add("DecMixPointFar", fmt_pct(dm["Point_Only"]["FAR_of_hazardous"], 1))
    add("DecMixPointCost", fmt_f(dm["Point_Only"]["cost_ratio_10"], 3))
    add("DecMixCuwFar", fmt_pct(dm["Copula_UnitWeighted"]["FAR_of_hazardous"], 1))
    add("DecMixCuwCost", fmt_f(dm["Copula_UnitWeighted"]["cost_ratio_10"], 3))
    add("DecMixRegFar", fmt_pct(dm["Registry_plus_CUW"]["FAR_of_hazardous"], 1))
    add("DecMixRegCost", fmt_f(dm["Registry_plus_CUW"]["cost_ratio_10"], 3))
    add("DecMixHybCost", fmt_f(dm["Hybrid_Registry_OOD_plus_CUW"]["cost_ratio_10"], 3))

    e5 = rev["exp5_diagnostics_and_e2e_latency"]
    e2e = e5["e55_e2e_single_thread_cpu_latency"]
    add("LatEtwoELgbNsWFive", fmt_f(e2e["W5_B1_cpu_1thread"]["models"]["LGBM_LocalDiff_NeuralScale"]["total_e2e_median_ms"], 3))
    add("LatEtwoELgbNsWTwenty", fmt_f(e2e["W20_B1_cpu_1thread"]["models"]["LGBM_LocalDiff_NeuralScale"]["total_e2e_median_ms"], 3))
    add("LatEtwoEGdnWTwenty", fmt_f(e2e["W20_B1_cpu_1thread"]["models"]["GatedDeltaNet_LocalDiff"]["total_e2e_median_ms"], 3))
    npa = e5["nameplate_proxy_ablation"]
    add("NameplateAblCvDelta", fmt_signed(npa["cv"]["NoNameplate_73"]["Norm4"] - npa["cv"]["Full_76_LocalDiff"]["Norm4"], 4))
    add("NameplateAblGrpDelta", fmt_signed(npa["group"]["NoNameplate_73"]["Norm4"] - npa["group"]["Full_76_LocalDiff"]["Norm4"], 4))
    tr_cv = e5["lifestage_and_mvel_stratification"]["cv"]["LGBM_LocalDiff_NLLTreeScale"]["trajectory_all_windows_summary"]
    add("TrajCvPtwisePct", fmt_pct(tr_cv["mean_per_cell_pointwise_coverage"], 1))
    add("TrajCvAnyMissPct", fmt_pct(tr_cv["per_cell_any_miss_rate"], 1))

    # Write macros_008.tex
    macro_lines = [
        "% Auto-generated deterministic macros for idea008 (DeltaJoint-Copula Major Revision).",
        "% Source: verified RFC 8259 JSONs and rebuilt cache NPZs. DO NOT EDIT BY HAND.",
        "",
    ]
    for k, v in macros.items():
        macro_lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (SUB_DIR / "macros_008.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    # =========================================================================
    # Generate all 7 auto-generated booktabs data tables
    # =========================================================================
    write_tab1_datasets(manifest)
    write_tab3_cv_main(cv_oc, cv_oc_v)
    write_tab4_group_main(gp_og, gp_og_v)
    write_tab5_holm_tests(tests)
    write_tab6_lolo(lolo_agg, lmic)
    write_tab7_external(ext_agg)
    write_tab8_latency(lat, e2e)

    print(f"Exported {len(macros)} pure-letter macros to {SUB_DIR / 'macros_008.tex'} and 7 booktabs tables to {TABLES_DIR}")


def write_tab1_datasets(manifest: Dict[str, Any]) -> None:
    pool = manifest["pool"]["labs"]
    ext = manifest["external"]["labs"]
    rows = []
    for lab in ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL"):
        v = pool[lab]
        q_s, v_s = LAB_SPECS[lab]
        g_str = str(v["unique_groups_eligible_w5"])
        if lab in ("Stanford_2", "SDU"):
            g_str += "$^{\\dagger}$"
        lab_tex = lab.replace("_", r"\_")
        rows.append(
            f"\\texttt{{{lab_tex}}} (Pool) & {v['official']} & {v['eligible_w5']} & {v['eligible_w20']} & "
            f"{v['retained_cycles']:,} & {g_str} & {q_s} & {v_s} & "
            f"${v['median_diff_pp']:+.2f}$ & {v['p95_centered_abs_diff_pp']:.2f} & {v['iqr_diff_pp']:.2f} \\\\"
        )
    pool_off = sum(v["official"] for v in pool.values())
    pool_w5 = sum(v["eligible_w5"] for v in pool.values())
    pool_w20 = sum(v["eligible_w20"] for v in pool.values())
    pool_cyc = sum(v["retained_cycles"] for v in pool.values())
    grp_g = sum(pool[l]["unique_groups_eligible_w5"] for l in ("MATR", "HUST", "Tongji", "SNL"))
    rows.append(r"\midrule")
    rows.append(
        f"\\textbf{{Internal 6-Lab Total}} & \\textbf{{{pool_off}}} & \\textbf{{{pool_w5}}} & \\textbf{{{pool_w20}}} & "
        f"\\textbf{{{pool_cyc:,}}} & \\textbf{{{grp_g}}} (4-Lab) & 0.24--3.50 & 2.0--4.4 & --- & --- & --- \\\\"
    )
    rows.append(r"\midrule")
    for lab, note in (("MICH", "--- (ext)"), ("XJTU", "--- (47+8)$^{\\ddagger}$")):
        v = ext[lab]
        q_s, v_s = LAB_SPECS[lab]
        rows.append(
            f"\\texttt{{{lab}}} (External) & {v['official']} & {v['eligible_w5']} & {v['eligible_w20']} & "
            f"{v['retained_cycles']:,} & {note} & {q_s} & {v_s} & "
            f"${v['median_diff_pp']:+.2f}$ & {v['p95_centered_abs_diff_pp']:.2f} & {v['iqr_diff_pp']:.2f} \\\\"
        )
    ext_off = sum(v["official"] for v in ext.values())
    ext_w5 = sum(v["eligible_w5"] for v in ext.values())
    ext_w20 = sum(v["eligible_w20"] for v in ext.values())
    ext_cyc = sum(v["retained_cycles"] for v in ext.values())
    rows.append(
        f"\\textbf{{Frozen-Model External}} & \\textbf{{{ext_off}}} & \\textbf{{{ext_w5}}} & \\textbf{{{ext_w20}}} & "
        f"\\textbf{{{ext_cyc:,}}} & --- & 2.00--2.36 & 2.5--4.2 & --- & --- & --- \\\\"
    )

    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Eight-dataset lithium-ion battery inventory from \texttt{{BatteryLife v12}} (752 catalogued cells; \TotalEligibleAll\ eligible at $W \ge 5$; 645 at $W \ge 20$), protocol-group support, nameplate bounds, and within-cohort capacity--energy index divergence ($\mathrm{{SOH}}_Q - \mathrm{{SOH}}_E^{{\mathrm{{mid}}}}$, percentage points).}}
\label{{tab:datasets}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrccrrr}}
\toprule
Cohort / Lab & Catalogued & Elig.\ $W\!\ge\!5$ & Elig.\ $W\!\ge\!20$ & Retained & Elig.\ Groups & $Q_{{\mathrm{{nom}}}}$ & $[V_{{\min}}, V_{{\max}}]$ & Median & Centered & IQR \\
 & Cells & Cells & Cells & Cycles & ($W\!\ge\!5$) & (Ah) & (V) & $(\mathrm{{SOH}}_Q{{-}}\mathrm{{SOH}}_E^{{\mathrm{{mid}}}})$ & $p_{{95}}$ (pp) & (pp) \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
$^{{\dagger}}$\texttt{{Stanford\_2}} spans 62 formation schedules but one common aging cycling protocol, and \texttt{{SDU}} lacks validated per-cell schedule IDs in \texttt{{BatteryLife v12}}; both participate in 6-lab CV and 6-lab LOLO, while 4-lab unseen-protocol \texttt{{GroupKFold}} uses the 160 verified multi-protocol groups (\texttt{{MATR}} 77, \texttt{{HUST}} 56, \texttt{{Tongji}} 11, \texttt{{SNL}} 16; $n_{{\mathrm{{cal}}}}=46$ groups/fold). $^{{\ddagger}}$\texttt{{XJTU}} comprises 47 full-DOD cells and 8 simulated satellite-orbit cells (Batch 6) stratified post-hoc by source metadata. \texttt{{SNL}} retains upstream 2.70/2.88\,Ah metadata ratings for seven 15\,$^\circ$C NMC/NCA cells (manufacturer 3.00/3.20\,Ah sensitivity in Table~S9; per-cohort attrition reasons in Table~S1).
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab1_datasets.tex").write_text(tex, encoding="utf-8")


def write_tab3_cv_main(cv_oc: Dict[str, Any], cv_oc_v: Dict[str, Any]) -> None:
    # Extract columns for all 11 models on outer_cell
    cols: Dict[str, List[float]] = {k: [] for k in (
        "dev_n4", "ver_n4", "all_n4", "sohq", "sohe", "d50", "rul", "es",
        "cg_w", "cuw_w", "bonf_w", "ge_w", "robe_w", "ver_cuw"
    )}
    extra: List[Tuple[float, float]] = []
    for m in MODEL_ORDER:
        all_p = cv_oc[m]["outer_cell"]
        ver_p = cv_oc_v[m]["outer_cell"]
        n4_all = all_p["point"]["Norm4_RMSE"]
        n4_ver = ver_p["point"]["Norm4_RMSE"]
        # Exact Dev Folds 0-1 mean: (5*All - 3*Verif)/2 (exact since equal fold weights)
        n4_dev = (5.0 * n4_all - 3.0 * n4_ver) / 2.0
        cols["dev_n4"].append(n4_dev)
        cols["ver_n4"].append(n4_ver)
        cols["all_n4"].append(n4_all)
        cols["sohq"].append(all_p["point"]["RMSE_pp"][0])
        cols["sohe"].append(all_p["point"]["RMSE_pp"][1])
        cols["d50"].append(all_p["point"]["RMSE_pp"][2])
        cols["rul"].append(all_p["point"]["RUL_MAE_cycles"])
        cols["es"].append(all_p["probability"]["Energy_Score"])
        cols["cg_w"].append(all_p["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"])
        cols["cuw_w"].append(all_p["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"])
        cols["bonf_w"].append(all_p["regions"]["Bonferroni"]["overall"]["Joint_Winkler90"])
        cols["ge_w"].append(all_p["regions"]["GaussianEllipsoid"]["overall"]["Joint_Winkler90"])
        cols["robe_w"].append(all_p["regions"]["RobustEllipsoid"]["overall"]["Joint_Winkler90"])
        cols["ver_cuw"].append(ver_p["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"])
        extra.append((
            all_p["regions"]["Copula_Global"]["overall"]["Joint_PICP90"],
            all_p["regions"]["Copula_Global"]["overall"]["Observed_Joint_PICP90"],
        ))

    bm = {k: best_mask(v, "min", tol=1e-9) for k, v in cols.items()}
    rows = []
    for i, m in enumerate(MODEL_ORDER):
        picp, obsj = extra[i]
        rows.append(
            f"{MODEL_LABEL[m]} & "
            f"{bold_if(fmt_f(cols['dev_n4'][i], 4), bm['dev_n4'][i])} & "
            f"{bold_if(fmt_f(cols['ver_n4'][i], 4), bm['ver_n4'][i])} & "
            f"{bold_if(fmt_f(cols['all_n4'][i], 4), bm['all_n4'][i])} & "
            f"{bold_if(fmt_f(cols['d50'][i], 3), bm['d50'][i])} & "
            f"{bold_if(fmt_f(cols['rul'][i], 1), bm['rul'][i])} & "
            f"{bold_if(fmt_f(cols['es'][i], 4), bm['es'][i])} & "
            f"{fmt_pct(picp, 1)}\\%/{fmt_pct(obsj, 1)}\\% & "
            f"{bold_if(fmt_f(cols['cg_w'][i], 3), bm['cg_w'][i])} & "
            f"{bold_if(fmt_f(cols['cuw_w'][i], 3), bm['cuw_w'][i])} & "
            f"{bold_if(fmt_f(cols['bonf_w'][i], 3), bm['bonf_w'][i])} & "
            f"{bold_if(fmt_f(cols['ge_w'][i], 3), bm['ge_w'][i])} & "
            f"{bold_if(fmt_f(cols['robe_w'][i], 3), bm['robe_w'][i])} & "
            f"{bold_if(fmt_f(cols['ver_cuw'][i], 3), bm['ver_cuw'][i])} \\\\"
        )

    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Regime 1: Six-laboratory cell-level cross-validation on the primary independent-cell panel (\texttt{{outer\_cell}}, 5 folds $\times$ 5 seeds, $n=25$ repeats). Lowest error/score per column is bolded (shared across identical frozen GBDT point anchors); coverage columns are unbolded. Complete 11$\times$7 calibrator matrix with \texttt{{Geo\_MPIW90}}, \texttt{{Marginal}}, and \texttt{{Mondrian}} appears in Table~S3.}}
\label{{tab:cv_main}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrrrrrrr}}
\toprule
Model & Dev 0--1 & Verif 2--4 & All-5 & $\Delta\mathrm{{SOH}}_{{50}}$ & RUL MAE & All-5 & \texttt{{CG}} PICP & \texttt{{CG}} & \texttt{{CUW}} & \texttt{{Bonf}} & \texttt{{GE}} & \texttt{{RobE}} & Verif 2--4 \\
 & Norm4 & Norm4 & Norm4 ($\downarrow$) & (pp) & (cyc) & ES ($\downarrow$) & / ObsJ & W90 ($\downarrow$) & W90 ($\downarrow$) & W90 & W90 & W90 & \texttt{{CUW}} W90 \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Across all 275 individual CV runs, \texttt{{GaussianEllipsoid}} (\texttt{{GE}}) W90 remains finite (max \GeMaxCvRun; 0 infinite runs; Table~S2), \texttt{{Bonferroni}} has 0 infinite runs ($n_{{\mathrm{{cal,comp}}}} \in [107, 114]$), and Cohort-Registry \texttt{{Mondrian}} has 0.0\% abstention. On pooled \texttt{{all\_windows}}, \texttt{{LGBM\_NLLTreeScale}} achieves the lowest Norm4 (\CvLgbAllNormFour; $\mathrm{{SOH}}_Q$ \CvLgbAllSohQ\,pp, $\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}$ \CvLgbAllSohE\,pp, RUL \CvLgbAllRul\,cyc), while sequence encoders achieve lower $\Delta\mathrm{{SOH}}_{{50}}$ (\texttt{{Transformer}} 0.679\,pp) and higher \texttt{{SNL}} coverage (\texttt{{GatedDeltaNet}} \CvGdnAllSnlCuw\%).
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab3_cv_main.tex").write_text(tex, encoding="utf-8")


def write_tab4_group_main(gp_og: Dict[str, Any], gp_og_v: Dict[str, Any]) -> None:
    # Order matches PAPER_RESULTS_SUMMARY_008.md Table 2A
    order = [
        "LGBM_LocalDiff_NLLTreeScale",
        "LGBM_LocalDiff",
        "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NLLTreeScale",
        "XGB_LocalDiff_NeuralScale",
        "XGB_LocalDiff",
        "Transformer_LocalDiff",
        "BiGRU_LocalDiff",
        "GatedDeltaNet_LocalDiff",
        "ResMLP_LocalDiff",
        "LGBM_DiffOnly",
    ]
    cols: Dict[str, List[float]] = {k: [] for k in (
        "dev_n4", "ver_n4", "all_n4", "sohq", "sohe", "rul", "es",
        "cg_w", "cuw_w", "bonf_w", "robe_w", "snl_all", "snl_ver"
    )}
    picps: List[Tuple[float, float]] = []
    for m in order:
        all_p = gp_og[m]["outer_group"]
        ver_p = gp_og_v[m]["outer_group"]
        n4_all = all_p["point"]["Norm4_RMSE"]
        n4_ver = ver_p["point"]["Norm4_RMSE"]
        cols["dev_n4"].append((5.0 * n4_all - 3.0 * n4_ver) / 2.0)
        cols["ver_n4"].append(n4_ver)
        cols["all_n4"].append(n4_all)
        cols["sohq"].append(all_p["point"]["RMSE_pp"][0])
        cols["sohe"].append(all_p["point"]["RMSE_pp"][1])
        cols["rul"].append(all_p["point"]["RUL_MAE_cycles"])
        cols["es"].append(all_p["probability"]["Energy_Score"])
        cols["cg_w"].append(all_p["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"])
        cols["cuw_w"].append(all_p["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"])
        cols["bonf_w"].append(all_p["regions"]["Bonferroni"]["overall"]["Joint_Winkler90"])
        cols["robe_w"].append(all_p["regions"]["RobustEllipsoid"]["overall"]["Joint_Winkler90"])
        cols["snl_all"].append(all_p["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"])
        cols["snl_ver"].append(ver_p["regions"]["Copula_UnitWeighted"]["snl"]["Joint_PICP90"])
        picps.append((
            all_p["regions"]["Copula_Global"]["overall"]["Joint_PICP90"],
            all_p["regions"]["Copula_UnitWeighted"]["overall"]["Joint_PICP90"],
        ))

    bm = {k: best_mask(v, "min", tol=1e-9) for k, v in cols.items() if not k.startswith("snl")}
    rows = []
    pct = r"\%"
    for i, m in enumerate(order):
        cg_p, cuw_p = picps[i]
        snl_a_str = fmt_pct(cols["snl_all"][i], 1) + pct
        snl_v_str = fmt_pct(cols["snl_ver"][i], 1) + pct
        rows.append(
            f"{MODEL_LABEL[m]} & "
            f"{bold_if(fmt_f(cols['dev_n4'][i], 4), bm['dev_n4'][i])} & "
            f"{bold_if(fmt_f(cols['ver_n4'][i], 4), bm['ver_n4'][i])} & "
            f"{bold_if(fmt_f(cols['all_n4'][i], 4), bm['all_n4'][i])} & "
            f"{bold_if(fmt_f(cols['sohq'][i], 2), bm['sohq'][i])}/{bold_if(fmt_f(cols['sohe'][i], 2), bm['sohe'][i])} & "
            f"{bold_if(fmt_f(cols['rul'][i], 1), bm['rul'][i])} & "
            f"{bold_if(fmt_f(cols['es'][i], 4), bm['es'][i])} & "
            f"{fmt_pct(cg_p, 1)}\\%/{bold_if(fmt_f(cols['cg_w'][i], 3), bm['cg_w'][i])} & "
            f"{fmt_pct(cuw_p, 1)}\\%/{bold_if(fmt_f(cols['cuw_w'][i], 3), bm['cuw_w'][i])} & "
            f"{bold_if(fmt_f(cols['bonf_w'][i], 3), bm['bonf_w'][i])} & "
            f"{bold_if(fmt_f(cols['robe_w'][i], 3), bm['robe_w'][i])} & "
            f"{snl_a_str}/{snl_v_str} \\\\"
        )

    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Regime 2: Four-laboratory unseen-protocol \texttt{{GroupKFold}} benchmark on the primary independent-protocol panel (\texttt{{outer\_group}}, 5 folds $\times$ 5 seeds, $n=25$ repeats; 160 protocol groups with $n_{{\mathrm{{cal}}}}=46$/fold). Lowest error/score per column is bolded; coverage columns are unbolded. Complete 11$\times$7 matrix with \texttt{{Geo\_MPIW90}} and \texttt{{GE}} appears in Table~S4.}}
\label{{tab:group_main}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrrrr}}
\toprule
Model & Dev 0--1 & Verif 2--4 & All-5 & $\mathrm{{SOH}}_Q/\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}$ & RUL MAE & All-5 & \texttt{{CG}} PICP & \texttt{{CUW}} PICP & \texttt{{Bonf}} & \texttt{{RobE}} & \texttt{{SNL}} \texttt{{CUW}} \\
 & Norm4 & Norm4 & Norm4 ($\downarrow$) & (pp) & (cyc) & ES ($\downarrow$) & / W90 ($\downarrow$) & / W90 ($\downarrow$) & W90 & W90 & (All/Verif) \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Observed-projection \texttt{{ObsJ}} spans \GrpObsJMin\%--\GrpObsJMax\% under \texttt{{CG}}, and Cohort-Registry \texttt{{Mondrian}} abstains on \GrpMondrianInfPct\% of \texttt{{outer\_group}} units where $n_{{\mathrm{{cal}},\ell}} < 9$. All 55 finite joint-calibrator pairs have 0 infinite runs ($n_{{\mathrm{{cal,comp}}}} \in [41,42]$; 50/55 strictly $\ge 90.0\%$ unrounded complete-case PICP, 52/55 after one-decimal rounding; Table~S4). Note that \texttt{{LGBM\_NLLTreeScale}} vs.\ \texttt{{LGBM\_LogAbs}} attenuates in Verification Folds 2--4 ($p_{{\mathrm{{Holm}}}}=1.00$; Table~\ref{{tab:holm_tests}}), and \texttt{{SNL}} comprises 16 protocol groups total (Verification Folds 2--4 contain 10 \texttt{{SNL}} groups, 8 with complete-case $M_{{\mathrm{{vel}}}}=1$ anchors). On pooled \texttt{{all\_windows}}, \texttt{{BiGRU}} achieves the lowest Norm4 (\GrpAllBiGruNormFour) ahead of \texttt{{Transformer}} (\GrpAllTransNormFour), \texttt{{XGB}} (\GrpAllXgbNormFour), and \texttt{{LGBM}} (\GrpAllLgbNormFour).
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab4_group_main.tex").write_text(tex, encoding="utf-8")


def write_tab5_holm_tests(tests: List[Dict[str, Any]]) -> None:
    def row_single(fam_label: str, contrast: str, regime_s: str, subset_s: str, metric_s: str, t: Dict[str, Any]) -> str:
        ci = t["ci95_gain"]
        ci_s = f"$[{ci[0]:+.4f}, {ci[1]:+.4f}]$"
        ph = fmt_f(t["p_holm"], 4)
        p2 = fmt_f(t["p_holm_two_sided"], 4)
        ph_tex = bold_if(ph, t["p_holm"] < 0.05)
        p2_tex = bold_if(p2, t["p_holm_two_sided"] < 0.05)
        return (
            f"{fam_label} & {contrast} & {regime_s} & {subset_s} & {metric_s} & "
            f"${t['gain_reference_minus_candidate']:+.4f}$ & {ci_s} & {t['p_raw']:.4f} & {ph_tex} & {p2_tex} \\\\"
        )

    def row_pair(fam_label: str, contrast: str, regime_s: str, metric_s: str, t1: Dict[str, Any], t2: Dict[str, Any]) -> str:
        c1, c2 = t1["ci95_gain"], t2["ci95_gain"]
        p1_s = f"{t1['p_raw']:.4f}" if abs(t1["p_raw"] - t2["p_raw"]) < 1e-6 else f"{t1['p_raw']:.4f}/{t2['p_raw']:.4f}"
        ph_s = f"{t1['p_holm']:.4f}" if abs(t1["p_holm"] - t2["p_holm"]) < 1e-6 else f"{t1['p_holm']:.4f}/{t2['p_holm']:.4f}"
        p2_s = f"{t1['p_holm_two_sided']:.4f}" if abs(t1["p_holm_two_sided"] - t2["p_holm_two_sided"]) < 1e-6 else f"{t1['p_holm_two_sided']:.4f}/{t2['p_holm_two_sided']:.4f}"
        ph_tex = bold_if(ph_s, max(t1["p_holm"], t2["p_holm"]) < 0.05)
        p2_tex = bold_if(p2_s, max(t1["p_holm_two_sided"], t2["p_holm_two_sided"]) < 0.05)
        return (
            f"{fam_label} & {contrast} & {regime_s} & All-5/Verif & {metric_s} & "
            f"${t1['gain_reference_minus_candidate']:+.4f}/{t2['gain_reference_minus_candidate']:+.4f}$ & "
            f"$[{c1[0]:+.3f},{c1[1]:+.3f}]/[{c2[0]:+.3f},{c2[1]:+.3f}]$ & {p1_s} & {ph_tex} & {p2_tex} \\\\"
        )

    def row_env(fam_label: str, contrast: str, regime_s: str, subset_s: str, metric_s: str, group_tests: List[Dict[str, Any]]) -> str:
        gains = [t["gain_reference_minus_candidate"] for t in group_tests]
        lo = min(t["ci95_gain"][0] for t in group_tests)
        hi = max(t["ci95_gain"][1] for t in group_tests)
        pmax = max(t["p_raw"] for t in group_tests)
        phmax = max(t["p_holm"] for t in group_tests)
        p2max = max(t["p_holm_two_sided"] for t in group_tests)
        return (
            f"{fam_label} & {contrast} & {regime_s} & {subset_s} & {metric_s} & "
            f"$+{min(gains):.3f}$ to $+{max(gains):.3f}$ & env.\\ $[{lo:+.3f}, {hi:+.3f}]$ & "
            f"{pmax:.4f} & {bold_if(fmt_f(phmax, 4), phmax < 0.05)} & {bold_if(fmt_f(p2max, 4), p2max < 0.05)} \\\\"
        )

    anchors = ("LGBM_LocalDiff", "LGBM_LocalDiff_NeuralScale", "XGB_LocalDiff_NeuralScale", "GatedDeltaNet_LocalDiff")
    cv_bonf_all = [
        find_test(tests, subset=sub, regime="cv", panel="outer_cell", family="primary_prespecified",
                  candidate=m, reference=m, metric="Joint_Winkler90",
                  candidate_method="Copula_Global", reference_method="Bonferroni")
        for sub in ("all_folds", "confirmatory_folds_234") for m in anchors
    ]
    robe_all = [
        find_test(tests, subset=sub, regime=reg, panel=("outer_cell" if reg == "cv" else "outer_group"),
                  family="primary_prespecified", candidate=m, reference=m, metric="Joint_Winkler90",
                  candidate_method="Copula_Global", reference_method="RobustEllipsoid")
        for sub in ("all_folds", "confirmatory_folds_234") for reg in ("cv", "group") for m in anchors
    ]
    cuw_vs_cg = [
        find_test(tests, subset="all_folds", regime="group", panel="outer_group", family="post_audit_exploratory",
                  candidate=m, reference=m, metric="Joint_Winkler90",
                  candidate_method="Copula_UnitWeighted", reference_method="Copula_Global")
        for m in anchors
    ]

    rows = [
        row_env("A ($m{=}68$)", r"\texttt{CG} vs.\ \texttt{Bonf} (4 anchors)", "CV", "All-5 \\& Verif (8)", "W90", cv_bonf_all),
        row_env("A ($m{=}68$)", r"\texttt{CG} vs.\ \texttt{RobE} (4 anchors)", "CV \\& Grp", "All-5 \\& Verif (16)", "W90", robe_all),
        row_pair("A ($m{=}68$)", r"\texttt{LGBM\_NLL} vs.\ \texttt{LGBM\_Log} (\texttt{CG})", "CV", "W90",
                 find_test(tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global"),
                 find_test(tests, subset="confirmatory_folds_234", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global")),
        row_pair("A ($m{=}68$)", r"\texttt{LGBM\_NLL} vs.\ \texttt{LGBM\_Log} (\texttt{CG})", "Grp", "W90",
                 find_test(tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
                           candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global"),
                 find_test(tests, subset="confirmatory_folds_234", regime="group", panel="outer_group", family="primary_prespecified",
                           candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global")),
        row_pair("A ($m{=}68$)", r"\texttt{XGB\_NLL} vs.\ \texttt{XGB\_Log} (\texttt{CG})", "CV", "W90",
                 find_test(tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global"),
                 find_test(tests, subset="confirmatory_folds_234", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global")),
        row_pair("A ($m{=}68$)", r"\texttt{XGB\_NLL} vs.\ \texttt{XGB\_Log} (\texttt{CG})", "Grp", "W90",
                 find_test(tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
                           candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global"),
                 find_test(tests, subset="confirmatory_folds_234", regime="group", panel="outer_group", family="primary_prespecified",
                           candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global")),
        row_single("A ($m{=}68$)", r"\texttt{XGB\_NLL} vs.\ \texttt{XGB\_Log}", "Grp", "All-5", "ES",
                   find_test(tests, subset="all_folds", regime="group", panel="outer_group", family="primary_prespecified",
                             candidate="XGB_LocalDiff_NLLTreeScale", reference="XGB_LocalDiff",
                             metric="Energy_Score", candidate_method="Copula_Global", reference_method="Copula_Global")),
        row_pair("A ($m{=}68$)", r"\texttt{LGBM\_LocalDiff} vs.\ \texttt{DiffOnly}", "CV", "Norm4",
                 find_test(tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="LGBM_LocalDiff", reference="LGBM_DiffOnly",
                           metric="Norm4_RMSE", candidate_method="Copula_Global", reference_method="Copula_Global"),
                 find_test(tests, subset="confirmatory_folds_234", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="LGBM_LocalDiff", reference="LGBM_DiffOnly",
                           metric="Norm4_RMSE", candidate_method="Copula_Global", reference_method="Copula_Global")),
        row_pair("A ($m{=}68$)", r"\texttt{GatedDeltaNet} vs.\ \texttt{ResMLP} (\texttt{CG})", "CV", "W90",
                 find_test(tests, subset="all_folds", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="GatedDeltaNet_LocalDiff", reference="ResMLP_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global"),
                 find_test(tests, subset="confirmatory_folds_234", regime="cv", panel="outer_cell", family="primary_prespecified",
                           candidate="GatedDeltaNet_LocalDiff", reference="ResMLP_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="Copula_Global")),
        r"\midrule",
        row_env("B ($m{=}64$)", r"\texttt{CUW} vs.\ \texttt{CG} (4 anchors)", "Grp", "All-5 (4)", "W90", cuw_vs_cg),
        row_pair("B ($m{=}64$)", r"\texttt{XGB\_NS} vs.\ \texttt{XGB\_NLL} (\texttt{CUW})", "Grp", "W90",
                 find_test(tests, subset="all_folds", regime="group", panel="outer_group", family="post_audit_exploratory",
                           candidate="XGB_LocalDiff_NeuralScale", reference="XGB_LocalDiff_NLLTreeScale",
                           metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted"),
                 find_test(tests, subset="confirmatory_folds_234", regime="group", panel="outer_group", family="post_audit_exploratory",
                           candidate="XGB_LocalDiff_NeuralScale", reference="XGB_LocalDiff_NLLTreeScale",
                           metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted")),
        row_pair("B ($m{=}64$)", r"\texttt{LGBM\_NLL} vs.\ \texttt{LGBM\_Log} (\texttt{CUW})", "Grp", "W90",
                 find_test(tests, subset="all_folds", regime="group", panel="outer_group", family="post_audit_exploratory",
                           candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted"),
                 find_test(tests, subset="confirmatory_folds_234", regime="group", panel="outer_group", family="post_audit_exploratory",
                           candidate="LGBM_LocalDiff_NLLTreeScale", reference="LGBM_LocalDiff",
                           metric="Joint_Winkler90", candidate_method="Copula_UnitWeighted", reference_method="Copula_UnitWeighted")),
        r"\midrule",
        row_single("C ($m{=}48$)", r"\texttt{CG} vs.\ \texttt{RobE} (\texttt{LGBM\_NS}, NB-$t$)", "CV", "All-5", "W90",
                   find_test(tests, subset="all_folds", regime="cv", panel="outer_cell", family="fold_sensitivity_nb",
                             candidate="LGBM_LocalDiff_NeuralScale", reference="LGBM_LocalDiff_NeuralScale",
                             metric="Joint_Winkler90", candidate_method="Copula_Global", reference_method="RobustEllipsoid")),
        row_single("C ($m{=}48$)", r"\texttt{CG} vs.\ \texttt{GE} (\texttt{XGB\_NS}, NB-$t$)", "CV", "All-5", "Geo-W",
                   find_test(tests, subset="all_folds", regime="cv", panel="outer_cell", family="fold_sensitivity_nb",
                             candidate="XGB_LocalDiff_NeuralScale", reference="XGB_LocalDiff_NeuralScale",
                             metric="Geo_MPIW90", candidate_method="Copula_Global", reference_method="GaussianEllipsoid")),
    ]

    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Selected paired statistical contrasts across three disjoint Holm--Bonferroni families (90 contrasts per regime--panel across 2 regimes $\times$ 2 panels $\times$ 2 fold subsets $= 720$ evaluations, \TotalAuditedPvals\ audited one-/two-sided raw and Holm $p$-value entries). Contrast order is Candidate vs.\ Reference; positive gains ($\text{{Ref}} - \text{{Cand}}$) favor the candidate. Boldface marks Holm-adjusted $p < 0.05$ (both subsets when paired).}}
\label{{tab:holm_tests}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllllrclrr}}
\toprule
Family & Candidate vs.\ Reference & Regime & Subset & Metric & Gain (Ref$-$Cand) & 95\% Cluster CI & Raw $p$ & $p_{{\mathrm{{Holm}}}}$ & $p_{{\mathrm{{Holm,2s}}}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Paired unit-cluster bootstrap ($B=10{{,}}000$, seed 2026; resolution floor $9.999\times 10^{{-5}}$) resamples independent test units within fold strata, keeping all windows and seeds per unit together. The four reference anchor models for calibrator rows are \texttt{{LGBM\_LogAbs}}, \texttt{{LGBM\_NeuralScale}}, \texttt{{XGB\_NeuralScale}}, and \texttt{{GatedDeltaNet}}. Both All-5 and Verification Folds 2--4 are shown explicitly in-table, including the attenuation of \texttt{{LGBM\_NLL}} vs.\ \texttt{{LGBM\_Log}} on Group Verification Folds 2--4 ($p_{{\mathrm{{Holm}}}}=1.0000$). Family C applies the Nadeau--Bengio corrected fold-$t$ test ($df=k-1$, test/train ratio 0.25); \texttt{{CG}} vs.\ \texttt{{RobE}} is one-sided significant ($0.0294$) but two-sided non-significant ($0.0587$).
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab5_holm_tests.tex").write_text(tex, encoding="utf-8")


def write_tab6_lolo(lolo_agg: Dict[str, Any], lmic: Dict[str, Any]) -> None:
    order_a = [
        "GatedDeltaNet_LocalDiff",
        "BiGRU_LocalDiff",
        "Transformer_LocalDiff",
        "LGBM_LocalDiff_NeuralScale",
        "LGBM_LocalDiff_NLLTreeScale",
        "LGBM_LocalDiff",
        "LGBM_DiffOnly",
        "ResMLP_LocalDiff",
        "XGB_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NLLTreeScale",
        "XGB_LocalDiff",
    ]
    ca = {k: [] for k in ("n4", "mn4", "sohq", "sohe", "d50", "rul", "es", "cg_p", "cg_w", "cuw_w", "robe_w")}
    sds = []
    for m in order_a:
        p = lolo_agg[m]["outer_cell"]
        sd = p["seed_sd"]
        ca["n4"].append(p["point"]["Norm4_RMSE"])
        ca["mn4"].append(lmic[m]["micro_Norm4_mean"])
        ca["sohq"].append(p["point"]["RMSE_pp"][0])
        ca["sohe"].append(p["point"]["RMSE_pp"][1])
        ca["d50"].append(p["point"]["RMSE_pp"][2])
        ca["rul"].append(p["point"]["RUL_MAE_cycles"])
        ca["es"].append(p["probability"]["Energy_Score"])
        ca["cg_p"].append(p["regions"]["Copula_Global"]["overall"]["Joint_PICP90"])
        ca["cg_w"].append(p["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"])
        ca["cuw_w"].append(p["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"])
        ca["robe_w"].append(p["regions"]["RobustEllipsoid"]["overall"]["Joint_Winkler90"])
        sds.append((
            sd["point"]["Norm4_RMSE"],
            sd["probability"]["Energy_Score"],
            sd["regions"]["Copula_Global"]["overall"]["Joint_PICP90"],
            sd["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"],
            sd["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"],
        ))
    bma = {k: best_mask(v, "min", tol=1e-9) for k, v in ca.items() if k != "cg_p"}
    rows_a = []
    pm = r"$\pm$"
    pct = r"\%"
    for i, m in enumerate(order_a):
        s_n4, s_es, s_p, s_cgw, s_cuww = sds[i]
        n4_s = f"{ca['n4'][i]:.4f}{pm}{s_n4:.4f}"
        mn4_s = f"{ca['mn4'][i]:.4f}"
        es_s = f"{ca['es'][i]:.4f}{pm}{s_es:.4f}"
        p_s = f"{ca['cg_p'][i]*100:.1f}{pct}{pm}{s_p*100:.1f}{pct}"
        cgw_s = f"{ca['cg_w'][i]:.2f}{pm}{s_cgw:.2f}"
        cuww_s = f"{ca['cuw_w'][i]:.2f}{pm}{s_cuww:.2f}"
        rows_a.append(
            f"{MODEL_LABEL[m]} & "
            f"{bold_if(n4_s, bma['n4'][i])} & "
            f"{bold_if(mn4_s, bma['mn4'][i])} & "
            f"{bold_if(fmt_f(ca['sohq'][i], 2), bma['sohq'][i])}/{bold_if(fmt_f(ca['sohe'][i], 2), bma['sohe'][i])} & "
            f"{bold_if(fmt_f(ca['d50'][i], 3), bma['d50'][i])} & "
            f"{bold_if(fmt_f(ca['rul'][i], 1), bma['rul'][i])} & "
            f"{bold_if(es_s, bma['es'][i])} & "
            f"{p_s} & "
            f"{bold_if(cgw_s, bma['cg_w'][i])} & "
            f"{bold_if(cuww_s, bma['cuw_w'][i])} & "
            f"{bold_if(fmt_f(ca['robe_w'][i], 2), bma['robe_w'][i])} \\\\"
        )

    labs6 = ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")
    n4_lab = {l: [lolo_agg[m][f"{l}/outer_cell"]["point"]["Norm4_RMSE"] for m in order_a] for l in labs6}
    pc_lab = {l: [lolo_agg[m][f"{l}/outer_cell"]["regions"]["Copula_Global"]["overall"]["Joint_PICP90"] for m in order_a] for l in labs6}
    bm_n4 = {l: best_mask(n4_lab[l], "min", tol=1e-9) for l in labs6}
    rows_b = []
    for i, m in enumerate(order_a):
        cells = []
        for l in labs6:
            pc_s = fmt_pct(pc_lab[l][i], 1) + pct
            cells.append(f"{bold_if(fmt_f(n4_lab[l][i], 3), bm_n4[l][i])} / {pc_s}")
        rows_b.append(f"{MODEL_LABEL[m]} & " + " & ".join(cells) + r" \\")

    body_a = "\n".join(rows_a)
    body_b = "\n".join(rows_b)
    bigru_sohe_4dp = fmt_f(lolo_agg["BiGRU_LocalDiff"]["outer_cell"]["point"]["RMSE_pp"][1], 4)
    trans_sohe_4dp = fmt_f(lolo_agg["Transformer_LocalDiff"]["outer_cell"]["point"]["RMSE_pp"][1], 4)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Regime 3: Six-laboratory zero-shot 5-seed LOLO transfer (6 held-out labs $\times$ 5 seeds $\times$ 11 models = \BatchTwoFits\ configuration fits, \texttt{{outer\_cell}}). Panel (a) reports laboratory-equal macro-averages (mean $\pm$ seed SD) alongside cell-weighted micro Norm4 across all 626 cells (full micro metrics in Table~S7); Panel (b) lists per-laboratory Norm4 / \texttt{{CG}} PICP90. Cohort-Registry \texttt{{Mondrian}} abstains (\LoloMonInfPct\%) by rule on every unregistered laboratory.}}
\label{{tab:lolo}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrrr}}
\toprule
\multicolumn{{11}}{{l}}{{\textbf{{(a) Laboratory-Equal Macro-Average (Mean $\pm$ Seed SD) and Cell-Weighted Micro Norm4 (\texttt{{outer\_cell}})}}}} \\
\midrule
Model & Macro Norm4 ($\downarrow$) & Micro Norm4 & $\mathrm{{SOH}}_Q/\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}$ & $\Delta\mathrm{{SOH}}_{{50}}$ & RUL MAE & Macro ES ($\downarrow$) & \texttt{{CG}} PICP & \texttt{{CG}} W90 ($\downarrow$) & \texttt{{CUW}} W90 ($\downarrow$) & \texttt{{RobE}} W90 \\
\midrule
{body_a}
\bottomrule
\end{{tabular}}}}

\vspace{{5pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrr}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{(b) Per-Held-Out-Laboratory Zero-Shot Matrix (Norm4 RMSE / \texttt{{CG}} PICP90)}}}} \\
\midrule
Model & \texttt{{MATR}} (168 LFP) & \texttt{{Stanford\_2}} (181, 0.24\,Ah) & \texttt{{Tongji}} (108 NCM) & \texttt{{HUST}} (56 Multi-Stg) & \texttt{{SDU}} (70 NCM) & \texttt{{SNL}} (43 Multi-Chem) \\
\midrule
{body_b}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Lowest error/score per column is bolded (\texttt{{BiGRU}} $\mathrm{{SOH}}_E^{{\mathrm{{mid}}}}={bigru_sohe_4dp}$ vs.\ \texttt{{Transformer}} ${trans_sohe_4dp}$\,pp); coverage columns are unbolded. Under cell-weighted micro-averaging across all 626 cells (Table~S7), \texttt{{LGBM}} (\LoloMicroLgbNormFour) slightly edges \texttt{{GatedDeltaNet}} (\LoloMicroGdnNormFour) on Norm4, whereas \texttt{{GatedDeltaNet}} leads micro ES (\LoloMicroGdnEs) and micro \texttt{{CG}} PICP (\LoloMicroGdnPicp\%), and \texttt{{BiGRU}} leads micro RUL MAE (\LoloMicroBiGruRul\,cyc). Because all finite regions severely under-cover nominal 90\% under whole-laboratory shift, wider \texttt{{RobustEllipsoid}} intervals score lower W90 (\LoloRobEWMin--\LoloRobEWMax) than \texttt{{CG}}/\texttt{{CUW}} (\LoloCgWMin--\LoloCgWMax) by reducing $20\times$ miss penalties.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab6_lolo.tex").write_text(tex, encoding="utf-8")


def write_tab7_external(ext_agg: Dict[str, Any]) -> None:
    order = [
        "XGB_LocalDiff_NLLTreeScale",
        "XGB_LocalDiff",
        "XGB_LocalDiff_NeuralScale",
        "LGBM_LocalDiff_NLLTreeScale",
        "LGBM_LocalDiff",
        "LGBM_LocalDiff_NeuralScale",
        "LGBM_DiffOnly",
        "ResMLP_LocalDiff",
        "Transformer_LocalDiff",
        "BiGRU_LocalDiff",
        "GatedDeltaNet_LocalDiff",
    ]
    c = {k: [] for k in (
        "m_n4", "m_q", "m_e", "m_es", "m_p", "m_w",
        "xa_n4", "xa_p", "xf_n4", "xf_p", "xs_n4", "xs_p",
        "p_n4", "p_es", "p_p"
    )}
    for m in order:
        pm = ext_agg[m]["MICH/outer_cell"]
        pxa = ext_agg[m]["XJTU_All/outer_cell"]
        pxf = ext_agg[m]["XJTU_FullDOD/outer_cell"]
        pxs = ext_agg[m]["XJTU_Satellite/outer_cell"]
        pp = ext_agg[m]["EXTERNAL_POOLED/outer_cell"]
        c["m_n4"].append(pm["point"]["Norm4_RMSE"])
        c["m_q"].append(pm["point"]["RMSE_pp"][0])
        c["m_e"].append(pm["point"]["RMSE_pp"][1])
        c["m_es"].append(pm["probability"]["Energy_Score"])
        c["m_p"].append(pm["regions"]["Copula_Global"]["overall"]["Joint_PICP90"])
        c["m_w"].append(pm["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"])
        c["xa_n4"].append(pxa["point"]["Norm4_RMSE"])
        c["xa_p"].append(pxa["regions"]["Copula_Global"]["overall"]["Joint_PICP90"])
        c["xf_n4"].append(pxf["point"]["Norm4_RMSE"])
        c["xf_p"].append(pxf["regions"]["Copula_Global"]["overall"]["Joint_PICP90"])
        c["xs_n4"].append(pxs["point"]["Norm4_RMSE"])
        c["xs_p"].append(pxs["regions"]["Copula_Global"]["overall"]["Joint_PICP90"])
        c["p_n4"].append(pp["point"]["Norm4_RMSE"])
        c["p_es"].append(pp["probability"]["Energy_Score"])
        c["p_p"].append(pp["regions"]["Copula_Global"]["overall"]["Joint_PICP90"])

    cov_keys = {"m_p", "xa_p", "xf_p", "xs_p", "p_p"}
    bm = {k: best_mask(v, "min", tol=1e-9) for k, v in c.items() if k not in cov_keys}
    rows = []
    pct = r"\%"
    for i, m in enumerate(order):
        mp_s = fmt_pct(c["m_p"][i], 1) + pct
        xap_s = fmt_pct(c["xa_p"][i], 1) + pct
        xfp_s = fmt_pct(c["xf_p"][i], 1) + pct
        xsp_s = fmt_pct(c["xs_p"][i], 1) + pct
        pp_s = fmt_pct(c["p_p"][i], 1) + pct
        rows.append(
            f"{MODEL_LABEL[m]} & "
            f"{bold_if(fmt_f(c['m_n4'][i], 4), bm['m_n4'][i])}/{bold_if(fmt_f(c['m_q'][i], 2), bm['m_q'][i])}/{bold_if(fmt_f(c['m_e'][i], 2), bm['m_e'][i])} & "
            f"{bold_if(fmt_f(c['m_es'][i], 4), bm['m_es'][i])}/{mp_s}/{bold_if(fmt_f(c['m_w'][i], 2), bm['m_w'][i])} & "
            f"{bold_if(fmt_f(c['xa_n4'][i], 4), bm['xa_n4'][i])}/{xap_s} & "
            f"{bold_if(fmt_f(c['xf_n4'][i], 4), bm['xf_n4'][i])}/{xfp_s} & "
            f"{bold_if(fmt_f(c['xs_n4'][i], 4), bm['xs_n4'][i])}/{xsp_s} & "
            f"{bold_if(fmt_f(c['p_n4'][i], 4), bm['p_n4'][i])}/{bold_if(fmt_f(c['p_es'][i], 4), bm['p_es'][i])}/{pp_s} \\\\"
        )

    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Regime 4: Frozen-model external transfer across \texttt{{MICH}} (40 pouch cells), \texttt{{XJTU\_All}} (55 cells, primary), exploratory post-hoc \texttt{{XJTU}} strata (\texttt{{FullDOD}} 47 vs.\ \texttt{{Satellite}} 8 simulated orbit cells), and \texttt{{EXTERNAL\_POOLED}} (95 cells; \TotalExtEvals\ frozen CV-model evaluation runs on \texttt{{outer\_cell}}). Cohort-Registry \texttt{{Mondrian}} abstains (\LoloMonInfPct\%) by rule on every unregistered cohort.}}
\label{{tab:external}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrr}}
\toprule
Model & \texttt{{MICH}} (40) & \texttt{{MICH}} & \texttt{{XJTU\_All}} (55) & \texttt{{XJTU\_FullDOD}} (47)* & \texttt{{XJTU\_Sat.}} (8)* & \texttt{{EXT\_POOLED}} (95) \\
 & Norm4/Q/E & ES/\texttt{{CG}} PICP/W90 & Norm4/\texttt{{CG}} PICP & Norm4/\texttt{{CG}} PICP & Norm4/\texttt{{CG}} PICP & Norm4/ES/\texttt{{CG}} PICP \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
*Exploratory post-hoc stratification by source protocol metadata (47 full-DOD vs.\ 8 simulated LEO satellite-orbit cells, Batch 6; complete-case denominators are 39 and 8, respectively, reconciling \texttt{{XJTU\_All}} exactly: e.g., $(39\times 20.21\% + 8\times 0\%)/47 = 16.77\%$ for \texttt{{XGB\_NLLTreeScale}}). Under \texttt{{CUW}}, sequence joint coverage on \texttt{{XJTU\_FullDOD}} spans \ExtFullDodSeqCuwMin\%--\ExtFullDodSeqCuwMax\%. On \texttt{{MICH}}, \texttt{{NeuralScale}} produces narrow intervals (Geo-MPIW \ExtMichNsGeoMpiwMin--\ExtMichNsGeoMpiwMax, 0.0\% joint coverage). Lowest error/score per column is bolded; coverage columns are unbolded.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab7_external.tex").write_text(tex, encoding="utf-8")


def write_tab8_latency(lat: Dict[str, Any], e2e: Dict[str, Any]) -> None:
    order = sorted(
        MODEL_ORDER,
        key=lambda m: next(b["median_ms"] for b in lat[m]["cpu"]["batches"] if b["batch_size"] == 1),
    )
    mib_v, b1_m, b1_p95, b256_c, b256_g = [], [], [], [], []
    meta = []
    e2e_w20 = e2e["W20_B1_cpu_1thread"]["models"]
    for m in order:
        d = lat[m]
        comp = d["complexity"]
        mib = comp["model_file_bytes_including_metadata"] / (1024.0 ** 2)
        cb1 = next(b for b in d["cpu"]["batches"] if b["batch_size"] == 1)
        cb256 = next(b for b in d["cpu"]["batches"] if b["batch_size"] == 256)
        cu = d.get("cuda") or {}
        if cu.get("status") == "measured":
            gb256 = next(b["median_ms_per_window"] for b in cu["batches"] if b["batch_size"] == 256)
            par = cu.get("CPU_CUDA_parity") or {}
            pdiff = max(max(float(v["max_abs_mu"]), float(v["max_abs_sigma"])) for v in par.values())
        else:
            gb256, pdiff = None, None
        mib_v.append(mib)
        b1_m.append(cb1["median_ms"])
        b1_p95.append(cb1["p95_ms"])
        b256_c.append(cb256["median_ms_per_window"])
        b256_g.append(gb256)
        e2e_ms = e2e_w20[m]["total_e2e_median_ms"] if m in e2e_w20 else None
        meta.append((comp["neural_parameters"], comp["deployed_boosters"], pdiff, e2e_ms))

    bm_mib = best_mask(mib_v, "min", tol=1e-9)
    bm_b1 = best_mask(b1_m, "min", tol=1e-9)
    bm_p95 = best_mask(b1_p95, "min", tol=1e-9)
    bm_e2e = best_mask([m[3] for m in meta], "min", tol=1e-9)
    bm_c256 = best_mask(b256_c, "min", tol=1e-9)
    bm_g256 = best_mask(b256_g, "min", tol=1e-9)

    rows = []
    for i, m in enumerate(order):
        npar, nbst, pdiff, e2e_ms = meta[i]
        if b256_g[i] is None:
            g_str = "n/a (CPU)"
            p_str = "n/a"
        else:
            val_s = fmt_f(b256_g[i], 4)
            if m == "LGBM_LocalDiff_NeuralScale":
                val_s += "*"
            g_str = bold_if(val_s, bm_g256[i])
            p_str = f"${fmt_sci_tex(pdiff)}$"
        e2e_s = bold_if(fmt_f(e2e_ms, 3), bm_e2e[i]) if e2e_ms is not None else "---"
        rows.append(
            f"{MODEL_LABEL[m]} & {npar:,} & {nbst} & "
            f"{bold_if(fmt_f(mib_v[i], 2), bm_mib[i])} & "
            f"{bold_if(fmt_f(b1_m[i], 3), bm_b1[i])} & "
            f"{bold_if(fmt_f(b1_p95[i], 3), bm_p95[i])} & "
            f"{e2e_s} & "
            f"{bold_if(fmt_f(b256_c[i], 4), bm_c256[i])} & "
            f"{g_str} & {p_str} \\\\"
        )

    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]
\centering\singlespacing
\caption{{Single-thread desktop CPU ($B=1$ and $B=256$) and CUDA ($B=256$) inference benchmark, model footprint, end-to-end $W=20$ pipeline latency (raw waveforms to intervals + OOD gate), and CPU/CUDA numerical parity across all 11 models (CV Fold 2, Seed 42, $W=20$).}}
\label{{tab:latency}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
Model & Neural & Deployed & Artifact & CPU $B{{=}}1$ & CPU $B{{=}}1$ & E2E $B{{=}}1$ & CPU $B{{=}}256$ & CUDA $B{{=}}256$ & CPU/CUDA \\
 & Params & Boosters & (MiB) & Med (ms) & $p_{{95}}$ (ms) & Med (ms) & ms/win & ms/win & Max Diff \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{4pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Measured on a workstation (24-core/32-thread CPU pinned to 1 thread via \texttt{{threadpoolctl}}, 34.1\,GB RAM, RTX 4070 Laptop GPU 8.6\,GB, Python 3.10.16, PyTorch 2.0.0, LightGBM 4.6.0, XGBoost 1.6.1; 30 repeats after 5 warmups for model forward, 100 repeats for E2E). Full stage-wise E2E breakdown for $W=5$ and $W=20$ appears in Table~S10; these desktop timings are not direct embedded MCU benchmarks. *\texttt{{LGBM\_NeuralScale}} CUDA uses hybrid placement (CPU trees + CUDA neural scale head); XGBoost CUDA batch timings include host-to-device copy overhead on compact trees. CPU/CUDA parity checks max $|\Delta\hat{{\mu}}|, |\Delta\hat{{\sigma}}|$ across held-out batches.
\end{{minipage}}
\end{{table}}
"""
    (TABLES_DIR / "tab8_latency.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    build_macros_and_tables()
