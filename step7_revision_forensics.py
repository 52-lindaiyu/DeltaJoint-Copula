"""Complete forensic ledger audit for Major Revision (resolves M04, D01-D38, E01-E17, E48, E52).

Reads ONLY the verified v2.0 caches, manifest, and all 880 individual stage4 run JSONs
(zero retraining) to emit `data/results_008/stage4_full/revision_forensics_ledger.json`.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src import deltajoint_config as cfg

WORKSPACE = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE / "data"
CACHE_DIR = DATA_DIR / "cache_008"
RES_DIR = DATA_DIR / "results_008"
S4_FULL = RES_DIR / "stage4_full"
S4_LOLO = RES_DIR / "stage4_lolo"


def load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def audit_cache_and_labels() -> Dict[str, Any]:
    manifest = load_json(CACHE_DIR / "deltajoint_manifest.json")
    pool = np.load(CACHE_DIR / "deltajoint_cache.npz", allow_pickle=False)
    ext = np.load(CACHE_DIR / "deltajoint_external_cache.npz", allow_pickle=False)

    # 1. Empirical ranges of SOH_Q, SOH_E^mid, ratio (D08, D09)
    y_all = np.vstack([pool["Y"], ext["Y"]])
    q_all, e_all, d50_all, lrul_all = y_all[:, 0], y_all[:, 1], y_all[:, 2], y_all[:, 3]
    ratio_all = e_all / q_all
    mvel_all = np.concatenate([pool["M_vel"], ext["M_vel"]])

    # 2. Check >1.0 SOH_Q / SOH_E^mid counts
    gt1_q = int(np.sum(q_all > 1.0))
    gt1_e = int(np.sum(e_all > 1.0))

    # 3. Check physical cell ID uniqueness across all 8 labs (E17)
    pool_ids = [str(x) for x in pool["cell_ids"]]
    ext_ids = [str(x) for x in ext["cell_ids"]]
    overlap_ids = sorted(set(pool_ids) & set(ext_ids))
    # Also check stem-level uniqueness
    pool_stems = [Path(x).stem for x in pool_ids]
    ext_stems = [Path(x).stem for x in ext_ids]
    stem_overlap = sorted(set(pool_stems) & set(ext_stems))

    # 4. Inspect XJTU_Satellite cells (D02)
    ext_labs = np.asarray(ext["labs"], dtype=str)
    ext_cids = np.asarray(ext["cell_ids"], dtype=str)
    ext_offs = np.asarray(ext["cell_offsets"], dtype=np.int64)
    ext_cycs = np.asarray(ext["cycle_numbers"], dtype=np.int64)
    sat_details = []
    for ci in range(len(ext_cids)):
        if ext_cids[ci].startswith("XJTU_Sim_satellite"):
            a, b = int(ext_offs[ci]), int(ext_offs[ci + 1])
            cy = ext_cycs[a:b]
            yq = ext["Y"][a:b, 0]
            ye = ext["Y"][a:b, 1]
            rul = np.expm1(ext["Y"][a:b, 3])
            sat_details.append({
                "cell_id": str(ext_cids[ci]),
                "n_retained_cycles": int(b - a),
                "cycle_min": int(cy.min()),
                "cycle_max": int(cy.max()),
                "soh_q_min": float(yq.min()),
                "soh_q_max": float(yq.max()),
                "soh_e_min": float(ye.min()),
                "soh_e_max": float(ye.max()),
                "rul_max": float(rul.max()),
                "eligible_w5": bool(ext["eligible_w5"][ci]),
                "eligible_w20": bool(ext["eligible_w20"][ci]),
            })

    # 5. Exact per-lab attrition & exclusion reasons from manifest (D03)
    exclusions = {}
    for sec in ("pool", "external"):
        for lab, info in manifest[sec]["labs"].items():
            exclusions[lab] = {
                "official": info["official"],
                "cached_cells": info["cached_cells"],
                "eligible_w5": info["eligible_w5"],
                "eligible_w20": info["eligible_w20"],
                "dropped_official_to_w5": info["official"] - info["eligible_w5"],
                "cycle_exclusions": info.get("cycle_exclusions", {}),
            }

    # 6. Check Group fold sizes across all 5 folds (D05)
    elig_p = np.asarray(pool["eligible_w5"], dtype=bool)
    rows = np.flatnonzero(elig_p)
    group_folds_info = []
    for f_idx in range(5):
        fold = cfg.get_four_way_split(pool, f_idx, "group")
        rec = {"fold": f_idx}
        for part in ("train", "val_es", "cal_cp", "outer_test"):
            ix = fold[part]
            labs_p = np.asarray(pool["labs"][ix], dtype=str)
            grps_p = np.asarray(pool["groups"][ix], dtype=str)
            rec[part] = {
                "n_cells": int(len(ix)),
                "n_groups": int(len(np.unique(grps_p))),
                "groups_by_lab": {
                    lab: int(len(np.unique(grps_p[labs_p == lab])))
                    for lab in sorted(set(labs_p))
                },
            }
        group_folds_info.append(rec)

    # 7. Exact RUL >= 0 & EOL censoring check (M16)
    rul_all = np.expm1(lrul_all)
    mvel_zero_rate = float(np.mean(mvel_all == 0))
    # Distinguish near-EOL (RUL < 50) vs missing intermediate future cycle when M_vel == 0
    mvel0 = mvel_all == 0
    mvel0_near_eol = int(np.sum(mvel0 & (rul_all < 50.0)))
    mvel0_missing_mid = int(np.sum(mvel0 & (rul_all >= 50.0)))

    # 8. Exact Iso-SOH RUL at 92% +/- 0.5% distribution (D06)
    iso_vals = []
    iso_by_lab = {}
    for cache in (pool, ext):
        Y = cache["Y"]
        offs = cache["cell_offsets"]
        labs_arr = cache["labs"]
        for ci in range(len(labs_arr)):
            s, e = int(offs[ci]), int(offs[ci + 1])
            m = np.abs(Y[s:e, 0] - 0.92) <= 0.005
            if np.any(m):
                med = float(np.median(np.expm1(Y[s:e, 3][m])))
                iso_vals.append(med)
                iso_by_lab.setdefault(str(labs_arr[ci]), []).append(med)
    iso_arr = np.asarray(iso_vals)

    return {
        "manifest_fingerprint": manifest["fingerprint"],
        "empirical_target_ranges": {
            "SOH_Q_min": float(q_all.min()),
            "SOH_Q_max": float(q_all.max()),
            "SOH_Q_gt_1_count": gt1_q,
            "SOH_E_mid_min": float(e_all.min()),
            "SOH_E_mid_max": float(e_all.max()),
            "SOH_E_mid_gt_1_count": gt1_e,
            "ratio_min": float(ratio_all.min()),
            "ratio_max": float(ratio_all.max()),
            "RUL_min": float(rul_all.min()),
            "RUL_max": float(rul_all.max()),
            "RUL_lt_0_count": int(np.sum(rul_all < 0)),
        },
        "m_vel_breakdown": {
            "total_cycles": int(len(mvel_all)),
            "m_vel_0_total": int(np.sum(mvel0)),
            "m_vel_0_pct": round(100.0 * mvel_zero_rate, 2),
            "m_vel_0_near_eol_rul_lt_50": mvel0_near_eol,
            "m_vel_0_missing_future_obs_rul_ge_50": mvel0_missing_mid,
        },
        "cell_id_disjointness": {
            "pool_unique_cells": len(set(pool_ids)),
            "ext_unique_cells": len(set(ext_ids)),
            "exact_id_overlap": overlap_ids,
            "stem_overlap": stem_overlap,
        },
        "iso_soh_92_summary": {
            "n_cells_participating": int(len(iso_arr)),
            "min_cell_median": float(iso_arr.min()),
            "p05": float(np.percentile(iso_arr, 5)),
            "q25": float(np.percentile(iso_arr, 25)),
            "median": float(np.percentile(iso_arr, 50)),
            "q75": float(np.percentile(iso_arr, 75)),
            "p95": float(np.percentile(iso_arr, 95)),
            "max_cell_median": float(iso_arr.max()),
            "span_ratio": float(iso_arr.max() / iso_arr.min()),
            "per_lab_counts": {k: len(v) for k, v in sorted(iso_by_lab.items())},
        },
        "xjtu_satellite_cells": sat_details,
        "per_lab_exclusions": exclusions,
        "group_5fold_inventory": group_folds_info,
        "snl_nameplate_note": manifest.get("snl_nameplate_note", ""),
        "energy_method": manifest.get("energy_method", ""),
    }


def audit_all_880_runs() -> Dict[str, Any]:
    all_runs: List[Dict[str, Any]] = []
    for folder in (S4_FULL / "runs", S4_LOLO / "runs"):
        for fp in sorted(folder.glob("*.json")):
            j = load_json(fp)
            all_runs.extend(j["runs"])

    # 1. M04: Exact Bonferroni n_cal_complete & inf_rate across EVERY run (550 CV/Group + 330 LOLO)
    bonf_inf_runs = []
    n_cal_stats: Dict[str, Dict[str, Any]] = {}
    ge_max_by_regime: Dict[str, Dict[str, Any]] = {}
    finite_55_check: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total_runs": 0, "finite_runs": 0, "inf_runs": 0})
    obs_vs_complete: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    # Also compute LOLO micro-average vs macro-average (D21) & 4-lab matched cohort CV vs Group vs LOLO (E52)
    lolo_micro_accum: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: defaultdict(lambda: {"n_complete": 0, "covered_complete": 0.0, "n_rows": 0, "covered_obs": 0.0,
                                     "sse_z": np.zeros(4), "n_obs": np.zeros(4), "rul_abs": 0.0, "es_sum": 0.0, "es_n": 0})
    )
    matched4_cv: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    matched4_lolo: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    group_labs_set = {"MATR", "HUST", "Tongji", "SNL"}

    # Full 11x7 matrix collectors for CV outer_cell & Group outer_group (D17)
    full_matrix: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )

    for r in all_runs:
        mode = r["split_mode"]
        model = r["model"]
        fold = r["fold"]
        seed = r["seed"]
        rep = r["report"]
        n_cal = int(rep["n_cal_units"])
        n_cal_comp = int(rep["n_cal_complete"])
        st = n_cal_stats.setdefault(mode, {
            "n_runs": 0, "min_n_cal": 10**9, "max_n_cal": 0,
            "min_n_cal_complete": 10**9, "max_n_cal_complete": 0,
            "runs_with_n_cal_complete_lt_39": 0,
        })
        st["n_runs"] += 1
        st["min_n_cal"] = min(st["min_n_cal"], n_cal)
        st["max_n_cal"] = max(st["max_n_cal"], n_cal)
        st["min_n_cal_complete"] = min(st["min_n_cal_complete"], n_cal_comp)
        st["max_n_cal_complete"] = max(st["max_n_cal_complete"], n_cal_comp)
        if n_cal_comp < 39:
            st["runs_with_n_cal_complete_lt_39"] += 1

        primary = "outer_group" if mode == "group" else "outer_cell"
        panel = rep["panels"][primary]
        regs = panel["regions"]

        # Check GE W90 across all 880 individual runs (D16)
        ge_w = regs["GaussianEllipsoid"]["overall"]["Joint_Winkler90"]
        ge_inf = regs["GaussianEllipsoid"]["overall"]["inf_rate"]
        gm = ge_max_by_regime.setdefault(mode, {"values": [], "inf_count": 0, "max_run": None})
        if ge_w is None or not math.isfinite(ge_w) or ge_inf > 0:
            gm["inf_count"] += 1
        else:
            gm["values"].append((float(ge_w), model, fold, seed))

        # Check Bonferroni & all 5 finite joint calibrators
        for cal_name in ("Marginal", "Bonferroni", "GaussianEllipsoid", "RobustEllipsoid",
                         "Copula_Global", "Copula_UnitWeighted", "Mondrian"):
            ov = regs[cal_name]["overall"]
            if mode in ("cv", "group"):
                for mk in ("Joint_PICP90", "Observed_Joint_PICP90", "Geo_MPIW90", "Joint_Winkler90", "inf_rate"):
                    val = ov[mk]
                    if val is not None:
                        full_matrix[mode][model][cal_name][mk].append(float(val))
            if cal_name == "Bonferroni" and ov["inf_rate"] > 0:
                bonf_inf_runs.append({
                    "mode": mode, "model": model, "fold": fold, "seed": seed,
                    "n_cal": n_cal, "n_cal_complete": n_cal_comp,
                    "bonf_inf_rate": ov["inf_rate"],
                    "bonf_cutoffs": rep["calibration_geometry"]["methods"]["Bonferroni"]["global_cutoff"],
                })
            if mode == "group" and cal_name in ("Bonferroni", "GaussianEllipsoid", "RobustEllipsoid",
                                                "Copula_Global", "Copula_UnitWeighted"):
                key = f"{model}__{cal_name}"
                finite_55_check[key]["total_runs"] += 1
                if ov["inf_rate"] == 0.0 and ov["Joint_Winkler90"] is not None:
                    finite_55_check[key]["finite_runs"] += 1
                else:
                    finite_55_check[key]["inf_runs"] += 1

        # LOLO exact micro-average across all 626 cells per seed (D21)
        if mode == "lolo":
            cl = r["cell_losses"]["outer_cell"]
            acc = lolo_micro_accum[model][seed]
            for u_loss in cl.values():
                acc["sse_z"] += np.asarray(u_loss["sse_z"], dtype=np.float64)
                acc["n_obs"] += np.asarray(u_loss["n"], dtype=np.float64)
                acc["rul_abs"] += float(u_loss["rul_abs_sum"])
                acc["es_sum"] += float(u_loss["es_sum"])
                acc["es_n"] += int(u_loss["es_n"])
            cg_ov = regs["Copula_Global"]["overall"]
            acc["n_complete"] += int(cg_ov["n_complete"])
            if cg_ov["Joint_PICP90"] is not None:
                acc["covered_complete"] += float(cg_ov["Joint_PICP90"]) * int(cg_ov["n_complete"])
            acc["n_rows"] += int(cg_ov["n_rows"])
            acc["covered_obs"] += float(cg_ov["Observed_Joint_PICP90"]) * int(cg_ov["n_rows"])

            # Matched 4-lab LOLO (E52)
            held = r.get("held_out_lab")
            if held in group_labs_set:
                matched4_lolo[model]["Norm4"].append(float(panel["point"]["Norm4_RMSE"]))
                matched4_lolo[model]["CG_PICP"].append(float(cg_ov["Joint_PICP90"]))
                matched4_lolo[model]["CG_W90"].append(float(cg_ov["Joint_Winkler90"]))

        # Matched 4-lab CV (E52): average CG_PICP / CG_W90 over only MATR, HUST, Tongji, SNL
        if mode == "cv":
            by_lab = regs["Copula_Global"]["by_lab"]
            n_c4, cov4 = 0, 0.0
            for lb in group_labs_set:
                if lb in by_lab and by_lab[lb]["Joint_PICP90"] is not None:
                    nc = int(by_lab[lb]["n_complete"])
                    n_c4 += nc
                    cov4 += float(by_lab[lb]["Joint_PICP90"]) * nc
            if n_c4 > 0:
                matched4_cv[model]["CG_PICP_4lab_micro"].append(cov4 / n_c4)
            # Also unit-level Norm4 on 4 labs from cell_losses
            cl = r["cell_losses"]["outer_cell"]
            # Check which cells belong to 4 labs via prefix
            sse4 = np.zeros(4)
            n4 = np.zeros(4)
            for cid, u_loss in cl.items():
                if cid.startswith(("MATR", "HUST", "Tongji", "SNL")):
                    sse4 += np.asarray(u_loss["sse_z"], dtype=np.float64)
                    n4 += np.asarray(u_loss["n"], dtype=np.float64)
            if np.all(n4 > 0):
                matched4_cv[model]["Norm4_4lab"].append(float(np.sqrt(np.mean(sse4 / n4))))

    # Summarize GE distribution across all 880 runs
    ge_summary = {}
    for mode, d in ge_max_by_regime.items():
        vals = sorted(d["values"], key=lambda x: x[0])
        arr = np.array([v[0] for v in vals])
        ge_summary[mode] = {
            "n_finite_runs": int(len(arr)),
            "n_inf_runs": int(d["inf_count"]),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(arr.max()),
            "max_run_id": f"{vals[-1][1]}_f{vals[-1][2]}_s{vals[-1][3]}",
        }

    # Summarize LOLO micro-average (pooled across all 626 cells) vs macro-average
    lolo_micro_summary = {}
    for model, by_seed in sorted(lolo_micro_accum.items()):
        n4s, ess, picps, obss, ruls = [], [], [], [], []
        for s, acc in sorted(by_seed.items()):
            n4s.append(float(np.sqrt(np.mean(acc["sse_z"] / acc["n_obs"]))))
            ess.append(float(acc["es_sum"] / acc["es_n"]))
            picps.append(float(acc["covered_complete"] / acc["n_complete"]))
            obss.append(float(acc["covered_obs"] / acc["n_rows"]))
            ruls.append(float(acc["rul_abs"] / acc["n_obs"][3]))
        lolo_micro_summary[model] = {
            "micro_Norm4_mean": float(np.mean(n4s)),
            "micro_Norm4_sd": float(np.std(n4s, ddof=1)),
            "micro_ES_mean": float(np.mean(ess)),
            "micro_CG_PICP_mean": float(np.mean(picps)),
            "micro_CG_ObsJ_mean": float(np.mean(obss)),
            "micro_RUL_MAE_mean": float(np.mean(ruls)),
        }

    # Summarize full 11x7 matrix for CV & Group
    full_matrix_summary = {}
    for mode in ("cv", "group"):
        full_matrix_summary[mode] = {}
        for model, cdict in sorted(full_matrix[mode].items()):
            full_matrix_summary[mode][model] = {}
            for cal_name, mdict in sorted(cdict.items()):
                full_matrix_summary[mode][model][cal_name] = {
                    mk: float(np.mean(vs)) if vs else None
                    for mk, vs in mdict.items()
                }

    # Summarize finite_55_check
    pairs_with_any_inf = {k: v for k, v in finite_55_check.items() if v["inf_runs"] > 0}

    # Summarize matched 4-lab CV -> Group -> LOLO (E52)
    matched4_summary = {}
    for model in sorted(matched4_cv):
        matched4_summary[model] = {
            "CV_4lab_Norm4": float(np.mean(matched4_cv[model]["Norm4_4lab"])),
            "CV_4lab_CG_PICP": float(np.mean(matched4_cv[model]["CG_PICP_4lab_micro"])),
            "LOLO_4lab_Norm4": float(np.mean(matched4_lolo[model]["Norm4"])),
            "LOLO_4lab_CG_PICP": float(np.mean(matched4_lolo[model]["CG_PICP"])),
            "LOLO_4lab_CG_W90": float(np.mean(matched4_lolo[model]["CG_W90"])),
        }

    # Summarize exact Group SNL cell-level denominators (D19, E48)
    snl_group_denoms = []
    for r in all_runs:
        if r["split_mode"] == "group" and r["model"] == "LGBM_LocalDiff_NeuralScale":
            snl_ov = r["report"]["panels"]["outer_group"]["regions"]["Copula_UnitWeighted"]["snl"]
            snl_group_denoms.append({
                "fold": r["fold"], "seed": r["seed"],
                "n_rows": snl_ov["n_rows"], "n_complete": snl_ov["n_complete"],
                "Joint_PICP90": snl_ov["Joint_PICP90"],
                "Observed_Joint_PICP90": snl_ov["Observed_Joint_PICP90"],
            })

    # Summarize exact XJTU complete-case denominators across seeds (D26)
    xjtu_denoms = defaultdict(list)
    for r in all_runs:
        if r["split_mode"] == "cv" and r["model"] == "XGB_LocalDiff_NLLTreeScale":
            for cohort in ("XJTU_All", "XJTU_FullDOD", "XJTU_Satellite"):
                ov = r["report"]["panels"][f"external/{cohort}/outer_cell"]["regions"]["Copula_Global"]["overall"]
                xjtu_denoms[cohort].append({
                    "fold": r["fold"], "seed": r["seed"],
                    "n_rows": ov["n_rows"], "n_complete": ov["n_complete"],
                    "Joint_PICP90": ov["Joint_PICP90"],
                    "Observed_Joint_PICP90": ov["Observed_Joint_PICP90"],
                })

    return {
        "total_runs_audited": len(all_runs),
        "n_cal_support_by_regime": n_cal_stats,
        "bonferroni_inf_runs_count": len(bonf_inf_runs),
        "bonferroni_inf_runs_sample": bonf_inf_runs[:10],
        "group_55_finite_pairs_with_any_inf": pairs_with_any_inf,
        "gaussian_ellipsoid_880_runs_summary": ge_summary,
        "lolo_micro_vs_macro_summary": lolo_micro_summary,
        "matched_4lab_cv_lolo_summary": matched4_summary,
        "full_11x7_matrix": full_matrix_summary,
        "group_snl_denominators_sample": snl_group_denoms,
        "xjtu_denominators_summary": {
            k: {
                "mean_n_rows": float(np.mean([x["n_rows"] for x in v])),
                "min_n_complete": int(min(x["n_complete"] for x in v)),
                "max_n_complete": int(max(x["n_complete"] for x in v)),
                "mean_n_complete": float(np.mean([x["n_complete"] for x in v])),
                "mean_Joint_PICP90": float(np.mean([x["Joint_PICP90"] for x in v])),
                "mean_ObsJ": float(np.mean([x["Observed_Joint_PICP90"] for x in v])),
            }
            for k, v in xjtu_denoms.items()
        },
    }


def main() -> None:
    cache_rep = audit_cache_and_labels()
    runs_rep = audit_all_880_runs()
    out = {"cache_and_labels": cache_rep, "runs_880_forensics": runs_rep}
    out_path = S4_FULL / "revision_forensics_ledger.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== KEY FORENSIC FINDINGS ===")
    print("Total runs audited:", runs_rep["total_runs_audited"])
    print("n_cal_support_by_regime:", json.dumps(runs_rep["n_cal_support_by_regime"], indent=2))
    print("Bonferroni inf runs count:", runs_rep["bonferroni_inf_runs_count"])
    print("Group 55 pairs with ANY inf:", len(runs_rep["group_55_finite_pairs_with_any_inf"]), list(runs_rep["group_55_finite_pairs_with_any_inf"].keys())[:5])
    print("GE 880-run summary:", json.dumps(runs_rep["gaussian_ellipsoid_880_runs_summary"], indent=2))
    print("Empirical target ranges:", json.dumps(cache_rep["empirical_target_ranges"], indent=2))
    print("M_vel breakdown:", json.dumps(cache_rep["m_vel_breakdown"], indent=2))
    print("Cell ID overlaps:", cache_rep["cell_id_disjointness"])
    print("Iso-SOH summary:", json.dumps(cache_rep["iso_soh_92_summary"], indent=2))
    print("XJTU_Satellite cells:", len(cache_rep["xjtu_satellite_cells"]), cache_rep["xjtu_satellite_cells"][0])
    print("XJTU denoms:", json.dumps(runs_rep["xjtu_denominators_summary"], indent=2))
    print("LOLO micro top 5:")
    for m, d in sorted(runs_rep["lolo_micro_vs_macro_summary"].items(), key=lambda kv: kv[1]["micro_Norm4_mean"])[:5]:
        print(f"  {m}: micro_Norm4={d['micro_Norm4_mean']:.4f}±{d['micro_Norm4_sd']:.4f}, micro_ES={d['micro_ES_mean']:.4f}, micro_CG_PICP={d['micro_CG_PICP_mean']*100:.1f}%, micro_RUL={d['micro_RUL_MAE_mean']:.1f}")
    print("Saved full ledger to", out_path)


if __name__ == "__main__":
    main()
