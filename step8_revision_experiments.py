"""Major Revision supplementary experiments for DeltaJoint-Copula (RESS).

Modules (each checkpointed atomically under stage4_full/revision_parts/):
  1. exp1_factorial_and_cuw_ablation:
       - Complete 2x2 factorial {Tree, MLP} x {LogAbs, Gaussian-NLL} on bit-exact
         frozen LGBM_LocalDiff and XGB_LocalDiff point anchors across ALL 5 folds x
         5 seeds (n=25) in CV (outer_cell) and Group (outer_group), adding the 4th
         cell MLP_LogAbs with identical 17,244-param _TabScale, 3-fold unit-OOF,
         1e-3 scale floor, and inner Gaussian-NLL early stopping.
       - Complete 5-way CUW factor ablation (Copula_Global, CUW_WeightOnly,
         CUW_CapOnly, CUW_TailOnly, CUW_WeightAndCap, Full Copula_UnitWeighted) +
         simple statistical baselines (MaxAbsNorm, Homoscedastic_Copula,
         Homoscedastic_CUW, CompleteCase_CUW) across all 25 CV + 25 Group repeats
         (8 tree-backbone/scale configs) and Fold-2 Seed-42 neural models (4 models).
       - Multi-level calibration curves at nominal coverage 50%, 80%, 90%, 95%.
       - Unit-cluster bootstrap (B=5,000) 95% CIs for factorial main effects,
         interactions, and CUW factor contrasts.
  2. exp2_fewshot_recalibration:
       - Zero-retrain split-conformal quantile recalibration on target cohorts
         (n_cal in {0, 9, 12, 20, 30, 39}; 100 cell-disjoint splits) for frozen
         Fold-2 CV models on external MICH (40) & XJTU_FullDOD (47) (explicit
         abstention on 8-cell XJTU_Satellite) plus seed-42 LOLO models across all
         6 held-out laboratories.
  3. exp3_covariate_ood_gating:
       - Unsupervised covariate-only OOD detection (Ledoit-Wolf Mahalanobis and
         10-NN Euclidean on train-standardized 76-dim features; zero labels/lab IDs)
         on both unregistered external cohorts and registered intra-lab unseen
         protocol shift (Group Fold 2 & SNL), with AUROC, AUPRC, Risk-Coverage
         curves, and OOD-distance vs Neural/NLLTree scale-ratio correlation.
  4. exp4_energy_proxies_and_decision_rule:
       - Stronger conditional-oracle SOH_E proxies (OracleQ+LabMedian,
         OracleQ+Ridge, OracleQ+GBDT(Q, I, T, Nameplate)) vs blind learned models;
         evaluation-only comparison between SOH_E^mid and true BOL-normalized
         energy SOH across all 8 cohorts.
       - Concrete maintenance / second-life screening decision rule comparing
         FAR, FRR, automated pass rate, and asymmetric decision cost across
         Point-Only, Marginal, Bonferroni, CG, CUW, Registry, and Hybrid OOD+CUW.
  5. exp5_lifestage_snl_qmin_nameplate_and_e2e_latency:
       - Life-stage (Early/Mid/Late) & M_vel stratification + per-cell trajectory
         any-miss rate on CV & Group Fold 2.
       - SNL 15C manufacturer nameplate sensitivity (3.00/3.20 vs 2.70/2.88 Ah).
       - Raw BatteryLife pickle scan for q_min != 0 in _discharge_label (E04).
       - Nameplate ablation (removing log Q_nom, V_min, V_max from tabular inputs).
       - Full end-to-end single-thread CPU pipeline latency breakdown (B=1, W=5/20)
         and complete hardware/software environment metadata.
"""
from __future__ import annotations

try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from src import hw_guard

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import warnings

sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)

import lightgbm as lgb
from numba import njit
import numpy as np
import psutil
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
import xgboost as xgb

from step1_build_cache import (
    _arrays,
    _base_features,
    _expand,
    iter_raw_cells,
    load_cache,
    window_sequences,
    window_tables,
)
from step2_phase0_showdown import GAUSSIAN_LOG_ABS_CORRECTION, atomic_json, masked_location_scale, read_json
from src import deltajoint_config as cfg
from src import showdown_neural as neural
from src.copula_mtcp import (
    BonferroniCP,
    CopulaMTCP,
    EmpiricalMargin,
    MarginalCP,
    UnitWeightedCopulaMTCP,
    _SplitCalibration,
    split_quantile,
)
from src.showdown_metrics import _panel, _probability, _region_summary, _residual_draws, _winkler
from src.showdown_windows import build_fold_data
from src.stage4_artifacts import load_inputs, load_model
from src.stage4_models import (
    _TabScale,
    _TreeNeuralScale,
    _cpu_array,
    fit_stage4,
)
from src.stage4_windows import external_panels, get_lolo_split

GUARD = hw_guard.GLOBAL_HW_GUARD
ROOT = cfg.WORKSPACE / "data" / "results_008" / "stage4_full"
PARTS_DIR = ROOT / "revision_parts"
OUT_PATH = ROOT / "revision_experiments_results.json"
SEEDS = (42, 123, 777, 2024, 3407)
PRIMARY = {"cv": "outer_cell", "group": "outer_group"}


# ---------------------------------------------------------------------------
# Helpers: strict JSON sanitization, custom CUW factor calibrators, MLP_LogAbs
# ---------------------------------------------------------------------------

def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


class FactorEmpiricalMargin:
    """Parameterized EmpiricalMargin decoupling unit weights, shared p_cap, and tail scale."""

    def __init__(self, sample, *, weights=None, p_cap=None, relative_tail=False):
        sample = np.asarray(sample, dtype=np.float64)
        if sample.ndim != 1 or not sample.size or not np.isfinite(sample).all() or np.any(sample < 0):
            raise ValueError("finite nonnegative validation residuals required")
        n = sample.size
        cap = n / (n + 1.0) if p_cap is None else float(p_cap)
        if weights is None:
            x, counts = np.unique(sample, return_counts=True)
            mid_raw = np.cumsum(counts) - (counts - 1.0) / 2.0
            if p_cap is None:
                p = mid_raw / (n + 1.0)
            else:
                p = cap * (mid_raw / mid_raw[-1])
        else:
            w = np.asarray(weights, dtype=np.float64)
            order = np.argsort(sample, kind="stable")
            x, starts = np.unique(sample[order], return_index=True)
            mass = np.add.reduceat(w[order] / w.sum(), starts)
            mid = np.cumsum(mass) - mass / 2.0
            p = cap * (mid / mid[-1])
        if x[0] > 0:
            x, p = np.r_[0.0, x], np.r_[0.0, p]
        self.x, self.p = x, p
        if relative_tail and x[-1] > 0:
            self.tail_scale = float(x[-1])
        else:
            self.tail_scale = max(float(x[-1]), 1.0)

    def cdf(self, x):
        x = np.asarray(x, dtype=np.float64)
        excess = np.maximum(x - self.x[-1], 0.0)
        tail = 1.0 - (1.0 - self.p[-1]) / (1.0 + excess / self.tail_scale)
        return np.where(x > self.x[-1], tail, np.interp(x, self.x, self.p))

    def inverse(self, p):
        p = np.asarray(p, dtype=np.float64)
        p = np.where(p < 1.0, np.nextafter(p, 1.0), p)
        result = np.array(np.interp(p, self.p, self.x), copy=True)
        tail = (p > self.p[-1]) & (p < 1.0)
        result[tail] = self.x[-1] + self.tail_scale * (p[tail] - self.p[-1]) / (1.0 - p[tail])
        return np.where(p >= 1.0, np.inf, result)


class FactorCopulaMTCP(CopulaMTCP):
    """Copula-diagonal calibrator with switchable unit weights, shared cap, and relative tail."""

    def __init__(self, alpha=0.10, *, use_weights=False, use_shared_cap=False,
                 use_relative_tail=False, complete_case_cal=False):
        super().__init__(alpha=alpha)
        self.use_weights = bool(use_weights)
        self.use_shared_cap = bool(use_shared_cap)
        self.use_relative_tail = bool(use_relative_tail)
        self.complete_case_cal = bool(complete_case_cal)

    def _fit_validation(self, errors, valid):
        self.margins = []
        shared_cap = len(errors) / (len(errors) + 1.0) if self.use_shared_cap else None
        for j in range(4):
            keep = valid[:, j]
            if self.use_weights:
                _, idx, counts = np.unique(self._fit_unit_ids[keep], return_inverse=True, return_counts=True)
                w = 1.0 / counts[idx]
                cap = shared_cap if self.use_shared_cap else (keep.sum() / (keep.sum() + 1.0))
            else:
                w = None
                cap = shared_cap
            self.margins.append(
                FactorEmpiricalMargin(
                    np.abs(errors[keep, j]),
                    weights=w,
                    p_cap=cap,
                    relative_tail=self.use_relative_tail,
                )
            )

    def calibrate(self, cal_errors, *, unit_ids, labs=None, mask=None):
        if self.complete_case_cal:
            m = np.ones((len(cal_errors), 4), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
            if m.ndim == 1:
                full = m.copy()
            else:
                full = m.all(axis=1)
            return super().calibrate(
                cal_errors[full],
                unit_ids=np.asarray(unit_ids)[full],
                labs=None if labs is None else np.asarray(labs)[full],
                mask=None if mask is None else np.asarray(mask)[full],
            )
        return super().calibrate(cal_errors, unit_ids=unit_ids, labs=labs, mask=mask)


class MaxAbsNormCP(_SplitCalibration):
    """Simple baseline: S_i = max_{j in J_i} |e_ij| without empirical CDF rank transformation."""

    def scores(self, errors, valid):
        return np.where(valid, np.abs(errors), -np.inf).max(axis=1)

    def _width(self, cutoffs):
        return np.broadcast_to(cutoffs[:, None], (len(cutoffs), 4))


def _logabs_loss(sigma, residual, mask):
    """Train-standardized LogAbs MSE matching Tree_LogAbs target + Gaussian SD correction."""
    target_log = torch.log(residual.abs() + 1e-4) + GAUSSIAN_LOG_ABS_CORRECTION
    pred_log = torch.log(sigma)
    sq = (pred_log - target_log).square()
    return (sq * mask).sum() / mask.sum().clamp_min(1)


def _scale_rounds_logabs(model, z, residual, mask, fit, stop, *, seed, epochs, patience, lr, deadline):
    """Fit _TabScale with LogAbs MSE; stop on inner Gaussian NLL (identical to Tree_LogAbs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_ids = torch.as_tensor(fit, device=neural.DEVICE)
    stop_ids = None if stop is None else torch.as_tensor(stop, device=neural.DEVICE)
    optimizer = torch.optim.AdamW(model.scale_head.parameters(), lr=lr, weight_decay=1e-2, fused=True)
    best, best_epoch = math.inf, 0
    for epoch in range(1, epochs + 1):
        neural._guard(deadline, "MLP_LogAbs scale epoch")
        model.scale_head.train()
        order = torch.as_tensor(rng.permutation(len(fit)), device=neural.DEVICE)
        for rows in neural._chunks(fit_ids[order]):
            optimizer.zero_grad(set_to_none=True)
            sigma = model.scale_from_latent(z[rows])
            loss = _logabs_loss(sigma, residual[rows], mask[rows])
            loss.backward()
            optimizer.step()
        model.scale_head.eval()
        if stop_ids is not None:
            with torch.no_grad():
                val_nll = neural._nll(model.scale_from_latent(z[stop_ids]), residual[stop_ids], mask[stop_ids]).item()
            if not math.isfinite(val_nll):
                raise FloatingPointError("Nonfinite MLP_LogAbs inner stopping NLL")
            if val_nll < best:
                best, best_epoch = val_nll, epoch
            if epoch - best_epoch >= patience:
                break
    return best_epoch if stop is not None else epochs


def fit_mlp_logabs_scale(name, anchor, train, val, mode, seed, epochs=60, patience=10, lr=0.002):
    """4th factorial cell: MLP architecture (_TabScale, 17,244 params) + LogAbs MSE loss."""
    device = neural.DEVICE
    tx = torch.as_tensor(train.tab(False), device=device, dtype=torch.float32)
    var, mean = torch.var_mean(tx, dim=0, unbiased=False)
    std = neural._nonconstant(var.sqrt())
    vx = (torch.as_tensor(val.tab(False), device=device, dtype=torch.float32) - mean) / std
    ys = torch.as_tensor(anchor.scale, device=device, dtype=torch.float32)
    yc = torch.as_tensor(anchor.center, device=device, dtype=torch.float32)
    mask = torch.as_tensor(val.mask, device=device, dtype=torch.bool)
    y = torch.as_tensor(val.y, device=device, dtype=torch.float32)
    y_std = torch.where(mask, (y - yc) / ys, 0.0)
    mu_std = (torch.as_tensor(anchor.predict_point(val), device=device, dtype=torch.float32) - yc) / ys
    residual = torch.where(mask, y_std - mu_std, 0.0)
    splits = cfg.make_val_oof_splits(val.cell_ids, val.groups, mode, seed)

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        model = _TabScale().to(device)
        initial = neural._snapshot(model.scale_head)
        oof = torch.full_like(mu_std, torch.nan)
        rounds = []
        for j, (fit_ix, stop_ix, hold_ix) in enumerate(splits):
            fit_ix = np.asarray(fit_ix, dtype=np.int64)
            stop_ix = np.asarray(stop_ix, dtype=np.int64)
            hold_ix = np.asarray(hold_ix, dtype=np.int64)
            fold_seed = int(np.random.SeedSequence([seed, 2, j]).generate_state(1)[0])
            model.scale_head.load_state_dict(initial)
            best = _scale_rounds_logabs(
                model, vx, residual, mask, fit_ix, stop_ix,
                seed=fold_seed, epochs=epochs, patience=patience, lr=lr, deadline=None,
            )
            develop = np.sort(np.r_[fit_ix, stop_ix])
            model.scale_head.load_state_dict(initial)
            _scale_rounds_logabs(
                model, vx, residual, mask, develop, None,
                seed=fold_seed, epochs=best, patience=patience, lr=lr, deadline=None,
            )
            with torch.no_grad():
                ix_t = torch.as_tensor(hold_ix, device=device)
                oof[ix_t] = model.scale_from_latent(vx[ix_t])
            rounds.append(best)
        final_epochs = max(1, int(np.rint(np.mean(rounds))))
        model.scale_head.load_state_dict(initial)
        _scale_rounds_logabs(
            model, vx, residual, mask, np.arange(len(mu_std)), None,
            seed=seed, epochs=final_epochs, patience=patience, lr=lr, deadline=None,
        )
        model.scale_head.requires_grad_(False)
        model.eval()
    fit_obj = _TreeNeuralScale(name, anchor, model, mean, std, ys, device)
    fit_obj.val = val
    fit_obj.val_sigma = _cpu_array(oof * ys)
    return fit_obj


def _make_panel_dict(part, mu, sigma, scope):
    return dict(
        mu=np.asarray(mu, dtype=np.float64),
        sigma=np.asarray(sigma, dtype=np.float64),
        y=np.asarray(part.y, dtype=np.float64),
        mask=np.asarray(part.mask, dtype=bool),
        cell_ids=np.asarray(part.cell_ids, dtype=str),
        unit_ids=np.asarray(part.groups if scope == "group" else part.cell_ids, dtype=str),
        labs=np.asarray(part.labs, dtype=str),
    )


def _eval_calibrator(est, val_p, cal_p, test_p, train_scale, alpha=0.10):
    est.fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])
    est.calibrate(cal_p["residual"], unit_ids=cal_p["unit_ids"], labs=cal_p["labs"], mask=cal_p["mask"])
    lo, hi = est.intervals(test_p["mu"], test_p["sigma"], labs=None)
    inside = (lo <= test_p["y"]) & (test_p["y"] <= hi)
    covered = np.all(~test_p["mask"] | inside, axis=1)
    overall = _region_summary(test_p, lo, hi, covered, train_scale, slice(None), alpha)
    snl_rows = np.flatnonzero(test_p["labs"] == "SNL")
    snl = _region_summary(test_p, lo, hi, covered, train_scale, snl_rows, alpha) if len(snl_rows) else None

    # Per-unit exact Winkler sums, widths, and coverage for paired cluster bootstrap
    units, ix = np.unique(test_p["unit_ids"], return_inverse=True)
    w_mat = _winkler(test_p["y"], lo, hi, train_scale, alpha)
    obs = test_p["mask"]
    open_ax = obs & ~np.isfinite(w_mat)
    w_fin = np.where(obs & ~open_ax, w_mat, 0.0)
    w_sums = np.column_stack([np.bincount(ix, weights=w_fin[:, j], minlength=len(units)) for j in range(4)])
    n_obs = np.column_stack([np.bincount(ix, weights=obs[:, j], minlength=len(units)) for j in range(4)])
    cov_sum = np.bincount(ix, weights=covered.astype(float), minlength=len(units))
    comp = obs.all(axis=1)
    cov_comp_sum = np.bincount(ix, weights=(covered & comp).astype(float), minlength=len(units))
    n_comp = np.bincount(ix, weights=comp.astype(float), minlength=len(units))
    n_rows = np.bincount(ix, minlength=len(units))
    width_norm = np.where(np.isfinite(hi - lo), (hi - lo) / train_scale, np.nan)
    width_sums = np.column_stack([
        np.bincount(ix, weights=np.nan_to_num(width_norm[:, j], nan=0.0), minlength=len(units))
        for j in range(4)
    ])
    unit_stats = {
        str(u): dict(
            w_sum=w_sums[i].tolist(),
            n_obs=n_obs[i].astype(int).tolist(),
            cov_obs=float(cov_sum[i]),
            n_rows=int(n_rows[i]),
            cov_comp=float(cov_comp_sum[i]),
            n_comp=int(n_comp[i]),
            width_sum=width_sums[i].tolist(),
            is_snl=bool(np.any((test_p["unit_ids"] == u) & (test_p["labs"] == "SNL"))),
        )
        for i, u in enumerate(units)
    }
    return overall, snl, unit_stats


def _cluster_boot_ci_w90(unit_records_a, unit_records_b, *, n_boot=5000, seed=2026):
    """Paired unit-cluster bootstrap CI for W90(A) - W90(B) and Geo_MPIW(A) - Geo_MPIW(B).
    Also returns paired differences in Observed_Joint_PICP90, Joint_PICP90, and SNL Joint_PICP90.
    Each input is a list of dicts (one per fold/seed repeat) mapping unit_id -> unit_stats.
    """
    n_rep = len(unit_records_a)
    all_units = sorted(set().union(*(d.keys() for d in unit_records_a)))
    u_pos = {u: i for i, u in enumerate(all_units)}
    n_u = len(all_units)

    # Build membership strata (units in same test fold share fold membership)
    membership = np.zeros((n_u, n_rep), dtype=bool)
    mats_a, mats_b = [], []
    is_snl = np.zeros(n_u, dtype=bool)
    for r in range(n_rep):
        da, db = unit_records_a[r], unit_records_b[r]
        # 16 columns: 4 w_sum, 4 n_obs, 4 width_sum, n_rows, cov_obs, cov_comp, n_comp
        ma = np.zeros((n_u, 16), dtype=np.float64)
        mb = np.zeros((n_u, 16), dtype=np.float64)
        for u, va in da.items():
            idx = u_pos[u]
            membership[idx, r] = True
            if va["is_snl"]:
                is_snl[idx] = True
            vb = db[u]
            ma[idx, 0:4] = va["w_sum"]
            ma[idx, 4:8] = va["n_obs"]
            ma[idx, 8:12] = va["width_sum"]
            ma[idx, 12] = va["n_rows"]
            ma[idx, 13] = va["cov_obs"]
            ma[idx, 14] = va["cov_comp"]
            ma[idx, 15] = va["n_comp"]

            mb[idx, 0:4] = vb["w_sum"]
            mb[idx, 4:8] = vb["n_obs"]
            mb[idx, 8:12] = vb["width_sum"]
            mb[idx, 12] = vb["n_rows"]
            mb[idx, 13] = vb["cov_obs"]
            mb[idx, 14] = vb["cov_comp"]
            mb[idx, 15] = vb["n_comp"]
        mats_a.append(ma)
        mats_b.append(mb)

    _, grp = np.unique(membership, axis=0, return_inverse=True)
    strata = [np.flatnonzero(grp == g) for g in np.unique(grp)]

    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, n_u), dtype=np.float64)
    for s in strata:
        picks = rng.integers(0, len(s), size=(n_boot, len(s)))
        for b in range(n_boot):
            np.add.at(weights[b], s[picks[b]], 1.0)

    def eval_weights(W, mats):
        w90 = np.zeros(len(W))
        geo = np.zeros(len(W))
        obs_cov = np.zeros(len(W))
        comp_cov = np.zeros(len(W))
        snl_cov = np.zeros(len(W))
        snl_cnt = 0
        for m in mats:
            st = W @ m
            with np.errstate(divide="ignore", invalid="ignore"):
                w90 += np.mean(st[:, 0:4] / st[:, 4:8], axis=1)
                mean_w = st[:, 8:12] / st[:, 12:13]
                geo += np.exp(np.mean(np.log(np.maximum(mean_w, 1e-12)), axis=1))
                obs_cov += st[:, 13] / st[:, 12]
                comp_cov += st[:, 14] / st[:, 15]
            if np.any(m[is_snl, 15] > 0):
                snl_m = m.copy()
                snl_m[~is_snl] = 0.0
                sst = W @ snl_m
                with np.errstate(divide="ignore", invalid="ignore"):
                    snl_cov += np.where(sst[:, 15] > 0, sst[:, 14] / sst[:, 15], np.nan)
                snl_cnt += 1
        return (
            w90 / len(mats),
            geo / len(mats),
            obs_cov / len(mats),
            comp_cov / len(mats),
            (snl_cov / snl_cnt) if snl_cnt else np.full(len(W), np.nan),
        )

    ones = np.ones((1, n_u), dtype=np.float64)
    obs_a = eval_weights(ones, mats_a)
    obs_b = eval_weights(ones, mats_b)
    boot_a = eval_weights(weights, mats_a)
    boot_b = eval_weights(weights, mats_b)

    out = {}
    for k, name in enumerate(("W90", "Geo_MPIW90", "Observed_Joint_PICP90", "Joint_PICP90", "SNL_Joint_PICP90")):
        diff_obs = float(obs_a[k][0] - obs_b[k][0])
        diff_boot = boot_a[k] - boot_b[k]
        valid = np.isfinite(diff_boot)
        if not np.isfinite(diff_obs) or valid.sum() < 100:
            out[name] = None
            continue
        db = diff_boot[valid]
        lo, hi = np.quantile(db, [0.025, 0.975])
        # Centered two-sided Monte Carlo p-value
        centered = np.abs(db - diff_obs)
        p_2s = float((1 + np.sum(centered >= abs(diff_obs))) / (len(db) + 1))
        out[name] = dict(
            diff=diff_obs,
            ci_lo=float(lo),
            ci_hi=float(hi),
            p_two_sided=p_2s,
            val_a=float(obs_a[k][0]),
            val_b=float(obs_b[k][0]),
        )
    return out


# ---------------------------------------------------------------------------
# Module 1: Complete 2x2 Factorial + 5-way CUW Ablation + Multi-Level Curves
# ---------------------------------------------------------------------------

def run_exp1(cache):
    part_path = PARTS_DIR / "part1_factorial_cuw.json"
    if part_path.exists():
        print("[Exp1] Loaded cached part1_factorial_cuw.json", flush=True)
        return read_json(part_path)

    print("[Exp1] Running 2x2 Factorial + 5-Way CUW Ablation across 5 folds x 5 seeds (CV & Group)...", flush=True)
    t0 = time.perf_counter()

    cal_specs = {
        "Copula_Global": lambda a: FactorCopulaMTCP(a, use_weights=False, use_shared_cap=False, use_relative_tail=False),
        "CUW_WeightOnly": lambda a: FactorCopulaMTCP(a, use_weights=True, use_shared_cap=False, use_relative_tail=False),
        "CUW_CapOnly": lambda a: FactorCopulaMTCP(a, use_weights=False, use_shared_cap=True, use_relative_tail=False),
        "CUW_TailOnly": lambda a: FactorCopulaMTCP(a, use_weights=False, use_shared_cap=False, use_relative_tail=True),
        "CUW_WeightAndCap": lambda a: FactorCopulaMTCP(a, use_weights=True, use_shared_cap=True, use_relative_tail=False),
        "Copula_UnitWeighted": lambda a: FactorCopulaMTCP(a, use_weights=True, use_shared_cap=True, use_relative_tail=True),
        "MaxAbsNorm": lambda a: MaxAbsNormCP(a),
        "CompleteCase_CUW": lambda a: FactorCopulaMTCP(a, use_weights=True, use_shared_cap=True, use_relative_tail=True, complete_case_cal=True),
        "Bonferroni": lambda a: BonferroniCP(a),
    }
    homosc_specs = {
        "Homoscedastic_Copula": lambda a: FactorCopulaMTCP(a, use_weights=False, use_shared_cap=False, use_relative_tail=False),
        "Homoscedastic_CUW": lambda a: FactorCopulaMTCP(a, use_weights=True, use_shared_cap=True, use_relative_tail=True),
    }

    scale_cells = ("Tree_LogAbs", "Tree_FisherNLL", "MLP_LogAbs", "MLP_GaussianNLL")
    backbones = ("LGBM_LocalDiff", "XGB_LocalDiff")
    parity_max_diff = 0.0

    # Storage: regime -> backbone -> scale_cell -> cal_name -> list of metrics / unit_stats
    agg = {}
    unit_store = {}
    es_store = {}
    multilevel = {}

    for mode in ("cv", "group"):
        scope = "group" if mode == "group" else "cell"
        panel_key = PRIMARY[mode]
        agg[mode] = {b: {sc: {c: [] for c in (*cal_specs, *homosc_specs)} for sc in scale_cells} for b in backbones}
        unit_store[mode] = {b: {sc: {c: [] for c in (*cal_specs, *homosc_specs)} for sc in scale_cells} for b in backbones}
        es_store[mode] = {b: {sc: [] for sc in scale_cells} for b in backbones}
        multilevel[mode] = {b: {sc: {lvl: {"CG": [], "CUW": []} for lvl in ("50", "80", "90", "95")} for sc in scale_cells} for b in backbones}

        for fold in range(5):
            GUARD.check(f"exp1_{mode}_f{fold}")
            split = cfg.get_four_way_split(cache, fold, mode)
            data = build_fold_data(cache, split, 2026 + fold, mode, train_cap=64)
            for part_name in ("train", "val_es", "cal_cp", panel_key):
                data[part_name].tab(False)
            train_scale = masked_location_scale(data["train"].y, data["train"].mask)[1]

            for seed in SEEDS:
                GUARD.check(f"exp1_{mode}_f{fold}_s{seed}")
                # Fit LGBM and XGB anchors in parallel (6 threads each = 12/24 cores)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_lgb = pool.submit(fit_stage4, "LGBM_LocalDiff", data["train"], data["val_es"], None, mode=mode, seed=seed, tree_rounds=1200)
                    f_xgb = pool.submit(fit_stage4, "XGB_LocalDiff", data["train"], data["val_es"], None, mode=mode, seed=seed, tree_rounds=1200)
                    anchors = {"LGBM_LocalDiff": f_lgb.result(), "XGB_LocalDiff": f_xgb.result()}

                for base in backbones:
                    anchor = anchors[base]
                    # Fit Fisher NLL tree scale on CPU + MLP_GaussianNLL and MLP_LogAbs on GPU
                    nll_tree = fit_stage4(base + "_NLLTreeScale", data["train"], data["val_es"], None, mode=mode, seed=seed, tree_rounds=1200, anchor=anchor)
                    mlp_nll = fit_stage4(base + "_NeuralScale", data["train"], data["val_es"], None, mode=mode, seed=seed, anchor=anchor)
                    mlp_logabs = fit_mlp_logabs_scale(base + "_MLPLogAbs", anchor, data["train"], data["val_es"], mode, seed)

                    # Verify parity against committed stage4_full/runs/ JSON
                    committed = read_json(ROOT / "runs" / f"{mode}_{fold}_{seed}_{base}.json")["runs"]
                    by_m = {r["model"]: r for r in committed}

                    variants = {
                        "Tree_LogAbs": (anchor, base),
                        "Tree_FisherNLL": (nll_tree, base + "_NLLTreeScale"),
                        "MLP_GaussianNLL": (mlp_nll, base + "_NeuralScale"),
                        "MLP_LogAbs": (mlp_logabs, None),
                    }

                    for sc, (fitted, ref_name) in variants.items():
                        val_mu, val_sig = fitted.predict(data["val_es"])
                        cal_mu, cal_sig = fitted.predict(data["cal_cp"])
                        tst_mu, tst_sig = fitted.predict(data[panel_key])

                        val_p = _panel(_make_panel_dict(data["val_es"], val_mu, val_sig, scope))
                        cal_p = _panel(_make_panel_dict(data["cal_cp"], cal_mu, cal_sig, scope))
                        tst_p = _panel(_make_panel_dict(data[panel_key], tst_mu, tst_sig, scope))

                        # Energy Score (exact same draw_seed and n_draws=256 as Stage 4)
                        marg_d, joint_d, _ = _residual_draws(val_p, 2026 + fold, 256)
                        prob = _probability(tst_p, train_scale, marg_d, joint_d)
                        es_store[mode][base][sc].append(prob["Energy_Score"])

                        for cname, fn in cal_specs.items():
                            ov, snl, ustats = _eval_calibrator(fn(0.10), val_p, cal_p, tst_p, train_scale, alpha=0.10)
                            agg[mode][base][sc][cname].append(dict(overall=ov, snl=snl))
                            unit_store[mode][base][sc][cname].append(ustats)

                            if cname == "Copula_Global" and ref_name is not None:
                                ref_w90 = by_m[ref_name]["report"]["panels"][panel_key]["regions"]["Copula_Global"]["overall"]["Joint_Winkler90"]
                                parity_max_diff = max(parity_max_diff, abs(ov["Joint_Winkler90"] - ref_w90))
                            if cname == "Copula_UnitWeighted" and ref_name is not None:
                                ref_cuw = by_m[ref_name]["report"]["panels"][panel_key]["regions"]["Copula_UnitWeighted"]["overall"]["Joint_Winkler90"]
                                parity_max_diff = max(parity_max_diff, abs(ov["Joint_Winkler90"] - ref_cuw))

                        # Homoscedastic baselines (constant sigma = train_scale)
                        if sc == "Tree_LogAbs":
                            v_h = _panel(_make_panel_dict(data["val_es"], val_mu, np.broadcast_to(train_scale, val_mu.shape), scope))
                            c_h = _panel(_make_panel_dict(data["cal_cp"], cal_mu, np.broadcast_to(train_scale, cal_mu.shape), scope))
                            t_h = _panel(_make_panel_dict(data[panel_key], tst_mu, np.broadcast_to(train_scale, tst_mu.shape), scope))
                            for hname, fn in homosc_specs.items():
                                ov, snl, ustats = _eval_calibrator(fn(0.10), v_h, c_h, t_h, train_scale, alpha=0.10)
                                for sc_fill in scale_cells:
                                    agg[mode][base][sc_fill][hname].append(dict(overall=ov, snl=snl))
                                    unit_store[mode][base][sc_fill][hname].append(ustats)

                        # Multi-level calibration curves (50%, 80%, 90%, 95%)
                        for lvl, alpha in (("50", 0.50), ("80", 0.20), ("90", 0.10), ("95", 0.05)):
                            ov_cg, _, _ = _eval_calibrator(FactorCopulaMTCP(alpha, use_weights=False, use_shared_cap=False, use_relative_tail=False), val_p, cal_p, tst_p, train_scale, alpha=alpha)
                            ov_cuw, _, _ = _eval_calibrator(FactorCopulaMTCP(alpha, use_weights=True, use_shared_cap=True, use_relative_tail=True), val_p, cal_p, tst_p, train_scale, alpha=alpha)
                            multilevel[mode][base][sc][lvl]["CG"].append(ov_cg)
                            multilevel[mode][base][sc][lvl]["CUW"].append(ov_cuw)

                    del nll_tree, mlp_nll, mlp_logabs
                del anchors
                gc.collect()
                torch.cuda.empty_cache()
            del data
            gc.collect()
            print(f"  [Exp1] Finished {mode} fold {fold} (elapsed {time.perf_counter()-t0:.1f}s, max_parity_diff={parity_max_diff:.2e})", flush=True)

    # Also run CUW 5-way ablation on Fold 2 Seed 42 for all 4 frozen neural models
    neural_f2 = {}
    for mode in ("cv", "group"):
        scope = "group" if mode == "group" else "cell"
        panel_key = PRIMARY[mode]
        split = cfg.get_four_way_split(cache, 2, mode)
        data = build_fold_data(cache, split, 2026 + 2, mode, train_cap=64)
        train_scale = masked_location_scale(data["train"].y, data["train"].mask)[1]
        neural_f2[mode] = {}
        for mname in ("ResMLP_LocalDiff", "BiGRU_LocalDiff", "Transformer_LocalDiff", "GatedDeltaNet_LocalDiff"):
            folder = ROOT / "xai_artifacts_f2_s42" / mode / mname
            fitted = load_model(folder, device="cuda:0", threads=1)
            val_mu, val_sig = fitted.predict(data["val_es"])
            cal_mu, cal_sig = fitted.predict(data["cal_cp"])
            tst_mu, tst_sig = fitted.predict(data[panel_key])
            val_p = _panel(_make_panel_dict(data["val_es"], val_mu, val_sig, scope))
            cal_p = _panel(_make_panel_dict(data["cal_cp"], cal_mu, cal_sig, scope))
            tst_p = _panel(_make_panel_dict(data[panel_key], tst_mu, tst_sig, scope))
            neural_f2[mode][mname] = {}
            for cname, fn in cal_specs.items():
                ov, snl, _ = _eval_calibrator(fn(0.10), val_p, cal_p, tst_p, train_scale, alpha=0.10)
                neural_f2[mode][mname][cname] = dict(overall=ov, snl=snl)
            v_h = _panel(_make_panel_dict(data["val_es"], val_mu, np.broadcast_to(train_scale, val_mu.shape), scope))
            c_h = _panel(_make_panel_dict(data["cal_cp"], cal_mu, np.broadcast_to(train_scale, cal_mu.shape), scope))
            t_h = _panel(_make_panel_dict(data[panel_key], tst_mu, np.broadcast_to(train_scale, tst_mu.shape), scope))
            for hname, fn in homosc_specs.items():
                ov, snl, _ = _eval_calibrator(fn(0.10), v_h, c_h, t_h, train_scale, alpha=0.10)
                neural_f2[mode][mname][hname] = dict(overall=ov, snl=snl)
            del fitted
        del data
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize averages & paired bootstrap CIs
    def _mean_reg_list(lst):
        out = {}
        for field in ("Observed_Joint_PICP90", "Joint_PICP90", "Geo_MPIW90", "Joint_Winkler90", "inf_rate"):
            vals = [x["overall"][field] for x in lst if x["overall"][field] is not None]
            out[field] = float(np.mean(vals)) if len(vals) == len(lst) else None
            out[field + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        snl_vals = [x["snl"]["Joint_PICP90"] for x in lst if x["snl"] is not None and x["snl"]["Joint_PICP90"] is not None]
        snl_obs = [x["snl"]["Observed_Joint_PICP90"] for x in lst if x["snl"] is not None and x["snl"]["Observed_Joint_PICP90"] is not None]
        snl_w90 = [x["snl"]["Joint_Winkler90"] for x in lst if x["snl"] is not None and x["snl"]["Joint_Winkler90"] is not None]
        out["SNL_Joint_PICP90"] = float(np.mean(snl_vals)) if snl_vals else None
        out["SNL_Observed_Joint_PICP90"] = float(np.mean(snl_obs)) if snl_obs else None
        out["SNL_W90"] = float(np.mean(snl_w90)) if snl_w90 else None
        return out

    summary = {"parity_max_abs_w90_diff": float(parity_max_diff), "factorial_2x2": {}, "cuw_ablation": {}, "multilevel_calibration": {}, "neural_f2_cuw_ablation": neural_f2}

    for mode in ("cv", "group"):
        summary["factorial_2x2"][mode] = {}
        summary["cuw_ablation"][mode] = {}
        summary["multilevel_calibration"][mode] = {}
        for base in backbones:
            # 2x2 factorial table & paired contrasts (on CG and CUW)
            cells_out = {}
            for sc in scale_cells:
                cells_out[sc] = dict(
                    Energy_Score=float(np.mean(es_store[mode][base][sc])),
                    Energy_Score_sd=float(np.std(es_store[mode][base][sc], ddof=1)),
                    CG=_mean_reg_list(agg[mode][base][sc]["Copula_Global"]),
                    CUW=_mean_reg_list(agg[mode][base][sc]["Copula_UnitWeighted"]),
                    MaxAbsNorm=_mean_reg_list(agg[mode][base][sc]["MaxAbsNorm"]),
                    Homosc_CG=_mean_reg_list(agg[mode][base][sc]["Homoscedastic_Copula"]),
                    Homosc_CUW=_mean_reg_list(agg[mode][base][sc]["Homoscedastic_CUW"]),
                )
            # Paired CIs for all 2x2 edges and exact ANOVA decomposition
            contrasts = {}
            for cal_key in ("Copula_Global", "Copula_UnitWeighted"):
                u_tl = unit_store[mode][base]["Tree_LogAbs"][cal_key]
                u_tn = unit_store[mode][base]["Tree_FisherNLL"][cal_key]
                u_ml = unit_store[mode][base]["MLP_LogAbs"][cal_key]
                u_mn = unit_store[mode][base]["MLP_GaussianNLL"][cal_key]
                contrasts[cal_key] = dict(
                    TreeNLL_minus_TreeLogAbs=_cluster_boot_ci_w90(u_tn, u_tl, seed=2026),
                    MLPNLL_minus_MLPLogAbs=_cluster_boot_ci_w90(u_mn, u_ml, seed=2027),
                    MLPLogAbs_minus_TreeLogAbs=_cluster_boot_ci_w90(u_ml, u_tl, seed=2028),
                    MLPNLL_minus_TreeNLL=_cluster_boot_ci_w90(u_mn, u_tn, seed=2029),
                    MLPNLL_minus_TreeLogAbs=_cluster_boot_ci_w90(u_mn, u_tl, seed=2030),
                )
                # Scalar ANOVA decomposition (Loss main effect, Arch main effect, Interaction)
                c = cells_out
                ck = "CG" if cal_key == "Copula_Global" else "CUW"
                anova = {}
                for metric in ("Joint_Winkler90", "Geo_MPIW90", "Joint_PICP90", "SNL_Joint_PICP90"):
                    tl, tn, ml, mn = c["Tree_LogAbs"][ck][metric], c["Tree_FisherNLL"][ck][metric], c["MLP_LogAbs"][ck][metric], c["MLP_GaussianNLL"][ck][metric]
                    if all(v is not None for v in (tl, tn, ml, mn)):
                        loss_eff = 0.5 * ((tn - tl) + (mn - ml))
                        arch_eff = 0.5 * ((ml - tl) + (mn - tn))
                        inter = (mn - ml) - (tn - tl)
                        anova[metric] = dict(loss_main_effect=float(loss_eff), arch_main_effect=float(arch_eff), interaction=float(inter))
                contrasts[cal_key]["anova_decomposition"] = anova

            # Energy score ANOVA
            tl_e, tn_e, ml_e, mn_e = [cells_out[sc]["Energy_Score"] for sc in scale_cells]
            contrasts["Energy_Score_anova"] = dict(
                loss_main_effect=float(0.5 * ((tn_e - tl_e) + (mn_e - ml_e))),
                arch_main_effect=float(0.5 * ((ml_e - tl_e) + (mn_e - tn_e))),
                interaction=float((mn_e - ml_e) - (tn_e - tl_e)),
            )
            summary["factorial_2x2"][mode][base] = dict(cells=cells_out, contrasts=contrasts)

            # 5-way CUW ablation summary + paired CIs vs Copula_Global
            summary["cuw_ablation"][mode][base] = {}
            for sc in scale_cells:
                ab_cal = {cname: _mean_reg_list(agg[mode][base][sc][cname]) for cname in (*cal_specs, *homosc_specs)}
                ab_ci = {}
                ref_u = unit_store[mode][base][sc]["Copula_Global"]
                for cname in ("CUW_WeightOnly", "CUW_CapOnly", "CUW_TailOnly", "CUW_WeightAndCap", "Copula_UnitWeighted", "MaxAbsNorm", "Homoscedastic_Copula", "Homoscedastic_CUW", "CompleteCase_CUW"):
                    ab_ci[cname + "_minus_CG"] = _cluster_boot_ci_w90(unit_store[mode][base][sc][cname], ref_u, seed=2031)
                summary["cuw_ablation"][mode][base][sc] = dict(metrics=ab_cal, paired_vs_CG=ab_ci)

            # Multi-level calibration curves
            summary["multilevel_calibration"][mode][base] = {}
            for sc in ("Tree_FisherNLL", "MLP_GaussianNLL"):
                summary["multilevel_calibration"][mode][base][sc] = {}
                for lvl in ("50", "80", "90", "95"):
                    summary["multilevel_calibration"][mode][base][sc][lvl] = {}
                    for mkey in ("CG", "CUW"):
                        arr = multilevel[mode][base][sc][lvl][mkey]
                        summary["multilevel_calibration"][mode][base][sc][lvl][mkey] = dict(
                            Observed_Joint_PICP=float(np.mean([x["Observed_Joint_PICP90"] for x in arr])),
                            Joint_PICP=float(np.mean([x["Joint_PICP90"] for x in arr])),
                            Geo_MPIW=float(np.mean([x["Geo_MPIW90"] for x in arr])) if all(x["Geo_MPIW90"] is not None for x in arr) else None,
                            inf_rate=float(np.mean([x["inf_rate"] for x in arr])),
                        )

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    atomic_json(part_path, _clean(summary))
    print(f"[Exp1] DONE in {summary['elapsed_seconds']:.1f}s (max parity diff = {parity_max_diff:.2e})", flush=True)
    return _clean(summary)


# ---------------------------------------------------------------------------
# Module 2: Target-Cohort Few-Shot Zero-Retrain Split-Conformal Recalibration
# ---------------------------------------------------------------------------

def _recal_curve(val_p, orig_cal_p, target_p, train_scale, n_cal_grid, *, n_splits=100, seed=2026):
    """Fit marginal CDFs strictly on source val_es; recalibrate ONLY scalar quantile on target_cal."""
    N = len(target_p["y"])
    results = {}

    # Fit source validation marginal CDFs once
    cg_src = CopulaMTCP(0.10).fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])
    cuw_src = UnitWeightedCopulaMTCP(0.10).fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])

    # n_cal = 0: zero-shot source calibration
    cg_src.calibrate(orig_cal_p["residual"], unit_ids=orig_cal_p["unit_ids"], mask=orig_cal_p["mask"])
    cuw_src.calibrate(orig_cal_p["residual"], unit_ids=orig_cal_p["unit_ids"], mask=orig_cal_p["mask"])

    def eval_frozen(est, idx):
        sub = {k: v[idx] for k, v in target_p.items()}
        lo, hi = est.intervals(sub["mu"], sub["sigma"], labs=None)
        inside = (lo <= sub["y"]) & (sub["y"] <= hi)
        covered = np.all(~sub["mask"] | inside, axis=1)
        return _region_summary(sub, lo, hi, covered, train_scale, slice(None), 0.10)

    all_idx = np.arange(N)
    results["n_cal_0_zeroshot"] = dict(
        n_cal=0,
        n_test=int(N),
        CG=eval_frozen(cg_src, all_idx),
        CUW=eval_frozen(cuw_src, all_idx),
    )

    if N < 10:
        results["abstention_reason"] = f"Target cohort has only {N} independent cells (< 9 minimum for finite 90% quantile + held-out test cells); fail-closed abstention."
        return results

    rng = np.random.default_rng(seed)
    for n_cal in n_cal_grid:
        if n_cal < 9 or N - n_cal < 5:
            continue
        cg_rows, cuw_rows = [], []
        for _ in range(n_splits):
            perm = rng.permutation(N)
            c_ix, t_ix = perm[:n_cal], perm[n_cal:]
            # Re-calibrate ONLY the scalar quantile on target_cal (zero overlap with target_test)
            cg_scores_cal = cg_src.scores(target_p["residual"][c_ix], target_p["mask"][c_ix])
            cuw_scores_cal = cuw_src.scores(target_p["residual"][c_ix], target_p["mask"][c_ix])
            cg_src.thresholds = {None: split_quantile(cg_scores_cal, 0.10)}
            cuw_src.thresholds = {None: split_quantile(cuw_scores_cal, 0.10)}
            cg_rows.append(eval_frozen(cg_src, t_ix))
            cuw_rows.append(eval_frozen(cuw_src, t_ix))

        def summarize_splits(rows):
            out = {}
            for field in ("Observed_Joint_PICP90", "Joint_PICP90", "Geo_MPIW90", "Joint_Winkler90", "inf_rate"):
                vals = np.array([r[field] for r in rows if r[field] is not None], dtype=float)
                if len(vals) == 0:
                    out[field] = None
                    continue
                out[field] = dict(
                    mean=float(np.mean(vals)),
                    sd=float(np.std(vals, ddof=1)),
                    p05=float(np.quantile(vals, 0.05)),
                    p50=float(np.quantile(vals, 0.50)),
                    p95=float(np.quantile(vals, 0.95)),
                    finite_fraction=float(len(vals) / len(rows)),
                )
            return out

        results[f"n_cal_{n_cal}"] = dict(
            n_cal=int(n_cal),
            n_test=int(N - n_cal),
            n_splits=int(n_splits),
            CG=summarize_splits(cg_rows),
            CUW=summarize_splits(cuw_rows),
        )
    return results


def run_exp2(cache, ext_cache):
    part_path = PARTS_DIR / "part2_fewshot_recal.json"
    if part_path.exists():
        print("[Exp2] Loaded cached part2_fewshot_recal.json", flush=True)
        return read_json(part_path)

    print("[Exp2] Running Target-Cohort Few-Shot Split-Conformal Recalibration (External + 6 LOLO labs)...", flush=True)
    t0 = time.perf_counter()
    out = {"external_fold2_cv": {}, "lolo_seed42": {}}

    # Part A: External cohorts on frozen Fold-2 CV models
    split_cv2 = cfg.get_four_way_split(cache, 2, "cv")
    data_cv2 = build_fold_data(cache, split_cv2, 2026 + 2, "cv", train_cap=64)
    train_scale_cv2 = masked_location_scale(data_cv2["train"].y, data_cv2["train"].mask)[1]
    ext_parts = external_panels(ext_cache, 2026)

    ext_models = (
        "LGBM_LocalDiff_NLLTreeScale",
        "LGBM_LocalDiff_NeuralScale",
        "XGB_LocalDiff_NLLTreeScale",
        "XGB_LocalDiff_NeuralScale",
        "GatedDeltaNet_LocalDiff",
        "BiGRU_LocalDiff",
        "Transformer_LocalDiff",
    )
    for mname in ext_models:
        GUARD.check(f"exp2_ext_{mname}")
        folder = ROOT / "xai_artifacts_f2_s42" / "cv" / mname
        dev = "cuda:0" if mname in ("GatedDeltaNet_LocalDiff", "BiGRU_LocalDiff", "Transformer_LocalDiff") or mname.endswith("_NeuralScale") else "cpu"
        fitted = load_model(folder, device=dev, threads=6)
        val_mu, val_sig = fitted.predict(data_cv2["val_es"])
        cal_mu, cal_sig = fitted.predict(data_cv2["cal_cp"])
        val_p = _panel(_make_panel_dict(data_cv2["val_es"], val_mu, val_sig, "cell"))
        cal_p = _panel(_make_panel_dict(data_cv2["cal_cp"], cal_mu, cal_sig, "cell"))

        out["external_fold2_cv"][mname] = {}
        for cohort in ("MICH", "XJTU_FullDOD", "XJTU_Satellite"):
            part_ext = ext_parts[f"external/{cohort}/outer_cell"]
            t_mu, t_sig = fitted.predict(part_ext)
            t_p = _panel(_make_panel_dict(part_ext, t_mu, t_sig, "cell"))
            out["external_fold2_cv"][mname][cohort] = _recal_curve(
                val_p, cal_p, t_p, train_scale_cv2, n_cal_grid=(9, 12, 20, 30), n_splits=100, seed=2026
            )
        del fitted
        gc.collect()
        torch.cuda.empty_cache()

    del data_cv2
    gc.collect()

    # Part B: All 6 held-out LOLO labs (seed=42) for LGBM & XGB NLL/NeuralScale
    for lab_idx, lab in enumerate(cfg.LABS):
        GUARD.check(f"exp2_lolo_{lab}")
        split_l = get_lolo_split(cache, lab_idx)
        data_l = build_fold_data(cache, split_l, 2026 + lab_idx, "cv", train_cap=64)
        for p in ("train", "val_es", "cal_cp", "outer_cell"):
            data_l[p].tab(False)
        ts_l = masked_location_scale(data_l["train"].y, data_l["train"].mask)[1]

        out["lolo_seed42"][lab] = {}
        for base in ("LGBM_LocalDiff", "XGB_LocalDiff"):
            anchor = fit_stage4(base, data_l["train"], data_l["val_es"], None, mode="cv", seed=42, tree_rounds=1200)
            nll_tree = fit_stage4(base + "_NLLTreeScale", data_l["train"], data_l["val_es"], None, mode="cv", seed=42, tree_rounds=1200, anchor=anchor)
            mlp_nll = fit_stage4(base + "_NeuralScale", data_l["train"], data_l["val_es"], None, mode="cv", seed=42, anchor=anchor)
            for mname, fitted in ((base + "_NLLTreeScale", nll_tree), (base + "_NeuralScale", mlp_nll)):
                val_mu, val_sig = fitted.predict(data_l["val_es"])
                cal_mu, cal_sig = fitted.predict(data_l["cal_cp"])
                tst_mu, tst_sig = fitted.predict(data_l["outer_cell"])
                val_p = _panel(_make_panel_dict(data_l["val_es"], val_mu, val_sig, "cell"))
                cal_p = _panel(_make_panel_dict(data_l["cal_cp"], cal_mu, cal_sig, "cell"))
                tst_p = _panel(_make_panel_dict(data_l["outer_cell"], tst_mu, tst_sig, "cell"))
                out["lolo_seed42"][lab][mname] = _recal_curve(
                    val_p, cal_p, tst_p, ts_l, n_cal_grid=(9, 12, 20, 30, 39), n_splits=100, seed=2026 + lab_idx
                )
            del anchor, nll_tree, mlp_nll
        del data_l
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Exp2] Finished LOLO {lab} (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)

    out["elapsed_seconds"] = float(time.perf_counter() - t0)
    atomic_json(part_path, _clean(out))
    print(f"[Exp2] DONE in {out['elapsed_seconds']:.1f}s", flush=True)
    return _clean(out)


# ---------------------------------------------------------------------------
# Module 3: Covariate-Only OOD Detection vs Registry-Only Abstention
# ---------------------------------------------------------------------------

def run_exp3(cache, ext_cache):
    part_path = PARTS_DIR / "part3_covariate_ood.json"
    if part_path.exists():
        print("[Exp3] Loaded cached part3_covariate_ood.json", flush=True)
        return read_json(part_path)

    print("[Exp3] Running Covariate-Only OOD Detection (Mahalanobis + 10-NN) & Risk-Coverage Curves...", flush=True)
    t0 = time.perf_counter()

    # Load CV Fold 2 & Group Fold 2 data
    split_cv = cfg.get_four_way_split(cache, 2, "cv")
    data_cv = build_fold_data(cache, split_cv, 2026 + 2, "cv", train_cap=64)
    ts_cv = masked_location_scale(data_cv["train"].y, data_cv["train"].mask)[1]

    split_gp = cfg.get_four_way_split(cache, 2, "group")
    data_gp = build_fold_data(cache, split_gp, 2026 + 2, "group", train_cap=64)
    ts_gp = masked_location_scale(data_gp["train"].y, data_gp["train"].mask)[1]

    ext_parts = external_panels(ext_cache, 2026)

    def fit_ood_detectors(x_train_raw):
        mean = x_train_raw.mean(axis=0)
        std = x_train_raw.std(axis=0)
        std = np.where(std > 1e-7, std, 1.0)
        x_tr = (x_train_raw - mean) / std
        lw = LedoitWolf().fit(x_tr)
        # Subsample at most 8,000 train rows deterministically for fast kNN
        rng = np.random.default_rng(2026)
        sub_ix = rng.choice(len(x_tr), size=min(8000, len(x_tr)), replace=False)
        knn = NearestNeighbors(n_neighbors=10, metric="euclidean", n_jobs=6).fit(x_tr[sub_ix])

        def score(x_raw):
            xz = (x_raw - mean) / std
            mahal = np.sqrt(np.maximum(lw.mahalanobis(xz), 0.0))
            dists, _ = knn.kneighbors(xz)
            knn_d = dists.mean(axis=1)
            return mahal, knn_d

        return score, float(lw.shrinkage_)

    # 1. CV Fold 2 detectors -> ID vs External cohorts
    score_cv, lw_shrink_cv = fit_ood_detectors(data_cv["train"].tab(False))
    id_mahal_cv, id_knn_cv = score_cv(data_cv["outer_cell"].tab(False))
    cal_mahal_cv, cal_knn_cv = score_cv(data_cv["cal_cp"].tab(False))

    # Threshold calibrated strictly on cal_cp to retain 95% of ID calibration anchors
    tau_mahal_95 = float(np.quantile(cal_mahal_cv, 0.95))
    tau_knn_95 = float(np.quantile(cal_knn_cv, 0.95))

    def ood_metrics(id_s, ood_s, tau95):
        y_true = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
        y_score = np.r_[id_s, ood_s]
        auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))
        id_accept = float(np.mean(id_s <= tau95))
        ood_reject = float(np.mean(ood_s > tau95))
        return dict(
            auroc=auroc,
            auprc=auprc,
            id_accept_at_cal95=id_accept,
            ood_reject_at_cal95=ood_reject,
            id_median=float(np.median(id_s)),
            ood_median=float(np.median(ood_s)),
        )

    ext_eval = {}
    for cohort in ("MICH", "XJTU_FullDOD", "XJTU_Satellite", "EXTERNAL_POOLED"):
        p_ext = ext_parts[f"external/{cohort}/outer_cell"]
        m_ext, k_ext = score_cv(p_ext.tab(False))
        ext_eval[cohort] = dict(
            n_cells=len(p_ext),
            mahalanobis=ood_metrics(id_mahal_cv, m_ext, tau_mahal_95),
            knn10=ood_metrics(id_knn_cv, k_ext, tau_knn_95),
        )

    # 2. Group Fold 2 detectors -> Registered intra-lab unseen protocol shift!
    score_gp, lw_shrink_gp = fit_ood_detectors(data_gp["train"].tab(False))
    # Compare unseen protocol test windows (outer_group & all_windows) against cal_cp & CV ID
    gp_cal_m, gp_cal_k = score_gp(data_gp["cal_cp"].tab(False))
    gp_tst_m, gp_tst_k = score_gp(data_gp["outer_group"].tab(False))
    gp_all_m, gp_all_k = score_gp(data_gp["outer_test"].tab(False))
    tau_gp_m95 = float(np.quantile(gp_cal_m, 0.95))
    tau_gp_k95 = float(np.quantile(gp_cal_k, 0.95))

    # Also evaluate discrimination of SNL unseen protocols vs non-SNL seen/unseen protocols
    snl_mask_all = data_gp["outer_test"].labs == "SNL"
    intra_lab_snl = dict(
        mahalanobis=ood_metrics(gp_all_m[~snl_mask_all], gp_all_m[snl_mask_all], tau_gp_m95),
        knn10=ood_metrics(gp_all_k[~snl_mask_all], gp_all_k[snl_mask_all], tau_gp_k95),
    )

    # Risk-Coverage curve on pooled (CV ID + External Pooled) & on Group unseen protocols
    def risk_coverage(model_name, mode_name, data_obj, ts, extra_parts=None):
        folder = ROOT / "xai_artifacts_f2_s42" / mode_name / model_name
        dev = "cuda:0" if model_name.endswith("_NeuralScale") or model_name == "GatedDeltaNet_LocalDiff" else "cpu"
        fitted = load_model(folder, device=dev, threads=6)
        scope = "group" if mode_name == "group" else "cell"
        val_p = _panel(_make_panel_dict(data_obj["val_es"], *fitted.predict(data_obj["val_es"]), scope))
        cal_p = _panel(_make_panel_dict(data_obj["cal_cp"], *fitted.predict(data_obj["cal_cp"]), scope))
        cuw = UnitWeightedCopulaMTCP(0.10).fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])
        cuw.calibrate(cal_p["residual"], unit_ids=cal_p["unit_ids"], mask=cal_p["mask"])

        if extra_parts is not None:
            # Combine CV ID outer_cell + External Pooled outer_cell (unregistered mixed stream)
            p_id = data_obj["outer_cell"]
            p_ex = extra_parts["external/EXTERNAL_POOLED/outer_cell"]
            mu_id, sig_id = fitted.predict(p_id)
            mu_ex, sig_ex = fitted.predict(p_ex)
            y = np.vstack([p_id.y, p_ex.y])
            mask = np.vstack([p_id.mask, p_ex.mask]).astype(bool)
            mu = np.vstack([mu_id, mu_ex])
            sig = np.vstack([sig_id, sig_ex])
            labs = np.r_[p_id.labs, p_ex.labs]
            cells = np.r_[p_id.cell_ids, p_ex.cell_ids]
            m_id, k_id = score_cv(p_id.tab(False))
            m_ex, k_ex = score_cv(p_ex.tab(False))
            ood_m, ood_k = np.r_[m_id, m_ex], np.r_[k_id, k_ex]
            is_reg = np.r_[np.ones(len(p_id), dtype=bool), np.zeros(len(p_ex), dtype=bool)]
            tau_m, tau_k = tau_mahal_95, tau_knn_95
        else:
            p_t = data_obj["outer_test"]
            mu, sig = fitted.predict(p_t)
            y, mask = p_t.y, p_t.mask.astype(bool)
            labs, cells = p_t.labs, p_t.cell_ids
            ood_m, ood_k = gp_all_m, gp_all_k
            is_reg = np.ones(len(p_t), dtype=bool)
            tau_m, tau_k = tau_gp_m95, tau_gp_k95

        lo, hi = cuw.intervals(mu, sig, labs=None)
        inside = (lo <= y) & (y <= hi)
        covered = np.all(~mask | inside, axis=1)
        panel_all = _panel(dict(y=y, mu=mu, sigma=sig, mask=mask, cell_ids=cells, unit_ids=cells, labs=labs))

        def eval_subset(keep_mask):
            n_acc = int(keep_mask.sum())
            if n_acc == 0:
                return dict(accept_rate=0.0, n_accepted=0, Observed_Joint_PICP90=None, Joint_PICP90=None, W90=None, Norm4=None)
            reg = _region_summary(panel_all, lo, hi, covered, ts, np.flatnonzero(keep_mask), 0.10)
            err = np.where(mask[keep_mask], mu[keep_mask] - y[keep_mask], 0.0)
            cnt = mask[keep_mask].sum(axis=0)
            rmse = np.sqrt((err ** 2).sum(axis=0) / np.maximum(cnt, 1))
            norm4 = float(np.sqrt(np.mean((rmse / ts) ** 2)))
            return dict(
                accept_rate=float(n_acc / len(y)),
                n_accepted=n_acc,
                Observed_Joint_PICP90=reg["Observed_Joint_PICP90"],
                Joint_PICP90=reg["Joint_PICP90"],
                W90=reg["Joint_Winkler90"],
                Geo_MPIW90=reg["Geo_MPIW90"],
                Norm4=norm4,
            )

        curve_m = {}
        for q_keep in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            thr = np.quantile(ood_m, q_keep)
            curve_m[f"keep_{int(q_keep*100)}pct"] = eval_subset(ood_m <= thr)
        curve_k = {}
        for q_keep in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            thr = np.quantile(ood_k, q_keep)
            curve_k[f"keep_{int(q_keep*100)}pct"] = eval_subset(ood_k <= thr)

        gates = dict(
            no_gate=eval_subset(np.ones(len(y), dtype=bool)),
            registry_only=eval_subset(is_reg),
            mahalanobis_cal95=eval_subset(ood_m <= tau_m),
            knn10_cal95=eval_subset(ood_k <= tau_k),
            hybrid_registry_plus_mahal95=eval_subset(is_reg & (ood_m <= tau_m)),
            hybrid_registry_plus_knn95=eval_subset(is_reg & (ood_k <= tau_k)),
        )
        del fitted
        return dict(gates=gates, mahalanobis_curve=curve_m, knn10_curve=curve_k)

    rc_mixed = {}
    rc_group = {}
    for mname in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "GatedDeltaNet_LocalDiff"):
        rc_mixed[mname] = risk_coverage(mname, "cv", data_cv, ts_cv, extra_parts=ext_parts)
        rc_group[mname] = risk_coverage(mname, "group", data_gp, ts_gp, extra_parts=None)

    # E61 check: Spearman correlation between OOD distance & Neural/NLLTree scale ratio on Group Fold 2 all_windows
    e61_corr = {}
    for base in ("LGBM_LocalDiff", "XGB_LocalDiff"):
        f_nll = load_model(ROOT / "xai_artifacts_f2_s42" / "group" / (base + "_NLLTreeScale"), device="cpu", threads=6)
        f_ns = load_model(ROOT / "xai_artifacts_f2_s42" / "group" / (base + "_NeuralScale"), device="cuda:0", threads=6)
        _, s_nll = f_nll.predict(data_gp["outer_test"])
        _, s_ns = f_ns.predict(data_gp["outer_test"])
        ratio = s_ns / s_nll
        e61_corr[base] = {}
        for j, tname in enumerate(("SOH_Q", "SOH_E", "dSOH_50", "log1p_RUL")):
            rho_m, p_m = spearmanr(gp_all_m, ratio[:, j])
            rho_k, p_k = spearmanr(gp_all_k, ratio[:, j])
            e61_corr[base][tname] = dict(
                spearman_mahal=float(rho_m), p_mahal=float(p_m),
                spearman_knn10=float(rho_k), p_knn10=float(p_k),
                snl_median_ratio=float(np.median(ratio[snl_mask_all, j])),
                non_snl_median_ratio=float(np.median(ratio[~snl_mask_all, j])),
            )
        del f_nll, f_ns

    out = dict(
        ledoit_wolf_shrinkage=dict(cv_fold2=lw_shrink_cv, group_fold2=lw_shrink_gp),
        cal95_thresholds=dict(cv_mahal=tau_mahal_95, cv_knn10=tau_knn_95, group_mahal=tau_gp_m95, group_knn10=tau_gp_k95),
        external_ood_detection=ext_eval,
        intra_lab_group_snl_detection=intra_lab_snl,
        risk_coverage_mixed_id_plus_external=rc_mixed,
        risk_coverage_registered_group_shift=rc_group,
        e61_ood_distance_vs_scale_ratio=e61_corr,
        elapsed_seconds=float(time.perf_counter() - t0),
    )
    atomic_json(part_path, _clean(out))
    print(f"[Exp3] DONE in {out['elapsed_seconds']:.1f}s", flush=True)
    return _clean(out)


# ---------------------------------------------------------------------------
# Module 4: Stronger SOH_E Proxies, BOL-Energy Comparison & Screening Rule
# ---------------------------------------------------------------------------

def run_exp4(cache, ext_cache):
    part_path = PARTS_DIR / "part4_energy_and_decision.json"
    if part_path.exists():
        print("[Exp4] Loaded cached part4_energy_and_decision.json", flush=True)
        return read_json(part_path)

    print("[Exp4] Running Stronger SOH_E Proxies, BOL-Energy Reference & Maintenance Screening Rule...", flush=True)
    t0 = time.perf_counter()

    # Part A: Stronger conditional-oracle SOH_E proxies on CV Fold 2 & Group Fold 2
    proxies_out = {}
    for mode in ("cv", "group"):
        split = cfg.get_four_way_split(cache, 2, mode)
        data = build_fold_data(cache, split, 2026 + 2, mode, train_cap=64)
        tr_tab = data["train"].tab(False)
        te_tab = data["outer_test"].tab(False)
        y_tr, y_te = data["train"].y, data["outer_test"].y

        # Columns in 76-dim tab: mean of 8 channels are 0..7:
        # 0:v_dch, 1:v_chg, 2:dv_dch, 3:dv_chg, 4:i_dch, 5:i_chg, 6:t_norm, 7:m_t
        # static are 72..75: log_Q_nom, V_min, V_max, W/20
        # 1. OracleQ + Lab Median offset
        lab_med = {}
        for lab in np.unique(data["train"].labs):
            m = data["train"].labs == lab
            lab_med[lab] = float(np.median(y_tr[m, 1] - y_tr[m, 0]))
        pred_med = np.array([y_te[i, 0] + lab_med[data["outer_test"].labs[i]] for i in range(len(y_te))])

        # 2. OracleQ + Ridge(SOH_Q, static) — zero voltage curve inputs
        x_r_tr = np.column_stack([y_tr[:, 0], tr_tab[:, 72:76]])
        x_r_te = np.column_stack([y_te[:, 0], te_tab[:, 72:76]])
        ridge = Ridge(alpha=1.0).fit(x_r_tr, y_tr[:, 1])
        pred_ridge = ridge.predict(x_r_te)

        # 3. OracleQ + GBDT(SOH_Q, currents, temp, mask, static) — true Q + operating conditions, NO voltage curves!
        op_cols = [4, 5, 6, 7, 72, 73, 74, 75]
        x_g_tr = np.column_stack([y_tr[:, 0], tr_tab[:, op_cols]])
        x_g_te = np.column_stack([y_te[:, 0], te_tab[:, op_cols]])
        gbdt_op = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=6, verbose=-1
        ).fit(x_g_tr, y_tr[:, 1])
        pred_gbdt_op = gbdt_op.predict(x_g_te)

        # Compare against blind learned models (zero SOH_Q input!)
        f_lgb = load_model(ROOT / "xai_artifacts_f2_s42" / mode / "LGBM_LocalDiff_NLLTreeScale", device="cpu", threads=6)
        f_gdn = load_model(ROOT / "xai_artifacts_f2_s42" / mode / "GatedDeltaNet_LocalDiff", device="cuda:0", threads=6)
        mu_lgb, _ = f_lgb.predict(data["outer_test"])
        mu_gdn, _ = f_gdn.predict(data["outer_test"])

        def err_stats(pred, truth):
            diff = pred - truth
            return dict(
                RMSE_pp=float(np.sqrt(np.mean(diff ** 2)) * 100.0),
                MAE_pp=float(np.mean(np.abs(diff)) * 100.0),
                R2=float(1.0 - np.sum(diff ** 2) / np.sum((truth - truth.mean()) ** 2)),
            )

        proxies_out[mode] = dict(
            n_windows=len(y_te),
            OracleQ_LabMedian=err_stats(pred_med, y_te[:, 1]),
            OracleQ_Ridge_Nameplate=err_stats(pred_ridge, y_te[:, 1]),
            OracleQ_GBDT_Operating_NoVoltage=err_stats(pred_gbdt_op, y_te[:, 1]),
            Blind_LGBM_LocalDiff=err_stats(mu_lgb[:, 1], y_te[:, 1]),
            Blind_GatedDeltaNet_LocalDiff=err_stats(mu_gdn[:, 1], y_te[:, 1]),
        )
        del f_lgb, f_gdn, data
        gc.collect()

    # Part B: Evaluation-only comparison of SOH_E^mid vs true BOL-normalized energy SOH (E_dch / E_dch,BOL)
    bol_cmp = {}
    for tag, cobj in (("internal", cache), ("external", ext_cache)):
        offs = cobj["cell_offsets"]
        labs = cobj["labs"]
        y = cobj["Y"]
        elig = cobj["eligible_w5"]
        for lab in np.unique(labs):
            soh_e_mid_all, soh_e_bol_all, soh_q_bol_all, v_ratio_all = [], [], [], []
            for ci in np.flatnonzero((labs == lab) & elig):
                a, b = offs[ci], offs[ci + 1]
                yc = y[a:b]
                if len(yc) < 5:
                    continue
                # First retained cycle (earliest cycle) as evaluation-only BOL proxy
                q0, e0 = float(yc[0, 0]), float(yc[0, 1])
                if q0 <= 0 or e0 <= 0:
                    continue
                soh_e_mid_all.append(yc[:, 1])
                soh_e_bol_all.append(yc[:, 1] / e0)
                soh_q_bol_all.append(yc[:, 0] / q0)
                v_ratio_all.append(yc[:, 1] / np.maximum(yc[:, 0], 1e-6))
            em = np.concatenate(soh_e_mid_all)
            eb = np.concatenate(soh_e_bol_all)
            qb = np.concatenate(soh_q_bol_all)
            vr = np.concatenate(v_ratio_all)
            r_pearson = float(np.corrcoef(em, eb)[0, 1])
            rho_spear = float(spearmanr(em, eb).statistic)
            bol_cmp[str(lab)] = dict(
                n_cycles=int(len(em)),
                pearson_SOHEmid_vs_SOHEbol=r_pearson,
                spearman_SOHEmid_vs_SOHEbol=rho_spear,
                mean_SOHEmid_minus_SOHEbol_pp=float(np.mean(em - eb) * 100.0),
                mean_Vbar_over_Vmid=float(np.mean(vr)),
                sd_Vbar_over_Vmid=float(np.std(vr)),
                p95_abs_SOHEbol_minus_SOHQbol_pp=float(np.quantile(np.abs(eb - qb), 0.95) * 100.0),
            )

    # Part C: Concrete Maintenance / Second-Life Screening Decision Rule (E63)
    # Hazardous cell: true SOH_Q < q_thr OR SOH_E^mid < e_thr OR RUL < rul_thr
    # Auto-pass healthy iff lower bounds clear all 3 AND gate accepts; else manual bench inspection.
    split_cv = cfg.get_four_way_split(cache, 2, "cv")
    data_cv = build_fold_data(cache, split_cv, 2026 + 2, "cv", train_cap=64)
    ts_cv = masked_location_scale(data_cv["train"].y, data_cv["train"].mask)[1]
    split_gp = cfg.get_four_way_split(cache, 2, "group")
    data_gp = build_fold_data(cache, split_gp, 2026 + 2, "group", train_cap=64)
    ts_gp = masked_location_scale(data_gp["train"].y, data_gp["train"].mask)[1]
    ext_parts = external_panels(ext_cache, 2026)

    # Fit Mahalanobis OOD gate on CV Fold 2 train (same as Exp3)
    tr_x = data_cv["train"].tab(False)
    tr_m, tr_s = tr_x.mean(0), np.where(tr_x.std(0) > 1e-7, tr_x.std(0), 1.0)
    lw_cv = LedoitWolf().fit((tr_x - tr_m) / tr_s)
    tau_m95 = float(np.quantile(np.sqrt(np.maximum(lw_cv.mahalanobis((data_cv["cal_cp"].tab(False) - tr_m) / tr_s), 0.0)), 0.95))

    def eval_screening(y_true, lo_pred, accept_mask, *, q_thr, e_thr, rul_thr):
        rul_true = np.expm1(y_true[:, 3])
        is_haz = (y_true[:, 0] < q_thr) | (y_true[:, 1] < e_thr) | (rul_true < rul_thr)
        is_hlth = ~is_haz
        rul_lo = np.expm1(np.maximum(lo_pred[:, 3], 0.0))
        auto_pass = accept_mask & np.isfinite(lo_pred[:, 0]) & np.isfinite(lo_pred[:, 1]) & np.isfinite(lo_pred[:, 3]) & (
            (lo_pred[:, 0] >= q_thr) & (lo_pred[:, 1] >= e_thr) & (rul_lo >= rul_thr)
        )
        fa = int(np.sum(auto_pass & is_haz))
        fr = int(np.sum((~auto_pass) & is_hlth))
        n_haz = int(is_haz.sum())
        n_hlth = int(is_hlth.sum())
        n_tot = len(y_true)
        return dict(
            n_total=n_tot,
            n_hazardous=n_haz,
            n_healthy=n_hlth,
            auto_pass_rate=float(auto_pass.mean()),
            inspection_rate=float((~auto_pass).mean()),
            false_accept_count=fa,
            false_reject_count=fr,
            FAR_of_hazardous=float(fa / n_haz) if n_haz else 0.0,
            FRR_of_healthy=float(fr / n_hlth) if n_hlth else 0.0,
            cost_ratio_5=float((5.0 * fa + fr) / n_tot),
            cost_ratio_10=float((10.0 * fa + fr) / n_tot),
            cost_ratio_20=float((20.0 * fa + fr) / n_tot),
        )

    decision_out = {}
    scenarios = (
        ("standard_85_150", 0.85, 0.85, 150.0),
        ("strict_88_200", 0.88, 0.88, 200.0),
    )

    for reg_tag, mode_name, data_obj, model_name, eval_kind in (
        ("CV_ID", "cv", data_cv, "LGBM_LocalDiff_NLLTreeScale", "internal"),
        ("Group_ProtocolShift", "group", data_gp, "LGBM_LocalDiff_NeuralScale", "internal"),
        ("Mixed_ID_plus_External", "cv", data_cv, "LGBM_LocalDiff_NeuralScale", "mixed"),
    ):
        scope = "group" if mode_name == "group" else "cell"
        dev = "cuda:0" if model_name.endswith("_NeuralScale") else "cpu"
        fitted = load_model(ROOT / "xai_artifacts_f2_s42" / mode_name / model_name, device=dev, threads=6)
        val_p = _panel(_make_panel_dict(data_obj["val_es"], *fitted.predict(data_obj["val_es"]), scope))
        cal_p = _panel(_make_panel_dict(data_obj["cal_cp"], *fitted.predict(data_obj["cal_cp"]), scope))

        cals = {
            "Marginal": MarginalCP(0.10),
            "Bonferroni": BonferroniCP(0.10),
            "Copula_Global": CopulaMTCP(0.10),
            "Copula_UnitWeighted": UnitWeightedCopulaMTCP(0.10),
        }
        for est in cals.values():
            est.fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])
            est.calibrate(cal_p["residual"], unit_ids=cal_p["unit_ids"], mask=cal_p["mask"])

        if eval_kind == "internal":
            part_t = data_obj["outer_group" if mode_name == "group" else "outer_cell"]
            mu, sig = fitted.predict(part_t)
            y_t = part_t.y
            is_reg = np.ones(len(y_t), dtype=bool)
            ood_m = np.sqrt(np.maximum(lw_cv.mahalanobis((part_t.tab(False) - tr_m) / tr_s), 0.0))
        else:
            p1 = data_obj["outer_cell"]
            p2 = ext_parts["external/EXTERNAL_POOLED/outer_cell"]
            mu1, s1 = fitted.predict(p1)
            mu2, s2 = fitted.predict(p2)
            mu, sig = np.vstack([mu1, mu2]), np.vstack([s1, s2])
            y_t = np.vstack([p1.y, p2.y])
            is_reg = np.r_[np.ones(len(p1), dtype=bool), np.zeros(len(p2), dtype=bool)]
            x_cat = np.vstack([p1.tab(False), p2.tab(False)])
            ood_m = np.sqrt(np.maximum(lw_cv.mahalanobis((x_cat - tr_m) / tr_s), 0.0))

        decision_out[reg_tag] = {"model": model_name}
        for sc_name, q_t, e_t, r_t in scenarios:
            policies = {}
            all_acc = np.ones(len(y_t), dtype=bool)
            policies["Point_Only"] = eval_screening(y_t, mu, all_acc, q_thr=q_t, e_thr=e_t, rul_thr=r_t)
            for cname, est in cals.items():
                lo, _ = est.intervals(mu, sig, labs=None)
                policies[cname] = eval_screening(y_t, lo, all_acc, q_thr=q_t, e_thr=e_t, rul_thr=r_t)
            lo_cuw, _ = cals["Copula_UnitWeighted"].intervals(mu, sig, labs=None)
            policies["Registry_plus_CUW"] = eval_screening(y_t, lo_cuw, is_reg, q_thr=q_t, e_thr=e_t, rul_thr=r_t)
            policies["Hybrid_Registry_OOD_plus_CUW"] = eval_screening(
                y_t, lo_cuw, is_reg & (ood_m <= tau_m95), q_thr=q_t, e_thr=e_t, rul_thr=r_t
            )
            decision_out[reg_tag][sc_name] = policies
        del fitted

    out = dict(
        stronger_soh_e_proxies=proxies_out,
        soh_e_mid_vs_bol_energy=bol_cmp,
        maintenance_screening_decision=decision_out,
        elapsed_seconds=float(time.perf_counter() - t0),
    )
    atomic_json(part_path, _clean(out))
    print(f"[Exp4] DONE in {out['elapsed_seconds']:.1f}s", flush=True)
    return _clean(out)


# ---------------------------------------------------------------------------
# Module 5: Life-Stage Stratification, SNL Nameplate Sensitivity, Raw q_min
#           Audit (E04), Nameplate Ablation (E13), & E2E CPU Latency Breakdown
# ---------------------------------------------------------------------------

@njit
def _scan_qmin_in_cycle(v, i, qd, t, qnom):
    """Exact mirror of _discharge_label returning (best_qmin, best_qmax, best_span)."""
    best_span, best_qmin, best_qmax = -1.0, 0.0, 0.0
    in_epoch, saw_charge = False, False
    seg_qmin, seg_qmax = 0.0, 0.0
    chg_thresh = 0.01 * qnom
    for j in range(len(v)):
        if np.isfinite(i[j]) and i[j] > chg_thresh:
            if in_epoch:
                saw_charge = True
            continue
        if not (i[j] < 0.0 and np.isfinite(qd[j]) and qd[j] >= 0.0 and 0.2 < v[j] < 6.0 and np.isfinite(t[j])):
            continue
        if in_epoch and saw_charge:
            saw_charge = False
            if qd[j] < seg_qmax:
                span = seg_qmax - seg_qmin
                if span > best_span or (span == best_span and seg_qmax > best_qmax):
                    best_span, best_qmin, best_qmax = span, seg_qmin, seg_qmax
                in_epoch = False
        if not in_epoch:
            in_epoch = True
            saw_charge = False
            seg_qmin = qd[j]
            seg_qmax = qd[j]
            continue
        if qd[j] > seg_qmax:
            seg_qmax = qd[j]
    if in_epoch:
        span = seg_qmax - seg_qmin
        if span > best_span or (span == best_span and seg_qmax > best_qmax):
            best_span, best_qmin, best_qmax = span, seg_qmin, seg_qmax
    return best_qmin, best_qmax, best_span


def run_exp5(cache):
    part_path = PARTS_DIR / "part5_diagnostics_and_latency.json"
    if part_path.exists():
        print("[Exp5] Loaded cached part5_diagnostics_and_latency.json", flush=True)
        return read_json(part_path)

    print("[Exp5] Running Life-Stage Stratification, SNL Nameplate Sensitivity, E04 q_min Audit, E13 Nameplate Ablation & E2E Latency...", flush=True)
    t0 = time.perf_counter()

    # 5A: Life-stage & M_vel stratification + per-cell trajectory any-miss rate (Fold 2 CV & Group)
    lifestage_out = {}
    for mode in ("cv", "group"):
        scope = "group" if mode == "group" else "cell"
        split = cfg.get_four_way_split(cache, 2, mode)
        data = build_fold_data(cache, split, 2026 + 2, mode, train_cap=64)
        ts = masked_location_scale(data["train"].y, data["train"].mask)[1]
        lifestage_out[mode] = {}
        for mname in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "GatedDeltaNet_LocalDiff"):
            dev = "cuda:0" if mname in ("LGBM_LocalDiff_NeuralScale", "GatedDeltaNet_LocalDiff") else "cpu"
            fitted = load_model(ROOT / "xai_artifacts_f2_s42" / mode / mname, device=dev, threads=6)
            val_p = _panel(_make_panel_dict(data["val_es"], *fitted.predict(data["val_es"]), scope))
            cal_p = _panel(_make_panel_dict(data["cal_cp"], *fitted.predict(data["cal_cp"]), scope))
            all_p = _panel(_make_panel_dict(data["outer_test"], *fitted.predict(data["outer_test"]), scope))

            cuw = UnitWeightedCopulaMTCP(0.10).fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])
            cuw.calibrate(cal_p["residual"], unit_ids=cal_p["unit_ids"], mask=cal_p["mask"])
            lo, hi = cuw.intervals(all_p["mu"], all_p["sigma"], labs=None)
            inside = (lo <= all_p["y"]) & (all_p["y"] <= hi)
            covered = np.all(~all_p["mask"] | inside, axis=1)

            q = all_p["y"][:, 0]
            mvel = all_p["mask"][:, 2]
            strata = {
                "Early_SOH_gt_95": q > 0.95,
                "Mid_SOH_85_to_95": (q >= 0.85) & (q <= 0.95),
                "Late_SOH_lt_85": q < 0.85,
                "M_vel_1_complete": mvel,
                "M_vel_0_near_EOL_or_missing": ~mvel,
            }
            st_out = {}
            for sname, smask in strata.items():
                idx = np.flatnonzero(smask)
                if len(idx) == 0:
                    st_out[sname] = None
                    continue
                reg = _region_summary(all_p, lo, hi, covered, ts, idx, 0.10)
                err = np.where(all_p["mask"][idx], all_p["mu"][idx] - all_p["y"][idx], 0.0)
                cnt = all_p["mask"][idx].sum(0)
                rmse = np.sqrt((err ** 2).sum(0) / np.maximum(cnt, 1))
                live_dim = cnt > 0
                norm_active = float(np.sqrt(np.mean((rmse[live_dim] / ts[live_dim]) ** 2)))
                st_out[sname] = dict(
                    n_windows=int(len(idx)),
                    Observed_Joint_PICP90=reg["Observed_Joint_PICP90"],
                    Joint_PICP90=reg["Joint_PICP90"],
                    W90=reg["Joint_Winkler90"],
                    Geo_MPIW90=reg["Geo_MPIW90"],
                    Norm_Active_RMSE=norm_active,
                )

            # Trajectory-level per-cell any-miss rate across all non-overlapping windows of a cell (E32)
            uniq_cells = np.unique(all_p["cell_ids"])
            any_miss = []
            win_counts = []
            cell_cov_rates = []
            for cid in uniq_cells:
                cm = all_p["cell_ids"] == cid
                any_miss.append(bool(np.any(~covered[cm])))
                win_counts.append(int(cm.sum()))
                cell_cov_rates.append(float(covered[cm].mean()))
            st_out["trajectory_all_windows_summary"] = dict(
                n_cells=int(len(uniq_cells)),
                median_windows_per_cell=float(np.median(win_counts)),
                mean_per_cell_pointwise_coverage=float(np.mean(cell_cov_rates)),
                per_cell_any_miss_rate=float(np.mean(any_miss)),
                per_cell_simultaneous_all_covered_rate=float(1.0 - np.mean(any_miss)),
            )
            lifestage_out[mode][mname] = st_out
            del fitted
        del data
        gc.collect()

    # 5B: SNL 15C manufacturer nameplate sensitivity (3.00/3.20 vs 2.70/2.88 Ah) on Group Fold 2
    split_gp = cfg.get_four_way_split(cache, 2, "group")
    data_gp = build_fold_data(cache, split_gp, 2026 + 2, "group", train_cap=64)
    ts_gp = masked_location_scale(data_gp["train"].y, data_gp["train"].mask)[1]
    snl_part = data_gp["outer_test"]
    snl_idx = np.flatnonzero(snl_part.labs == "SNL")
    snl_tab_orig = snl_part.tab(False)[snl_idx].copy()
    snl_tab_mfr = snl_tab_orig.copy()
    n_snl_15c_win = 0
    for k, row_i in enumerate(snl_idx):
        cid = str(snl_part.cell_ids[row_i])
        if "_15C_" in cid:
            if "NMC" in cid:
                snl_tab_mfr[k, 72] = math.log(3.0)
                n_snl_15c_win += 1
            elif "NCA" in cid:
                snl_tab_mfr[k, 72] = math.log(3.2)
                n_snl_15c_win += 1

    snl_sens = {"n_snl_test_windows": int(len(snl_idx)), "n_snl_15c_test_windows_modified": int(n_snl_15c_win)}
    for mname in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale"):
        dev = "cuda:0" if mname.endswith("_NeuralScale") else "cpu"
        fitted = load_model(ROOT / "xai_artifacts_f2_s42" / "group" / mname, device=dev, threads=6)
        val_p = _panel(_make_panel_dict(data_gp["val_es"], *fitted.predict(data_gp["val_es"]), "group"))
        cal_p = _panel(_make_panel_dict(data_gp["cal_cp"], *fitted.predict(data_gp["cal_cp"]), "group"))
        cuw = UnitWeightedCopulaMTCP(0.10).fit(val_p["residual"], unit_ids=val_p["unit_ids"], mask=val_p["mask"])
        cuw.calibrate(cal_p["residual"], unit_ids=cal_p["unit_ids"], mask=cal_p["mask"])

        res_pair = {}
        for label_s, x_tab in (("source_metadata_2p70_2p88", snl_tab_orig), ("manufacturer_3p00_3p20", snl_tab_mfr)):
            mu, sig = fitted.predict_batch(x_tab=x_tab)
            lo, hi = cuw.intervals(mu, sig, labs=None)
            y_s = snl_part.y[snl_idx]
            m_s = snl_part.mask[snl_idx].astype(bool)
            inside = (lo <= y_s) & (y_s <= hi)
            cov = np.all(~m_s | inside, axis=1)
            p_s = _panel(dict(y=y_s, mu=mu, sigma=sig, mask=m_s, cell_ids=snl_part.cell_ids[snl_idx], unit_ids=snl_part.groups[snl_idx], labs=snl_part.labs[snl_idx]))
            reg = _region_summary(p_s, lo, hi, cov, ts_gp, slice(None), 0.10)
            err = np.where(m_s, mu - y_s, 0.0)
            rmse = np.sqrt((err ** 2).sum(0) / np.maximum(m_s.sum(0), 1))
            res_pair[label_s] = dict(
                Norm4=float(np.sqrt(np.mean((rmse / ts_gp) ** 2))),
                SOH_Q_RMSE_pp=float(rmse[0] * 100.0),
                Observed_Joint_PICP90=reg["Observed_Joint_PICP90"],
                Joint_PICP90=reg["Joint_PICP90"],
                W90=reg["Joint_Winkler90"],
            )
        snl_sens[mname] = res_pair
        del fitted

    # 5C: E13 Nameplate Ablation (drop static nameplate cols 72,73,74 -> keep only curves + W/20) on CV & Group Fold 2
    nameplate_ablation = {}
    for mode in ("cv", "group"):
        split = cfg.get_four_way_split(cache, 2, mode)
        data = build_fold_data(cache, split, 2026 + 2, mode, train_cap=64)
        ts = masked_location_scale(data["train"].y, data["train"].mask)[1]
        x_tr, y_tr, m_tr = data["train"].tab(False), data["train"].y, data["train"].mask.astype(bool)
        x_va, y_va, m_va = data["val_es"].tab(False), data["val_es"].y, data["val_es"].mask.astype(bool)
        x_te, y_te, m_te = data["outer_test"].tab(False), data["outer_test"].y, data["outer_test"].mask.astype(bool)
        keep_no_np = [i for i in range(76) if i not in (72, 73, 74)]

        res_m = {}
        for variant_name, cols in (("Full_76_LocalDiff", list(range(76))), ("NoNameplate_73", keep_no_np)):
            rmses = []
            for j in range(4):
                reg_lgb = lgb.LGBMRegressor(
                    objective="huber", alpha=1.0, n_estimators=600, learning_rate=0.05,
                    num_leaves=31, subsample=0.9, colsample_bytree=0.9, random_state=42 + j, n_jobs=6, verbose=-1
                )
                reg_lgb.fit(
                    x_tr[m_tr[:, j]][:, cols], (y_tr[m_tr[:, j], j] - y_tr[m_tr[:, j], j].mean()) / ts[j],
                    eval_set=[(x_va[m_va[:, j]][:, cols], (y_va[m_va[:, j], j] - y_tr[m_tr[:, j], j].mean()) / ts[j])],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                pred_j = reg_lgb.predict(x_te[m_te[:, j]][:, cols]) * ts[j] + y_tr[m_tr[:, j], j].mean()
                rmses.append(float(np.sqrt(np.mean((pred_j - y_te[m_te[:, j], j]) ** 2))))
            norm4 = float(np.sqrt(np.mean((np.array(rmses) / ts) ** 2)))
            res_m[variant_name] = dict(Norm4=norm4, RMSE_native=rmses, SOH_Q_RMSE_pp=rmses[0] * 100.0, SOH_E_RMSE_pp=rmses[1] * 100.0)
        nameplate_ablation[mode] = res_m
        del data

    # 5D: E04 raw q_min != 0 audit across all 8 raw BatteryLife archives (sampled fast scan: 5 cells/lab + ALL SNL & XJTU)
    # Actually let's check ALL 752 cells across all 8 archives - or measure speed on first lab
    qmin_audit = {"by_lab": {}, "total_cycles_checked": 0, "total_qmin_gt_1e3_qnom": 0, "max_qmin_over_qnom": 0.0, "snl_15c_raw_metadata": []}
    raw_ok = cfg.RAW_DIR.exists()
    if raw_ok:
        for lab in (*cfg.LABS, *cfg.EXTERNAL_LABS):
            GUARD.check(f"exp5_qmin_{lab}")
            n_cyc, n_gt_1e3, n_gt_1e2, max_ratio, max_abs_diff = 0, 0, 0, 0.0, 0.0
            n_cells_lab = 0
            for cid, obj, eol in iter_raw_cells(lab):
                n_cells_lab += 1
                static = cfg.resolve_nameplate(lab, cid, obj)
                qnom = static[0]
                if lab == "SNL" and "_15C_" in cid:
                    qmin_audit["snl_15c_raw_metadata"].append(dict(
                        cell_id=cid,
                        raw_nominal_capacity_in_Ah=obj.get("nominal_capacity_in_Ah"),
                        resolved_qnom=float(qnom),
                        min_v=obj.get("min_voltage_limit_in_V"),
                        max_v=obj.get("max_voltage_limit_in_V"),
                    ))
                for cyc in obj["cycle_data"]:
                    num = int(cyc["cycle_number"])
                    if num > eol:
                        continue
                    arr = _arrays(cyc)
                    if arr is None:
                        continue
                    qmin, qmax, span = _scan_qmin_in_cycle(arr[0], arr[1], arr[3], arr[4], qnom)
                    if qmax <= 0:
                        continue
                    n_cyc += 1
                    ratio = qmin / qnom
                    if ratio > 1e-3:
                        n_gt_1e3 += 1
                    if ratio > 1e-2:
                        n_gt_1e2 += 1
                    if ratio > max_ratio:
                        max_ratio = ratio
                    diff = (qmax - span) / qnom
                    if diff > max_abs_diff:
                        max_abs_diff = diff
            qmin_audit["by_lab"][lab] = dict(
                n_cells=n_cells_lab,
                n_cycles_checked=n_cyc,
                n_qmin_gt_0p1pct_qnom=n_gt_1e3,
                frac_qmin_gt_0p1pct_qnom=float(n_gt_1e3 / max(n_cyc, 1)),
                n_qmin_gt_1pct_qnom=n_gt_1e2,
                frac_qmin_gt_1pct_qnom=float(n_gt_1e2 / max(n_cyc, 1)),
                max_qmin_over_qnom=float(max_ratio),
                max_qmax_minus_span_over_qnom=float(max_abs_diff),
            )
            qmin_audit["total_cycles_checked"] += n_cyc
            qmin_audit["total_qmin_gt_1e3_qnom"] += n_gt_1e3
            qmin_audit["max_qmin_over_qnom"] = max(qmin_audit["max_qmin_over_qnom"], float(max_ratio))
            print(f"  [Exp5D] q_min scanned {lab}: {n_cells_lab} cells, {n_cyc} cyc, >0.1%={n_gt_1e3}, max={max_ratio:.5f}", flush=True)
    else:
        qmin_audit["status"] = "RAW_DIR not mounted"

    # 5E: Full End-to-End Single-Thread CPU Pipeline Latency Breakdown (B=1, W=5 & W=20)
    # Measure: (1) raw waveform interp (_base_features + _expand), (2) window_sequences + window_tables,
    # (3) model forward pass, (4) conformal CDF inverse + expm1 + Mahalanobis OOD gate!
    sample_cycles = []
    if raw_ok:
        for cid, obj, eol in iter_raw_cells("MATR"):
            qnom, vlo, vhi = cfg.resolve_nameplate("MATR", cid, obj)
            for cyc in obj["cycle_data"][:40]:
                arr = _arrays(cyc)
                if arr is not None:
                    val_bf, err_bf = _base_features(arr, qnom, vlo, vhi)
                    if val_bf is not None:
                        sample_cycles.append((arr, qnom, vlo, vhi))
                if len(sample_cycles) >= 20:
                    break
            if len(sample_cycles) >= 20:
                break

    # Pre-fit a single CUW calibrator & Mahalanobis gate ONCE outside single-thread timing
    split_cv2 = cfg.get_four_way_split(cache, 2, "cv")
    data_cv2 = build_fold_data(cache, split_cv2, 2026 + 2, "cv", train_cap=64)
    tr_x2 = data_cv2["train"].tab(False)
    tr_m2, tr_s2 = tr_x2.mean(0), np.where(tr_x2.std(0) > 1e-7, tr_x2.std(0), 1.0)
    lw2 = LedoitWolf().fit((tr_x2 - tr_m2) / tr_s2)
    f_cal_ref = load_model(ROOT / "xai_artifacts_f2_s42" / "cv" / "LGBM_LocalDiff_NLLTreeScale", device="cpu", threads=6)
    val_p_ref = _panel(_make_panel_dict(data_cv2["val_es"], *f_cal_ref.predict(data_cv2["val_es"]), "cell"))
    cal_p_ref = _panel(_make_panel_dict(data_cv2["cal_cp"], *f_cal_ref.predict(data_cv2["cal_cp"]), "cell"))
    cuw_ref = UnitWeightedCopulaMTCP(0.10).fit(val_p_ref["residual"], unit_ids=val_p_ref["unit_ids"], mask=val_p_ref["mask"])
    cuw_ref.calibrate(cal_p_ref["residual"], unit_ids=cal_p_ref["unit_ids"], mask=cal_p_ref["mask"])
    del f_cal_ref

    e2e_latency = {}
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        # Warmup numba JIT
        if sample_cycles:
            for arr, qn, vl, vh in sample_cycles[:5]:
                b0, _ = _base_features(arr, qn, vl, vh)
                _expand(b0[0][None], np.array([b0[1]]))

        for W in (5, 20):
            # Stage 1: Raw waveform interpolation + 8-ch expansion for W cycles
            t_interp = []
            if len(sample_cycles) >= W:
                sub_cyc = sample_cycles[:W]
                for _ in range(10):
                    bases, mts = [], []
                    for arr, qn, vl, vh in sub_cyc:
                        b0, _ = _base_features(arr, qn, vl, vh)
                        bases.append(b0[0]); mts.append(b0[1])
                    z8 = _expand(np.asarray(bases), np.asarray(mts))
                for _ in range(60):
                    s = time.perf_counter_ns()
                    bases, mts = [], []
                    for arr, qn, vl, vh in sub_cyc:
                        b0, _ = _base_features(arr, qn, vl, vh)
                        bases.append(b0[0]); mts.append(b0[1])
                    z8 = _expand(np.asarray(bases), np.asarray(mts))
                    t_interp.append((time.perf_counter_ns() - s) / 1e6)
            else:
                z8 = np.zeros((W, 32, 8), dtype=np.float16)

            static_1 = np.array([[math.log(1.1), 2.0, 3.6, W / 20.0]], dtype=np.float32)

            # Stage 2: 12-ch sequence + 76-dim tabular feature extraction
            t_seq, t_tab = [], []
            for _ in range(15):
                x12 = window_sequences(z8[None], False)
                xt76 = window_tables(x12, static_1, False)
            for _ in range(100):
                s = time.perf_counter_ns()
                x12 = window_sequences(z8[None], False)
                t_seq.append((time.perf_counter_ns() - s) / 1e6)
                s2 = time.perf_counter_ns()
                xt76 = window_tables(x12, static_1, False)
                t_tab.append((time.perf_counter_ns() - s2) / 1e6)

            # Stage 3 & 4: Model forward + Conformal/expm1/OOD post-processing
            m_lat = {}
            for mname in ("LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale", "XGB_LocalDiff_NeuralScale", "ResMLP_LocalDiff", "GatedDeltaNet_LocalDiff"):
                fitted = load_model(ROOT / "xai_artifacts_f2_s42" / "cv" / mname, device="cpu", threads=1)
                cuw = cuw_ref

                is_seq = mname == "GatedDeltaNet_LocalDiff"
                t_fwd, t_post = [], []
                for _ in range(15):
                    mu1, sig1 = fitted.predict_batch(x_seq=x12, static=static_1, x_tab=xt76)
                    lo1, hi1 = cuw.intervals(mu1, sig1, labs=None)
                    _ = np.expm1(np.maximum(lo1[:, 3], 0.0))
                    _ = lw2.mahalanobis((xt76 - tr_m2) / tr_s2)
                for _ in range(100):
                    s = time.perf_counter_ns()
                    mu1, sig1 = fitted.predict_batch(x_seq=x12, static=static_1, x_tab=xt76)
                    t_fwd.append((time.perf_counter_ns() - s) / 1e6)
                    sp = time.perf_counter_ns()
                    lo1, hi1 = cuw.intervals(mu1, sig1, labs=None)
                    _ = np.expm1(np.maximum(lo1[:, 3], 0.0))
                    _ = lw2.mahalanobis((xt76 - tr_m2) / tr_s2)
                    t_post.append((time.perf_counter_ns() - sp) / 1e6)

                med_interp = float(np.median(t_interp)) if t_interp else 0.0
                med_feat = float(np.median(t_seq)) if is_seq else float(np.median(t_seq) + np.median(t_tab))
                med_fwd = float(np.median(t_fwd))
                med_post = float(np.median(t_post))
                m_lat[mname] = dict(
                    interp_median_ms=med_interp,
                    feature_prep_median_ms=med_feat,
                    model_forward_median_ms=med_fwd,
                    model_forward_p95_ms=float(np.quantile(t_fwd, 0.95)),
                    post_conformal_ood_median_ms=med_post,
                    total_e2e_median_ms=med_interp + med_feat + med_fwd + med_post,
                )
                del fitted

            e2e_latency[f"W{W}_B1_cpu_1thread"] = dict(
                interp_median_ms=float(np.median(t_interp)) if t_interp else None,
                interp_p95_ms=float(np.quantile(t_interp, 0.95)) if t_interp else None,
                seq12_median_ms=float(np.median(t_seq)),
                tab76_median_ms=float(np.median(t_tab)),
                models=m_lat,
            )

    env_meta = dict(
        os=platform.platform(),
        cpu=platform.processor(),
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=psutil.cpu_count(logical=True),
        ram_gb=round(psutil.virtual_memory().total / 1e9, 2),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else None,
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        lightgbm=lgb.__version__,
        xgboost=xgb.__version__,
    )

    out = dict(
        environment=env_meta,
        lifestage_and_mvel_stratification=lifestage_out,
        snl_nameplate_sensitivity=snl_sens,
        nameplate_proxy_ablation=nameplate_ablation,
        e04_raw_qmin_audit=qmin_audit,
        e55_e2e_single_thread_cpu_latency=e2e_latency,
        elapsed_seconds=float(time.perf_counter() - t0),
    )
    atomic_json(part_path, _clean(out))
    print(f"[Exp5] DONE in {out['elapsed_seconds']:.1f}s", flush=True)
    return _clean(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", default="1,2,3,4,5", help="Comma-separated module IDs to run")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached part JSON exists")
    args = parser.parse_args()

    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    selected = {int(x.strip()) for x in args.parts.split(",") if x.strip()}
    if args.force:
        names = {
            1: "part1_factorial_cuw.json",
            2: "part2_fewshot_recal.json",
            3: "part3_covariate_ood.json",
            4: "part4_energy_and_decision.json",
            5: "part5_diagnostics_and_latency.json",
        }
        for idx in selected:
            p = PARTS_DIR / names[idx]
            if p.exists():
                p.unlink()

    cache = load_cache(cfg.CACHE_DIR / "deltajoint_cache.npz")
    ext_cache = load_cache(cfg.CACHE_DIR / "deltajoint_external_cache.npz")

    merged = {"generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if 1 in selected:
        merged["exp1_factorial_and_cuw_ablation"] = run_exp1(cache)
    elif (PARTS_DIR / "part1_factorial_cuw.json").exists():
        merged["exp1_factorial_and_cuw_ablation"] = read_json(PARTS_DIR / "part1_factorial_cuw.json")

    if 2 in selected:
        merged["exp2_fewshot_recalibration"] = run_exp2(cache, ext_cache)
    elif (PARTS_DIR / "part2_fewshot_recal.json").exists():
        merged["exp2_fewshot_recalibration"] = read_json(PARTS_DIR / "part2_fewshot_recal.json")

    if 3 in selected:
        merged["exp3_covariate_ood_gating"] = run_exp3(cache, ext_cache)
    elif (PARTS_DIR / "part3_covariate_ood.json").exists():
        merged["exp3_covariate_ood_gating"] = read_json(PARTS_DIR / "part3_covariate_ood.json")

    if 4 in selected:
        merged["exp4_energy_proxies_and_decision_rule"] = run_exp4(cache, ext_cache)
    elif (PARTS_DIR / "part4_energy_and_decision.json").exists():
        merged["exp4_energy_proxies_and_decision_rule"] = read_json(PARTS_DIR / "part4_energy_and_decision.json")

    if 5 in selected:
        merged["exp5_diagnostics_and_e2e_latency"] = run_exp5(cache)
    elif (PARTS_DIR / "part5_diagnostics_and_latency.json").exists():
        merged["exp5_diagnostics_and_e2e_latency"] = read_json(PARTS_DIR / "part5_diagnostics_and_latency.json")

    merged["hardware_peak"] = GUARD.summary_dict()
    atomic_json(OUT_PATH, _clean(merged))
    print(f"ALL REQUESTED REVISION EXPERIMENTS MERGED -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
