"""Analyze the trained Stage 4 fold-2 models without refitting or recalibrating."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import hw_guard

import argparse
import hashlib
import json
import threading
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from src import deltajoint_config as cfg
from src.deltajoint_model import use_ieee_fp32
from src.showdown_metrics import _point
from src.stage4_artifacts import (FEATURE_GROUPS, XAI_BACKBONES, SCALE_FAMILIES, load_inputs, load_model,
                                  permuted_window_part, residual_dependence, write_json)
from src.showdown_windows import WindowSet, build_fold_data
from step1_build_cache import iter_eval_windows, load_cache, window_tables


GUARD = hw_guard.GLOBAL_HW_GUARD
TARGETS = ("SOH_Q", "SOH_E", "dSOH_50", "log1p_RUL")
CHANNELS = ("voltage_discharge", "voltage_charge", "slope_discharge", "slope_charge",
            "current_discharge", "current_charge", "temperature", "temperature_mask")
TABLE_FEATURES = [f"{s}_{ch}" for s in ("mean", "std", "min", "max", "q25", "q75",
                                         "end_change", "mean_acceleration") for ch in CHANNELS]
TABLE_FEATURES += [f"{half}_{ch}" for half in ("lower_grid", "upper_grid") for ch in
                   ("voltage_discharge", "slope_discharge", "voltage_charge", "slope_charge")]
TABLE_FEATURES += ["log_Q_nom", "V_min_spec", "V_max_spec", "W_over_20"]


def _table_groups():
    by_channel = ("local_voltage", "local_voltage", "slope", "slope", "currents", "currents",
                  "temperature_and_mask", "temperature_and_mask")
    # First six statistics are levels. For the two temporal statistics, voltage
    # and slope changes belong to drift; current and temperature retain their own groups.
    temporal = ("drift",) * 4 + by_channel[4:]
    labels = by_channel * 6 + temporal * 2 + ("local_voltage", "slope") * 4 + ("nameplate_and_width",) * 4
    if len(labels) != len(TABLE_FEATURES) or set(labels) != set(FEATURE_GROUPS):
        raise RuntimeError("The six SHAP groups must cover every table column exactly once")
    return {group: [i for i, label in enumerate(labels) if label == group] for group in FEATURE_GROUPS}


class InferenceBatch:
    """Preconstructed host inputs. Model normalization, transfer and inference remain timed."""
    def __init__(self, part, ids):
        self.width = part.width[ids]
        self.static = part.static[ids]
        self.x = part.sequence(ids, False)
        self._diff_x = self.x.copy()
        self._diff_x[..., :2] = 0
        self.tables = {False: window_tables(self.x, self.static, False),
                       True: window_tables(self._diff_x, self.static, True)}

    def __len__(self):
        return len(self.width)

    def tab(self, diff_only=False):
        return self.tables[bool(diff_only)]

    def sequence(self, ids, diff_only=False):
        return (self._diff_x if diff_only else self.x)[ids]


def _rmse(y, mu, mask):
    n = mask.sum(0)
    total = np.where(mask, (y.astype(np.float64) - mu)**2, 0).sum(0)
    return [float(np.sqrt(s/k)) if k else None for s, k in zip(total, n)]


def permutation_importance(model, part, pred, *, seed=42):
    baseline = _rmse(pred["y"], pred["mu"], pred["mask"].astype(bool))
    replay_mu, replay_sigma = model.predict(part)
    if not (np.allclose(replay_mu, pred["mu"], atol=1e-5, rtol=1e-5) and
            np.allclose(replay_sigma, pred["sigma"], atol=1e-5, rtol=1e-5)):
        raise ValueError("Deployment artifact does not reproduce the heldout predictions")
    rows = {}
    for group in FEATURE_GROUPS:
        GUARD.check("paired masked RMSE permutation:" + group)
        shuffled = permuted_window_part(part, group, seed)
        mu, _ = model.predict(shuffled)
        score = _rmse(pred["y"], mu, pred["mask"].astype(bool))
        rows[group] = {"n_changed_donors": int(np.count_nonzero(shuffled.donor != np.arange(len(part)))),
                       "delta_RMSE": [a-b if a is not None else None for a,b in zip(score, baseline)]}
    return {"baseline_RMSE": baseline, "observed_target_counts": pred["mask"].sum(0).tolist(),
            "seed": seed, "groups": rows,
            "interpretation": "Paired conditional feature-block perturbation within W. Drift and level blocks "
                              "are edited separately in the visible representation. Tables are rebuilt after "
                              "each edit. Static W/20 is fixed within W; its effect is not identifiable here."}


def tree_shap(model, part):
    """Explain the actual early-stopped LightGBM point ensemble in each target's units."""
    import lightgbm as lgb
    try:
        import shap
        unavailable = None
    except (ImportError, AttributeError) as exc:
        shap, unavailable = None, f"{type(exc).__name__}: {exc}"
    x = part.tab(False)
    per_target = {}
    groups = _table_groups()
    for col, booster in enumerate(model.point):
        GUARD.check("four-output native LightGBM TreeSHAP")
        sums = np.zeros(x.shape[1], np.float64)
        signed = np.zeros_like(sums)
        abs_group_sums = np.zeros(len(groups))
        signed_group_sums = np.zeros(len(groups))
        max_group_error = 0.
        bias, max_additivity_error = 0., 0.
        scaler = float(model.scale[col])
        location = float(model.center[col])
        deployed = lgb.Booster(model_str=booster.model_to_string(num_iteration=int(model.best_step)))
        # LightGBM keeps the objective in the serialized tree model, while
        # SHAP 0.46 looks it up in the Python wrapper's otherwise empty params.
        deployed.params["objective"] = deployed.dump_model(num_iteration=1)["objective"].split()[0]
        explainer = None
        fallback = unavailable
        if shap is not None:
            try:
                explainer = shap.TreeExplainer(deployed, feature_perturbation="tree_path_dependent")
            except (ImportError, AttributeError) as exc:
                fallback = f"{type(exc).__name__}: {exc}"
        for first in range(0, len(x), 256):
            block = x[first:first+256]
            if explainer is not None:
                try:
                    terms = np.asarray(explainer.shap_values(block, check_additivity=False))
                    offsets = np.full(len(block), np.asarray(explainer.expected_value).item())
                except (ImportError, AttributeError) as exc:
                    fallback, explainer = f"{type(exc).__name__}: {exc}", None
            if explainer is None:
                raw = deployed.predict(block, pred_contrib=True, num_threads=1)
                terms, offsets = raw[:, :-1], raw[:, -1]
            phi, base = terms * scaler, offsets * scaler + location
            point = deployed.predict(block, num_threads=1) * scaler + location
            reconstructed = base + phi.sum(1)
            if not np.allclose(reconstructed, point, atol=1e-6, rtol=1e-5):
                raise ArithmeticError("TreeSHAP contributions do not reconstruct frozen point predictions")
            max_additivity_error = max(max_additivity_error, float(np.max(np.abs(reconstructed - point))))
            grouped = np.column_stack([phi[:, ix].sum(1) for ix in groups.values()])
            group_prediction = base + grouped.sum(1)
            if not np.allclose(group_prediction, point, atol=1e-6, rtol=1e-5):
                raise ArithmeticError("Six grouped SHAP contributions do not reconstruct the frozen prediction")
            max_group_error = max(max_group_error, float(np.max(np.abs(group_prediction - point))))
            abs_group_sums += np.abs(grouped).sum(0)
            signed_group_sums += grouped.sum(0)
            sums += np.abs(phi).sum(0)
            signed += phi.sum(0)
            bias += float(base.sum())
        per_target[TARGETS[col]] = {"mean_abs_shap": (sums/len(x)).tolist(),
                                    "mean_shap": (signed/len(x)).tolist(), "mean_base_value": bias/len(x),
                                    "max_additivity_error": max_additivity_error,
                                    "max_group_additivity_error": max_group_error,
                                    "mean_abs_group_shap": dict(zip(groups, (abs_group_sums/len(x)).tolist())),
                                    "mean_group_shap": dict(zip(groups, (signed_group_sums/len(x)).tolist())),
                                    "engine": "shap.TreeExplainer" if fallback is None else "LightGBM native TreeSHAP",
                                    "fallback_reason": fallback}
    return {"features": TABLE_FEATURES, "group_columns_zero_based": groups,
            "group_definition": "For each window, sum signed feature contributions within the group, then "
                                "average absolute group contributions over windows. Temporal endpoint changes "
                                "and accelerations of voltage and slope map to drift.",
            "n": len(x), "units": "native model target", "targets": per_target}


def uncertainty_ratios(tree, neural):
    if any(not np.array_equal(tree[k], neural[k]) for k in ("cell_ids", "labs", "first", "width", "mask")):
        raise ValueError("Uncertainty ratio inputs are not paired by window")
    if not np.allclose(tree["mu"], neural["mu"], atol=1e-7, rtol=1e-7):
        raise ValueError("The neural-scale comparison does not share the same frozen tree points")
    out = {}
    for lab in cfg.LABS:
        ids = tree["labs"] == lab
        ts, ns = tree["sigma"][ids], neural["sigma"][ids]
        out[lab] = {"n_windows": int(ids.sum()), "n_cells": len(set(tree["cell_ids"][ids])),
                    "mean_tree_sigma": ts.mean(0).tolist() if len(ts) else [None]*4,
                    "mean_neural_sigma": ns.mean(0).tolist() if len(ns) else [None]*4,
                    "ratio_of_mean_sigmas": (ns.mean(0)/ts.mean(0)).tolist() if len(ts) else [None]*4,
                    "median_paired_neural_over_tree": np.median(ns/ts, axis=0).tolist() if len(ts) else [None]*4,
                    "mean_paired_neural_over_tree": np.mean(ns/ts, axis=0).tolist() if len(ts) else [None]*4}
    other_labs = (("MATR",), ("Stanford_2",), ("MATR", "Stanford_2"))
    cross = {}
    for method, data in (("TreeScale", tree), ("NeuralScale", neural)):
        ratios = cross[method] = {}
        for labs in other_labs:
            numerator, denominator = (np.isin(data["labs"], selected) for selected in (("SNL",), labs))
            s = np.asarray(data["sigma"], dtype=np.float64)
            top = s[numerator].mean(0) if numerator.any() else None
            base = s[denominator].mean(0) if denominator.any() else None
            ratios["SNL_over_" + "_plus_".join(labs)] = {
                "numerator_n_windows": int(numerator.sum()), "denominator_n_windows":int(denominator.sum()),
                "numerator_n_cells":len(np.unique(data["cell_ids"][numerator])),
                "denominator_n_cells":len(np.unique(data["cell_ids"][denominator])),
                "numerator_mean_sigma":top.tolist() if top is not None else [None]*4,
                "denominator_mean_sigma":base.tolist() if base is not None else [None]*4,
                "ratio_of_mean_sigmas":(top/base).tolist() if top is not None and base is not None else [None]*4}
    out["cross_lab_window_weighted_mean_sigma"] = cross
    return out


def gate_spectra(fit, part, pred):
    groups = {}
    q = pred["y"][:, 0]
    bands = (("Q_gt_0.95", q > .95), ("Q_0.85_to_0.95_inclusive", (q >= .85) & (q <= .95)),
             ("Q_lt_0.85", q < .85))
    captured = []
    def capture(_module, _args, signals):
        alpha, beta = (t.detach().cpu().numpy() for t in signals[-2:])
        captured.append(np.stack((alpha, beta, alpha*(1-beta)), axis=-1))
    handle = fit.model.fast.register_forward_hook(capture)
    try:
        for w in np.unique(part.width):
            ids = np.flatnonzero(part.width == w)
            for band, membership in bands:
                indices = ids[pred["mask"][ids, 0].astype(bool) & membership[ids]]
                captured.clear()
                for start in range(0, len(indices), 128):
                    GUARD.check("measure frozen GDN gates")
                    fit.predict(InferenceBatch(part, indices[start:start+128]))
                record = {"n_windows": len(indices), "per_head": {}}
                if len(indices):
                    values = np.concatenate(captured, axis=0)
                    if values.shape[:2] != (len(indices), w):
                        raise ValueError("Gate samples are misaligned with the source windows")
                    for ix, channel in enumerate(("alpha", "beta", "rho_key_direction")):
                        v = values[..., ix]
                        record["per_head"][channel] = {"mean": v.mean(axis=(0,1), dtype=np.float64).tolist(),
                                                       "q05_q50_q95": np.quantile(v, [.05,.5,.95], axis=(0,1)).tolist()}
                groups[f"W{w}/{band}"] = record
    finally:
        handle.remove()
    return {"rho_definition": "alpha*(1-beta), one-step retention in the normalized key direction",
            "SOH_Q_stage": "Q > 0.95; 0.85 <= Q <= 0.95; Q < 0.85", "strata": groups}


def _latency(model, batch, device, reps=30, warmup=5):
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    with torch.inference_mode():
        for _ in range(warmup):
            model.predict(batch)
        sync()
        elapsed = []
        for rep in range(reps):
            if rep % 10 == 0:
                GUARD.check("guard between timed inference repetitions")
            sync()
            start = time.perf_counter_ns()
            model.predict(batch)
            sync()
            elapsed.append((time.perf_counter_ns()-start)/1e6)
    return {"batch_size": len(batch), "width": int(batch.width[0]),
            "repeats": reps, "warmup": warmup, "median_ms": float(np.median(elapsed)),
            "p95_ms": float(np.quantile(elapsed,.95)), "median_ms_per_window": float(np.median(elapsed)/len(batch))}


class InferenceMemory:
    """Per-model baselines before restoration; system snapshots outside the latency clock."""
    def __init__(self, device):
        self.cuda = device == "cuda"
        self.process = psutil.Process()
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            self.allocated = torch.cuda.memory_allocated()
            self.reserved = torch.cuda.memory_reserved()
        self.initial = self._snapshot()
        self.peak = self.initial.copy()

    def _snapshot(self):
        sample = {"process_rss_bytes": self.process.memory_info().rss,
                  "system_ram_percent": psutil.virtual_memory().percent}
        if self.cuda:
            free, total = torch.cuda.mem_get_info()
            sample["whole_gpu_used_bytes"] = total-free
        return sample

    def sample(self):
        for key, value in self._snapshot().items():
            self.peak[key] = max(self.peak[key], value)

    def report(self, model, batch):
        # Native XGBoost allocations do not appear in PyTorch allocator counters.
        # Collect an extra forward pass with a sampler so timing has no polling thread.
        done = threading.Event()
        def poll():
            while not done.wait(.005):
                self.sample()
        self.sample()
        worker = threading.Thread(target=poll, daemon=True)
        worker.start()
        try:
            model.predict(batch)
            if self.cuda:
                torch.cuda.synchronize()
        finally:
            done.set()
            worker.join()
        self.sample()
        values = {"scope": "From model restoration through B1/B256 inference. Host RSS and whole-device usage "
                           "are sampled, including a separate untimed B256 pass polled every 5 ms.",
                  "baseline": self.initial, "sampled_peak": self.peak,
                  "sampled_peak_minus_baseline": {k:self.peak[k]-v for k,v in self.initial.items()},
                  "torch_cuda_allocator": None}
        if self.cuda:
            values["torch_cuda_allocator"] = {
                "scope": "PyTorch allocator only; native CUDA tree memory appears in whole-device measurements",
                "baseline_allocated_bytes": self.allocated, "baseline_reserved_bytes": self.reserved,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated()-self.allocated,
                "incremental_peak_reserved_bytes": torch.cuda.max_memory_reserved()-self.reserved}
        return values


def model_counts(fit, name, model_bytes):
    # Record the scalar weights and the ensemble structure independently. Tree
    # thresholds, categorical conditions and leaf values have distinct meanings.
    import lightgbm as lgb
    hybrid = name.endswith("_NeuralScale")
    trees = name.startswith(("LGBM_", "XGB_"))
    anchor = getattr(fit, "anchor", fit)
    modules = [getattr(fit, k, None) for k in (("scale_head", "model") if hybrid else ("model",))]
    parameters = {id(p): p.numel() for module in modules if isinstance(module, torch.nn.Module)
                  for p in module.parameters()}
    boosters = list(getattr(anchor, "point", [])) if trees else []
    n_point = len(boosters)
    if trees and not hybrid:
        boosters += list(getattr(fit, "spread", None) or getattr(anchor, "spread", []))
        if n_point != 4 or len(boosters) != 8:
            raise ValueError("Each deployed point + tree-scale model needs four point and four scale boosters")
    stats = []
    for i, booster in enumerate(boosters):
        if isinstance(booster, lgb.Booster):
            n = int(anchor.best_step) if i < n_point else -1
            trees_info = booster.dump_model(num_iteration=n)["tree_info"]
            leaves = sum(t["num_leaves"] for t in trees_info)
            stats.append({"trees": len(trees_info), "leaves": leaves, "internal_nodes": leaves-len(trees_info)})
        else:
            import xgboost as xgb
            if not isinstance(booster, xgb.Booster):
                raise TypeError("Unsupported booster while counting fitted components")
            dump = booster.get_dump(dump_format="json")
            if i < n_point:
                dump = dump[:int(anchor.best_step)]
            internal, leaves = 0, 0
            for tree in dump:
                stack = [json.loads(tree)]
                while stack:
                    node = stack.pop()
                    if "leaf" in node:
                        leaves += 1
                    else:
                        internal += 1
                        stack.extend(node["children"])
            stats.append({"trees": len(dump), "leaves": leaves, "internal_nodes": internal})
    return {"neural_parameters": int(sum(parameters.values())), "deployed_boosters": len(stats),
            "per_booster": stats, "model_file_bytes_including_metadata": model_bytes}


def activate_xgb_cuda(fit):
    """Require a native CUDA build and confirmed booster placement for these exact weights."""
    import xgboost as xgb
    if not xgb.build_info().get("USE_CUDA"):
        return False, "Installed XGBoost was built without CUDA"
    anchor = getattr(fit, "anchor", fit)
    boosters = list(anchor.point) + list(getattr(fit, "spread", None) or getattr(anchor, "spread", []))
    for booster in boosters:
        if int(xgb.__version__.split(".")[0]) < 2:
            booster.set_param({"predictor": "gpu_predictor", "gpu_id": 0})
            param = json.loads(booster.save_config())["learner"]["gradient_booster"]["gbtree_train_param"]
            if param.get("predictor") != "gpu_predictor":
                return False, "XGBoost did not select gpu_predictor"
        else:
            booster.set_param({"device": "cuda:0"})
            selected = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
            if not selected.startswith("cuda"):
                return False, f"XGBoost selected {selected!r}"
    return True, "native XGBoost CUDA point and scale tree predictors"


def pareto_frontier(by_model):
    output = {}
    for device in ("cpu", "cuda"):
        for size in (1, 256):
            points = []
            for name, info in by_model.items():
                if info[device]["status"] != "measured":
                    continue
                time_ms = next(b["median_ms"] for b in info[device]["batches"] if b["batch_size"] == size)
                auc = info["outer_all_windows_accuracy"]["Norm4_RMSE"]
                if auc is not None:
                    points.append((name, time_ms, auc))
            output[f"{device}/B{size}"] = [
                {"name": name, "median_ms": ms, "Norm4_RMSE": score}
                for name, ms, score in sorted(points, key=lambda x: x[1])
                if not any(t <= ms and q <= score and (t < ms or q < score) for _,t,q in points)]
    return output


def matched_w20_windows(cache, outer_cells):
    """Choose anchors without labels, then vary only the visible suffix length."""
    cells = np.asarray(outer_cells)
    eligible = cells[np.asarray(cache["eligible_w20"])[cells]]
    endpoints = []
    for cell in sorted(eligible, key=lambda i: cache["cell_ids"][i]):
        GUARD.check("matched W20 outer endpoints")
        first, stop = cache["cell_offsets"][cell:cell+2]
        cycles = cache["cycle_numbers"][first:stop]
        ends = [k+19 for k in iter_eval_windows(cycles,20)]
        if not ends:
            raise ValueError("Cell marked eligible_w20 has no contiguous twenty-cycle window")
        endpoints.extend((cell,k) for k in ends)
    if not endpoints:
        raise ValueError("No eligible twenty-cycle evaluation endpoints")
    parts = {w:WindowSet(cache, [(cell,k+1-w,w) for cell,k in endpoints]) for w in cfg.WINDOW_LENGTHS}
    base = parts[20]
    for view in parts.values():
        if not (np.array_equal(view.cell_ids,base.cell_ids) and np.array_equal(view._end,base._end) and
                np.array_equal(view.y,base.y,equal_nan=True) and np.array_equal(view.mask,base.mask)):
            raise AssertionError("Matched suffixes disagree on endpoint identity or observed labels")
    return parts


def endpoint_identity(cache, part):
    ends = np.asarray(cache["cycle_numbers"][part._end], dtype="<i8")
    ids = np.asarray(part.cell_ids, dtype=str)
    if len(set(zip(ids.tolist(), ends.tolist()))) != len(ends):
        raise ValueError("Duplicate cell/cycle endpoint in the matched cohort")
    digest = hashlib.sha256()
    for cell, end in zip(ids, ends):
        digest.update(str(cell).encode("utf-8") + b"\0" + int(end).to_bytes(8,"little",signed=True))
    return {"n_endpoints":len(ends), "n_cells":len(set(ids)),
            "cell_id_and_cycle_end_sha256":digest.hexdigest(), "n_observed":part.mask.sum(0).tolist(),
            "labels_sha256":hashlib.sha256(np.ascontiguousarray(part.y).tobytes()).hexdigest(),
            "mask_sha256":hashlib.sha256(np.ascontiguousarray(part.mask).tobytes()).hexdigest()}


def naive_energy_proxy(train, panels):
    """A conditional diagnostic with oracle current SOH_Q and training-window offsets."""
    offsets = {}
    for lab in np.unique(train.labs):
        live = (train.labs == lab) & train.mask[:,0] & train.mask[:,1]
        if not live.any():
            raise ValueError(f"No paired training observations for {lab}")
        y = np.asarray(train.y[live], dtype=np.float64)
        offsets[str(lab)] = {"median_E_minus_Q":float(np.median(y[:,1]-y[:,0])),
                             "n_windows":len(y), "n_cells":len(set(train.cell_ids[live]))}
    scores = {}
    for name, panel in panels.items():
        live = panel.mask[:,0] & panel.mask[:,1]
        if np.intersect1d(train.cell_ids,panel.cell_ids).size:
            raise ValueError("Proxy fit and evaluation cells overlap")
        y = np.asarray(panel.y[live],dtype=np.float64)
        labs, ids = panel.labs[live], panel.cell_ids[live]
        mu = y[:,0] + np.asarray([offsets[str(l)]["median_E_minus_Q"] for l in labs])
        err = mu-y[:,1]
        def score(sel):
            n = int(sel.sum())
            rmse = float(np.sqrt(np.mean(err[sel]**2))) if n else None
            return {"n_windows":n, "n_cells":len(set(ids[sel])),
                    "RMSE_SOH_E_mid":rmse, "RMSE_pp":100*rmse if n else None}
        scores[name] = {"overall":score(np.ones(len(y),dtype=bool)),
                        "by_lab":{str(l):score(labs==l) for l in np.unique(panel.labs)}}
    return {"input":"Observed SOH_Q plus the within-lab training-window median of SOH_E_mid minus SOH_Q",
            "train_lab_offsets":offsets, "panels":scores}


def paired_scale_comparison(numerator, denominator):
    for key in ("cell_ids","first","width","labs","mask","y"):
        if not np.array_equal(numerator[key], denominator[key], equal_nan=(key == "y")):
            raise ValueError("Scale comparison needs identical held-out windows and label masks")
    if not np.array_equal(numerator["mu"], denominator["mu"]):
        raise ValueError("Scale controls do not share their frozen point predictions")
    labs = numerator["labs"]
    rows = {}
    for label, use in [("pooled", np.ones(len(labs),dtype=bool)), *((str(l), labs==l) for l in np.unique(labs))]:
        a,b = (np.asarray(p["sigma"][use], dtype=np.float64) for p in (numerator,denominator))
        ratio = a/b
        rows[label] = {"n_windows":len(a), "n_cells":len(set(numerator["cell_ids"][use])),
                       "ratio_of_mean_sigmas":(a.mean(0)/b.mean(0)).tolist(),
                       "mean_paired_ratio":ratio.mean(0).tolist(), "median_paired_ratio":np.median(ratio,axis=0).tolist()}
    return rows


def _file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda:file.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def _verify_snapshot(root, manifests, cache_path):
    design = json.loads((root.parent/"design.json").read_text(encoding="utf-8"))
    actual = _file_sha(cache_path)
    cache_manifest = json.loads((cache_path.parent/"deltajoint_manifest.json").read_text(encoding="utf-8"))
    if actual != design["main_cache_sha256"] or actual != cache_manifest["pool"]["sha256"]:
        raise ValueError("Main cache SHA-256 differs from the production design or cache manifest")
    for folder,entry in manifests.values():
        if entry.get("main_cache_sha256") != actual:
            raise ValueError("Frozen bundle was fitted against another cache")
        if _file_sha(folder/entry["calibration_geometry"]) != entry["calibration_geometry_sha256"]:
            raise ValueError("Frozen calibration geometry checksum mismatch")
    code = Path(__file__).resolve().parent
    for name, expected in design["source_sha256"].items():
        candidates = [p for p in (code/name,code/"src"/name) if p.is_file()]
        if len(candidates) != 1 or _file_sha(candidates[0]) != expected:
            raise ValueError(f"Current source differs from the frozen training design: {name}")
    return design, actual


def evaluate(bundle_dir, *, reps=30, warmup=5, cache_path=None):
    from src.stage4_models import MODELS
    root = Path(bundle_dir)
    manifests = {}
    for path in sorted(root.glob("*/*/bundle.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        manifests[(entry["mode"], entry["model"])] = (path.parent, entry)
    expected = {(mode,m) for mode in ("cv","group") for m in MODELS}
    if expected != set(manifests):
        raise ValueError(f"Missing Stage 4 frozen models: {sorted(expected-set(manifests))}")
    fold_seed = {(e["fold"], e["seed"]) for _,e in manifests.values()}
    if len(fold_seed) != 1:
        raise ValueError("Mixed folds or seeds in Stage 4 diagnostics")
    fold, seed = fold_seed.pop()
    cache_path = Path(cache_path or cfg.CACHE_DIR/"deltajoint_cache.npz")
    design, main_sha = _verify_snapshot(root, manifests, cache_path)
    cache = load_cache(cache_path)
    out = {"fold": fold, "seed": seed, "targets": TARGETS, "modes": {}, "latency": {},
           "latency_scope": "paired precomputed host features to physical mu and sigma, including host/device "
                            "transfers, excluding raw feature preparation and CP; CPU compute threads=1"}
    out.update(main_cache_sha256=main_sha, analysis_code_sha256=_file_sha(__file__),
               fit_design_sha256=hashlib.sha256(json.dumps(design,sort_keys=True).encode()).hexdigest())
    available_device = "cuda" if torch.cuda.is_available() else "cpu"
    cpu_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            for mode in ("cv", "group"):
                summary = out["modes"][mode] = {"residual_dependence": {}, "anchor_residual_dependence": {},
                                                "permutation": {}}
                preds = {}
                split = cfg.get_four_way_split(cache,fold,mode)
                fold_data = build_fold_data(cache,split,2026+fold,mode,train_cap=design["train_cap"])
                main_folder, main_entry = manifests[(mode,"LGBM_LocalDiff")]
                main_panel = fold_data["outer_test"]
                with np.load(main_folder/main_entry["panels"]["all_windows"]["predictions"],allow_pickle=False) as frozen:
                    for key in ("cell_ids","first","width","y","mask"):
                        if not np.array_equal(frozen[key],getattr(main_panel,key),equal_nan=(key=="y")):
                            raise ValueError(f"Reconstructed {mode} outer rows differ from trained fold: {key}")
                matched = matched_w20_windows(cache,split["outer_test"])
                summary["matched_W20"] = {"identity":endpoint_identity(cache,matched[20]),"models":{}}
                proxy_panels = {"all_windows":fold_data["outer_test"],"outer_cell":fold_data["outer_cell"],
                                "matched_W20_endpoints":matched[20]}
                if mode=="group":
                    proxy_panels["outer_group"] = fold_data["outer_group"]
                summary["naive_SOH_E_mid_proxy"] = naive_energy_proxy(fold_data["train"],proxy_panels)
                summary["calibration_geometry"] = {}
                for name in MODELS:
                    folder, entry = manifests[(mode,name)]
                    geometry_path = folder/entry["calibration_geometry"]
                    summary["calibration_geometry"][name] = {
                        **json.loads(geometry_path.read_text(encoding="utf-8")),
                        "path":geometry_path.relative_to(root).as_posix(),"sha256":entry["calibration_geometry_sha256"]}
                    model = load_model(folder,"cpu" if name.startswith(("LGBM_","XGB_")) else available_device)
                    rows = {}
                    for w,part in matched.items():
                        GUARD.check("frozen predictor on matched suffix")
                        mu,sigma = model.predict(part)
                        if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or not (sigma>0).all():
                            raise ValueError("Invalid matched-W20 predictions")
                        sd = np.asarray(entry["outer_all_windows_accuracy"]["train_sd"])
                        panel = {"y":np.asarray(part.y,dtype=np.float64),"mu":np.asarray(mu,dtype=np.float64),
                                 "mask":part.mask,"cell_ids":part.cell_ids,
                                 "unit_ids":part.groups if mode=="group" else part.cell_ids}
                        rows[str(w)] = _point(panel,sd)[0]
                    summary["matched_W20"]["models"][name] = rows
                    for role,p in proxy_panels.items():
                        proxy = summary["naive_SOH_E_mid_proxy"]["panels"][role]
                        if role=="all_windows":
                            learned = entry["outer_all_windows_accuracy"]["RMSE_native"][1]
                        elif role=="matched_W20_endpoints":
                            learned = rows["20"]["RMSE_native"][1]
                        else:
                            prediction,_ = model.predict(p)
                            learned = _rmse(p.y,prediction,p.mask)[1]
                        baseline = proxy["overall"]["RMSE_SOH_E_mid"]
                        proxy.setdefault("learned_comparisons",{})[name] = {
                            "RMSE_SOH_E_mid":learned, "learned_minus_proxy_pp":
                                100*(learned-baseline) if learned is not None and baseline is not None else None}
                    del model
                del fold_data, matched, proxy_panels
                for name in XAI_BACKBONES:
                    if (mode, name) not in manifests:
                        continue
                    folder, entry = manifests[(mode,name)]
                    panel = entry["panels"]["all_windows"]
                    part = load_inputs(root / panel["inputs"])
                    with np.load(folder / panel["predictions"], allow_pickle=False) as stored:
                        pred = {k: stored[k] for k in stored.files}
                    preds[name] = pred
                    model = load_model(folder, "cpu" if name=="LGBM_LocalDiff" else available_device)
                    if mode == "cv":
                        summary["permutation"][name] = permutation_importance(model, part, pred, seed=seed)
                    if name == "LGBM_LocalDiff" and mode == "cv":
                        summary["tree_shap"] = tree_shap(model, part)
                    if name in XAI_BACKBONES[1:]:
                        summary["residual_dependence"][name] = residual_dependence(
                            pred["y"], pred["mu"], pred["sigma"], pred["mask"])
                        anchor = "outer_group" if mode == "group" else "outer_cell"
                        if anchor in entry["panels"]:
                            with np.load(folder/entry["panels"][anchor]["predictions"], allow_pickle=False) as a:
                                if len(np.unique(a["unit_ids"])) != len(a["y"]):
                                    raise ValueError(f"More than one residual per independent {mode} anchor")
                                summary["anchor_residual_dependence"][name] = {
                                    "panel":anchor, "dependence":residual_dependence(
                                        a["y"],a["mu"],a["sigma"],a["mask"])}
                    if name == "GatedDeltaNet_LocalDiff":
                        summary["gates"] = gate_spectra(model, part, pred)
                    del part, model
                if all(n in preds for n in XAI_BACKBONES[:2]):
                    summary["uncertainty_ratios"] = uncertainty_ratios(*(preds[n] for n in XAI_BACKBONES[:2]))
                summary["paired_scale_ratios"] = {}
                for base,names in SCALE_FAMILIES.items():
                    for name in names:
                        if name not in preds:
                            folder, entry = manifests[(mode,name)]
                            with np.load(folder/entry["panels"]["all_windows"]["predictions"],allow_pickle=False) as a:
                                preds[name] = {k:a[k] for k in ("mu","sigma","cell_ids","first","width","labs","mask","y")}
                    tree,nll,neural = names
                    summary["paired_scale_ratios"][base] = {f"{num}_over_{den}":paired_scale_comparison(preds[num],preds[den])
                                                            for num,den in ((nll,tree),(neural,nll),(neural,tree))}
            cvfolder, spec = manifests[("cv","LGBM_LocalDiff")]
            source = load_inputs(root / spec["panels"]["all_windows"]["inputs"])
            w = int(20 if 20 in source.width else max(source.width))
            available = np.flatnonzero(source.width == w)
            batches = {n: InferenceBatch(source, np.resize(available, n)) for n in (1,256)}
            for name in MODELS:
                GUARD.check("single-thread frozen model timing")
                folder, entry = manifests[("cv",name)]
                result = out["latency"][name] = {"outer_all_windows_accuracy":entry["outer_all_windows_accuracy"]}
                cpu_reference = None
                for device in ("cpu", "cuda"):
                    tree_only = name.startswith("LGBM_") and not name.endswith("_NeuralScale")
                    if device=="cuda" and (tree_only or not torch.cuda.is_available()):
                        result[device] = {"status": "unavailable",
                                          "reason": "Frozen predictor uses native CPU tree inference" if tree_only
                                                    else "CUDA unavailable"}
                        continue
                    memory = InferenceMemory(device)
                    model = load_model(folder, device)
                    memory.sample()
                    if device=="cpu":
                        cpu_reference = {size:model.predict(batch) for size,batch in batches.items()}
                    placement = "CPU point trees + CUDA scale head" if device=="cuda" and name.endswith("_NeuralScale") else device
                    if device=="cuda" and name.startswith("XGB_"):
                        hybrid = name.endswith("_NeuralScale")
                        ok, backend = activate_xgb_cuda(model.anchor if hybrid else model)
                        if not ok:
                            if not hybrid:
                                result[device] = {"status":"unavailable", "reason":backend}
                                del model
                                continue
                        else:
                            placement = "native CUDA XGBoost points + CUDA neural scale" if hybrid else backend
                    parity = {}
                    if device=="cuda":
                        for size,batch in batches.items():
                            reference_check = model.predict(batch)
                            pairs = list(zip(cpu_reference[size],reference_check))
                            if not all(np.allclose(a,b,atol=1e-5,rtol=1e-5) for a,b in pairs):
                                raise ValueError(f"Frozen CPU/CUDA predictors disagree: {name} B={size}")
                            parity[str(size)] = dict(zip(("max_abs_mu","max_abs_sigma"),
                                                        (float(np.max(np.abs(a-b))) for a,b in pairs)))
                    samples = [_latency(model, batch, device, reps, warmup) for batch in batches.values()]
                    for row in samples:
                        row["n_unique_source_windows"] = min(len(available), row["batch_size"])
                    result[device] = {"status": "measured", "placement": placement, "batches": samples,
                                      "memory": memory.report(model, batches[256])}
                    if parity:
                        result[device]["CPU_CUDA_parity"] = parity
                    if device=="cpu":
                        result["complexity"] = model_counts(model, name, (folder/entry["weights"]).stat().st_size)
                    del model
    finally:
        torch.set_num_threads(cpu_threads)
    out["pareto"] = pareto_frontier(out["latency"])
    out["hardware"] = GUARD.summary_dict()
    out["complete"] = True
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=cfg.WORKSPACE/"data"/"results_008"/"stage4_full")
    p.add_argument("--bundle-dir", type=Path)
    p.add_argument("--cache", type=Path, help="Frozen internal NPZ; its manifest and training design must match")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    bundle = args.bundle_dir or args.out_dir/"xai_artifacts_f2_s42"
    output = args.output or args.out_dir/"xai_and_latency_results.json"
    if not output.resolve().is_relative_to(cfg.WORKSPACE.resolve()):
        p.error("Output must stay inside the research workspace")
    use_ieee_fp32()
    result = evaluate(bundle, cache_path=args.cache)
    write_json(output, result)
    print(output, flush=True)


if __name__ == "__main__":
    main()
