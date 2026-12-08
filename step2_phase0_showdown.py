"""Seven-way paired Phase 0 comparison. Run with the project GPU interpreter."""
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from src import hw_guard

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)
import lightgbm as lgb
import numpy as np

import torch

from step1_build_cache import load_cache
from src.checkpoint_ledger import AtomicCheckpointLedger
from src.deltajoint_config import CACHE_DIR, WORKSPACE, get_four_way_split, make_val_oof_splits
from src.showdown_windows import build_fold_data
from src.showdown_neural import fit_neural, prepare_neural
from src.showdown_metrics import evaluate_model, summarize_experiment


GUARD = hw_guard.GLOBAL_HW_GUARD
RESULTS_DIR = WORKSPACE / "data" / "results_008"
TREE_PATIENCE = 40
MODELS = {
    "LGBM_DiffOnly": ("tree", True),
    "LGBM_LocalDiff": ("tree", False),
    "BaseSOTA_GDN_DiffOnly": ("base", True),
    "BaseSOTA_GDN_LocalDiff": ("base", False),
    "DeltaJoint_woSlow": ("woSlow", False),
    "DeltaJoint_woBridge": ("woBridge", False),
    "DeltaJoint_Full": ("full", False),
}
COMPARISONS = [("DeltaJoint_Full", name) for name in MODELS if name != "DeltaJoint_Full"]
COMPARISONS += [("LGBM_LocalDiff","LGBM_DiffOnly"), ("BaseSOTA_GDN_LocalDiff","BaseSOTA_GDN_DiffOnly")]
GAUSSIAN_LOG_ABS_CORRECTION = (np.euler_gamma + math.log(2.)) / 2


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masked_location_scale(y, mask):
    valid = np.where(mask, y, np.nan).astype(np.float64)
    return np.nanmean(valid,axis=0), np.maximum(np.nanstd(valid,axis=0),1e-6)


def mean_huber(y, mu):
    magnitude = np.abs(y-mu)
    return "normalized_huber", float(np.mean(np.where(magnitude < 1., magnitude**2/2, magnitude-.5))), False


def validation_gaussian_nll(log_abs_y, log_abs_prediction):
    absolute_error = np.maximum(np.exp(log_abs_y) - 1e-4, 0.)
    log_sigma = log_abs_prediction + GAUSSIAN_LOG_ABS_CORRECTION
    return "gaussian_nll", float(np.mean(log_sigma + .5*(absolute_error / np.exp(log_sigma))**2)), False


def check_time(deadline, label):
    GUARD.check(label)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Phase 0.5 active runtime budget reached in " + label)


def tree_params(seed):
    return dict(metric="None", learning_rate=.05, num_leaves=23, max_bin=63,
                min_child_samples=24, reg_lambda=1., colsample_bytree=.9,
                subsample=.9, subsample_freq=1, n_jobs=6, verbosity=-1,
                random_state=seed, force_col_wise=True, deterministic=True)


def point_trees(x, y, mask, vx, vy, vm, seed, rounds, deadline):
    boosters, curve = [], []
    for col in range(4):
        params = tree_params(seed + col)
        params.update(objective="huber", alpha=1., num_threads=params.pop("n_jobs"))
        live, valid = mask[:, col], vm[:, col]
        training = lgb.Dataset(x[live], label=y[live, col], params=params)
        validation = lgb.Dataset(vx[valid], label=vy[valid, col], reference=training)
        b = lgb.Booster(params, train_set=training)
        b.add_valid(validation, "val_es")
        boosters.append(b)
    def normalized_huber(pred, dataset):
        return mean_huber(dataset.get_label(), pred)
    best, best_step = math.inf, 0
    for step in range(1, rounds + 1):
        if step % 8 == 1:
            check_time(deadline, "tree_point")
        scores = []
        for booster in boosters:
            booster.update()
            scores.append(booster.eval_valid(feval=normalized_huber)[0][2])
        loss = float(np.mean(scores))
        curve.append(loss)
        if loss < best:
            best, best_step = loss, step
        if step - best_step >= TREE_PATIENCE:
            break
    for booster in boosters:
        booster.free_dataset()
    return boosters, best_step, curve


def scale_tree(x, r, fit, stop, seed, rounds, deadline):
    model = lgb.LGBMRegressor(objective="regression", n_estimators=rounds, **tree_params(seed))
    def clock_callback(env):
        if env.iteration % 16 == 0:
            check_time(deadline, "tree_scale")
    options = dict(callbacks=[clock_callback])
    if stop is not None:
        options.update(eval_set=[(x[stop], r[stop])], eval_metric=validation_gaussian_nll)
        options["callbacks"].append(lgb.early_stopping(TREE_PATIENCE, first_metric_only=True, verbose=False))
    model.fit(x[fit], r[fit], **options)
    return model.booster_


class TreeFit:
    def __init__(self, train, val, diff, mode, seed, rounds, *, deadline=None, scale_rounds=None):
        self.diff, self.val = diff, val
        start = time.perf_counter()
        x, vx = train.tab(diff), val.tab(diff)
        y, mask = train.y, train.mask.astype(bool)
        vy, vm = val.y, val.mask.astype(bool)
        self.center, self.scale = masked_location_scale(y, mask)
        self.point, self.best_step, curve = point_trees(
            x, (y-self.center)/self.scale, mask, vx, (vy-self.center)/self.scale,
            vm, seed, rounds, deadline)
        self.val_mu = self._mean(vx)
        residual = np.log(np.abs(vy-self.val_mu)+1e-4)
        self.val_sigma = np.full_like(self.val_mu, np.nan)
        units = val.cell_ids if mode == "cv" else val.groups
        folds = make_val_oof_splits(val.cell_ids, val.groups, mode, seed)
        histories = []
        for fold, (fit, stop, held) in enumerate(folds):
            best = []
            available = np.sort(np.r_[fit, stop])
            for col in range(4):
                actual = vm[:, col]
                local_seed = seed+fold*4+col
                selecting = scale_tree(vx, residual[:, col], fit[actual[fit]], stop[actual[stop]],
                                       local_seed, scale_rounds or rounds, deadline)
                n = max(1, selecting.best_iteration)
                best.append(n)
                refit = scale_tree(vx, residual[:, col], available[actual[available]], None,
                                   local_seed, n, deadline)
                log_abs = refit.predict(vx[held], num_threads=6)
                self.val_sigma[held, col] = np.exp(log_abs + GAUSSIAN_LOG_ABS_CORRECTION)
            histories.append(dict(fit_units=np.unique(units[fit]).tolist(),
                                  stop_units=np.unique(units[stop]).tolist(),
                                  hold_units=np.unique(units[held]).tolist(), best_rounds=best))
        if not np.isfinite(self.val_sigma).all():
            raise ValueError("Incomplete val_es OOF scale predictions")
        final = np.maximum(1, np.rint(np.mean([h["best_rounds"] for h in histories], axis=0)).astype(int))
        self.spread = [scale_tree(vx, residual[:, c], np.flatnonzero(vm[:, c]), None,
                                  seed+c, int(final[c]), deadline) for c in range(4)]
        self.history = dict(point_best_iteration=self.best_step, val_huber=curve, scale_oof=histories,
                            scale_final_iterations=final.tolist(), n_jobs=6, scale_likelihood="Gaussian",
                            oof_unit=mode, seconds=time.perf_counter()-start,
                            center=self.center.tolist(), scale=self.scale.tolist())

    def _mean(self, x):
        return np.column_stack([b.predict(x, num_iteration=self.best_step, num_threads=6)
                                for b in self.point])*self.scale+self.center

    def predict(self, part):
        if part is self.val:
            return self.val_mu, self.val_sigma
        x = part.tab(self.diff)
        logs = np.column_stack([b.predict(x, num_threads=6) for b in self.spread])
        return self._mean(x), np.exp(logs + GAUSSIAN_LOG_ABS_CORRECTION)


def make_prediction(fitted, rows, unit):
    mu,sigma = fitted.predict(rows)
    if mu.shape != rows.y.shape or sigma.shape != rows.y.shape or not np.isfinite(mu).all():
        raise ValueError("invalid predictive mean or output shape")
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("conditional scales must be finite and positive")
    return dict(y=rows.y,mask=rows.mask,mu=mu,sigma=sigma,labs=rows.labs,
                cell_ids=rows.cell_ids,unit_ids=rows.cell_ids if unit == "cell" else rows.groups)


def window_identity(rows):
    h = hashlib.sha256()
    for col in (rows.cell,rows.first,rows.width):
        h.update(np.ascontiguousarray(col,dtype=np.int64).tobytes())
    return dict(n=len(rows),cells=len(np.unique(rows.cell)),groups=len(np.unique(rows.groups)),
                width_counts={str(w):int((rows.width == w).sum()) for w in (5,10,15,20)},
                order_sha256=h.hexdigest())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def args_and_design():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--patience",type=int,default=18)
    parser.add_argument("--tree-rounds",type=int,default=1200)
    parser.add_argument("--train-cap",type=int,default=64)
    parser.add_argument("--out-dir",type=Path,default=RESULTS_DIR/"phase05_round2")
    parser.add_argument("--budget-minutes",type=float,default=45.)
    args = parser.parse_args()
    if min(args.epochs,args.patience,args.tree_rounds) < 1 or args.budget_minutes < 0:
        parser.error("invalid training limits")
    if not 1 <= args.train_cap <= 128:
        parser.error("--train-cap must be between 1 and 128")
    args.out_dir = args.out_dir.resolve()
    old_dir = (RESULTS_DIR/"phase05_round1").resolve()
    if (WORKSPACE.resolve() not in args.out_dir.parents or
            args.out_dir == old_dir or old_dir in args.out_dir.parents or
            args.out_dir in old_dir.parents):
        parser.error("--out-dir must be a workspace subdirectory separate from prior results")
    paths = [Path(__file__),Path(__file__).parent/"step1_build_cache.py"]
    paths += [Path(__file__).parent/"src"/(name+".py") for name in
              ("showdown_metrics","showdown_neural","showdown_windows","deltajoint_config",
               "deltajoint_model","copula_mtcp","checkpoint_ledger","hw_guard")]
    design = dict(source_sha256={p.name:digest(p) for p in paths},folds=[0,1],seeds=[42,123],
        round=2, modes=["cv","group"],models=list(MODELS),widths=[5,10,15,20],
        train_windows_max_per_cell=args.train_cap,point_weight_decay=.01,ema_decay=.992,
        batch_size=256,epochs=args.epochs,patience=args.patience,scale_epochs=60,scale_patience=10,
        tree_rounds=args.tree_rounds,tree_patience=TREE_PATIENCE,tree_learning_rate=.05,precision='IEEE_FP32',n_draws=256,
        group_labs=['MATR','HUST','Tongji','SNL'],stage2='val_es_unit_3fold_nested',n_boot=10000,alpha=.1,
        cache_sha256=digest(CACHE_DIR/"deltajoint_cache.npz"))
    return args,design


def final_summary(runs, design, timing, complete):
    full = dict(complete=complete,finished_runs=len(runs),expected_runs=56,design=design,
                runs=[{k:v for k,v in r.items() if k != "cell_losses"} for r in runs],
                timing=timing,hardware=GUARD.summary_dict())
    if complete:
        full["aggregate"] = summarize_experiment(runs,COMPARISONS,n_boot=10000,seed=2026,
                                    primary_panels={"cv":"all_windows","group":"all_windows"})
    return full


def run_one(name, mode, fold, seed, data, prepared, identities, args, deadline, key):
    variant, diff = MODELS[name]
    unit = "cell" if mode == "cv" else "group"
    check_time(deadline, "start " + key)
    train_rows = data["train"] if variant == "tree" else prepared[diff].train.part
    if window_identity(train_rows) != identities["train"]:
        raise RuntimeError("Unpaired training-window identities: " + key)
    print("START", key, flush=True)
    start = time.perf_counter()
    if variant == "tree":
        model = TreeFit(data["train"], data["val_es"], diff, mode, seed, args.tree_rounds, deadline=deadline)
    else:
        torch.cuda.reset_peak_memory_stats()
        model = fit_neural(variant, prepared[diff], seed=seed, mode=mode, max_epochs=args.epochs,
                           patience=args.patience, scale_epochs=60, scale_patience=10, deadline=deadline)
    trained = time.perf_counter()-start
    pred_seconds = 0.
    def predict(role):
        nonlocal pred_seconds
        check_time(deadline, "predict " + role)
        tick = time.perf_counter()
        value = make_prediction(model, data[role], unit)
        pred_seconds += time.perf_counter()-tick
        return value
    def panels():
        out = dict(all_windows=predict("outer_test"), outer_cell=predict("outer_cell"))
        if mode == "group":
            out["outer_group"] = predict("outer_group")
        return out
    scale = masked_location_scale(data["train"].y, data["train"].mask)[1]
    tick = time.perf_counter()
    report, losses = evaluate_model(predict("val_es"), lambda: predict("cal_cp"), panels, scale,
                                    full=name=="DeltaJoint_Full", draw_seed=2026+fold, n_draws=256)
    scores_seconds = time.perf_counter()-tick-pred_seconds
    hardware = GUARD.summary_dict()
    if variant != "tree":
        hardware.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return dict(run_key=key, model=name, split_mode=mode, fold=fold, seed=seed,
                window_identity=identities, train_seconds=trained, inference_seconds=pred_seconds,
                calibration_metrics_seconds=scores_seconds, history=model.history,
                target_training_scale=scale.tolist(), report=report, cell_losses=losses, hardware=hardware)


def time_projection(runs, cold, prep_times):
    by_mode = {}
    for mode in ("cv", "group"):
        by_mode[mode] = {}
        for model in MODELS:
            values = [sum(r[k] for k in ("train_seconds","inference_seconds","calibration_metrics_seconds"))
                      for r in runs if r["split_mode"] == mode and r["model"] == model]
            if not values:
                return None
            by_mode[mode][model] = float(np.mean(values))
    prep = np.mean([sum(cost.values()) for cost in prep_times.values()]) if prep_times else 0.
    # Within a fold tree training shares the host with GPU work. Summing the two workload
    # streams is conservative for the serial schedule; max assumes full overlap.
    def fold_cost(mode, overlapping):
        tree, neural = [sum(t for m,t in by_mode[mode].items() if (MODELS[m][0]=="tree")==is_tree)
                        for is_tree in (True, False)]
        return max(tree, neural) if overlapping else tree+neural
    def hours(overlapping):
        return float((cold+80*prep+55*fold_cost("cv",overlapping)+25*fold_cost("group",overlapping))/3600)
    return dict(seconds_by_mode_model=by_mode, setup_seconds_per_fold=float(prep), setup_count=80,
                serial_hours=hours(False), overlapped_hours=hours(True), cv_fits_per_model=25,
                group_fits_per_model=25, lolo_fits_per_model=30, includes_cache_cold_seconds=cold,
                assumption="Six-lab LOLO uses six-lab CV mean runtime. All seven models, same epoch caps. "
                           "Overlap estimate assumes parallel CPU trees and GPU fits. Actual LOLO cost unmeasured.")


def main():
    entered = time.monotonic()
    args, design = args_and_design()
    fingerprint = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()[:20]
    destination = args.out_dir
    out = destination / "runs" / fingerprint
    gate = read_json(CACHE_DIR/"phase05_round2_gate_results.json")
    if not (gate["passed"] and gate["tests_run"] == 12 and gate["gate2"].get("nameplate_parity")):
        raise RuntimeError("Round 2 requires all twelve gates")
    ledger = AtomicCheckpointLedger(destination/"phase05_ledger.json")
    atomic_json(out/"design.json", design)
    budget_log = out/"budget.json"
    previous_seconds = read_json(budget_log)["charged_seconds"] if budget_log.exists() else 0.
    deadline = entered+60*args.budget_minutes-previous_seconds if args.budget_minutes else None
    def charge():
        atomic_json(budget_log, dict(charged_seconds=previous_seconds+time.monotonic()-entered))
    cache = load_cache(CACHE_DIR/"deltajoint_cache.npz")
    runs, prep_times = [], {}
    for path in sorted(out.glob("*.json")):
        if path.name in {"design.json","budget.json"}:
            continue
        record = read_json(path)
        key = record["run_key"]
        if not key.startswith(fingerprint+"/") or path.stem != key.split("/")[-1]:
            raise RuntimeError("Checkpoint key differs from design or path")
        if ledger.is_done(key) and ledger.get(key)["sha256"] != digest(path):
            raise RuntimeError("Checkpoint digest mismatch")
        if not ledger.is_done(key):
            ledger.mark_done(key, dict(path=str(path.relative_to(destination)), sha256=digest(path)))
        runs.append(record)
    existing = {r["run_key"]:r for r in runs}
    def commit(record):
        key = record["run_key"]
        path = out/(key.split("/")[-1]+".json")
        atomic_json(path,record)
        ledger.mark_done(key,dict(path=str(path.relative_to(destination)),sha256=digest(path)))
        runs.append(record)
        existing[key] = record
        charge()
        print(f"DONE {len(runs)}/56 {key} train={record['train_seconds']:.2f}s", flush=True)

    stop_reason = None
    try:
        # A single CPU tree stream overlaps a single GPU stream. Each fold/seed
        # finishes all paired arms on identical rows before the next context.
        with ThreadPoolExecutor(max_workers=1) as cpu:
            for seed in design["seeds"]:
                for fold in design["folds"]:
                    for mode in design["modes"]:
                        ctx = f"{mode}_{fold}_{seed}"
                        keys = {n:f"{fingerprint}/{ctx}_{n}" for n in MODELS}
                        if all(k in existing for k in keys.values()):
                            continue
                        check_time(deadline,ctx)
                        tick = time.perf_counter()
                        data = build_fold_data(cache,get_four_way_split(cache,fold,mode),2026+fold,mode,
                                               train_cap=args.train_cap)
                        ids = {k:window_identity(v) for k,v in data.items()}
                        for key in keys.values():
                            if key in existing and existing[key]["window_identity"] != ids:
                                raise RuntimeError("Regenerated window pool mismatch")
                        prep_times[ctx] = dict(windows_seconds=time.perf_counter()-tick)
                        def one(name):
                            return run_one(name,mode,fold,seed,data,prepared,ids,args,deadline,keys[name])
                        trees = [n for n,v in MODELS.items() if v[0]=="tree" and keys[n] not in existing]
                        prepared = {}
                        futures = [cpu.submit(one,n) for n in trees]
                        def collect_trees(wait=False):
                            for f in list(futures):
                                if wait or f.done():
                                    futures.remove(f)
                                    commit(f.result())
                        try:
                            for name in ("DeltaJoint_Full","BaseSOTA_GDN_LocalDiff","DeltaJoint_woSlow",
                                         "DeltaJoint_woBridge","BaseSOTA_GDN_DiffOnly"):
                                if keys[name] in existing:
                                    continue
                                collect_trees()
                                diff = MODELS[name][1]
                                if diff not in prepared:
                                    prepared.clear()
                                    tick = time.perf_counter()
                                    prepared[diff] = prepare_neural(data["train"],data["val_es"],diff,
                                                                    deadline=deadline)
                                    prep_times[ctx]["neural_"+str(diff)] = time.perf_counter()-tick
                                commit(one(name))
                        finally:
                            collect_trees(wait=True)
                        del prepared, data
                        gc.collect()
                        torch.cuda.empty_cache()
    except TimeoutError as exc:
        stop_reason = str(exc)
    charge()
    cold = read_json(CACHE_DIR/"deltajoint_manifest.json")["cold_start_seconds"]
    timing = dict(preparation_by_fold=prep_times,cache_cold_seconds=cold,
                  budget_seconds=args.budget_minutes*60,session_seconds=time.monotonic()-entered,
                  previous_active_seconds=previous_seconds)
    complete = len(runs)==56
    full = final_summary(runs,design,timing,complete)
    full["run_fingerprint"], full["stop_reason"] = fingerprint, stop_reason
    full["projection"] = time_projection(runs, cold, prep_times) if complete else None
    timing["session_seconds"] = time.monotonic()-entered
    timing["total_active_seconds"] = previous_seconds+timing["session_seconds"]
    full["hardware"] = GUARD.summary_dict()
    for key in ("torch_peak_allocated_bytes","torch_peak_reserved_bytes"):
        full["hardware"][key] = max((r["hardware"].get(key,0) for r in runs), default=0)
    atomic_json(destination/"phase05_showdown_results.json",full)
    print("FINISHED",len(runs),"of 56;",round(timing["session_seconds"],2),"s",flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
