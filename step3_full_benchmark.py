"""Stage 4 benchmark. --timing-probe is limited to development fold zero, seed 42."""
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
import os
from pathlib import Path
import sys
import time

sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)
import numpy as np
import torch

from step1_build_cache import load_cache
from step2_phase0_showdown import atomic_json, digest, read_json, window_identity, masked_location_scale
from src.checkpoint_ledger import AtomicCheckpointLedger
from src.deltajoint_config import CACHE_DIR, WORKSPACE, LABS, get_four_way_split
from src.showdown_windows import build_fold_data
from src.stage4_windows import add_external_cohorts, external_panels, get_lolo_split, take_rows
from src.showdown_metrics import evaluate_model
from src.stage4_models import MODELS

GUARD = hw_guard.GLOBAL_HW_GUARD
ROOT = WORKSPACE / "data" / "results_008" / "stage4_full"
TREE_JOBS = ("LGBM_LocalDiff","XGB_LocalDiff","LGBM_DiffOnly")
GPU_JOBS = ("GatedDeltaNet_LocalDiff","BiGRU_LocalDiff","Transformer_LocalDiff","ResMLP_LocalDiff")
SCALE_PAIRS = {name: (name + "_NeuralScale", name + "_NLLTreeScale") for name in TREE_JOBS[:2]}
SEEDS = (42,123,777,2024,3407)
PRIMARY = {"cv":"outer_cell","lolo":"outer_cell","group":"outer_group"}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--regimes",default="cv,group,lolo,external")
    cli.add_argument("--folds",default="0,1,2,3,4",help="CV/group folds; LOLO always uses the selected labs")
    cli.add_argument("--lolo-labs",default=",".join(LABS))
    cli.add_argument("--seeds",default=",".join(map(str,SEEDS)))
    cli.add_argument("--train-cap",type=int,default=64)
    cli.add_argument("--epochs",type=int,default=100)
    cli.add_argument("--patience",type=int,default=18)
    cli.add_argument("--tree-rounds",type=int,default=1200)
    cli.add_argument("--budget-minutes",type=float,default=240)
    cli.add_argument("--out-dir",type=Path,default=ROOT)
    cli.add_argument("--timing-probe",action="store_true",help="Measure CV0 and Group0 only; real external data stays sealed")
    return cli


def design(args):
    code = Path(__file__).resolve().parent
    contexts, seeds = plan(args)
    manifest = read_json(CACHE_DIR/"deltajoint_manifest.json")
    cache_sha = digest(CACHE_DIR/"deltajoint_cache.npz")
    if manifest.get("schema_version") != 2 or cache_sha != manifest["pool"]["sha256"]:
        raise ValueError("Stage 4 v2 requires the rebuilt internal cache and its matching v2 manifest")
    sources = [Path(__file__),code/"step1_build_cache.py",code/"step2_phase0_showdown.py"]
    sources += [code/"src"/(n+".py") for n in ("hw_guard","checkpoint_ledger","deltajoint_config",
        "deltajoint_model","showdown_neural","showdown_windows","showdown_metrics","copula_mtcp",
        "stage4_models","stage4_windows","stage4_artifacts")]
    return dict(epochs=args.epochs,patience=args.patience,tree_rounds=args.tree_rounds,train_cap=args.train_cap,
                seeds=seeds,folds=sorted({f for m,f in contexts if m in ("cv","group")}),
                confirmatory_folds=[2,3,4],lolo_labs=[LABS[f] for m,f in contexts if m=="lolo"],
                verification_subset_label="Phase-0/0.5-Held-Out Verification Folds (Folds 2-4, post-remediation)",
                external=bool(args.timing_probe or "external" in args.regimes),timing_only=args.timing_probe,
                models=list(MODELS),batch=256,precision="IEEE fp32",n_boot=10000,n_draws=256,alpha=.1,
                source_sha256={p.name:digest(p) for p in sorted(set(sources))},
                main_cache_sha256=cache_sha,
                external_window_seed=2026,
                external_cache_sha256=manifest["external"]["sha256"])


def analysis_source_hashes():
    code=Path(__file__).resolve().parent
    return {p.name:digest(p) for p in (code/"src"/"stage4_statistics.py",code/"step4_xai_and_latency.py")}


def plan(args):
    regimes = set(args.regimes.split(","))
    folds = list(dict.fromkeys(int(s) for s in args.folds.split(",")))
    seeds = list(dict.fromkeys(int(s) for s in args.seeds.split(",")))
    labs = list(dict.fromkeys(args.lolo_labs.split(",")))
    if (not regimes.issubset({*PRIMARY,"external"}) or not set(folds).issubset(range(5)) or
            min(seeds)<0 or not set(labs).issubset(LABS) or not 1<=args.train_cap<=128 or
            min(args.epochs,args.patience,args.tree_rounds)<1 or args.budget_minutes<=0):
        raise ValueError("Invalid regimes, folds, labs, seeds, cap or budget")
    if args.timing_probe:
        return [("cv",0),("group",0)], [42]
    if "external" in regimes:
        regimes.add("cv")
    return [(m,f) for m in PRIMARY if m in regimes for f in
            ([LABS.index(lab) for lab in labs] if m=="lolo" else folds)], seeds


def predict_rows(fit, rows, unit):
    mu,sigma = fit.predict(rows)
    return dict(mu=mu,sigma=sigma,y=rows.y,mask=rows.mask,cell_ids=rows.cell_ids,
                unit_ids=rows.groups if unit=="group" else rows.cell_ids,labs=rows.labs,width=rows.width)


def internal_panels(data, mode):
    result = {PRIMARY[mode]:data[PRIMARY[mode]], "all_windows":data["outer_test"]}
    if mode=="group":
        result["outer_cell"] = data["outer_cell"]
    return result


def proxy_external_panels(data):
    # Development-cell timing replica. Only public aggregate external counts enter
    # this function. At most floor(32366/5) independent non-overlapping windows.
    cells = np.unique(data["outer_cell"].cell)[:95]
    if len(cells)<95:
        raise ValueError("Development timing replica requires 95 eligible cells")
    by_cell = dict(zip(cells, ["MICH"]*40+["XJTU"]*55))
    panels = {}
    for kind,key in (("all_windows","outer_test"),("outer_cell","outer_cell")):
        real = data[key]
        keep = np.flatnonzero(np.isin(real.cell,cells))
        if kind=="all_windows":
            keep = np.resize(keep,32366//5)
        view = take_rows(real,keep)
        labs = np.array([by_cell[c] for c in view.cell])
        add_external_cohorts(panels, kind, view, labs, np.isin(view.cell, cells[-8:]))
    return panels


class ExternalSource:
    def __init__(self, probe):
        self.probe = probe
        self.cache = None
        self.by_seed = {}

    def get(self, data, window_seed):
        if window_seed not in self.by_seed:
            if self.probe:
                panels = proxy_external_panels(data)
            else:
                if self.cache is None:
                    path=CACHE_DIR/"deltajoint_external_cache.npz"
                    expected=read_json(CACHE_DIR/"deltajoint_manifest.json")["external"]["sha256"]
                    if digest(path)!=expected:
                        raise ValueError("External archive does not match the frozen manifest")
                    self.cache = load_cache(path)
                    if np.intersect1d(self.cache["cell_ids"],data["train"]._cache["cell_ids"]).size:
                        raise ValueError("An external cell ID overlaps the internal inventory")
                panels = external_panels(self.cache,window_seed)
            self.by_seed[window_seed] = panels
        return self.by_seed[window_seed]


def external_predictions(fit, parts, probe):
    out = {}
    for kind in ("all_windows","outer_cell"):
        key = "external/EXTERNAL_POOLED/"+kind
        pooled = parts[key]
        raw = predict_rows(fit,pooled,"cell")
        if probe:
            mich_cells = parts["external/MICH/"+kind].cell
            raw["labs"] = np.where(np.isin(pooled.cell,mich_cells),"MICH","XJTU")
            raw["cell_ids"] = np.char.add("runtime_replica/",np.asarray(raw["cell_ids"],dtype=str))
            raw["unit_ids"] = raw["cell_ids"]
        out[key] = raw
        for panel, subset in parts.items():
            if panel == key or panel == "external/XJTU/" + kind or not panel.endswith("/" + kind):
                continue
            keep = np.isin(pooled.cell, subset.cell)
            out[panel] = {k:v[keep] for k,v in raw.items()}
        out["external/XJTU/" + kind] = out["external/XJTU_All/" + kind]
    return out


def score(fitted, name, mode, fold, seed, data, external, args, destination, cache_sha256=None):
    from src.stage4_artifacts import save_bundle
    scope = "group" if mode=="group" else "cell"
    rows = internal_panels(data,mode)
    predictions = {}
    inference = 0.
    def predict(part):
        nonlocal inference
        start = time.perf_counter()
        raw = predict_rows(fitted,part,scope)
        inference += time.perf_counter()-start
        return raw
    def after_calibration():
        nonlocal inference
        predictions.update({k:predict(v) for k,v in rows.items()})
        if mode=="cv" and external is not None:
            start = time.perf_counter()
            extra = external.get(data,2026)
            predictions.update(external_predictions(fitted,extra,args.timing_probe))
            inference += time.perf_counter()-start
            rows.update(extra)
        return {k:v for k,v in predictions.items() if not k.startswith("external/XJTU/")}
    tick = time.perf_counter()
    scale = masked_location_scale(data["train"].y,data["train"].mask)[1]
    report,losses = evaluate_model(predict(data["val_es"]),lambda:predict(data["cal_cp"]),
                after_calibration,scale,full=True,draw_seed=2026+fold,n_draws=256)
    for kind in ("all_windows", "outer_cell"):
        legacy = f"external/XJTU/{kind}"
        if legacy in predictions:
            canonical = f"external/XJTU_All/{kind}"
            report["panels"][legacy] = report["panels"][canonical]
            losses[legacy] = losses[canonical]
    score_seconds = time.perf_counter()-tick-inference
    artifacts = None
    representative = 0 if args.timing_probe else 2
    save = mode in ("cv", "group")
    if fold==representative and seed==42 and save:
        root = destination / f"xai_artifacts_f{fold}_s{seed}"
        keys = [k for k in rows if not args.timing_probe or not k.startswith("external/")]
        save_bundle(root,mode,name,fitted,{k:rows[k] for k in keys},{k:predictions[k] for k in keys},
                    fold=fold,seed=seed,geometry=report["calibration_geometry"],cache_sha256=cache_sha256)
        artifacts = root.name
    record = dict(model=name,split_mode=mode,fold=fold,seed=seed,report=report,cell_losses=losses,
                held_out_lab=LABS[fold] if mode=="lolo" else None,history=fitted.history,
                inference_seconds=inference,calibration_metrics_seconds=score_seconds,
                target_training_scale=scale.tolist(),artifacts=artifacts,hardware=GUARD.summary_dict())
    return record


def execute_fold(cache,mode,fold,seeds,args,destination,store,external,deadline):
    from src.stage4_models import fit_stage4, prepare_fold_models
    tick = time.perf_counter()
    guard = lambda: check_deadline(deadline)
    unit_mode = "group" if mode=="group" else "cv"
    split = get_lolo_split(cache,fold) if mode=="lolo" else get_four_way_split(cache,fold,mode)
    data = build_fold_data(cache,split,2026+fold,unit_mode,train_cap=args.train_cap)
    identities = {k:window_identity(v) for k,v in data.items()}
    for part in ("train","val_es"):
        for diff in (False,True):
            data[part].tab(diff)
    prepared = prepare_fold_models(data["train"],data["val_es"],deadline=deadline)
    setup_seconds = time.perf_counter()-tick
    def fit(name,seed,anchor=None):
        guard()
        print(f"START {mode}/{fold}/{seed} {name}",flush=True)
        before = time.perf_counter()
        cpu_only = name in TREE_JOBS or name.endswith("_NLLTreeScale")
        model = fit_stage4(name,data["train"],data["val_es"],None if cpu_only else prepared,
                           mode=unit_mode,seed=seed,epochs=args.epochs,patience=args.patience,
                           tree_rounds=args.tree_rounds,anchor=anchor,deadline=deadline)
        active_rows = data["train"] if cpu_only else prepared.train.part
        if window_identity(active_rows)!=identities["train"]:
            raise RuntimeError(f"{name} fitted different training-window rows")
        return model,time.perf_counter()-before
    def assess(name,fitted,seconds,seed):
        guard()
        r = score(fitted,name,mode,fold,seed,data,external,args,destination,store.cache_sha256)
        r.update(train_seconds=seconds,window_identity=identities)
        return r
    for seed in seeds:
        key = f"{mode}_{fold}_{seed}"
        started = time.perf_counter()
        def commit(job,records):
            if any(r["window_identity"]!=identities for r in records):
                raise RuntimeError("Unpaired training windows")
            store.commit(key,job,records)
            print(f"DONE {key} {', '.join(r['model'] for r in records)}",flush=True)
        missing = [n for n in (*TREE_JOBS,*GPU_JOBS) if not store.done(key,n)]
        if not missing:
            continue
        # One six-thread CPU tree stream; all CUDA fits, including heads grafted
        # onto frozen trees, run sequentially on the main thread.
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = {name:worker.submit(fit,name,seed) for name in TREE_JOBS if name in missing}
            def finish_trees(wait=False):
                for name,future in list(pending.items()):
                    if not wait and not future.done():
                        continue
                    tree,seconds = future.result()
                    records = [assess(name,tree,seconds,seed)]
                    for paired in SCALE_PAIRS.get(name, ()):
                        hybrid,seconds = fit(paired,seed,tree)
                        records.append(assess(paired,hybrid,seconds,seed))
                        del hybrid
                    commit(name,records)
                    del pending[name],tree
            for name in GPU_JOBS:
                finish_trees()
                if name in missing:
                    fitted,seconds = fit(name,seed)
                    commit(name,[assess(name,fitted,seconds,seed)])
                    del fitted
            finish_trees(wait=True)
        store.context(key,time.perf_counter()-started,setup_seconds,len(missing)==len(TREE_JOBS)+len(GPU_JOBS))
    del prepared,data
    gc.collect()
    torch.cuda.empty_cache()


def check_deadline(deadline):
    GUARD.check("stage4 context")
    if time.monotonic()>=deadline:
        raise TimeoutError("Stage 4 wall-clock budget reached")


class Results:
    """Anchor and its scale variant commit as one atomic unit."""
    def __init__(self, destination, spec):
        self.root = destination
        self.cache_sha256 = spec.get("main_cache_sha256")
        self.hash = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        path = destination/"design.json"
        if path.exists() and read_json(path)!=spec:
            raise ValueError("This directory holds a different design; use a separate --out-dir")
        atomic_json(path,spec)
        self.files = destination/"runs"
        self.ledger = AtomicCheckpointLedger(destination/"stage4_ledger.json")
        self.clock_file = destination/"active_runtime.json"
        self.prior = read_json(self.clock_file) if self.clock_file.exists() else dict(seconds=0.,contexts={})
        self.started = time.monotonic()
        self.previous = self.prior["seconds"]
        self.prior_hardware = self.prior.get("hardware",{})
        self.checked = set()
        self.verified_artifacts = {}

    def bundle_hashes(self,run):
        if not run["artifacts"]:
            return {}
        root=self.root/run["artifacts"]
        folder=root/run["split_mode"]/run["model"]
        manifest=folder/"bundle.json"
        entry=read_json(manifest)
        if (entry["model"], entry["mode"], entry["fold"], entry["seed"])!=(
                run["model"],run["split_mode"],run["fold"],run["seed"]):
            raise ValueError("Representative artifact does not match its fit")
        members={manifest,folder/entry["weights"]}
        if "calibration_geometry" in entry:
            geometry = folder/entry["calibration_geometry"]
            if digest(geometry) != entry["calibration_geometry_sha256"]:
                raise ValueError("Calibration geometry does not match the bundle digest")
            members.add(geometry)
        for p in entry["panels"].values():
            members.add(folder/p["predictions"])
            if "inputs" in p:
                members.add(root/p["inputs"])
        return {str(p.relative_to(self.root)):digest(p) for p in members}

    def verify_artifacts(self,receipts):
        for rel,checksum in receipts.items():
            if self.verified_artifacts.get(rel)==checksum:
                continue
            if digest(self.root/rel)!=checksum:
                raise RuntimeError("Representative artifact checksum mismatch: "+rel)
            self.verified_artifacts[rel]=checksum

    def done(self,ctx,job):
        token = ctx+"_"+job
        if token in self.checked:
            return True
        path = self.files/(token+".json")
        if not path.exists():
            if self.ledger.is_done(token):
                raise RuntimeError(f"Missing committed job {token}")
            return False
        fingerprint = digest(path)
        if self.ledger.is_done(token):
            receipt=self.ledger.get(token)
            if receipt["sha256"]!=fingerprint:
                raise RuntimeError("Corrupt checkpoint: "+token)
            self.verify_artifacts(receipt.get("artifacts",{}))
        else:
            data=read_json(path)
            if data["design"]!=self.hash or data["job"]!=token:
                raise RuntimeError("Uncommitted checkpoint belongs to a different job")
            self.verify_artifacts(data["artifacts"])
            self.ledger.mark_done(token,dict(sha256=fingerprint,artifacts=data["artifacts"]))
        self.checked.add(token)
        return True

    def commit(self,ctx,job,records):
        token = ctx+"_"+job
        path = self.files/(token+".json")
        receipts={}
        for r in records:
            receipts.update(self.bundle_hashes(r))
        atomic_json(path,dict(design=self.hash,job=token,runs=records,artifacts=receipts))
        self.ledger.mark_done(token,dict(sha256=digest(path),artifacts=receipts))
        self.checked.add(token)
        self.charge()

    def charge(self):
        self.prior["seconds"] = self.previous+time.monotonic()-self.started
        self.prior["hardware"] = session_hardware = GUARD.summary_dict()
        for k,old in self.prior_hardware.items():
            if k.startswith("peak_"):
                session_hardware[k] = max(old,session_hardware[k])
            elif k=="flush_events":
                session_hardware[k] += old
        atomic_json(self.clock_file,self.prior)

    def context(self,key,seconds,prep,uninterrupted):
        self.prior["contexts"][key]=dict(context_seconds=seconds,setup_seconds=prep,
                                          entire_context_measured=uninterrupted)
        self.charge()

    def records(self, contexts, seeds):
        records=[]
        for mode,fold in contexts:
            for seed in seeds:
                key=f"{mode}_{fold}_{seed}"
                for job in (*TREE_JOBS,*GPU_JOBS):
                    if self.done(key,job):
                        batch=read_json(self.files/(key+"_"+job+".json"))["runs"]
                        for run in batch:
                            # The full unit sums remain in the immutable job. Only
                            # confirmatory CV/group panels need them in memory.
                            keep={"all_windows",PRIMARY[mode]} if mode in ("cv","group") else set()
                            run["cell_losses"]={k:v for k,v in run["cell_losses"].items() if k in keep}
                        records.extend(batch)
        return records


def run_suite(args,spec,contexts,seeds,destination):
    store=Results(destination,spec)
    deadline=store.started+args.budget_minutes*60-store.previous
    cache=load_cache(CACHE_DIR/"deltajoint_cache.npz")
    ext=ExternalSource(args.timing_probe) if spec["external"] else None
    stop=None
    try:
        for mode,fold in contexts:
            if all(store.done(f"{mode}_{fold}_{s}",n) for s in seeds for n in (*TREE_JOBS,*GPU_JOBS)):
                continue
            check_deadline(deadline)
            execute_fold(cache,mode,fold,seeds,args,destination,store,ext,deadline)
    except TimeoutError as e:
        stop=str(e)
    finally:
        store.charge()
    complete=all(store.done(f"{m}_{f}_{s}",n) for m,f in contexts for s in seeds for n in (*TREE_JOBS,*GPU_JOBS))
    if args.timing_probe:
        if not complete:
            raise TimeoutError("Probe incomplete; completed atomic jobs can be resumed")
        return store
    from src.stage4_statistics import summarize_stage4
    records=store.records(contexts,seeds)
    full_folds = all(sorted(f for m,f in contexts if m==mode)==list(range(5))
                     for mode in {m for m,_ in contexts} & {"cv","group"})
    summary=summarize_stage4(records,n_boot=10000,seed=2026) if complete and records and full_folds else None
    store.charge()
    meta=dict(design=spec,complete=complete,stop_reason=stop,n_runs=len(records),selected_contexts=contexts,
              seeds=seeds,summary=summary,timing=store.prior,hardware=store.prior["hardware"],job_directory="runs",
              analysis_source_sha256=analysis_source_hashes())
    atomic_json(destination/"stage4_full_results.json",meta)
    return complete


def time_statistics(records):
    """Time the real bootstrap shapes on relabelled development records only."""
    from src.stage4_statistics import summarize_stage4
    replicas=[]
    for r in records:
        for fold in range(5):
            losses = {p:{f"{fold}:{u}":v for u,v in d.items()} for p,d in r["cell_losses"].items()}
            for seed in SEEDS:
                replicas.append(dict(r,fold=fold,seed=seed,cell_losses=losses))
    tick=time.perf_counter()
    result = summarize_stage4(replicas,n_boot=10000,seed=2026)
    return time.perf_counter()-tick,len(result["tests"])


def measure_xai(destination):
    import subprocess
    script=Path(__file__).with_name("step4_xai_and_latency.py")
    tick=time.perf_counter()
    subprocess.run([sys.executable,"-B",str(script),"--bundle-dir",str(destination/"xai_artifacts_f0_s42"),
                    "--output",str(destination/"development_xai.json")],check=True)
    return time.perf_counter()-tick


def timing_report(store,args,destination):
    contexts=store.prior["contexts"]
    if any(not v["entire_context_measured"] for v in contexts.values()) or len(contexts)!=2:
        raise RuntimeError("Timing requires uninterrupted full-roster contexts for both regimes")
    cv,group=contexts["cv_0_42"],contexts["group_0_42"]
    records=store.records([("cv",0),("group",0)],[42])
    stats_seconds,n_tests=time_statistics(records)
    xai_seconds=measure_xai(destination)
    manifest=read_json(CACHE_DIR/"deltajoint_manifest.json")
    cold=float(manifest["cold_start_seconds"])
    # Conservative: use the measured CV context including proxy external scoring,
    # checkpoint and bundle writes for each of the six unseen LOLO laboratories.
    fit_cost=55*cv["context_seconds"]+25*group["context_seconds"]
    prep_cost=11*cv["setup_seconds"]+5*group["setup_seconds"]
    warm=fit_cost+prep_cost+stats_seconds+xai_seconds
    total=warm+cold
    return dict(cap=args.train_cap,epochs=args.epochs,patience=args.patience,tree_rounds=args.tree_rounds,
                complete_models=len(records),contexts=contexts,per_model=[{k:r[k] for k in
                    ("model","split_mode","train_seconds","inference_seconds","calibration_metrics_seconds")}
                    for r in records],stage4_bootstrap_seconds=stats_seconds,timed_tests=n_tests,
                development_xai_and_latency_seconds=xai_seconds,cache_cold_seconds=cold,
                extrapolated_fold_setup_seconds=prep_cost,projected_context_seconds=fit_cost,
                warm_projected_hours=warm/3600,cold_projected_hours=total/3600,
                projected_within_3p5h=total<=3.5*3600,hardware=GUARD.summary_dict(),
                analysis_source_sha256=analysis_source_hashes(),fit_design_sha256=store.hash,
                assumptions="One development fold and seed per design. 25 CV + 25 group + 30 LOLO "
                            "per predictor; LOLO approximated by measured CV including external overhead. "
                            "16 setups. External timing uses 95 development cells and 6473 mixed-width "
                            "development rows as a runtime replica. Real external labels stay sealed. "
                            "Bootstrap and XAI timed on development data. Runtime is a projection, not a bound.")


def main():
    args=parser().parse_args()
    contexts,seeds=plan(args)
    destination=args.out_dir.resolve()
    if WORKSPACE.resolve() not in destination.parents:
        raise ValueError("Outputs must be under the authorized workspace")
    if args.timing_probe:
        results=[]
        caps=[args.train_cap]
        if args.train_cap==64:
            caps.append(48)
        for cap in caps:
            args.train_cap=cap
            path=destination/f"timing_cap{cap}"
            info=design(args)
            if (path/"design.json").exists() and read_json(path/"design.json")!=info:
                version=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:12]
                path=destination/f"timing_cap{cap}_{version}"
            store=run_suite(args,info,contexts,seeds,path)
            report=timing_report(store,args,path)
            results.append(report)
            atomic_json(destination/"timing_probe_stage4.json",
                        dict(measurements=results,limit_hours=3.5,recommended_train_cap=next(
                            (r["cap"] for r in results if r["projected_within_3p5h"]),None),
                             hardware=GUARD.summary_dict()))
            print(f"PROJECTION cap={cap} {report['cold_projected_hours']:.3f} h",flush=True)
            if report["projected_within_3p5h"]:
                break
        return 0
    spec=design(args)
    ok=run_suite(args,spec,contexts,seeds,destination)
    return 0 if ok else 2


if __name__=="__main__":
    sys.exit(main())
