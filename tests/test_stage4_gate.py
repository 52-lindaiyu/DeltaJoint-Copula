"""Small Stage 4 acceptance fixtures using the production estimators and cache."""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE/"src"), str(CODE)]
import hw_guard

from contextlib import ExitStack
from functools import lru_cache
from itertools import combinations
import os
import time
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import t as student_t

import step1_build_cache as builder
import step2_phase0_showdown as phase0
import step3_full_benchmark as benchmark
from src import deltajoint_config as cfg, showdown_metrics as metrics
from src import showdown_neural, stage4_models as models, stage4_statistics as stats
from src.deltajoint_model import local_curve_statistics
from src.showdown_windows import WindowSet
from src.stage4_windows import get_lolo_split

REPORT = {}
CACHE = cfg.WORKSPACE / os.environ.get("DELTAJOINT_TEST_CACHE_DIR", cfg.CACHE_DIR)
REPORT_DIR = (cfg.WORKSPACE / "data/results_008/remediation_gates"
              if "DELTAJOINT_TEST_CACHE_DIR" in os.environ else benchmark.ROOT)


@lru_cache(maxsize=1)
def main_cache():
    return builder.load_cache(CACHE/"deltajoint_cache.npz")


def training_fixture(cache, indices):
    """Only this deliberately small gate selects complete outcomes for OOF stress."""
    groups, rows = set(), []
    for cell in indices:
        group = cache["groups"][cell]
        if group in groups:
            continue
        a,b = cache["cell_offsets"][cell:cell+2]
        starts = [k for k in builder.iter_eval_windows(cache["cycle_numbers"][a:b],5)
                  if cache["M_vel"][a+k+4]]
        if len(starts) < 4:
            continue
        for j in np.linspace(0,len(starts)-1,4,dtype=int):
            rows.append((cell,starts[j],5))
        groups.add(group)
        if len(groups) == 18:
            break
    if len(groups) < 9:
        raise AssertionError("Insufficient independent groups for OOF fixture")
    return WindowSet(cache,rows)


def sentinel_views(cache, candidates):
    for cell in candidates:
        a,b = cache["cell_offsets"][cell:cell+2]
        numbers = cache["cycle_numbers"][a:b]
        valid = [i for i in builder.iter_eval_windows(numbers,20) if i>1 and i+20<len(numbers)-1]
        if valid:
            break
    else:
        raise AssertionError("No internal test cell has a middle window and context on both sides")
    raw = {k:cache[k][a:b].copy() for k in ("Z_cyc","cycle_numbers","Y","M_vel")}
    raw.update({k:cache[k][[cell]].copy() for k in ("labs","static","groups","cell_ids")})
    raw["cell_offsets"] = np.array([0,b-a])
    parts = []
    for width in cfg.WINDOW_LENGTHS:
        first = valid[0]
        row = [(0,first,width)]
        # Separate interventions ensure two independent effects cannot cancel.
        variants = []
        for intervention in ("out_of_window", "cycle_offset"):
            changed = dict(raw)
            if intervention == "out_of_window":
                z = raw["Z_cyc"].copy()
                z[:first] = -1234.
                z[first+width:] = 9876.
                changed["Z_cyc"] = z
                changed["Y"] = np.full_like(raw["Y"],123.)
                changed["M_vel"] = ~raw["M_vel"].astype(bool)
            else:
                changed["cycle_numbers"] = raw["cycle_numbers"] + 500
            variants.append(WindowSet(changed,row))
        parts.append((WindowSet(raw,row), variants))
    return parts


def probability_fixture(prefix,n,rng):
    y = rng.normal(0,.25,(n,4))
    y[:,3] += 3.
    sigma = rng.uniform(.2,.4,size=y.shape)
    mask = np.ones_like(y,dtype=bool)
    mask[::6,2] = False
    labels = np.array([f"{prefix}-{i:03d}" for i in range(n)])
    return dict(y=y,mu=y+.3*rng.standard_normal(y.shape),sigma=sigma,mask=mask,
                cell_ids=labels,unit_ids=labels.copy(),labs=np.repeat("internal",n),
                width=np.resize(cfg.WINDOW_LENGTHS,n))


class Stage4Gate(unittest.TestCase):
    def test_neural_scale_100sigma_glitch_no_underflow(self):
        torch.manual_seed(131)
        rng=np.random.default_rng(131)
        sd=torch.tensor([.03,.07,.005,1.7])
        seq,tab,meta=torch.randn(16,5,32,12),torch.randn(16,76),torch.randn(16,4)
        seq[0,2,13,0] += 100.
        tab[0,0] += 100.
        errors=rng.normal(size=(128,4))
        minimum={}
        for name in (*models.NEURAL,"NeuralScale"):
            with self.subTest(name=name),torch.no_grad():
                model=(models._TabScale() if name=="NeuralScale" else models.make_model(name)).eval()
                if name=="NeuralScale":
                    latent,mu=tab,torch.zeros(16,4)
                else:
                    latent=model.encode_tab(tab) if getattr(model,"tabular",False) else model.encode(seq,meta)
                    mu=model.point_from_latent(latent)*sd
                self.assertIsInstance(model.scale_head[0],torch.nn.LayerNorm)
                for forced in (False,True):
                    if forced:
                        model.scale_head[-1].weight.zero_()
                        model.scale_head[-1].bias.fill_(-120.)
                    sigma=(model.scale_from_latent(latent)*sd).numpy()
                    self.assertTrue(np.isfinite(sigma).all() and (sigma >= (1e-3*sd).numpy()).all())
                    residual=errors / (np.tile(sigma,(8,1))/sd.numpy())
                    cp=metrics.GaussianEllipsoidCP().fit(residual[:64],unit_ids=np.arange(64))
                    cp.calibrate(residual[64:],unit_ids=np.arange(64,128))
                    lower,upper=cp.intervals(mu.numpy(),sigma)
                    self.assertTrue(np.isfinite(upper-lower).all() and (upper>lower).all())
                minimum[name]=float((sigma/sd.numpy()).min())
        REPORT["neural_scale_glitch"]=dict(input_standard_deviations=100.,minimum_by_model=minimum)

    def test_nll_tree_scale_fisher_roundtrip_and_counts(self):
        import io
        from step4_xai_and_latency import model_counts
        raw=np.array([-100.,-.5,0.,1.,100.])
        error=np.array([1e-4,.4,50.,-3.,1e-4])
        s=np.clip(raw-.3,-6.9,6.9)
        sq=error**2*np.exp(-2*s)
        cost,grad,hess=models.fisher_gaussian_nll(raw,error,-.3)
        np.testing.assert_allclose(cost,s+.5*sq)
        np.testing.assert_allclose(grad,np.clip(1.-sq,-20.,20.))
        np.testing.assert_array_equal(hess,np.full(5,2.))
        self.assertLessEqual(np.abs(grad/hess).max(),10.)

        class Rows:
            def __init__(self,n,seed):
                rng=np.random.default_rng(seed)
                self.table=rng.normal(size=(n,76)).astype(np.float32)
                self.width=np.full(n,5)
                self.first=np.arange(n)
                self.cell_ids=np.array([f"{seed}-c{i//2}" for i in range(n)])
                self.groups=np.array([f"{seed}-g{i//4}" for i in range(n)])
                self.y=(rng.normal(size=(n,4))*(.1 if seed==23 else 1.)).astype(np.float32)
                self.mask=np.ones((n,4),dtype=bool)
                self.mask[::4,2]=False
            def tab(self,diff_only=False):
                return self.table

        results={}
        for engine in ("LGBM","XGB"):
            with self.subTest(engine=engine):
                train,val,outer=(Rows(n,s) for n,s in ((192,11),(192,23),(16,29)))
                anchor_name=engine+"_LocalDiff"
                name=anchor_name+"_NLLTreeScale"
                anchor=models.fit_stage4(anchor_name,train,val,mode="cv",seed=42,tree_rounds=3)
                # Point weights are already frozen. Plant both 1e-4- and 50-SD residuals.
                val.y[:24]=anchor.predict_point(val)[:24]+1e-4*anchor.scale
                val.y[24]=anchor.predict_point(val)[24]+50.*anchor.scale
                fitted=models.fit_stage4(name,train,val,mode="cv",seed=42,tree_rounds=3,anchor=anchor)
                e=(val.y-anchor.predict_point(val))/anchor.scale
                def fit_rms(ids):
                    rms=[np.sqrt(np.mean(e[ids[val.mask[ids,c]],c]**2)) for c in range(4)]
                    return np.clip(np.log(np.maximum(rms,1e-3)),-6.9,6.9)
                folds=cfg.make_val_oof_splits(val.cell_ids,val.groups,"cv",42)
                for (fit,stop,_),detail in zip(folds,fitted.history["scale_oof"]):
                    np.testing.assert_allclose(detail["fit_spread_init"],fit_rms(fit),rtol=0.,atol=1e-12)
                    np.testing.assert_allclose(detail["refit_spread_init"],fit_rms(np.sort(np.r_[fit,stop])),
                                               rtol=0.,atol=1e-12)
                np.testing.assert_allclose(fitted.spread_init,fit_rms(np.arange(len(e))),rtol=0.,atol=1e-12)
                self.assertGreater(np.min(np.abs(fitted.spread_init)),1e-3)
                p,sigma=fitted.predict(outer)
                np.testing.assert_array_equal(p,anchor.predict(outer)[0])
                rel=sigma/anchor.scale
                self.assertTrue(np.isfinite(rel).all() and (rel>=np.exp(-6.9)).all() and (rel<=np.exp(6.9)).all())
                buf=io.BytesIO()
                torch.save(models.export_stage4(fitted),buf)
                length=buf.tell()
                buf.seek(0)
                restored=models.restore_stage4(torch.load(buf,map_location="cpu",weights_only=False))
                replay=restored.predict(outer)
                np.testing.assert_array_equal(replay[0],p)
                np.testing.assert_allclose(replay[1],sigma,atol=1e-6,rtol=0.)
                counts=model_counts(restored,name,length)
                self.assertEqual(counts["deployed_boosters"],8)
                results[name]=dict(boosters=counts["deployed_boosters"],spread_init=fitted.spread_init.tolist(),
                                   max_roundtrip_abs=float(np.abs(replay[1]-sigma).max()))
        REPORT["fisher_tree"]=results

    def test_hwm_monotone_energy_no_double_counting(self):
        def labels(q, i, v=None, t=None):
            q = np.asarray(q, dtype=float)
            v = np.full_like(q, 3.) if v is None else np.asarray(v, dtype=float)
            t = np.arange(len(q), dtype=float) if t is None else np.asarray(t, dtype=float)
            capacity, energy = builder._discharge_label(v, np.asarray(i, dtype=float), q, t, 1., 1.)
            self.assertLessEqual(energy, capacity * max(v) + 1e-12)
            return capacity, energy

        q, v = np.linspace(0., 1., 41), np.linspace(3.9, 2.9, 41)
        capacity, energy = labels(q, -np.ones_like(q), v)
        clean_error = abs(energy - np.sum(.5 * (v[1:] + v[:-1]) * np.diff(q)))
        self.assertEqual(capacity, 1.)
        self.assertLess(clean_error, 1e-12)
        cases = (
            # Carryover before charge has the larger qmax but the smaller span.
            ([1., 1.01, 0., 0., .25, .85], [-1,-1,1,-1,-1,-1], (.85, 2.55)),
            # The stray zero before real charge contributes zero discharge energy.
            ([0., 0., .1, .5, 1.], [-1,1,-1,-1,-1], (1., 2.7)),
            # A rest interrupts adjacency; the missing 0.2 Ah is never integrated.
            ([0., .3, .4, .5, .9], [-1,-1,0,-1,-1], (.9, 2.1)),
            # Counter reset without real charge: integrate only the new high.
            ([0., .6, 0., .4, .9], [-1,-1,-1,-1,-1], (.9, 2.7)),
            # First post-charge sample continues the epoch. A later reset must not split it.
            ([0., .5, .5, .6, .1, .9], [-1,-1,1,-1,-1,-1], (.9, 2.4)),
            ([0., .6, .6, .1, .9], [-1,-1,.003,-1,-1], (.9, 2.7)),
            # Exact span tie selects the epoch with larger qmax.
            ([.25, .75, 0., .5, 1.], [-1,-1,1,-1,-1], (1., 1.5)),
        )
        for counts, currents, expected in cases:
            with self.subTest(q=counts, i=currents):
                np.testing.assert_allclose(labels(counts, currents), expected, atol=1e-12, rtol=0)

        name = "MATR_b1c0.pkl"
        records = builder.iter_raw_cells("MATR", skip=set(cfg.load_label_map("MATR")) - {name})
        try:
            found, raw, _ = next(records)
            self.assertEqual(found, name)
            cycle = next(c for c in raw["cycle_data"] if c["cycle_number"] == 148)
            a = builder._arrays(cycle)
            qnom, low, high = cfg.resolve_nameplate("MATR", name, raw)
            q, energy_mid = builder._discharge_label(a[0], a[1], a[3], a[4], qnom, (low + high)/2)
        finally:
            records.close()
        self.assertAlmostEqual(energy_mid, 1.0784350128960802, places=10)
        self.assertAlmostEqual(q, .9767410909090909, places=10)
        REPORT["discharge_labels"] = dict(clean_monotone_error=clean_error,
                                          MATR_b1c0_cycle_148_SOH_E_mid=energy_mid)

    def test_checkpoint_includes_deployment_artifacts(self):
        REPORT_DIR.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=REPORT_DIR) as tmp:
            root=Path(tmp)
            item=dict(model="GatedDeltaNet_LocalDiff",split_mode="cv",fold=2,seed=42,
                      artifacts="xai_artifacts_f2_s42")
            folder=root/item["artifacts"]/"cv"/item["model"]
            folder.mkdir(parents=True)
            (folder/"weights.pt").write_bytes(b"fixture")
            geometry = folder/"calibration_geometry.json"
            benchmark.atomic_json(geometry, {"methods":{}})
            benchmark.atomic_json(folder/"bundle.json",dict(model=item["model"],mode="cv",
                                  fold=2,seed=42,weights="weights.pt",panels={},
                                  calibration_geometry=geometry.name,calibration_geometry_sha256=benchmark.digest(geometry)))
            spec=dict(stage="integrity_fixture")
            benchmark.Results(root,spec).commit("cv_2_42",item["model"],[item])
            self.assertTrue(benchmark.Results(root,spec).done("cv_2_42",item["model"]))
            saved = geometry.read_bytes()
            geometry.write_bytes(b"{}")
            with self.assertRaisesRegex(RuntimeError,"artifact checksum"):
                benchmark.Results(root,spec).done("cv_2_42",item["model"])
            geometry.write_bytes(saved)
            (folder/"weights.pt").write_bytes(b"different")
            with self.assertRaisesRegex(RuntimeError,"artifact checksum"):
                benchmark.Results(root,spec).done("cv_2_42",item["model"])
        REPORT["resume_integrity"]=dict(valid_bundle_resumed=True,changed_weight_detected=True,
                                        changed_geometry_detected=True)

    def test_all_models_blind_predictions_frozen_means_and_real_oof(self):
        cache = main_cache()
        fold = cfg.get_four_way_split(cache,0,"group")
        train, val = (training_fixture(cache,fold[r]) for r in ("train","val_es"))
        paired_views = sentinel_views(cache,fold["outer_test"])
        prep = models.prepare_fold_models(train,val)
        seed = 42
        splits = cfg.make_val_oof_splits(val.cell_ids,val.groups,"group",seed)
        seen = np.zeros(len(val),dtype=int)
        for fit, stop, hold in splits:
            seen[hold] += 1
            for x,y in combinations((fit,stop,hold),2):
                self.assertTrue(set(val.groups[x]).isdisjoint(val.groups[y]))
        np.testing.assert_array_equal(seen,1)
        anchors = {}
        fit_calls={}
        for name in models.MODELS:
            with self.subTest(name=name), ExitStack() as stack:
                is_tree = name.startswith(("LGBM","XGB")) and not name.endswith("_NeuralScale")
                if name.endswith("_NLLTreeScale"):
                    observed = stack.enter_context(patch.object(models,"_fisher_spread",wraps=models._fisher_spread))
                elif is_tree and name.startswith("XGB"):
                    observed = stack.enter_context(patch.object(models,"_xgb_spread",wraps=models._xgb_spread))
                elif is_tree:
                    observed = stack.enter_context(patch.object(phase0,"scale_tree",wraps=phase0.scale_tree))
                else:
                    observed = stack.enter_context(patch.object(showdown_neural,"_scale_rounds",wraps=showdown_neural._scale_rounds))
                anchor = anchors.get(name.rsplit("_",1)[0]) if name.endswith(("_NeuralScale","_NLLTreeScale")) else None
                fit = models.fit_stage4(name,train,val,prep,mode="group",seed=seed,epochs=1,patience=1,
                                        tree_rounds=2,scale_epochs=2,scale_patience=1,anchor=anchor)
                if name in ("LGBM_LocalDiff","XGB_LocalDiff"):
                    anchors[name] = fit
                vm, vs = fit.predict(val)
                self.assertTrue(np.isfinite(vm).all() and np.isfinite(vs).all() and np.all(vs>0))
                oof = fit.val_sigma if hasattr(fit,"val_sigma") else (fit.sigma_oof*prep.y_std).cpu().numpy()
                np.testing.assert_array_equal(vs,oof)
                for j,(train_ids,stop_ids,hold_ids) in enumerate(splits):
                    history = fit.history["scale_oof"][j]
                    for key,ids in zip(("fit_units","stop_units","hold_units"),(train_ids,stop_ids,hold_ids)):
                        self.assertEqual(set(history[key]),set(val.groups[ids]))
                    union = np.sort(np.r_[train_ids,stop_ids])
                    if is_tree:
                        for c in range(4):
                            first, refit = observed.call_args_list[8*j+2*c:8*j+2*c+2]
                            np.testing.assert_array_equal(first.args[2],train_ids[val.mask[train_ids,c]])
                            np.testing.assert_array_equal(first.args[3],stop_ids[val.mask[stop_ids,c]])
                            np.testing.assert_array_equal(refit.args[2],union[val.mask[union,c]])
                    else:
                        first, refit = observed.call_args_list[2*j:2*j+2]
                        np.testing.assert_array_equal(first.args[4],train_ids)
                        np.testing.assert_array_equal(first.args[5],stop_ids)
                        np.testing.assert_array_equal(refit.args[4],union)
                self.assertEqual(len(observed.call_args_list),28 if is_tree else 7)
                fit_calls[name]=len(observed.call_args_list)
                if anchor is not None:
                    self.assertIs(anchor.point,fit.point)
                    np.testing.assert_array_equal(vm,anchor.predict(val)[0])
                for original, variants in paired_views:
                    mu,sigma = fit.predict(original)
                    self.assertTrue(np.isfinite(mu).all() and np.isfinite(sigma).all() and np.all(sigma>0))
                    if anchor is not None:
                        np.testing.assert_array_equal(mu,anchor.predict(original)[0])
                    for variant in variants:
                        actual = fit.predict(variant)
                        np.testing.assert_array_equal(actual[0],mu)
                        np.testing.assert_array_equal(actual[1],sigma)
        REPORT["models"]=dict(models=list(models.MODELS),model_count=len(fit_calls),
                               train_rows=len(train),val_rows=len(val),val_groups=len(set(val.groups)),
                               widths=list(cfg.WINDOW_LENGTHS),interventions=["outside_window","cycle_shift_500"],
                               max_abs_mu_difference=0.,max_abs_sigma_difference=0.,
                               frozen_tree_max_abs_point_difference=0.,scale_fit_call_counts=fit_calls)

    def test_local_moments_in_fp32_and_fp64(self):
        rng = np.random.default_rng(137)
        for dtype in (np.float32,np.float64):
            x = rng.uniform(-.25,.25,(4,20,32,12)).astype(dtype)
            arr=x.astype(np.float64)
            ref=np.concatenate((arr.mean(-2),arr.std(-2),arr.min(-2),arr.max(-2),
                                np.quantile(arr,.25,axis=-2),np.quantile(arr,.75,axis=-2),
                                arr[...,:16,:].mean(-2),arr[...,16:,:].mean(-2)),axis=-1)
            actual=local_curve_statistics(torch.from_numpy(x)).numpy()
            self.assertLess(np.max(np.abs(actual-ref)),1e-7)
            REPORT.setdefault("max_local_moment_abs_error",{})[np.dtype(dtype).name]=float(np.max(np.abs(actual-ref)))

    def test_six_lolo_splits_are_lab_disjoint(self):
        cache = main_cache()
        metadata = {k:cache[k] for k in ("labs","cell_ids","eligible_w5")}
        all_test=set()
        allowed=set(np.flatnonzero(cache["eligible_w5"]))
        for fold,held in enumerate(cfg.LABS):
            roles = get_lolo_split(metadata,fold)
            self.assertEqual(set(roles),set(cfg.PARTITIONS))
            self.assertEqual(set.union(*(set(v) for v in roles.values())),allowed)
            for a,b in combinations(roles.values(),2):
                self.assertTrue(set(a).isdisjoint(b))
            cells=set(roles["outer_test"])
            self.assertTrue(cells.isdisjoint(all_test))
            all_test.update(cells)
            self.assertEqual(set(cache["labs"][list(cells)]),{held})
            for role in ("train","val_es","cal_cp"):
                self.assertEqual(set(cache["labs"][roles[role]]),set(cfg.LABS)-{held})
            _, counts=np.unique(cache["labs"][roles["cal_cp"]],return_counts=True)
            self.assertGreaterEqual(counts.min(),9)
            REPORT.setdefault("lolo",{})[held]=dict(outer_cells=len(cells),
                    min_cal_cells_per_included_lab=int(counts.min()), n_cal=int(counts.sum()))
        self.assertEqual(all_test,allowed)

    def test_external_frozen_calibration_unseen_mondrian_and_unit_scores(self):
        rng=np.random.default_rng(2026)
        val,cal,test=[probability_fixture(p,n,rng) for p,n in (("val",64),("cal",80),("ext",32))]
        test["labs"][:] = "MICH"
        test["unit_ids"][::2]=test["unit_ids"][1::2]
        events=[]
        base=metrics.CopulaMTCP.__base__
        def observed(f,stage):
            def call(obj,*args,**kwargs):
                self.assertTrue(all(str(u).startswith(stage) for u in kwargs["unit_ids"]))
                events.append(stage)
                return f(obj,*args,**kwargs)
            return call
        class External:
            def get(self,data,seed):
                self_outer.assertEqual(events,["val"]*6+["cal"]*6)
                events.append("external")
                return {"unseen":test}
        self_outer=self
        class FixturePredictor:
            history = {}
            def predict(self,rows):
                return rows["mu"],rows["sigma"]
        # Run the real evaluation order in the Stage 4 driver; its external reader
        # can only open after all six independently fitted rules have finished calibration.
        from types import SimpleNamespace
        data={"train":SimpleNamespace(y=val["y"],mask=val["mask"]),"val_es":val,
              "cal_cp":cal,"outer_cell":test,"outer_test":test}
        def external_pred(fit,parts,probe):
            return {"external/MICH/outer_cell":parts["unseen"]}
        with ExitStack() as scope:
            for key,stage in (("fit","val"),("calibrate","cal")):
                scope.enter_context(patch.object(base,key,observed(getattr(base,key),stage)))
            scope.enter_context(patch.object(benchmark,"predict_rows",side_effect=lambda f,p,unit:p))
            scope.enter_context(patch.object(benchmark,"external_predictions",side_effect=external_pred))
            output=benchmark.score(FixturePredictor(),"fixture","cv",0,42,data,External(),
                                   SimpleNamespace(timing_probe=False),None)
        self.assertEqual(events,["val"]*6+["cal"]*6+["external"])
        panel="external/MICH/outer_cell"
        result=output["report"]["panels"][panel]
        self.assertEqual(result["regions"]["Mondrian"]["overall"]["inf_rate"],1.)
        self.assertIsNone(result["regions"]["Mondrian"]["overall"]["Joint_Winkler90"])
        unit=list(output["cell_losses"][panel].values())
        complete=sum(u["es_n"] for u in unit)
        self.assertEqual(complete,int(test["mask"].all(axis=1).sum()))
        REPORT["external_sentinel"]=dict(real_calibration_access_order=events,simulated_unseen_lab="MICH",
                    unseen_mondrian_inf_rate=result["regions"]["Mondrian"]["overall"]["inf_rate"],
                    complete_vector_count=complete,independent_units=len(unit))
        self.assertAlmostEqual(sum(u["es_sum"] for u in unit)/complete,result["probability"]["Energy_Score"])
        counts=np.sum([u["n"] for u in unit],axis=0)
        for method, region in result["regions"].items():
            scores=[u["winkler"][method] for u in unit]
            if sum(sum(s["inf_count"]) for s in scores):
                self.assertIsNone(region["overall"]["Joint_Winkler90"])
            else:
                expected=np.mean(np.sum([s["finite_sum"] for s in scores],axis=0)/counts)
                self.assertAlmostEqual(expected,region["overall"]["Joint_Winkler90"])
        for w in cfg.WINDOW_LENGTHS:
            keep=test["width"]==w
            self.assertEqual(result["by_width"][str(w)]["n_rows"],int(keep.sum()))
            self.assertIsNotNone(result["by_width"][str(w)]["Copula_Global"])

    def test_unit_weighted_copula_and_robust_ellipsoid_validity(self):
        ids = np.array(["a","a","a","b","c","c"])
        x = np.tile([1.,1.,2.,1.,2.,1.],(4,1)).T * [1.,.1,1.,5.]
        mask = np.ones_like(x,dtype=bool)
        mask[[0,3,5],2] = False
        uw = metrics.UnitWeightedCopulaMTCP().fit(x,unit_ids=ids,mask=mask)
        cap = 6/7
        np.testing.assert_array_equal(uw._fit_unit_ids,ids)
        from src.copula_mtcp import EmpiricalMargin
        np.testing.assert_array_equal(EmpiricalMargin(x[:,0]).p,EmpiricalMargin(x[:,0],p_cap=.55).p)
        np.testing.assert_array_equal(uw.margins[0].x,[0.,1.,2.])
        # At x=1 the mass is 13/18 and at x=2 it is 5/18.
        np.testing.assert_allclose(uw.margins[0].p,[0.,cap*13/31,cap],rtol=1e-14)
        # Target 2 has two observed units: a (one 1 and one 2), c (one 2).
        np.testing.assert_allclose(uw.margins[2].p,[0.,cap/5,cap],rtol=1e-14)
        for margin in uw.margins:
            self.assertEqual(margin.p[-1],cap)
            tail=uw.margins[2].cdf(1.5*uw.margins[2].x[-1])
            self.assertAlmostEqual(float(margin.inverse(tail))/margin.x[-1],1.5)
        rng=np.random.default_rng(56)
        residual=rng.normal(size=(200,4))
        observed=np.ones_like(residual,dtype=bool)
        observed[100:,2]=False
        residual[100:,0]+=4.0
        residual[:,3]=.8*residual[:,1]+.2*residual[:,3]
        residual[-1,0]=1e4
        residual[~observed]=np.nan
        val_ids=np.array([f"v{i}" for i in range(200)])
        ell=metrics.RobustEllipsoidCP().fit(residual,unit_ids=val_ids,mask=observed)
        winsor=np.nanquantile(np.abs(residual),.99,axis=0)
        clipped=np.clip(residual,-winsor,winsor)
        second=np.nanmean(clipped**2,axis=0)
        np.testing.assert_allclose(ell.winsor_abs_q99,winsor)
        self.assertGreater(second[0],5*np.mean(clipped[:100,0]**2))
        np.testing.assert_allclose(np.diag(ell.covariance),second,rtol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(ell.covariance).min(),0.)
        self.assertLessEqual(ell.shrinkage_lambda,1.)
        self.assertGreaterEqual(ell.shrinkage_lambda,0.)
        pair_products=[]
        for j,k in combinations(range(4),2):
            keep=observed[:,j] & observed[:,k]
            a,b=clipped[keep,j],clipped[keep,k]
            pair_products.append((a/np.sqrt(np.mean(a**2)))*(b/np.sqrt(np.mean(b**2))))
        expected_lambda=np.clip(sum(v.var(ddof=1)/len(v) for v in pair_products)
                                /sum(v.mean()**2 for v in pair_products),0.,1.)
        self.assertAlmostEqual(ell.shrinkage_lambda,expected_lambda)
        no_signal=metrics.RobustEllipsoidCP().fit(np.zeros_like(residual),unit_ids=val_ids,mask=observed)
        self.assertEqual(no_signal.shrinkage_lambda,1.)
        scores=rng.normal(size=(50,4))
        scores[-7:,0]=500.
        cal_mask=np.ones_like(scores,dtype=bool)
        cal_mask[::2,2]=False
        cal_ids=np.array([f"c{i}" for i in range(len(scores))])
        ell.calibrate(scores,mask=cal_mask,unit_ids=cal_ids)
        independent=[np.sqrt(row[cols] @ np.linalg.solve(ell.covariance[np.ix_(cols,cols)],row[cols]))
                     for row,cols in zip(scores,cal_mask)]
        expected_cutoff=sorted(independent)[int(np.ceil(51*.9))-1]
        self.assertAlmostEqual(ell.thresholds[None],expected_cutoff)
        self.assertGreater(expected_cutoff,50.)
        for estimator,bad in ((ell,val_ids[0]),(uw,ids[0])):
            conflict=cal_ids.copy()
            conflict[0]=bad
            with self.assertRaisesRegex(ValueError,"overlap"):
                estimator.calibrate(scores,mask=cal_mask,unit_ids=conflict)
        REPORT["weighted_and_robust"]=dict(common_endpoint=cap,shrinkage_lambda=ell.shrinkage_lambda,
            min_eigenvalue=float(np.linalg.eigvalsh(ell.covariance).min()),unclipped_cutoff=expected_cutoff)

    def test_paired_statistics_registry_holm_and_corrected_t(self):
        d=np.array([.1,.3,.25])
        nb=stats.corrected_fold_test(d)
        expected=d.mean()/np.sqrt((1./len(d)+.25)*d.var(ddof=1))
        self.assertAlmostEqual(nb["t"],expected)
        self.assertEqual(nb["df"],2)
        self.assertAlmostEqual(nb["p_raw"],student_t.sf(expected,2))
        self.assertAlmostEqual(nb["p_raw_two_sided"],2*student_t.sf(expected,2))
        self.assertIsNone(stats.corrected_fold_test([1.,np.nan])["p_raw"])
        rng=np.random.default_rng(11)
        val,cal,outer=[probability_fixture(p,n,rng) for p,n in (("v",64),("c",64),("o",48))]
        # Multiple windows per independent unit with unequal observed counts.
        outer["unit_ids"]=np.repeat(np.arange(12).astype(str),4)
        trial=[]
        for name in models.MODELS:
            raw=dict(outer,mu=outer["mu"] if name=="LGBM_DiffOnly" else outer["y"]+.2*(outer["mu"]-outer["y"]))
            rep,loss=metrics.evaluate_model(val,cal,{"all_windows":raw},np.ones(4),full=True,n_draws=8)
            for mode,primary in (("cv","outer_cell"),("group","outer_group")):
                for f in range(5):
                    unique={f"{f}:{u}":row for u,row in loss["all_windows"].items()}
                    panels={p:rep["panels"]["all_windows"] for p in ("all_windows",primary)}
                    for s in (42,123):
                        trial.append(dict(split_mode=mode,fold=f,seed=s,model=name,report=dict(rep,panels=panels),
                                          cell_losses={p:unique for p in panels}))
        answer=stats.summarize_stage4(trial,n_boot=51,seed=77)
        expected_families={stats.PRIMARY:68,stats.EXPLORATORY:64,stats.SENSITIVITY:48}
        self.assertEqual(answer["families"],{f"{subset}/{role}/{family}":n for subset in stats.SUBSET_LABELS
                         for role in ("primary","secondary") for family,n in expected_families.items()})
        self.assertEqual(len(answer["tests"]),720)
        keys=[(x["test"],x["candidate"],x["reference"],x["metric"],x["candidate_method"],x["reference_method"])
              for x in answer["tests"] if x["subset"]=="all_folds" and x["regime"]=="cv" and x["panel_role"]=="primary"]
        self.assertEqual(len(keys),len(set(keys)))
        energy=[k[1:4] for k in keys if k[3]==stats.ES]
        self.assertEqual(len(energy),len(set(energy)))
        for family,n in expected_families.items():
            part=[x for x in answer["tests"] if x["holm_family"]==family and x["subset"]=="all_folds" and x["panel_role"]=="primary"]
            self.assertEqual(len(part),n)
            for raw,adjust in (("p_raw","p_holm"),("p_raw_two_sided","p_holm_two_sided")):
                self.assertEqual([x[adjust] for x in part],metrics.holm_adjust([x[raw] for x in part]))
        REPORT["statistics"]=dict(holm_families=answer["families"],n_contrasts_including_subsets=len(answer["tests"]),
                                  fixture_n_boot=51,smallest_possible_p=1/52,
                                  corrected_t=nb["t"],df=nb["df"],p_two_sided=nb["p_raw_two_sided"])
        for row in answer["tests"]:
            n=3 if row["subset"]=="confirmatory_folds_234" else 5
            self.assertEqual(row["n_independent_units"],12*n)
            self.assertEqual(row["n_folds"],n)
            if row["p_raw"] is not None:
                self.assertGreaterEqual(row["p_holm"],row["p_raw"])
            if row["test"]=="cluster_bootstrap" and row["p_raw"] is not None:
                self.assertGreaterEqual(row["p_raw"],1/52)
                self.assertAlmostEqual(52*row["p_raw"],round(52*row["p_raw"]))
                if row["metric"]==stats.N4 and row["candidate"]==stats.LGB and row["reference"]=="LGBM_DiffOnly":
                    self.assertEqual(row["p_raw"],1/52)
                    self.assertEqual(row["p_raw_two_sided"],1/52)
                if row["candidate"]==stats.LGB and row["reference"]==stats.GDN:
                    self.assertEqual(row["p_raw"],1.)
                    self.assertEqual(row["p_raw_two_sided"],1.)
        # Vary slopes by lab to distinguish SD of seed-level macro means from
        # averaging laboratory SDs or taking variation across laboratories.
        lolo=[]
        for f,lab in enumerate(cfg.LABS):
            for j,s in enumerate((42,123,777,2024,3407)):
                panel=rep["panels"]["all_windows"]
                reg={method:dict(v,by_lab={lab:v["overall"]}) for method,v in panel["regions"].items()}
                data=dict(panel,regions=reg,point=dict(panel["point"],Norm4_RMSE=100+f+(f-2)*j))
                lolo.append(dict(split_mode="lolo",model=stats.LGB,fold=f,seed=s,
                                 report=dict(rep,panels={"outer_cell":data})))
        summary=stats.summarize_stage4(lolo,n_boot=2)["aggregate"]["all_folds"]["lolo"][stats.LGB]
        sigma=np.std(np.arange(5),ddof=1)
        self.assertAlmostEqual(summary["outer_cell"]["seed_sd"]["point"]["Norm4_RMSE"],.5*sigma)
        for f,lab in enumerate(cfg.LABS):
            sd=summary[lab+"/outer_cell"]["seed_sd"]
            self.assertEqual(sd["n_seeds"],5)
            self.assertAlmostEqual(sd["point"]["Norm4_RMSE"],abs(f-2)*sigma)


    def test_val_es_oof_covariance_and_matched_w20_parity(self):
        import hashlib
        import json
        from types import SimpleNamespace
        import step4_xai_and_latency as xai
        from src import stage4_artifacts as artifacts
        from src.copula_mtcp import GaussianEllipsoidCP, RobustEllipsoidCP

        rng = np.random.default_rng(71)
        val, cal, outer = (probability_fixture(k,64,rng) for k in ("OOF","cal","outer"))
        val["sigma"] *= np.linspace(.3,2.,len(val["sigma"]))[:,None]
        report,_ = metrics.evaluate_model(val,cal,{"all_windows":outer},np.ones(4),full=True,n_draws=8)
        geometry = report["calibration_geometry"]
        e = (val["y"]-val["mu"])/val["sigma"]
        ce = (cal["y"]-cal["mu"])/cal["sigma"]
        REPORT_DIR.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=REPORT_DIR) as tmp, patch.object(models,"export_stage4",return_value={}):
            folder = Path(tmp)
            main_sha = hashlib.sha256(b"distinct internal cache identity").hexdigest()
            path = Path(artifacts.save_bundle(folder,"group","GatedDeltaNet_LocalDiff",SimpleNamespace(),{},{},
                                              fold=2,seed=42,geometry=geometry,cache_sha256=main_sha))
            spec = json.loads(path.read_text())
            geom_file = path.parent/spec["calibration_geometry"]
            self.assertEqual(hashlib.sha256(geom_file.read_bytes()).hexdigest(),spec["calibration_geometry_sha256"])
            self.assertEqual(spec["main_cache_sha256"],main_sha)
            saved = json.loads(geom_file.read_text())
            self.assertEqual(saved,geometry)
            for name, cls in (("GaussianEllipsoid",GaussianEllipsoidCP),("RobustEllipsoid",RobustEllipsoidCP)):
                est = cls().fit(e,unit_ids=val["unit_ids"],mask=val["mask"])
                est.calibrate(ce,unit_ids=cal["unit_ids"],labs=cal["labs"],mask=cal["mask"])
                got = saved["methods"][name]
                np.testing.assert_allclose(got["covariance"],est.covariance,rtol=1e-12,atol=0)
                np.testing.assert_allclose(got["global_cutoff"],est.thresholds[None],rtol=1e-12,atol=0)
                np.testing.assert_allclose(got["global_half_width"],est._width(est._cutoffs(1,None))[0],rtol=1e-12,atol=0)
                refit = cls().fit(val["y"]-val["mu"],unit_ids=val["unit_ids"],mask=val["mask"])
                self.assertFalse(np.allclose(refit.covariance,est.covariance))
            changed = dict(outer, y=outer["y"]+2.)
            other,_ = metrics.evaluate_model(val,cal,{"all_windows":changed},np.ones(4),full=True,n_draws=8)
            self.assertEqual(saved,other["calibration_geometry"])
            cache_file = folder/"fixture.npz"
            cache_file.write_bytes(b"distinct internal cache identity")
            model_root = folder/"snapshots"
            model_root.mkdir()
            (folder/"design.json").write_text(json.dumps({"main_cache_sha256":main_sha,"source_sha256":{}}))
            (folder/"deltajoint_manifest.json").write_text(json.dumps({"pool":{"sha256":main_sha}}))
            frozen = {("group","GatedDeltaNet_LocalDiff"):(path.parent,spec)}
            self.assertEqual(xai._verify_snapshot(model_root,frozen,cache_file)[1],main_sha)
            cache_file.write_bytes(b"other cache version")
            with self.assertRaisesRegex(ValueError,"cache SHA-256"):
                xai._verify_snapshot(model_root,frozen,cache_file)

        # Two disjoint runs in A, a short unusable cell B, and a valid C.
        numbers = [np.r_[np.arange(20),np.arange(40,83)],np.arange(17),np.arange(60,85)]
        n = sum(map(len,numbers))
        cache = {"cell_ids":np.array(["A","B","C"]), "eligible_w20":np.array([True,False,True]),
                 "labs":np.array(["MATR","MATR","SNL"]), "cell_offsets":np.r_[0,np.cumsum(list(map(len,numbers)))],
                 "cycle_numbers":np.concatenate(numbers), "Y":np.arange(n*4,dtype=float).reshape(n,4),
                 "M_vel":np.arange(n)%3!=0}
        views = xai.matched_w20_windows(cache,[2,1,0])
        expected = [("A",19),("A",59),("A",79),("C",79)]
        for w,p in views.items():
            self.assertEqual(list(zip(p.cell_ids,cache["cycle_numbers"][p._end])),expected)
            np.testing.assert_array_equal(p.y,views[20].y)
            np.testing.assert_array_equal(p.mask,views[20].mask)
            self.assertTrue((cache["cycle_numbers"][p._end]-cache["cycle_numbers"][p._start]==w-1).all())
            self.assertEqual(xai.endpoint_identity(cache,p),xai.endpoint_identity(cache,views[20]))
        keys = ("cell_ids","groups","labs","eligible_w5","eligible_w20","cycle_numbers","cell_offsets",
                "fold_id","fold_id_group","replicate_group")
        with np.load(CACHE/"deltajoint_cache.npz",allow_pickle=False) as stored:
            inventory = {k:stored[k] for k in keys}
        n_cycles = len(inventory["cycle_numbers"])
        inventory["Y"] = np.zeros((n_cycles,4),np.float32)
        inventory["M_vel"] = np.arange(n_cycles)%7!=0
        support = {}
        for mode,n_cells in (("cv",112),("group",66)):
            held = cfg.get_four_way_split(inventory,2,mode)["outer_test"]
            aligned = xai.matched_w20_windows(inventory,held)
            common = xai.endpoint_identity(inventory,aligned[20])
            self.assertEqual(common["n_cells"],n_cells)
            self.assertTrue(all(xai.endpoint_identity(inventory,v)==common for v in aligned.values()))
            support[mode] = common
        train = SimpleNamespace(labs=np.array(["MATR","MATR","MATR","SNL"]),
                                cell_ids=np.array(["tr1","tr2","tr3","tr4"]),mask=np.ones((4,4),bool),
                                y=np.array([[.8,.82,0,0],[.8,.84,0,0],[.8,1.5,0,0],[.8,.86,0,0]]))
        saved_proxy = xai.naive_energy_proxy(train,{"outer":views[20]})
        self.assertAlmostEqual(saved_proxy["train_lab_offsets"]["MATR"]["median_E_minus_Q"],.04)
        self.assertAlmostEqual(saved_proxy["train_lab_offsets"]["SNL"]["median_E_minus_Q"],.06)
        self.assertAlmostEqual(saved_proxy["panels"]["outer"]["overall"]["RMSE_SOH_E_mid"],
                               np.sqrt((3*.96**2+.94**2)/4))
        REPORT["oof_geometry_matched_endpoints"] = {"rtol":1e-12,"n_fixture_endpoints":len(expected),
                        "widths":list(views),"outer_outcome_intervention":True,"fold2_metadata_only":support}

    def test_external_stratification_partition_and_bundle(self):
        import json
        from types import SimpleNamespace
        from src import stage4_artifacts as artifacts
        from src.stage4_windows import external_panels

        # Use only observed cell identities, cycle continuity and eligibility from
        # the external inventory. Outcomes and means in this regression are synthetic.
        with np.load(CACHE/"deltajoint_external_cache.npz",allow_pickle=False) as source:
            cache = {k:source[k] for k in ("cell_ids","groups","labs","eligible_w5","cell_offsets","cycle_numbers")}
        cache["Y"] = np.zeros((len(cache["cycle_numbers"]),4),np.float32)
        cache["M_vel"] = np.arange(len(cache["Y"]))%5!=0
        fit = SimpleNamespace(scale=np.ones(4),
                              predict=lambda p:(np.tile(p._end[:,None],(1,4)).astype(float),np.ones((len(p),4))))
        panels = external_panels(cache,318)
        predictions = benchmark.external_predictions(fit,panels,False)
        self.assertEqual(set(panels),set(predictions))
        REPORT_DIR.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=REPORT_DIR) as temp, patch.object(models,"export_stage4",return_value={}):
            manifest_path = Path(artifacts.save_bundle(temp,"cv","LGBM_LocalDiff",fit,panels,predictions,
                    fold=2,seed=42,cache_sha256="a"*64,
                    geometry={"methods":{"GaussianEllipsoid":{},"RobustEllipsoid":{}}}))
            manifest = json.loads(manifest_path.read_text())
            def keys(p):
                return set(zip(p.cell_ids.tolist(),p.first.tolist(),p.width.tolist()))
            for kind in ("all_windows","outer_cell"):
                big, normal, sat = (panels[f"external/{lab}/{kind}"] for lab in
                                     ("XJTU_All","XJTU_FullDOD","XJTU_Satellite"))
                self.assertEqual([len(set(p.cell_ids)) for p in (big,normal,sat)],[55,47,8])
                self.assertEqual(keys(normal) | keys(sat),keys(big))
                self.assertFalse(set(normal.cell_ids) & set(sat.cell_ids))
                self.assertTrue(np.char.startswith(sat.cell_ids,"XJTU_Sim_satellite").all())
                self.assertFalse(np.char.startswith(normal.cell_ids,"XJTU_Sim_satellite").any())
                for lab,p in (("XJTU_All",big),("XJTU_FullDOD",normal),("XJTU_Satellite",sat)):
                    name = f"external/{lab}/{kind}"
                    self.assertTrue((predictions[name]["labs"]=="XJTU").all())
                    with np.load(manifest_path.parent/manifest["panels"][name]["predictions"]) as data:
                        np.testing.assert_array_equal(data["cell_ids"],p.cell_ids)
                        np.testing.assert_array_equal(data["first"],p.first)
                        np.testing.assert_array_equal(data["mu"][:,0],p._end)
        REPORT["external_metadata_partition"] = {"XJTU_All":55,"XJTU_FullDOD":47,"XJTU_Satellite":8,
                                                "raw_external_targets_read":False}


if __name__=="__main__":
    start=time.perf_counter()
    completed=unittest.main(verbosity=2,exit=False).result
    if len(sys.argv)==1:
        dest=REPORT_DIR/"stage4_gate_results.json"
        REPORT["cache_input"] = str(CACHE.resolve())
        dest.parent.mkdir(parents=True,exist_ok=True)
        REPORT.update(passed=completed.wasSuccessful(),tests_run=completed.testsRun,
                      elapsed_seconds=time.perf_counter()-start,hardware=hw_guard.GLOBAL_HW_GUARD.summary_dict(),
                      failures=[{"test":test.id(),"trace":trace} for test,trace in completed.errors+completed.failures])
        benchmark.atomic_json(dest,REPORT)
        print(dest)
    sys.exit(0 if completed.wasSuccessful() else 1)
