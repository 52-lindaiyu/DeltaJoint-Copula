"""Phase 0.5 acceptance gates, including small isolation fixtures, without a showdown."""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import hw_guard

from functools import lru_cache
from itertools import combinations
import json
import math
import os
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

import step1_build_cache as builder
from src import deltajoint_config as config
from src import showdown_metrics as metrics
from src.deltajoint_model import (GatedDeltaNetReference, HierMTGatedDeltaNet,
                                  benchmark_step, delta_step, make_single_track_baseline,
                                  local_curve_statistics, ols_per_cycle_slope, transition_operator)
from copula_mtcp import BonferroniCP, CopulaMTCP, GaussianEllipsoidCP, MarginalCP


REPORT = {}
CACHE = config.WORKSPACE / os.environ.get("DELTAJOINT_TEST_CACHE_DIR", config.CACHE_DIR)
GUARD = hw_guard.GLOBAL_HW_GUARD


@lru_cache(maxsize=1)
def main_cache():
    start = time.perf_counter()
    cache = builder.load_cache(CACHE / "deltajoint_cache.npz")
    REPORT["cache_decode_seconds"] = time.perf_counter() - start
    return cache


def manifest():
    return json.loads((CACHE / "deltajoint_manifest.json").read_text(encoding="utf-8"))


def cell_slice(cache, cell):
    first, last = cache["cell_offsets"][cell:cell + 2]
    return slice(int(first), int(last))


def measured_window_counts(cache, w):
    counts = []
    for cell in range(len(cache["cell_ids"])):
        if cell % 64 == 0:
            GUARD.check("count_evaluation_windows")
        numbers = cache["cycle_numbers"][cell_slice(cache, cell)]
        starts = np.fromiter(builder.iter_eval_windows(numbers, w), dtype=np.int64)
        if len(starts):
            if (starts < 0).any() or (starts + w > len(numbers)).any():
                raise AssertionError("window crosses a cell boundary")
            if (np.diff(starts) < w).any() or (np.diff(numbers[starts]) < w).any():
                raise AssertionError("overlapping evaluation windows")
            if not np.all(numbers[starts + w - 1] - numbers[starts] == w - 1):
                raise AssertionError("window crosses missing cycles")
        counts.append(len(starts))
    return np.array(counts)


class PhaseZero(unittest.TestCase):
    def test_gate11_future_gradient_boundary_and_matched_budget(self):
        torch.manual_seed(20262)
        net = HierMTGatedDeltaNet().eval()
        base = make_single_track_baseline(match_budget=True).eval()
        full_encoder = {n: tuple(p.shape) for n,p in net.encoder.named_parameters()}
        base_encoder = {n: tuple(p.shape) for n,p in base.encoder.named_parameters()}
        self.assertEqual(full_encoder,base_encoder)
        # Test the default learned bridge, not an ablation that returns zero.
        x = torch.randn(4,10,32,12)
        static = torch.randn(4,4)
        prediction = net(x,static)
        prediction.mu[:,2:].square().mean().backward()
        gradients = {}
        for name in ("current","current_head","bridge","future"):
            values = [p.grad.abs().sum().item() for p in getattr(net,name).parameters()
                      if p.grad is not None]
            gradients[name] = float(sum(values))
        self.assertEqual(gradients["current"],0.)
        self.assertEqual(gradients["current_head"],0.)
        self.assertGreater(gradients["bridge"],0.)
        self.assertGreater(gradients["future"],0.)
        counts = {}
        for name,model in (("full",net),("baseline",base)):
            model.zero_grad(set_to_none=True)
            pred = model(x,static)
            (pred.mu.square().mean()+pred.sigma.square().mean()).backward()
            reported = model.parameter_counts(with_static=True)
            active = sum(p.numel() for p in model.parameters()
                         if p.grad is not None and torch.isfinite(p.grad).all() and torch.any(p.grad != 0))
            self.assertEqual(active,reported["effective"])
            counts[name] = active
        self.assertEqual(counts["full"],counts["baseline"])
        self.assertAlmostEqual(net.eta_logit.item(),-2.)
        self.assertAlmostEqual(net.bridge_logit.item(),-1.)
        np.testing.assert_array_equal(net.slow.projection.bias.detach().numpy()[-net.slow.heads:],-2.)
        # Measure the parameterized slow decay at zero logit. This distinguishes
        # the new 0.90+0.099*sigmoid rule from the old interval.
        with torch.no_grad():
            net.slow.projection.weight.zero_()
            net.slow.projection.bias.zero_()
            alpha = net.slow(net.encoder(x))[3]
            torch.testing.assert_close(alpha, torch.full_like(alpha,.9495), rtol=0., atol=1e-7)
        for module in (net.slow_proj,net.bridge):
            dropouts = [m for m in module.modules() if isinstance(m,torch.nn.Dropout)]
            self.assertEqual([m.p for m in dropouts],[.15])
        net.eval()
        torch.manual_seed(1)
        first = net(x,static).mu.detach()
        torch.manual_seed(2)
        torch.testing.assert_close(net(x,static).mu,first,rtol=0.,atol=0.)
        net.train()
        a,b = (net(x,static).mu.detach() for _ in range(2))
        self.assertFalse(torch.equal(a,b))
        REPORT["gate11"] = dict(future_loss_gradient_l1=gradients,gradient_reachable_parameters=counts,
                                shared_encoder_parameter_tensors=len(full_encoder),
                                matched_parameter_difference=counts["full"]-counts["baseline"],
                                dropout_train_stochastic_eval_deterministic=True,
                                slow_alpha_at_zero_logit=alpha.flatten()[0].item())

    def test_gate12_blind_ols_and_independent_static_reference(self):
        rng = np.random.default_rng(182)
        intercept = rng.normal(size=(3,1,12))
        slope = rng.normal(size=(3,1,12))
        torch.manual_seed(582)
        net = HierMTGatedDeltaNet(eta=0,lambda_bridge=0).eval()
        reference = GatedDeltaNetReference.from_joint(net).eval()
        linear_error, arbitrary_error, prediction_error = 0.,0.,0.
        curve = rng.normal(size=(3,5,32,12)).astype(np.float32)
        curve[..., :2] = 0.  # DiffOnly intentionally hides these levels.
        expected_stats = np.concatenate((curve.mean(-2),curve.std(-2),curve.min(-2),curve.max(-2),
                                         np.quantile(curve,.25,axis=-2),np.quantile(curve,.75,axis=-2),
                                         curve[...,:16,:].mean(-2),curve[...,16:,:].mean(-2)),axis=-1)
        actual_stats = local_curve_statistics(torch.from_numpy(curve)).numpy()
        np.testing.assert_allclose(actual_stats,expected_stats,rtol=1e-5,atol=1e-6)
        np.testing.assert_array_equal(actual_stats.reshape(3,5,8,12)[...,:2],0.)
        moment_error = float(np.max(np.abs(actual_stats-expected_stats)))
        midpoint_error = 0.
        # Observe the actual midpoint branch input and reconstruct it by an
        # independent dense slow-only recurrence, including the last query.
        joint = HierMTGatedDeltaNet().eval()
        for length in (1,5,10,15,20):
            captured = []
            tokens = torch.randn(2,length,96)
            hook = joint.slow_proj.register_forward_pre_hook(lambda module,args: captured.append(args[0]))
            try:
                with torch.no_grad():
                    joint._readout(tokens)
                    q,k,v,alpha,beta = joint.slow(tokens)
                    ident = torch.eye(k.shape[-1])
                    states = [torch.zeros_like(v[:,0,...,None] * k[:,0,...,None,:])]
                    for t in range(length):
                        key, value = k[:,t,...,None], v[:,t,...,None]
                        kt = key.transpose(-2,-1)
                        a,b = alpha[:,t,...,None,None],beta[:,t,...,None,None]
                        states.append(a * (states[-1] @ (ident - b*(key @ kt))) + b*(value @ kt))
                    mid = max(length//2,1)
                    last_query = q[:,-1,...,None]
                    terminal = (states[-1] @ last_query).flatten(1)
                    drift = (((states[-1]-states[mid]) @ last_query)/max(length-mid,1)).flatten(1)
                    ref = torch.cat((terminal,drift),dim=1)
                    midpoint_error = max(midpoint_error,float((ref-captured[0]).abs().max()))
            finally:
                hook.remove()
        for w in (1,5,10,15,20):
            t = np.arange(w,dtype=np.float64)
            values = torch.from_numpy(intercept+slope*t[None,:,None]).float()
            actual = ols_per_cycle_slope(values).detach().numpy()
            if w == 1:
                np.testing.assert_array_equal(actual,np.zeros_like(actual))
            else:
                linear_error = max(linear_error,float(np.max(np.abs(actual-slope[:,0]))))
                # Independent least squares for non-affine data rejects a simple
                # endpoint difference masquerading as a per-cycle OLS slope.
                noisy = rng.normal(size=(3,w,12)).astype(np.float32)
                design = np.column_stack((np.ones(w),t))
                expected = np.stack([np.linalg.lstsq(design,y,rcond=None)[0][1] for y in noisy])
                observed = ols_per_cycle_slope(torch.from_numpy(noisy)).detach().numpy()
                arbitrary_error = max(arbitrary_error,float(np.max(np.abs(observed-expected))))
            with torch.no_grad():
                x = torch.randn(3,w,32,12)
                for static in (None,torch.randn(3,4)):
                    outputs = net(x,static)
                    # Independent reference computes both its dense transition
                    # and its temporal least-squares readout itself.
                    with patch("src.deltajoint_model.ols_per_cycle_slope",
                               side_effect=AssertionError("reference reused production OLS")), \
                         patch("src.deltajoint_model.delta_step",
                               side_effect=AssertionError("reference reused production rank-one update")):
                        expected = reference(x,static)
                    prediction_error = max(prediction_error,*(float((a-b).abs().max())
                                                               for a,b in zip(outputs,expected)))
        self.assertLess(linear_error,1e-5)
        self.assertLess(arbitrary_error,1e-5)
        self.assertLess(prediction_error,1e-6)
        self.assertLess(midpoint_error,1e-6)
        REPORT["gate12"] = dict(windows=[1,5,10,15,20],singleton_slope_exact_zero=True,
                                max_affine_slope_error=linear_error,max_non_affine_lstsq_error=arbitrary_error,
                                local_numpy_statistic_max_abs=moment_error,slow_midpoint_max_abs=midpoint_error,
                                max_dense_reference_error_with_and_without_static=prediction_error)

    def test_gate1_real_cache_and_splits(self):
        cache = main_cache()
        names, labs, groups = (cache[k] for k in ("cell_ids", "labs", "groups"))
        counts = {w: measured_window_counts(cache, w) for w in range(5, 21)}
        table, failures = {}, []
        published = manifest()["pool"]["fold_support"]
        np.testing.assert_array_equal(cache["eligible_w5"],counts[5] > 0)
        np.testing.assert_array_equal(cache["eligible_w20"],counts[20] > 0)
        for mode, outer_key in (("cv", "fold_id"), ("group", "fold_id_group")):
            table[mode] = []
            for j in range(5):
                GUARD.check("split_gate")
                fold = config.get_four_way_split(cache, j, mode)
                parts = [fold[k] for k in config.PARTITIONS]
                flat = np.concatenate(parts)
                active_labs = config.LABS if mode == "cv" else config.GROUP_LABS
                eligible = (counts[5] > 0) & np.isin(labs, active_labs)
                self.assertEqual(sorted(flat.tolist()), np.flatnonzero(eligible).tolist())
                if mode == "cv":
                    self.assertTrue(np.all(cache[outer_key][counts[5] == 0] == -1))
                for first, second in combinations(parts, 2):
                    self.assertFalse(set(names[first]) & set(names[second]))
                    if mode == "group":
                        self.assertFalse(set(groups[first]) & set(groups[second]))
                # The cached group folds are the immutable Round 0 assignments.
                if mode == "cv":
                    self.assertEqual(set(parts[-1]), set(np.flatnonzero((cache[outer_key] == j) & eligible)))
                cal = fold["cal_cp"]
                # The minimum supported length gives each counted unit a real anchor.
                cal = cal[counts[5][cal] > 0]
                cells = {lab: int(np.sum(labs[cal] == lab)) for lab in active_labs}
                unique = {lab: len(np.unique(groups[cal][labs[cal] == lab])) for lab in active_labs}
                total = len(np.unique(groups[cal]))
                units = "cell" if mode == "cv" else "group"
                # Pass only causal indexing metadata to the production sampler.
                safe = {k:cache[k] for k in ("cell_ids","groups","cell_offsets","cycle_numbers")}
                anchors = config.select_calibration_anchors(safe,cal,unit=units,seed=2026+j)
                self.assertEqual(len(anchors),len(cal) if units == "cell" else total)
                self.assertEqual(len({a["unit_id"] for a in anchors}),len(anchors))
                complete = 0
                for anchor in anchors:
                    cell, start, w = (anchor[k] for k in ("cell_index","first","window"))
                    self.assertIn(cell,cal)
                    self.assertTrue(5 <= w <= 20)
                    sl = cell_slice(cache,cell)
                    portion = cache["cycle_numbers"][sl][start:start+w]
                    self.assertEqual(len(portion),w)
                    self.assertTrue(np.all(np.diff(portion) == 1))
                    complete += int(cache["M_vel"][sl][start+w-1])
                table[mode].append(dict(fold=j, n_cal_cells=cells, n_cal_groups=unique,
                                        total_n_cal_groups=total, observed_four_target_anchors=complete))
                if mode == "cv":
                    self.assertEqual(published[mode][j]["n_cal_cells"],cells)
                    self.assertEqual(published[mode][j]["n_cal_groups"],unique)
                    self.assertEqual(published[mode][j]["total_n_cal_groups"],total)
                self.assertEqual(fold["n_cal_groups"], unique)
                for lab in active_labs:
                    if cells[lab] != fold["n_cal_cells"].get(lab, 0):
                        failures.append(f"{mode}/{j}/{lab}: counted an ineligible cell")
                    if mode == "cv" and cells[lab] < 9:
                        failures.append(f"CV {j}/{lab} has {cells[lab]} calibration cells")
                if mode == "group" and total < 9:
                    failures.append(f"group fold {j} has only {total} calibration groups")
        with np.load(CACHE / "deltajoint_external_cache.npz", allow_pickle=False) as external:
            self.assertFalse(set(names) & set(external["cell_ids"]))
            self.assertEqual(set(external["labs"]), {"MICH", "XJTU"})
            self.assertTrue(np.all(external["fold_id"] == -1))
            self.assertTrue(np.all(external["fold_id_group"] == -1))
        self.assertTrue(np.isfinite(cache["Y"]).all())
        self.assertTrue(np.isin(cache["M_vel"], [0, 1]).all())
        self.assertTrue(np.isin(cache["Z_cyc"][..., 7], [0, 1]).all())
        self.assertFalse(np.any((cache["Z_cyc"][..., 7] == 0) & (cache["Z_cyc"][..., 6] != 0)))
        size = (CACHE / "deltajoint_cache.npz").stat().st_size
        REPORT["gate1"] = dict(folds=table, bytes=size, independent_windows_by_W={
            str(w): int(n.sum()) for w, n in counts.items()}, violations=failures)
        self.assertLessEqual(size, 60_000_000)
        self.assertFalse(failures, "; ".join(failures))

    def test_gate2_counterfactual_from_raw_cell(self):
        cache = main_cache()
        original_ids = {str(name): i for i, name in enumerate(cache["cell_ids"])}
        chosen = None
        w = 10
        for name, cell in original_ids.items():
            if cache["labs"][cell] != "HUST":
                continue
            segment = cell_slice(cache, cell)
            nums = cache["cycle_numbers"][segment]
            starts = [s for s in builder.iter_eval_windows(nums, w) if nums[s] > 10 and s+w < len(nums)]
            if starts:
                start = starts[len(starts)//2]
                chosen = (name, cell, segment, nums[start:start+w], start)
                break
        self.assertIsNotNone(chosen, "missing eligible middle-of-life HUST test window")
        name, cell, segment, numbers, start = chosen
        skip = set(config.load_label_map("HUST")) - {name}
        records = builder.iter_raw_cells("HUST", config.RAW_DIR, skip=skip)
        try:
            raw_name, raw, official_eol = next(records)
        finally:
            records.close()
        self.assertEqual(name,raw_name)
        static = tuple(cache["static"][cell])
        wanted = set(numbers.tolist())
        rng = np.random.default_rng(2026)
        original, counterfactual = {}, {}
        disturbed = []
        for cycle in raw["cycle_data"]:
            k = int(cycle["cycle_number"])
            original[k] = cycle
            if k in wanted:
                changed = dict(cycle)
            else:
                # Replace every out-of-window sensor history, including BOL and future.
                changed = {key: rng.normal(size=8) for key in cycle if key != "cycle_number"}
                disturbed.append(k)
            changed["cycle_number"] = k + 500
            counterfactual[k + 500] = changed
        self.assertTrue(any(k <= 10 for k in disturbed) and any(k > numbers[-1] for k in disturbed))
        def extract(records, selected):
            return np.stack([builder.extract_cycle_partial_segment(records[int(k)], *static) for k in selected])
        z = extract(original, numbers)
        alt = extract(counterfactual, numbers + 500)
        np.testing.assert_array_equal(z, cache["Z_cyc"][segment][start:start+w])
        # Independently recompute full-discharge labels from raw observations.
        # They are compared on the label side only, never passed to the encoder.
        label_version = manifest()["schema_version"]
        def discharge_truth(cycle):
            v, i, q, t = [np.asarray(cycle[k], dtype=np.float64) for k in
                          ("voltage_in_V","current_in_A","discharge_capacity_in_Ah","time_in_s")]
            live = (i < 0) & np.isfinite(q) & np.isfinite(t) & (v > .2) & (v < 6)
            if label_version == 1:
                edges = live[1:] & live[:-1] & (np.diff(t) > 0) & (np.diff(q) > 0)
                energy = np.sum(((v[1:] + v[:-1])*.5*np.diff(q))[edges])
                peak = q[live].max()
            else:
                # Independent epoch oracle: label each discharge sample by the
                # preceding charge count and integrate each epoch's running maximum.
                self.assertEqual(label_version, 2)
                idx = np.flatnonzero(live & (q >= 0))
                charges = np.cumsum(np.isfinite(i) & (i > .01 * static[0]))[idx]
                epochs = []
                start, peak = 0, q[idx[0]]
                for j in range(1, len(idx)):
                    if charges[j] != charges[j-1] and q[idx[j]] < peak:
                        epochs.append(idx[start:j])
                        start, peak = j, q[idx[j]]
                    peak = max(peak, q[idx[j]])
                epochs.append(idx[start:])
                epoch = max(epochs, key=lambda ix: (q[ix].max() - q[ix[0]], q[ix].max()))
                peak = q[epoch].max()
                adjacent = (np.diff(epoch) == 1) & (np.diff(t[epoch]) > 0)
                voltage = .5 * (v[epoch][1:] + v[epoch][:-1])
                energy = np.sum((voltage * np.diff(np.maximum.accumulate(q[epoch])))[adjacent])
            return peak/static[0], energy/(static[0]*np.mean(static[1:]))
        truth_error = 0.
        for offset, k in enumerate(numbers):
            y = cache["Y"][segment][start+offset]
            q, e = discharge_truth(original[int(k)])
            truth = [q,e,np.log1p(official_eol-int(k))]
            truth_error = max(truth_error,float(np.max(np.abs(y[[0,1,3]]-truth))))
            if cache["M_vel"][segment][start+offset]:
                q50, _ = discharge_truth(original[int(k)+50])
                truth_error = max(truth_error,float(abs(y[2]-(q-q50))))
        self.assertLess(truth_error, 1e-6)
        # Perturb voltage/time-independent target information outside both local bands,
        # even within the selected cycles. Whole-discharge integration would change.
        modified = {}
        for k in numbers:
            row = dict(original[int(k)])
            i = np.asarray(row["current_in_A"])
            q = np.where(i > 0, row["charge_capacity_in_Ah"], row["discharge_capacity_in_Ah"])
            outer = (q < .15*static[0]) | (q > .55*static[0])
            v = np.array(row["voltage_in_V"], dtype=float)
            self.assertTrue(outer.any())
            v[outer] = rng.uniform(2.8, 4.0, outer.sum())
            row["voltage_in_V"] = v
            modified[int(k)] = row
        np.testing.assert_array_equal(z, extract(modified, numbers))
        torch.manual_seed(7)
        model = HierMTGatedDeltaNet().eval()
        peak = dict(X_seq=0.0, X_tab=0.0, model_out=0.0)
        for diff_only in (False, True):
            seq, tab = builder.build_window_features(z, static, diff_only)
            seq2, tab2 = builder.build_window_features(alt, static, diff_only)
            self.assertEqual(seq.shape, (w, 32, 12))
            self.assertEqual(tab.shape, (76,))
            expected_static = np.asarray([np.log(static[0]),static[1],static[2],w/20], dtype=np.float32)
            np.testing.assert_allclose(tab[-4:], expected_static, rtol=1e-6)
            np.testing.assert_array_equal(tab[-4:],tab2[-4:])
            expected = np.asarray(z, dtype=np.float32)
            np.testing.assert_array_equal(seq[..., 8:], expected[..., :4] - expected[:1, :, :4])
            np.testing.assert_array_equal(seq[..., 2:8], expected[..., 2:])
            np.testing.assert_array_equal(seq[..., :2], np.zeros_like(seq[..., :2]) if diff_only else expected[..., :2])
            if diff_only:
                shifted = expected.copy()
                shifted[..., :2] += .25
                shifted_seq, shifted_tab = builder.build_window_features(shifted, static, True)
                np.testing.assert_array_equal(seq, shifted_seq)
                np.testing.assert_array_equal(tab, shifted_tab)
            with torch.no_grad():
                features = torch.from_numpy(seq[None])
                constants = torch.from_numpy(tab[None,-4:])
                p1 = torch.cat(model(features, constants), dim=-1)
                p2 = torch.cat(model(torch.from_numpy(seq2[None]), torch.from_numpy(tab2[None,-4:])), dim=-1)
                changed_spec = constants.clone()
                changed_spec[:,1] += .2
                self.assertFalse(torch.equal(p1, torch.cat(model(features, changed_spec),dim=-1)))
            for key, value in (("X_seq", np.max(np.abs(seq-seq2))), ("X_tab", np.max(np.abs(tab-tab2))),
                               ("model_out", (p1-p2).abs().max().item())):
                peak[key] = max(peak[key], float(value))
        REPORT["gate2"] = dict(cell=name, shifted_cycles=500, randomized_cycles=len(disturbed), max_abs=peak,
                               nameplate_parity=True, tabular_dimensions=76,
                               raw_label_max_abs=truth_error)
        self.assertTrue(all(value == 0 for value in peak.values()))

    def test_gate3_single_track_and_gradient_isolation(self):
        torch.manual_seed(123)
        model = HierMTGatedDeltaNet(eta=0, lambda_bridge=0).eval()
        reference = GatedDeltaNetReference.from_joint(model).eval()
        worst = 0.0
        for window in (5, 10, 20):
            GUARD.check("dense_reference")
            x = torch.randn(4, window, 32, 12)
            constants = torch.tensor([[.3,2.,3.6,window/20.]]).repeat(4,1)
            with torch.no_grad():
                worst = max(worst, max((a-b).abs().max().item() for a,b in zip(model(x,constants), reference(x,constants))))
        model(x).sigma.sum().backward()
        grads = [name for name, p in model.named_parameters() if p.grad is not None]
        self.assertEqual(set(grads), {"scale_head."+n for n,_ in model.scale_head.named_parameters()})
        self.assertEqual(len(grads),6)
        net = HierMTGatedDeltaNet().cuda()
        tokens = net.encoder(x[:1].cuda())
        fast = net.fast(tokens)
        slow = net.slow(tokens)
        self.assertTrue(all(t.dtype == torch.float32 for t in (*fast,*slow)))
        self.assertTrue(((fast[3] > 0) & (fast[3] <= .99)).all().item())
        self.assertTrue(((fast[4] > 0) & (fast[4] < 1)).all().item())
        self.assertTrue(((slow[4] > 0) & (slow[4] < 1)).all().item())
        mu = net(x[:1].cuda()).mu
        mu.square().mean().backward()
        self.assertTrue(torch.isfinite(mu).all().item())
        REPORT["gate3"] = dict(max_abs=worst, scale_gradient_parameters=len(grads),
                               fp32_forward_backward=True, fast_alpha_max=fast[3].max().item())
        self.assertLess(worst, 1e-6)

    def test_gate4_transition_and_closed_bound(self):
        torch.manual_seed(3407)
        dtype = torch.float64
        worst_operator, worst_state, max_norm, direct_error = 0., 0., 0., 0.
        for length in (5, 10, 20, 50):
            GUARD.check("proposition_1")
            batch, d = 24, 8
            state = torch.randn(batch, d, d, dtype=dtype)
            initial = torch.linalg.matrix_norm(state, "fro")
            bound = initial
            vmax = torch.zeros(batch, dtype=dtype)
            for _ in range(length):
                key = torch.nn.functional.normalize(torch.randn(batch,d,dtype=dtype), dim=-1)
                v = torch.randn(batch,d,dtype=dtype)
                alpha = torch.rand(batch,dtype=dtype)*0.989 + .001
                beta = torch.rand(batch,dtype=dtype)*.998 + .001
                matrix = transition_operator(key, alpha, beta)
                norm = torch.linalg.matrix_norm(matrix, ord=2)
                worst_operator = max(worst_operator, (norm-alpha).max().item())
                max_norm = max(max_norm, norm.max().item())
                direct = state @ matrix + beta[:,None,None] * v.unsqueeze(-1) * key.unsqueeze(-2)
                state = delta_step(state, key, v, alpha, beta)
                direct_error = max(direct_error, (state-direct).abs().max().item())
                vmax = torch.maximum(vmax, torch.linalg.vector_norm(v, dim=-1))
                # Unrolled closed bound implemented recursively, using actual gates.
                bound = alpha * bound + beta * torch.linalg.vector_norm(v, dim=-1)
                worst_state = max(worst_state, (torch.linalg.matrix_norm(state, "fro")-bound).max().item())
            geometric_bound = .99**length*initial + vmax*(1-.99**length)/(1-.99)
            worst_state = max(worst_state, (torch.linalg.matrix_norm(state,"fro")-geometric_bound).max().item())
            # Independent closed geometric series for a constant aligned write.
            alpha0 = torch.full((batch,), .93, dtype=dtype)
            beta0 = torch.full_like(alpha0, .7)
            state = torch.zeros_like(state)
            for _ in range(length):
                state = delta_step(state, key, v, alpha0, beta0)
            factor = alpha0*(1-beta0)
            gain = beta0*(1-factor**length)/(1-factor)
            exact = gain[:,None,None] * v.unsqueeze(-1)*key.unsqueeze(-2)
            direct_error = max(direct_error, (state-exact).abs().max().item())
        REPORT["gate4"] = dict(max_spectral_norm=max_norm, operator_excess=worst_operator,
                               bound_excess=worst_state, closed_form_error=direct_error)
        self.assertLess(max_norm, .99)
        self.assertLess(max(worst_operator, worst_state, direct_error), 1e-5)

    def test_gate5_heavy_tail_coverage(self):
        rng = np.random.default_rng(20261129)
        def draw(n):
            common = rng.standard_t(3, (n,1))
            # Shared heavy tail, asymmetric positive side and target-specific noise.
            return (common + .4*np.abs(common) + .18*rng.standard_t(4,(n,4))) * [1.,2.,.4,3.]
        val = draw(1500)
        val_ids = [f"val-{i}" for i in range(len(val))]
        cop = CopulaMTCP().fit(val,unit_ids=val_ids)
        tails = np.asarray([50., 1.e4, 1.e8])
        for margin in cop.margins:
            self.assertTrue((margin.inverse(margin.cdf(tails)) >= tails).all())
        ids = np.arange(10)
        zero, one = np.zeros((1,4)), np.ones((1,4))
        hits = 0
        for i in range(10000):
            if i % 200 == 0:
                GUARD.check("mc_coverage")
            sample = draw(11)
            mask = rng.random(11) > .22
            cop.calibrate(sample[:10],unit_ids=ids,mask=mask[:10])
            lo, hi = cop.intervals(zero, one)
            live = np.array([True, True, mask[-1], True])
            hits += int(((sample[-1] >= lo[0]) & (sample[-1] <= hi[0]))[live].all())
        coverage = hits / 10000
        self.assertGreaterEqual(coverage, .90-.008)
        self.assertLessEqual(coverage, .90+1/11+.008)
        self.assertLess(abs(coverage-10/11), .015)
        # Width comparison at finite Bonferroni resolution for all four targets.
        bonf = BonferroniCP().fit(val,unit_ids=val_ids)
        bonf.calibrate(sample[:10], unit_ids=ids, mask=mask[:10])
        lo, hi = bonf.intervals(zero, one)
        self.assertTrue(np.isneginf(lo).all() and np.isposinf(hi).all())
        widths = []
        for i in range(200):
            if i % 25 == 0:
                GUARD.check("finite_width_comparison")
            sample = draw(199)
            mask = rng.random(199) > .22
            width = []
            for method in (cop, bonf):
                method.calibrate(sample,unit_ids=np.arange(199),mask=mask)
                lo, hi = method.intervals(zero, one)
                width.append(float(np.exp(np.log(hi-lo).mean())))
            widths.append(width)
        means = np.mean(widths, axis=0)
        self.assertTrue(np.isfinite(means).all() and means[0] < means[1])
        sample = draw(20)
        groups = ["small"]*8 + ["large"]*12
        cop.calibrate(sample,unit_ids=np.arange(20),labs=groups)
        for group, finite in (("small",False),("unseen",False),("large",True)):
            lo, hi = cop.intervals(zero, one, labs=[group])
            self.assertTrue(np.isfinite(hi).all() if finite else (np.isposinf(hi) & np.isneginf(lo)).all())
        with self.assertRaises(ValueError):
            cop.calibrate(sample,unit_ids=["repeat"]*20)
        with self.assertRaises(ValueError):
            cop.calibrate(sample,unit_ids=val_ids[:20])
        # All controls use the same points, observations and calibration split.
        marginal = MarginalCP().fit(val,unit_ids=val_ids).calibrate(sample,unit_ids=np.arange(20))
        ell = GaussianEllipsoidCP().fit(val,unit_ids=val_ids).calibrate(sample,unit_ids=np.arange(20))
        self.assertTrue(np.isfinite(marginal.intervals(zero,one)[1]).all())
        self.assertTrue(ell.contains(zero).all())
        REPORT["gate5"] = dict(repetitions=10000, n_cal=10, observed_joint_coverage=coverage,
                               continuous_rank_coverage=10/11, width_comparison_n=199,
                               copula_mean_geometric_width=float(means[0]),
                               bonferroni_mean_geometric_width=float(means[1]),
                               undersupported_and_unseen_labs_unbounded=True)

    def test_gate6_actual_cuda_and_budget(self):
        metrics = benchmark_step()
        REPORT["gate6"] = metrics
        self.assertIn("4070", metrics["device_name"])
        self.assertEqual(metrics["precision"], "float32")
        self.assertEqual(metrics["batch_size"], 256)
        self.assertEqual(metrics["parameters"], 283017)
        self.assertLess(metrics["peak_reserved_bytes"], 2_500_000_000)
        self.assertLess(max(metrics["guard"][k] for k in ("peak_sys_ram_pct","peak_gpu_vram_pct")), 88)
        cache = main_cache()
        counts = measured_window_counts(cache, 20)
        # Measure CPU preparation on actual training windows with no label reads.
        rng = np.random.default_rng(42)
        train0 = config.get_four_way_split(cache,0,"cv")["train"]
        cells = train0[counts[train0] > 0]
        windows = []
        while len(windows) < 256:
            cell = int(rng.choice(cells))
            sl = cell_slice(cache,cell)
            starts = list(builder.iter_eval_windows(cache["cycle_numbers"][sl],20))
            first = int(rng.choice(starts))
            windows.append((cache["Z_cyc"][sl][first:first+20],cache["static"][cell]))
        start_time = time.perf_counter()
        for i, (window, static) in enumerate(windows):
            if i % 32 == 0:
                GUARD.check("time_feature_staging")
            builder.build_window_features(window,static)
        preparation = (time.perf_counter()-start_time) / len(windows)
        # A costed unit is one full epoch over nonoverlapping real training
        # windows for one architecture, five seeds and both five-fold splits.
        batches = 0
        cv_validation = 0
        final_inference = 0
        for mode in ("cv","group"):
            for j in range(5):
                fold = config.get_four_way_split(cache,j,mode)
                train = fold["train"]
                batches += math.ceil(int(counts[train].sum())/metrics["batch_size"])*5
                cv_validation += math.ceil(int(counts[fold["val_es"]].sum())/metrics["batch_size"])*5
                final_inference += math.ceil(int(counts[fold["outer_test"]].sum())/metrics["batch_size"])*5
                n_cal = len(fold["cal_cp"]) if mode == "cv" else len(np.unique(cache["groups"][fold["cal_cp"]]))
                final_inference += math.ceil(n_cal/metrics["batch_size"])*5
        lolo_batches = sum(math.ceil(int(counts[cache["labs"] != lab].sum())/metrics["batch_size"])*5
                           for lab in config.LABS)
        final_inference += sum(math.ceil(int(counts[cache["labs"] == lab].sum())/metrics["batch_size"])*5
                               for lab in config.LABS)
        with np.load(CACHE / "deltajoint_external_cache.npz", allow_pickle=False) as archive:
            external = {k:archive[k] for k in ("cell_ids","cell_offsets","cycle_numbers")}
        external_windows = int(measured_window_counts(external,20).sum())
        final_inference += math.ceil(external_windows/metrics["batch_size"])*5*(10+6)
        cold = manifest()["cold_start_seconds"]
        per_epoch = ((batches+lolo_batches) * metrics["step_seconds"] +
                     cv_validation * metrics["inference_seconds"])
        setup = cold + REPORT["cache_decode_seconds"] + (int(counts.sum())+external_windows)*preparation
        final_pass = final_inference * metrics["inference_seconds"]
        metrics["projection"] = dict(cold_build_seconds=cold, two_cv_batches_per_epoch=batches,
            six_lolo_batches_per_epoch=lolo_batches, seconds_per_model_epoch_including_lolo=per_epoch,
            cv_validation_batches_per_epoch=cv_validation, one_time_evaluation_batches_per_model=final_inference,
            final_evaluation_seconds_per_model=final_pass, external_W20_windows=external_windows,
            cpu_seq_tab_seconds_per_window=preparation, unique_W20_windows=int(counts.sum()),
            cache_and_one_time_window_prep_seconds=setup,
            cold_plus_one_model_epoch_hours=(setup+per_epoch+final_pass)/3600,
            max_epochs_one_model_before_other_costs=max(0, (14400-setup-final_pass)/per_epoch),
            assumptions="All nonoverlapping W20 training windows; B256; 5 seeds; 10 CV folds + 6 LOLO. "
                        "One extraction/decode and one local+diff CPU preparation pass shared by all folds. "
                        "CV validation every epoch; final CV calibration anchors, held-out and external "
                        "windows once per trained model. LOLO counts the other five labs as training. "
                        "Other baselines, LOLO inner validation, transfers and Stage2 fits need separate budgets.")

    def test_hw_guard_first_sample_at_threshold(self):
        for first, field in (((88., 10., 20., 100.),"peak_sys_ram_pct"),
                             ((20., 10., 88., 100.),"peak_gpu_vram_pct")):
            tracker = hw_guard.HardwareTelemetryTracker()
            with patch.object(tracker, "_sample", side_effect=[first, (87.,10.,87.,100.)]) as samples:
                with self.assertRaises(MemoryError):
                    tracker.check("first_sample_88")
                self.assertEqual(samples.call_count, 1)
                self.assertEqual(getattr(tracker,field), 88.)
                self.assertEqual(tracker.flush_events,0)
        REPORT["hw_guard_regression"] = "RAM and VRAM both aborted on the first 88% sample"

    def test_gate8_symmetric_scores_and_unit_weighted_draws(self):
        rng = np.random.default_rng(442)
        n = 1200
        y = rng.standard_t(df=1.6, size=(n,4)) * np.array([.02,.06,.008,.24])
        groups = np.array(["G0"] * 1190 + ["G1"] * 10)
        y[:, 0] = np.where(groups == "G0", -4., 7.)
        mask = np.ones((n,4), dtype=bool)
        mask[:600,2] = False
        val = metrics._panel(dict(y=y, mu=np.zeros_like(y), sigma=np.ones_like(y), mask=mask,
                                  cell_ids=np.arange(n).astype(str), labs=["SNL"]*n, unit_ids=groups))
        draws, joint, support = metrics._residual_draws(val, 42, 256)
        self.assertEqual(draws.shape,(2,256,4))
        self.assertEqual(joint.shape,(2,256,4))
        self.assertEqual(support[0]["rows"],n)
        self.assertEqual(support[2]["rows"],600)
        self.assertEqual(support[-1]["rows"],600)
        share = float(np.mean(draws[...,0] == 7.))
        self.assertLess(abs(share-.5), .10)
        scores = []
        for j in range(24):
            ix = slice(j+601,j+602)
            held = {k:v[ix] for k,v in val.items()}
            result = metrics._probability(held, np.ones(4), draws, joint)
            scores.append(result["CRPS_native"] + [result["Energy_Score"]])
            reverse = metrics._probability(held, np.ones(4), draws[::-1], joint[::-1])
            np.testing.assert_allclose(reverse["CRPS_native"], result["CRPS_native"], rtol=1e-13)
            self.assertAlmostEqual(reverse["Energy_Score"], result["Energy_Score"], places=11)
        self.assertGreaterEqual(np.min(scores),0.)
        REPORT["gate8"] = dict(draws=256,min_scores=np.min(scores,axis=0).tolist(),
                               small_group_draw_share=share, signed_residual_support=support)

    def test_gate9_stratified_protocols_and_cluster_bootstrap(self):
        cache = main_cache()
        target_labs = {"MATR","HUST","Tongji","SNL"}
        all_cells, held = set(), []
        for j in range(5):
            fold = config.get_four_way_split(cache,j,"group")
            parts = [fold[k] for k in config.PARTITIONS]
            for indices in parts:
                self.assertEqual(set(cache["labs"][indices]),target_labs)
            gs = [set(cache["groups"][ix]) for ix in parts]
            self.assertTrue(all(not a.intersection(b) for a,b in combinations(gs,2)))
            self.assertGreaterEqual(len(gs[-1]),25)
            self.assertTrue(all_cells.isdisjoint(parts[-1]))
            all_cells.update(parts[-1])
            held.append(len(gs[-1]))
        expected = np.flatnonzero(cache["eligible_w5"] & np.isin(cache["labs"],list(target_labs)))
        self.assertEqual(all_cells,set(expected))
        # Two cells share a protocol and each contributes several windows.
        # Inspect the exact sufficient statistics consumed by the bootstrap.
        units = np.repeat(["protocol_a","protocol_b","protocol_c","protocol_d"],8)
        cells = np.repeat([f"c{i}" for i in range(8)],4)
        y = np.full((32,4),.3)
        runs = []
        for model, shift in (("candidate",.03),("reference",.1)):
            test = metrics._panel(dict(y=y,mu=y+shift,sigma=np.ones_like(y),mask=np.ones(32),
                                       cell_ids=cells,labs=["SNL"]*32,unit_ids=units))
            _, losses = metrics._point(test,np.ones(4))
            self.assertEqual(set(losses),set(units))
            for stats in losses.values():
                self.assertEqual(stats["n"],[8]*4)
            for seed in (42,123):
                runs.append(dict(model=model,fold=0,seed=seed,cell_losses=dict(all_windows=losses)))
        records = metrics._bootstrap_family(runs,"all_windows",[("candidate","reference")],10000,42)
        for item in records:
            self.assertEqual(item["n_independent_units"],4)
            self.assertEqual(item["p_raw"],1/10001)
            self.assertEqual(item["p_raw_two_sided"],1/10001)
        np.testing.assert_allclose(metrics.holm_adjust([.01,.20,.03]),[.03,.2,.06])
        REPORT["gate9"] = dict(outer_groups=held,n_eligible_cells=len(expected),
                               synthetic_cells=8,bootstrap_units=4,paired_tests=records)

    def test_gate10_static_bounds_and_scale_oof_isolation(self):
        from contextlib import ExitStack
        import step2_phase0_showdown as showdown
        from src import showdown_neural as neural
        from src.showdown_windows import WindowSet

        cache = main_cache()
        fold = config.get_four_way_split(cache,0,"group")
        def small_part(role, limit=18):
            rows, groups = [], set()
            for cell in fold[role]:
                group = cache["groups"][cell]
                if group in groups:
                    continue
                sl = cell_slice(cache,cell)
                starts = [k for k in builder.iter_eval_windows(cache["cycle_numbers"][sl],5)
                          if cache["M_vel"][sl][k+4]]
                if len(starts) < 4:
                    continue
                selected = np.linspace(0,len(starts)-1,4,dtype=int)
                rows.extend((cell,starts[j],5) for j in selected)
                groups.add(group)
                if len(groups) == limit:
                    break
            self.assertGreaterEqual(len(groups),6)
            return WindowSet(cache,rows)
        train, val = small_part("train"), small_part("val_es")
        # The actual production optimizer calls are observed (not replaced).
        # Inspecting the fold manifest alone would miss an in-sample fit
        # accidentally passed to the optimizer with an honest-looking history.
        with patch.object(showdown,"scale_tree",wraps=showdown.scale_tree) as scale_tree:
            tree = showdown.TreeFit(train,val,False,"group",19,2,scale_rounds=2)
        prep = neural.prepare_neural(train,val)
        with patch.object(neural,"_scale_rounds",wraps=neural._scale_rounds) as scale_head:
            network = neural.fit_neural("full",prep,seed=19,mode="group",max_epochs=2,
                                        patience=1,scale_epochs=2,scale_patience=1)
        self.assertEqual(len(scale_tree.call_args_list),28)
        self.assertEqual(len(scale_head.call_args_list),7)
        partitions = config.make_val_oof_splits(val.cell_ids,val.groups,"group",19)
        self.assertEqual(len(partitions),3)
        seen = np.zeros(len(val),dtype=int)
        for k,(fit,stop,hold) in enumerate(partitions):
            seen[hold] += 1
            shapes = (fit,stop,hold)
            for fitted in (tree,network):
                record = fitted.history["scale_oof"][k]
                for label,indices in zip(("fit_units","stop_units","hold_units"),shapes):
                    self.assertEqual(set(record[label]),set(val.groups[indices]))
                self.assertTrue(all(set(val.groups[a]).isdisjoint(val.groups[b])
                                    for a,b in combinations(shapes,2)))
            union = np.sort(np.r_[fit,stop])
            for col in range(4):
                calls = scale_tree.call_args_list[8*k+2*col:8*k+2*col+2]
                np.testing.assert_array_equal(calls[0].args[2],fit[val.mask[fit,col]])
                np.testing.assert_array_equal(calls[0].args[3],stop[val.mask[stop,col]])
                np.testing.assert_array_equal(calls[1].args[2],union[val.mask[union,col]])
            calls = scale_head.call_args_list[2*k:2*k+2]
            np.testing.assert_array_equal(calls[0].args[4],fit)
            np.testing.assert_array_equal(calls[0].args[5],stop)
            np.testing.assert_array_equal(calls[1].args[4],union)
        np.testing.assert_array_equal(seen,1)
        np.testing.assert_array_equal(tree.predict(val)[1],tree.val_sigma)
        np.testing.assert_array_equal(network.predict(val)[1],(network.sigma_oof*prep.y_std).cpu().numpy())
        torch.manual_seed(19)
        x = torch.from_numpy(train.sequence(np.arange(4))).cuda()
        center = torch.zeros(4,4,device="cuda")
        far = center.clone()
        far[:,0] = -5.
        model = network.model.eval()
        with torch.no_grad():
            gt,bt,gz,bz = model.film_parameters(far)
            self.assertTrue(all(v.abs().max().item() <= bound
                                for v,bound in ((gt,.5),(gz,.5),(bt,1.),(bz,1.))))
            middle, shifted = model.encode(x,center),model.encode(x,far)
            norm_ratio = (shifted.norm(dim=1)/middle.norm(dim=1).clamp_min(1e-8)).max().item()
            self.assertTrue(torch.isfinite(shifted).all().item())
            self.assertLess(norm_ratio,3.)

        events = []
        val_predictions = showdown.make_prediction(tree,val,"group")
        def deferred_panel(role, event):
            self.assertEqual(events.count("fit"),6)
            if event == "test":
                self.assertEqual(events.count("calibrate"),6)
            else:
                self.assertEqual(events.count("calibrate"),0)
            events.append(event)
            part = small_part(role,12)
            # One genuine window per protocol for calibration, causal sample
            # eligibility and group disjointness independently covered in Gate 1.
            first = np.unique(part.groups,return_index=True)[1]
            anchors = WindowSet(cache,list(zip(part.cell[first],part.first[first],part.width[first])))
            raw = showdown.make_prediction(tree,anchors,"group")
            return raw if event == "cal" else {"outer_group":raw}
        base = metrics.CopulaMTCP.__base__
        def traced(original,label):
            def observe(obj,*args,**kwargs):
                events.append(label)
                return original(obj,*args,**kwargs)
            return observe
        with ExitStack() as scope:
            for name in ("fit","calibrate"):
                scope.enter_context(patch.object(base,name,traced(getattr(base,name),name)))
            metrics.evaluate_model(val_predictions,lambda:deferred_panel("cal_cp","cal"),
                                   lambda:deferred_panel("outer_test","test"),
                                   tree.scale,full=True)
        self.assertEqual(events,["fit"]*6+["cal"]+["calibrate"]*6+["test"])
        REPORT["gate10"] = dict(train_rows=len(train), val_rows=len(val),
                                scale_oof_holds=[len(p[2]) for p in partitions],
                                actual_tree_scale_fit_calls=28, actual_neural_scale_fit_calls=7,
                                max_static_minus5_norm_ratio=norm_ratio, calibration_access_order=events)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    REPORT["passed"] = result.wasSuccessful()
    REPORT["tests_run"] = result.testsRun
    REPORT["failures"] = [dict(test=test.id(), detail=trace) for test,trace in result.failures+result.errors]
    REPORT["hardware"] = GUARD.summary_dict()
    # A focused developer test must not overwrite a full-suite acceptance record.
    if len(sys.argv) == 1:
        report_dir = (config.WORKSPACE / "data/results_008/remediation_gates"
                      if "DELTAJOINT_TEST_CACHE_DIR" in os.environ else CACHE)
        REPORT["cache_input"] = str(CACHE.resolve())
        path = report_dir / "phase05_round2_gate_results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8") as handle:
            json.dump(REPORT, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp,path)
    sys.exit(0 if result.wasSuccessful() else 1)
