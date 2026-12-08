"""Paired four-target evaluation on original SOH fractions and log1p(RUL).

The predictive law is mu + sigma * E. E is sampled from complete, signed
validation residuals after choosing an eligible independent unit uniformly,
then one eligible residual from that unit uniformly. Marginals use all rows
with the coordinate observed; joint draws use complete rows, so the two target
populations may differ under censoring. Models share the same draw indices.
CP calibrates prediction sets; a set alone specifies no density.
Energy Score uses train-SD units and is reported for complete four-vectors.
"""

import sys

if "src.hw_guard" in sys.modules:
    sys.modules.setdefault("hw_guard", sys.modules["src.hw_guard"])
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard
    sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)

import numpy as np

from .copula_mtcp import (BonferroniCP, CopulaMTCP, GaussianEllipsoidCP, MarginalCP,
                          RobustEllipsoidCP, UnitWeightedCopulaMTCP)


TARGETS = ("SOH_Q", "SOH_E", "dSOH_50", "log1p_RUL")


def _number(x):
    return float(x) if np.isfinite(x) else None


def _numbers(xs):
    return [_number(x) for x in xs]


def _panel(data):
    y, mu, sigma = (np.asarray(data[k], dtype=np.float64) for k in ("y", "mu", "sigma"))
    if y.ndim != 2 or y.shape[1] != 4 or y.shape != mu.shape or y.shape != sigma.shape or not len(y):
        raise ValueError("nonempty y, mu and sigma must share shape [n,4]")
    mask = np.asarray(data["mask"])
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be binary")
    if mask.shape == (len(y),):
        active = np.ones(y.shape, dtype=bool)
        active[:, 2] = mask
    elif mask.shape == y.shape:
        active = mask.astype(bool)
    else:
        raise ValueError("mask must be [n] or [n,4]")
    if (not active.any(axis=1).all() or not np.isfinite(y[active]).all()
            or not np.isfinite(mu).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0)):
        raise ValueError("active targets/estimates must be finite and scales positive")
    cells, labs, units = (np.asarray(data[k], dtype=str) for k in ("cell_ids", "labs", "unit_ids"))
    if any(x.shape != (len(y),) or (x == "").any() for x in (cells, labs, units)):
        raise ValueError("one nonempty cell ID, lab and calibration unit per prediction required")
    y = np.where(active, y, 0.)
    return dict(y=y, mu=mu, sigma=sigma, mask=active, cell_ids=cells, labs=labs,
                unit_ids=units, residual=np.where(active, (y - mu) / sigma, 0.))


def _means(numer, denom):
    return np.divide(numer, denom, out=np.full(np.shape(numer), np.nan, dtype=float), where=denom > 0)


def _point(panel, scale):
    y, pred, active = (panel[k] for k in ("y", "mu", "mask"))
    units, ix = np.unique(panel["unit_ids"], return_inverse=True)
    err = np.where(active, pred - y, 0.)
    counts = active.sum(axis=0)
    rmse = np.sqrt(_means((err ** 2).sum(axis=0), counts))
    mae = _means(np.abs(err).sum(axis=0), counts)
    with np.errstate(over="ignore", invalid="ignore"):
        rul_err = np.where(active[:, 3], np.expm1(pred[:, 3]) - np.expm1(y[:, 3]), 0.)
    if not np.isfinite(rul_err).all():
        raise FloatingPointError("cycle-scale RUL overflows for these predictions")
    summary = dict(MAE_native=_numbers(mae), RMSE_native=_numbers(rmse),
                   MAE_pp=_numbers(mae[:3] * 100), RMSE_pp=_numbers(rmse[:3] * 100),
                   Norm4_RMSE=_number(np.sqrt(np.mean((rmse / scale) ** 2))),
                   RUL_MAE_cycles=_number(np.abs(rul_err).sum() / max(1, counts[3])) if counts[3] else None,
                   RUL_RMSE_cycles=_number(np.sqrt((rul_err ** 2).sum() / counts[3])) if counts[3] else None,
                   n_obs=counts.tolist(), n_cells=len(np.unique(panel["cell_ids"])),
                   n_independent_units=len(units), n_rows=len(y))
    def by_cell(values):
        return np.column_stack([np.bincount(ix, weights=v, minlength=len(units)) for v in values.T])
    n_cell = by_cell(active).astype(np.int64)
    squared = by_cell((err / scale) ** 2)
    rul_ae = np.bincount(ix, weights=np.abs(rul_err), minlength=len(units))
    losses = {str(c): dict(n=n_cell[i].tolist(), sse_z=squared[i].tolist(),
                           rul_abs_sum=float(rul_ae[i])) for i, c in enumerate(units)}
    return summary, losses


def _residual_draws(val, seed, n):
    streams = np.random.SeedSequence(seed).spawn(5)
    marginal = np.empty((2,n,4), dtype=float)
    sizes = []
    for j, live_mask in enumerate([*val["mask"].T, val["mask"].all(axis=1)]):
        rows = np.flatnonzero(live_mask)
        rows = rows[np.argsort(val["unit_ids"][rows], kind="stable")]
        _, start, counts = np.unique(val["unit_ids"][rows], return_index=True, return_counts=True)
        sizes.append(dict(rows=len(rows), units=len(counts)))
        if not len(rows):
            if j != 4:
                raise ValueError("validation has no observed residual for a required target")
            joint = None
            continue
        rng = np.random.default_rng(streams[j])
        unit = rng.integers(len(counts), size=(2,n))
        ix = rows[start[unit] + rng.integers(counts[unit])]
        if j == 4:
            joint = val["residual"][ix]
        else:
            marginal[:,:,j] = val["residual"][ix,j]
    return marginal, joint, sizes


def _probability(panel, scale, marginal, joint, energy_rows=None):
    sums = np.zeros(4)
    energy = 0.
    total = 0
    y, mu, sigma, mask = (panel[k] for k in ("y", "mu", "sigma", "mask"))
    a,b = marginal
    for first in range(0, len(y), 128):
        hw_guard.GLOBAL_HW_GUARD.check("score_predictive_draws")
        sl = slice(first, first + 128)
        delta = (mu[sl] - y[sl])[:, None, :]
        s = sigma[sl, None, :]
        ea, eb = delta + s*a, delta + s*b
        # Exactly 0.5*(|ea|+|eb|-|ea-eb|); this form avoids cancellation.
        scores = np.where(np.signbit(ea) == np.signbit(eb),
                          np.minimum(np.abs(ea), np.abs(eb)), 0.).mean(axis=1)
        sums += np.where(mask[sl], scores, 0.).sum(axis=0)
        live = mask[sl].all(axis=1)
        if live.any() and joint is not None:
            ea, eb = ((delta[live] + s[live]*z) / scale for z in joint)
            summed = np.linalg.norm(ea, axis=2) + np.linalg.norm(eb, axis=2)
            gap = summed - np.linalg.norm(ea-eb, axis=2)
            if np.any(gap < -8*np.finfo(float).eps*np.maximum(1., summed)):
                raise ArithmeticError("energy-score triangle inequality violated")
            energy_scores = (0.5 * np.maximum(gap, 0.)).mean(axis=1)
            energy += energy_scores.sum()
            if energy_rows is not None:
                energy_rows[first+np.flatnonzero(live)] = energy_scores
            total += int(live.sum())
    return dict(CRPS_native=_numbers(_means(sums, mask.sum(axis=0))),
                Energy_Score=_number(energy / total) if total else None, n_complete=total)


def _winkler(y, lo, hi, scale, alpha):
    return ((hi - lo) + (2.0 / alpha)*(np.maximum(lo - y, 0.) + np.maximum(y - hi, 0.))) / scale


def _region_summary(panel, lo, hi, covered, scale, select, alpha):
    active, y = panel["mask"][select], panel["y"][select]
    lo, hi, covered = lo[select], hi[select], covered[select]
    complete = active.all(axis=1)
    bounded = np.isfinite(lo) & np.isfinite(hi)
    any_open = np.any(~bounded, axis=1)
    observed_open = np.any(active & ~bounded, axis=1)
    widths = (hi - lo) / scale
    # Use max(0, gap), never inf * False for an unbounded dimension.
    winkler = _winkler(y, lo, hi, scale, alpha)
    counts = active.sum(axis=0)
    # A width (and whether it is infinite) is known before seeing any label.
    mean_width = widths.mean(axis=0)
    mean_winkler = _means(np.where(active, winkler, 0.).sum(axis=0), counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        geo = np.exp(np.mean(np.log(mean_width)))
    per_row = np.where(active, winkler, 0.).sum(axis=1) / active.sum(axis=1)
    return dict(Joint_PICP90=float(covered[complete].mean()) if complete.any() else None,
                Observed_Joint_PICP90=float(covered.mean()),
                Marginal_PICP90=_numbers(_means((active & (lo <= y) & (y <= hi)).sum(axis=0), counts)),
                Geo_MPIW90=_number(geo), Joint_Winkler90=_number(np.mean(mean_winkler)),
                mean_width_train_sd=_numbers(mean_width), inf_rate=float(any_open.mean()),
                observed_inf_rate=float(observed_open.mean()),
                unbounded_rows=int(any_open.sum()), n_rows=len(active), n_complete=int(complete.sum()),
                finite_rows_Winkler90=float(per_row[~observed_open].mean()) if (~observed_open).any() else None)


def _calibration_geometry(estimators):
    geometry = {}
    for name, est in estimators.items():
        def cutoffs(labs):
            cut = est._cutoffs(1, labs)
            threshold = _number(cut[0]) if cut.ndim == 1 else _numbers(cut[0])
            return threshold, _numbers(est._width(cut)[0])
        threshold, widths = cutoffs(None)
        node = dict(global_cutoff=threshold, global_half_width=widths)
        if isinstance(est, GaussianEllipsoidCP):
            node["covariance"] = est.covariance.tolist()
        if isinstance(est, RobustEllipsoidCP):
            node.update(shrinkage_lambda=est.shrinkage_lambda, winsor_abs_q99=est.winsor_abs_q99.tolist())
        if name == "Mondrian":
            node["by_lab"] = {}
            for lab in est.thresholds:
                if lab is not None:
                    threshold, widths = cutoffs([lab])
                    node["by_lab"][str(lab)] = dict(cutoff=threshold, half_width=widths)
        geometry[name] = node
    return dict(methods=geometry, alpha=next(iter(estimators.values())).alpha,
                units="Standardized signed residual coordinates; multiply half-widths by predicted sigma. Null denotes +infinity. Unregistered Mondrian laboratories have unbounded regions.")


def evaluate_model(val, cal, tests, target_scale, *, full=False, draw_seed=2026, n_draws=256):
    """Fit all rules using val/cal only. Return JSON-safe metrics and cell loss sums."""
    scale = np.asarray(target_scale, dtype=np.float64)
    if scale.shape != (4,) or not np.isfinite(scale).all() or np.any(scale <= 0) or n_draws <= 1:
        raise ValueError("four positive finite train scales and at least two draws required")
    val = _panel(val)
    estimators = {"Copula_Global": CopulaMTCP(), "Bonferroni": BonferroniCP()}
    if full:
        estimators.update(Marginal=MarginalCP(), GaussianEllipsoid=GaussianEllipsoidCP(),
                          RobustEllipsoid=RobustEllipsoidCP(), Copula_UnitWeighted=UnitWeightedCopulaMTCP())
    for est in estimators.values():
        est.fit(val["residual"], unit_ids=val["unit_ids"], mask=val["mask"])
    marginal, joint, support = _residual_draws(val, draw_seed, n_draws)
    cal = _panel(cal() if callable(cal) else cal)
    if np.intersect1d(val["cell_ids"], cal["cell_ids"]).size:
        raise ValueError("calibration cells overlap validation cells")
    for est in estimators.values():
        est.calibrate(cal["residual"], unit_ids=cal["unit_ids"], labs=cal["labs"], mask=cal["mask"])
    if full:
        estimators["Mondrian"] = estimators["Copula_Global"]
    report = dict(panels={}, targets=list(TARGETS), train_scale=scale.tolist(),
                  calibration_geometry=_calibration_geometry(estimators),
                  predictive_law="Signed validation errors: uniform eligible unit, then eligible row; coordinate-observed reference for marginal CRPS and complete vectors for joint ES. Two independent draws per pair; symmetric nonnegative estimator; draw indices shared across models.",
                  n_reference_rows=support[-1]["rows"], n_reference_units=support[-1]["units"],
                  marginal_reference_support=support[:4], n_draws=int(n_draws),
                  n_cal_units=len(cal["unit_ids"]), n_cal_complete=int(cal["mask"].all(axis=1).sum()),
                  n_cal_units_by_lab={str(lab): int(np.sum(cal["labs"] == lab)) for lab in np.unique(cal["labs"])},
                  draw_seed=int(draw_seed), alpha=.10,
                  widths="Geo_MPIW90 is geometric mean of four mean axis-projection widths divided by train SD; Joint_Winkler90 is mean of four observed-coordinate normalized interval scores. Infinities are null plus inf_rate; complete-case PICP is descriptive and distinct from observed-projection coverage.")
    cell_losses = {}
    tests = tests() if callable(tests) else tests
    for name, raw in tests.items():
        panel = _panel(raw)
        if np.intersect1d(panel["cell_ids"], np.r_[val["cell_ids"], cal["cell_ids"]]).size:
            raise ValueError("test cells overlap calibration or validation cells")
        point, cell_losses[name] = _point(panel, scale)
        energy_rows = np.full(len(panel["y"]), np.nan)
        output = dict(point=point, probability=_probability(panel, scale, marginal, joint, energy_rows), regions={})
        units, ix = np.unique(panel["unit_ids"], return_inverse=True)
        active_es = np.isfinite(energy_rows)
        n_es = np.bincount(ix[active_es], minlength=len(units))
        sum_es = np.bincount(ix[active_es],weights=energy_rows[active_es],minlength=len(units))
        for i, unit in enumerate(units):
            cell_losses[name][unit].update(es_sum=float(sum_es[i]), es_n=int(n_es[i]), winkler={})
        by_width = {}
        if "width" in raw:
            width = np.asarray(raw["width"])
            if width.shape != (len(ix),) or not np.isin(width,[5,10,15,20]).all():
                raise ValueError("Every evaluation row needs a legal blind-window width")
            by_width = {str(w): np.flatnonzero(width == w) for w in (5,10,15,20)}
            output["by_width"] = {}
            for w,rows in by_width.items():
                point_subset = _point({k:v[rows] for k,v in panel.items()},scale)[0] if len(rows) else None
                output["by_width"][w] = dict(n_rows=len(rows),point=point_subset,Copula_Global=None)
        report["panels"][name] = output
        lab_rows = {lab: np.flatnonzero(panel["labs"] == lab) for lab in np.unique(panel["labs"])}
        for method, est in estimators.items():
            labs = panel["labs"] if method == "Mondrian" else None
            lo, hi = est.intervals(panel["mu"], panel["sigma"], labs=labs)
            if isinstance(est, GaussianEllipsoidCP):
                covered = est.contains(panel["residual"], labs=labs, mask=panel["mask"])
            else:
                inside = (lo <= panel["y"]) & (panel["y"] <= hi)
                covered = np.all(~panel["mask"] | inside, axis=1)
            overall = _region_summary(panel, lo, hi, covered, scale, slice(None), est.alpha)
            scores = _winkler(panel["y"],lo,hi,scale,est.alpha)
            # Keep each marginal's count in the shared n vector. An unbounded
            # observed coordinate is explicit in inf_count, never capped.
            observed = panel["mask"]
            open_axis = observed & ~np.isfinite(scores)
            scores = np.where(observed & ~open_axis,scores,0.)
            sums = np.column_stack([np.bincount(ix,weights=col,minlength=len(units)) for col in scores.T])
            opens = np.column_stack([np.bincount(ix,weights=col,minlength=len(units)) for col in open_axis.T])
            for j,unit in enumerate(units):
                cell_losses[name][unit]["winkler"][method] = dict(finite_sum=sums[j].tolist(),
                                                                 inf_count=opens[j].astype(int).tolist())
            if method == "Copula_Global":
                for w,rows in by_width.items():
                    if len(rows):
                        output["by_width"][w]["Copula_Global"] = _region_summary(
                            panel,lo,hi,covered,scale,rows,est.alpha)
            by_lab = {str(lab): _region_summary(panel, lo, hi, covered, scale, rows, est.alpha)
                      for lab, rows in lab_rows.items()}
            comparable = [(v["Joint_PICP90"], lab) for lab, v in by_lab.items() if v["Joint_PICP90"] is not None]
            worst = min(comparable) if comparable else (None, None)
            output["regions"][method] = dict(overall=overall, by_lab=by_lab,
                                             worst_lab=dict(lab=worst[1], Joint_PICP90=worst[0]),
                                             snl=by_lab.get("SNL"))
    return report, cell_losses


def _mean_field(rows, key):
    # An unbounded/undefined repeat must remain visible in the aggregate.
    a = np.asarray([r[key] for r in rows], dtype=float)
    mean = np.mean(a, axis=0)
    return _number(mean) if mean.ndim == 0 else _numbers(mean)


def _mean_region(items):
    fields = ("Joint_PICP90", "Observed_Joint_PICP90", "Marginal_PICP90", "Geo_MPIW90",
              "Joint_Winkler90", "inf_rate", "observed_inf_rate", "mean_width_train_sd")
    out = {k: _mean_field(items, k) for k in fields}
    out.update(n_repeats=len(items), n_rows_total=sum(item["n_rows"] for item in items),
               n_complete_total=sum(item["n_complete"] for item in items),
               unbounded_rows_total=sum(item["unbounded_rows"] for item in items))
    return out


def _aggregate_panels(runs, panel):
    panels = [r["report"]["panels"][panel] for r in runs]
    point = [p["point"] for p in panels]
    probability = [p["probability"] for p in panels]
    fields = ("MAE_native", "RMSE_native", "MAE_pp", "RMSE_pp", "Norm4_RMSE",
              "RUL_MAE_cycles", "RUL_RMSE_cycles")
    report = dict(point={k: _mean_field(point, k) for k in fields},
                  probability={k: _mean_field(probability, k) for k in ("CRPS_native", "Energy_Score")},
                  regions={}, n_repeats=len(runs))
    for name in panels[0]["regions"]:
        methods = [p["regions"][name] for p in panels]
        by_lab = {}
        for lab in sorted(set().union(*(m["by_lab"] for m in methods))):
            by_lab[lab] = _mean_region([m["by_lab"][lab] for m in methods if lab in m["by_lab"]])
        finite = [(v["Joint_PICP90"], l) for l, v in by_lab.items() if v["Joint_PICP90"] is not None]
        worst = min(finite) if finite else (None, None)
        report["regions"][name] = dict(overall=_mean_region([m["overall"] for m in methods]),
                                       by_lab=by_lab, worst_lab=dict(lab=worst[1], Joint_PICP90=worst[0]),
                                       snl=by_lab.get("SNL"))
    return report


def holm_adjust(p_values):
    """Holm step-down adjustment; missing hypotheses retain their family slots."""
    p = np.asarray([1. if v is None else v for v in p_values], dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid p-values")
    order = np.argsort(p, kind="stable")
    result = np.empty(len(p))
    result[order] = np.minimum(1., np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return [None if v is None else float(result[i]) for i, v in enumerate(p_values)]


def _paired_block(records, models, panel):
    """Pack counts and losses in one BLAS-friendly matrix per fold/seed."""
    lookup = {(r["model"], r["fold"], r["seed"]): r["cell_losses"][panel] for r in records}
    if len(lookup) != len(records):
        raise ValueError("duplicate model/fold/seed result")
    repeats = sorted({(r["fold"], r["seed"]) for r in records})
    cells = sorted(set().union(*(x.keys() for x in lookup.values())))
    cell_pos = {c: i for i, c in enumerate(cells)}
    matrices = []
    membership = np.zeros((len(cells), len(repeats)), dtype=bool)
    for i, rep in enumerate(repeats):
        ref = lookup[(models[0],) + rep]
        ids = sorted(ref)
        pos = np.array([cell_pos[c] for c in ids], dtype=int)
        membership[pos, i] = True
        counts = np.array([ref[c]["n"] for c in ids])
        matrix = np.zeros((len(cells), 4 + 5 * len(models)))
        matrix[pos, :4] = counts
        for j, model in enumerate(models):
            losses = lookup[(model,) + rep]
            if losses.keys() != ref.keys() or not np.array_equal(counts, [losses[c]["n"] for c in ids]):
                raise ValueError(f"unpaired cells or observation masks for {model}/{rep}/{panel}")
            matrix[pos, 4 + 5*j:8 + 5*j] = [losses[c]["sse_z"] for c in ids]
            matrix[pos, 8 + 5*j] = [losses[c]["rul_abs_sum"] for c in ids]
        matrices.append(matrix)
    # Same multiplicity for all models, all windows and seeds of every cell.
    # Stratifying by observed test-fold membership preserves each repeat's
    # number of sampled cells, including when different seeds share cells.
    _, group = np.unique(membership, axis=0, return_inverse=True)
    strata = [np.flatnonzero(group == g) for g in np.unique(group)]
    return matrices, strata


def _block_means(weights, matrices, n_models):
    result = np.zeros((len(weights), n_models, 2))
    for matrix in matrices:
        stats = weights @ matrix
        counts = stats[:, :4]
        losses = stats[:, 4:].reshape(len(weights), n_models, 5)
        with np.errstate(invalid="ignore", divide="ignore"):
            result[:, :, 0] += np.sqrt(np.mean(losses[:, :, :4] / counts[:, None, :], axis=2))
            result[:, :, 1] += losses[:, :, 4] / counts[:, 3, None]
    return result / len(matrices)


def _bootstrap_family(records, panel, comparisons, n_boot, seed):
    models = sorted({m for pair in comparisons for m in pair[:2]})
    selected = [r for r in records if r["model"] in models]
    matrices, strata = _paired_block(selected, models, panel)
    n_cells = matrices[0].shape[0]
    point = _block_means(np.ones((1, n_cells)), matrices, len(models))[0]
    draws = np.empty((n_boot, len(models), 2))
    rng = np.random.default_rng(seed)
    for first in range(0, n_boot, 256):
        hw_guard.GLOBAL_HW_GUARD.check("paired_cell_bootstrap")
        n = min(256, n_boot - first)
        weights = np.empty((n, n_cells))
        for cells in strata:
            weights[:, cells] = rng.multinomial(len(cells), np.full(len(cells), 1. / len(cells)), size=n)
        draws[first:first+n] = _block_means(weights, matrices, len(models))
    tests = []
    keys = ("Norm4_RMSE", "RUL_MAE_cycles")
    for comparison in comparisons:
        candidate, reference = comparison[:2]
        chosen = keys if len(comparison) == 2 else comparison[2]
        if isinstance(chosen, str):
            chosen = (chosen,)
        for metric in chosen:
            j = keys.index(metric)
            c, r = models.index(candidate), models.index(reference)
            effect = point[r, j] - point[c, j]
            differences = draws[:, r, j] - draws[:, c, j]
            # Reference minus candidate loss. Equality and degenerate zero
            # effects count in the reference tail. No wins from missing draws.
            ok = np.isfinite(effect) and np.isfinite(differences).all()
            p, p_two, ci = None, None, None
            if ok:
                tol = 16 * np.finfo(float).eps * max(1., abs(point[r, j]), abs(point[c, j]))
                centered = differences - effect
                b = np.count_nonzero(centered >= effect - tol)
                p = float((b + 1) / (n_boot + 1))
                b_two = np.count_nonzero(np.abs(centered) >= abs(effect) - tol)
                p_two = float((b_two + 1) / (n_boot + 1))
                ci = np.quantile(differences, [.025, .975]).tolist()
            tests.append(dict(panel=panel, candidate=candidate, reference=reference, metric=metric,
                              candidate_loss=_number(point[c, j]), reference_loss=_number(point[r, j]),
                              gain_reference_minus_candidate=_number(effect), ci95_gain=ci, p_raw=p,
                              p_raw_two_sided=p_two, n_independent_units=n_cells,
                              n_repeats=len(matrices), n_boot=n_boot,
                              undefined_draws=int((~np.isfinite(differences)).sum())))
    return tests


def summarize_experiment(runs, comparisons, n_boot=10000, seed=2026, primary_panels=None):
    """Aggregate each panel over fold/seed, test predeclared paired contrasts.

    Each run supplies model, split_mode, fold, seed, report and cell_losses.
    Comparisons are (candidate, reference) or (candidate, reference, metrics).
    Holm covers every specified contrast/metric/mode together. The Monte Carlo
    p-value uses the centered single-sided paired cluster-bootstrap distribution
    with (b+1)/(B+1). All windows of one cell always receive the same multiplier.
    """
    if not runs or not comparisons or n_boot < 1:
        raise ValueError("provide runs, preregistered comparisons, and positive n_boot")
    modes = sorted({r["split_mode"] for r in runs})
    primary_panels = primary_panels or {m: "all_windows" for m in modes}
    aggregate, tests = {}, []
    for mode in modes:
        mode_runs = [r for r in runs if r["split_mode"] == mode]
        aggregate[mode] = {}
        for model in sorted({r["model"] for r in mode_runs}):
            cohort = [r for r in mode_runs if r["model"] == model]
            names = sorted(cohort[0]["report"]["panels"])
            if any(sorted(r["report"]["panels"]) != names for r in cohort):
                raise ValueError(f"inconsistent evaluation panels for {mode}/{model}")
            aggregate[mode][model] = {name: _aggregate_panels(cohort, name) for name in names}
        family = _bootstrap_family(mode_runs, primary_panels[mode], comparisons, n_boot, seed)
        for record in family:
            record["split_mode"] = mode
        tests.extend(family)
    for test, adjusted in zip(tests, holm_adjust([t["p_raw"] for t in tests])):
        test["p_holm"] = adjusted
    for test, adjusted in zip(tests, holm_adjust([t["p_raw_two_sided"] for t in tests])):
        test["p_holm_two_sided"] = adjusted
    return dict(aggregate=aggregate, paired_tests=tests, n_boot=n_boot, bootstrap_seed=seed,
                holm_family_size=len(tests), primary_panels=primary_panels,
                aggregation="Equal weight per seed/fold; all rows of an independent unit (cell in CV, protocol/replicate group in grouped CV) travel together across models and repeats. Bootstrap strata preserve fold membership; positive gain favors candidate. One-sided and absolute two-sided centered p each have +1 correction and a separate Holm adjustment across the full preregistered family.")
