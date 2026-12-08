"""Frozen deployment models and row-aligned held-out predictions for Stage 4."""
from __future__ import annotations

try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from step1_build_cache import window_sequences, window_tables


GUARD = hw_guard.GLOBAL_HW_GUARD
XAI_BACKBONES = ("LGBM_LocalDiff", "LGBM_LocalDiff_NeuralScale", "GatedDeltaNet_LocalDiff")
REPRESENTATIVES = (*XAI_BACKBONES, "LGBM_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NLLTreeScale")
SCALE_FAMILIES = {base: (base, base + "_NLLTreeScale", base + "_NeuralScale")
                  for base in ("LGBM_LocalDiff", "XGB_LocalDiff")}
FEATURE_GROUPS = {"local_voltage": (0, 1), "slope": (2, 3), "drift": (8, 9, 10, 11),
                  "currents": (4, 5), "temperature_and_mask": (6, 7), "nameplate_and_width": ()}
PREDICTION_KEYS = ("y", "mask", "mu", "sigma", "labs", "cell_ids", "unit_ids")


def _write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=path.name+".", delete=False) as fh:
        temp = Path(fh.name)
        try:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            fh.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    _write(path, lambda fh: fh.write(json.dumps(data, allow_nan=False, ensure_ascii=False,
                                                indent=2).encode("utf-8")))


def _save_npz(path, **arrays):
    _write(path, lambda fh: np.savez_compressed(fh, **arrays))


def _array_hash(arrays):
    h = hashlib.sha256()
    for name, arr in arrays.items():
        contiguous = np.ascontiguousarray(arr)
        for item in (name, str(contiguous.dtype), str(contiguous.shape)):
            h.update(item.encode() + b"\0")
        h.update(memoryview(contiguous).cast("B"))
    return h.hexdigest()


def _inputs(root, part):
    fields = {"width": np.asarray(part.width, dtype=np.int64), "static": np.asarray(part.static),
              "cell_ids": np.asarray(part.cell_ids, dtype=str), "labs": np.asarray(part.labs, dtype=str),
              "groups": np.asarray(part.groups, dtype=str), "first": np.asarray(part.first, dtype=np.int64)}
    if not len(fields["width"]):
        raise ValueError("Cannot freeze an empty outer panel")
    key = _array_hash(fields)
    rel = Path("inputs") / (key + ".npz")
    if (root / rel).exists():
        return rel.as_posix()
    # Store only the eight source channels. The four drift channels and all 76
    # table columns are deterministically reconstructed by the production builder.
    for width in np.unique(fields["width"]):
        GUARD.check("freeze same-width heldout inputs")
        indices = np.flatnonzero(fields["width"] == width)
        parts = []
        for start in range(0, len(indices), 128):
            z = part.sequence(indices[start:start + 128], False)[..., :8]
            compact = z.astype(np.float16)
            parts.append(compact if np.array_equal(z, compact) else z.copy())
        fields["z_" + str(width)] = np.concatenate(parts, axis=0)
    _save_npz(root / rel, **fields)
    return rel.as_posix()


def save_bundle(root, mode, name, fitted, parts, predictions, *, fold, seed, geometry, cache_sha256):
    """Publish the manifest last. Identical outer inputs are shared across fitted families."""
    from .stage4_models import MODELS, export_stage4

    if mode not in {"cv", "group"} or name not in MODELS or fold not in {0, 2} or seed != 42:
        raise ValueError("Expected a registered model at the designated Stage 4 snapshot")
    if set(parts) != set(predictions):
        raise ValueError("Mismatch between input panel and prediction panel names")
    if len(cache_sha256) != 64 or any(c not in "0123456789abcdef" for c in cache_sha256):
        raise ValueError("Expected the frozen main-cache SHA-256")
    if not {"GaussianEllipsoid", "RobustEllipsoid"}.issubset(geometry["methods"]):
        raise ValueError("Missing calibration geometry for a fitted ellipsoid")
    root = Path(root)
    folder = root / mode / name
    accuracy = None
    if "all_windows" in predictions:
        raw = predictions["all_windows"]
        obs = np.asarray(raw["mask"], dtype=bool)
        y, mu = (np.asarray(raw[k], dtype=np.float64) for k in ("y", "mu"))
        if hasattr(fitted, "prepared"):
            train = fitted.prepared.train.part
            sd = np.maximum(np.nanstd(np.where(train.mask, train.y, np.nan).astype(np.float64), axis=0), 1e-6)
        else:
            sd = np.asarray(fitted.scale)
        counts = obs.sum(0)
        sums = np.where(obs,(y-mu)**2,0.).sum(0)
        rmse = [float(np.sqrt(v/n)) if n else None for v,n in zip(sums, counts)]
        norm = float(np.sqrt(np.mean((np.asarray(rmse)/sd)**2))) if counts.all() else None
        accuracy = {"n_windows": len(y), "n_observed": counts.tolist(), "RMSE_native": rmse,
                    "train_sd": sd.tolist(), "Norm4_RMSE": norm}
    GUARD.check("freeze stage4 fitted parameters")
    _write(folder / "weights.pt", lambda fh: torch.save(export_stage4(fitted), fh))
    geometry_path = folder / "calibration_geometry.json"
    write_json(geometry_path, geometry)
    panel_records = {}
    for panel in sorted(parts):
        if panel not in {"all_windows", "outer_cell", "outer_group"} and not (
                len(panel.split("/")) == 3 and panel.split("/")[0] == "external" and
                panel.split("/")[1] in {"MICH", "XJTU", "XJTU_All", "XJTU_FullDOD",
                                         "XJTU_Satellite", "EXTERNAL_POOLED"} and
                panel.split("/")[2] in {"all_windows", "outer_cell"}):
            raise ValueError(f"Unknown heldout panel {panel!r}")
        needs_scale_predictions = panel == "all_windows" and any(name in names for names in SCALE_FAMILIES.values())
        if name not in REPRESENTATIVES and not needs_scale_predictions:
            continue
        GUARD.check("freeze stage4 heldout predictions")
        p, data = parts[panel], predictions[panel]
        arrays = {k: np.asarray(data[k], dtype=str if k in ("labs", "cell_ids", "unit_ids") else None)
                  for k in PREDICTION_KEYS}
        arrays.update(width=np.asarray(p.width), first=np.asarray(p.first), groups=np.asarray(p.groups, dtype=str))
        n = len(p.width)
        if (any(len(arr) != n for arr in arrays.values()) or
                any(arrays[k].shape != (n, 4) for k in ("mu", "sigma", "mask", "y")) or
                not np.array_equal(arrays["cell_ids"], p.cell_ids) or not np.array_equal(arrays["labs"], p.labs)):
            raise ValueError("Heldout predictions do not match their saved row coordinates")
        if not (np.isfinite(arrays["mu"]).all() and np.isfinite(arrays["sigma"]).all()
                and (arrays["sigma"] > 0).all() and np.isfinite(arrays["y"][arrays["mask"].astype(bool)]).all()):
            raise ValueError("Invalid heldout predictions, observed labels, or scales")
        # Use the scoring precision and retain the observation mask in the same
        # archive. A zero for a censored coordinate carries no numerical weight.
        observed = arrays["mask"].astype(bool)
        residual = arrays["y"].astype(np.float64) - arrays["mu"].astype(np.float64)
        arrays["residual"] = np.where(observed, residual, 0.)
        arrays["standardized_residual"] = arrays["residual"] / arrays["sigma"]
        rel = Path("predictions") / (panel.replace("/", "__") + ".npz")
        _save_npz(folder / rel, **arrays)
        record = {"predictions": rel.as_posix(), "n_windows": n}
        if panel.startswith("external/"):
            cohort = panel.split("/")[1]
            record["cohort_role"] = ("post_hoc_protocol_metadata_stratum"
                                     if cohort in {"XJTU_Satellite","XJTU_FullDOD"}
                                     else "legacy_alias_of_XJTU_All" if cohort == "XJTU" else "primary_external")
        if panel == "all_windows":
            record["inputs"] = _inputs(root, p)
        panel_records[panel] = record
    manifest = dict(format_version=3, mode=mode, model=name, fold=int(fold), seed=int(seed),
                    main_cache_sha256=cache_sha256, calibration_geometry=geometry_path.name,
                    calibration_geometry_sha256=hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
                    weights="weights.pt", panels=panel_records, outer_all_windows_accuracy=accuracy)
    write_json(folder / "bundle.json", manifest)
    return str(folder / "bundle.json")


class FrozenWindows:
    """Immutable input rows. Source arrays stay grouped by length; output order is unchanged."""
    def __init__(self, arrays):
        self.width = np.asarray(arrays["width"])
        self.static = np.asarray(arrays["static"])
        self.cell_ids = np.asarray(arrays["cell_ids"])
        self.labs, self.groups, self.first = (np.asarray(arrays[k]) for k in ("labs", "groups", "first"))
        self.sources, self.local = {}, np.empty(len(self.width), dtype=int)
        for w in np.unique(self.width):
            ids = np.flatnonzero(self.width == w)
            self.local[ids] = np.arange(len(ids))
            self.sources[int(w)] = np.asarray(arrays[f"z_{w}"])

    def __len__(self):
        return len(self.width)

    def sequence(self, ids, diff_only=False):
        w = self.width[ids[0]]
        if np.any(self.width[ids] != w):
            raise ValueError("Mixed window lengths in a sequence batch")
        return window_sequences(self.sources[int(w)][self.local[ids]], diff_only)

    def tab(self, diff_only=False):
        return _tables(self, diff_only)


def _tables(rows, diff_only):
    out = np.empty((len(rows), 76), dtype=np.float32)
    for width in np.unique(rows.width):
        indices = np.flatnonzero(rows.width == width)
        for start in range(0, len(indices), 128):
            GUARD.check("rebuild stage4 table from paired source windows")
            ix = indices[start:start + 128]
            out[ix] = window_tables(rows.sequence(ix, diff_only), rows.static[ix], diff_only)
    return out


class _PermutedWindows:
    def __init__(self, part, group, donor):
        self.part, self.group, self.donor = part, group, donor
        self.width, self.cell_ids = part.width, part.cell_ids
        self.first, self.labs, self.groups = part.first, part.labs, part.groups
        self.static = part.static[donor] if group == "nameplate_and_width" else part.static

    def __len__(self):
        return len(self.width)

    def sequence(self, ids, diff_only=False):
        out = self.part.sequence(ids, False).copy()
        cols = FEATURE_GROUPS[self.group]
        if cols:
            out[..., cols] = self.part.sequence(self.donor[ids], False)[..., cols]
        if diff_only:
            out[..., :2] = 0
        return out

    def tab(self, diff_only=False):
        return _tables(self, diff_only)


def permuted_window_part(part, group, seed=42):
    """Transfer one joint sequence block per window, conditional on identical W."""
    if group not in FEATURE_GROUPS:
        raise ValueError("Unknown causal feature group")
    rng = np.random.default_rng(seed)
    donor = np.arange(len(part.width))
    for width in np.unique(part.width):
        order = rng.permutation(np.flatnonzero(part.width == width))
        donor[order] = np.roll(order, 1)
    return _PermutedWindows(part, group, donor)


def load_inputs(path):
    with np.load(path, allow_pickle=False) as arrays:
        return FrozenWindows(arrays)


def load_model(folder, device, threads=1):
    from .stage4_models import restore_stage4
    # Only deserialize locally generated, trusted Stage 4 training artifacts.
    state = torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=False)
    return restore_stage4(state, device=device, num_threads=threads)


def residual_dependence(y, mu, sigma, mask, threshold=.9):
    """Pairwise-complete empirical ranks with average tie handling and explicit denominators."""
    from scipy.stats import kendalltau, rankdata

    y, mu, sigma = (np.asarray(a, dtype=np.float64) for a in (y, mu, sigma))
    mask = np.asarray(mask, dtype=bool)
    if not 0 < threshold < 1 or any(a.shape != y.shape for a in (mu, sigma, mask)) or (
            y.ndim != 2 or y.shape[1] != 4 or not np.isfinite(y[mask]).all() or
            not np.isfinite(mu).all() or not np.isfinite(sigma).all() or not (sigma > 0).all()):
        raise ValueError("Expected four aligned finite observed outcomes and positive scales")
    err = (y - mu) / sigma
    out = {}
    for name, z in (("signed", err), ("absolute", np.abs(err))):
        matrices = {k: [[None] * 4 for _ in range(4)] for k in
                    ("n_pair", "spearman", "kendall_tau_b", "joint_upper_count",
                     "joint_upper_probability", "upper_given_row_exceeds", "row_upper_count")}
        for i in range(4):
            for j in range(i, 4):
                valid = mask[:, i] & mask[:, j]
                n = int(valid.sum())
                a, b = z[valid, i], z[valid, j]
                ua, ub = rankdata(a)/(n+1), rankdata(b)/(n+1)
                above_a, above_b = ua > threshold, ub > threshold
                both = int((above_a & above_b).sum())
                varies = n >= 2 and np.ptp(ua) > 0 and np.ptp(ub) > 0
                s = float(np.corrcoef(ua, ub)[0,1]) if varies else None
                t = float(kendalltau(a, b).statistic) if varies else None
                for row, col, high in ((i, j, above_a), (j, i, above_b)):
                    num = int(high.sum())
                    vals = (n, s, t, both, both/n if n else None, both/num if num else None, num)
                    for key, val in zip(matrices, vals):
                        matrices[key][row][col] = val
        matrices["row_upper_given_column_exceeds"] = [list(r) for r in zip(*matrices["upper_given_row_exceeds"])]
        matrices["column_upper_count"] = [list(r) for r in zip(*matrices["row_upper_count"])]
        out[name] = matrices
    return {"u_definition": "average pairwise-complete rank/(n_pair+1)", "threshold": threshold,
            "residual": "(observed-predicted)/predicted_scale", **out}
