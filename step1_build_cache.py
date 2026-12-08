"""Build the paired, cell-indexed DeltaJoint caches directly from BatteryLife ZIPs."""

try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from src import hw_guard

GUARD = hw_guard.GLOBAL_HW_GUARD

import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import zipfile

import numpy as np
from numba import njit

from src import deltajoint_config as cfg


GRID = np.linspace(0.15, 0.55, 32)
BASE_CHANNELS = (0, 1, 4, 5, 6)
POOL = ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")
EXTERNAL = ("MICH", "XJTU")
CHANNELS = ("v_norm_dch", "v_norm_chg", "dvdu_dch", "dvdu_chg",
            "i_c_dch", "i_c_chg", "t_norm_masked", "m_t")


def _arrays(cycle):
    names = ("voltage_in_V", "current_in_A", "charge_capacity_in_Ah",
             "discharge_capacity_in_Ah", "time_in_s")
    data = [np.asarray(cycle.get(name, ()), dtype=np.float64) for name in names]
    if data[0].ndim != 1 or len(data[0]) < 2 or any(x.shape != data[0].shape for x in data):
        return None
    temp = cycle.get("temperature_in_C")
    temp = np.asarray(temp, dtype=np.float64) if temp is not None else np.empty(0)
    return (*data, temp if temp.shape == data[0].shape else np.empty(0))


@njit
def _grid_support(coordinates, count):
    if count < 10:
        return 1
    gaps = np.diff(coordinates[:count])
    # A boundary can fall between two native samples. Allow one measured
    # interval (5% timing jitter), capped at the resolution of ten samples.
    tolerance = min(1.05 * np.median(gaps), 0.40 / 9.0) + 1e-9
    if coordinates[0] - 0.15 > tolerance or 0.55 - coordinates[count - 1] > tolerance:
        return 2
    return 3 if np.max(gaps) > 0.10 else 0


@njit
def _phase(v, i, q, t, temp, qnom, vlo, vhi, sign):
    # Interpolate exclusively between points in the permitted charge interval.
    # Track the phase's strictly increasing charge/time coordinates locally.
    count = 0
    n_temp = 0
    xp = np.empty(len(v))
    voltage = np.empty(len(v))
    current = np.empty(len(v))
    tp = np.empty(len(v))
    tx = np.empty(len(v))
    last_t = -np.inf
    for j in range(len(v)):
        x = q[j] / qnom
        if not (0.15 <= x <= 0.55 and sign * i[j] > 0 and 0.2 < v[j] < 6.0):
            continue
        if not (np.isfinite(t[j]) and t[j] > last_t and np.isfinite(i[j])):
            continue
        if count and x <= xp[count - 1]:
            continue
        xp[count] = x
        voltage[count] = (v[j] - vlo) / (vhi - vlo)
        current[count] = i[j] / qnom
        if temp.size and np.isfinite(temp[j]) and -60.0 < temp[j] < 130.0:
            tx[n_temp] = x
            tp[n_temp] = temp[j] / 100.0
            n_temp += 1
        count += 1
        last_t = t[j]
    out = np.zeros((32, 3))
    error = _grid_support(xp, count)
    if _grid_support(tx, n_temp):
        n_temp = 0
    if not error:
        out[:, 0] = np.interp(GRID, xp[:count], voltage[:count])
        out[:, 1] = np.interp(GRID, xp[:count], current[:count])
        if n_temp >= 10:
            out[:, 2] = np.interp(GRID, tx[:n_temp], tp[:n_temp])
    return out, error, n_temp


@njit
def _discharge_label(v, i, qd, t, qnom, vmid):
    best_span = -1.0
    best_qmax = 0.0
    best_energy = 0.0
    in_epoch = False
    saw_charge = False
    seg_qmin = 0.0
    seg_qmax = 0.0
    seg_energy = 0.0
    last = -1
    chg_thresh = 0.01 * qnom
    for j in range(len(v)):
        if np.isfinite(i[j]) and i[j] > chg_thresh:
            if in_epoch:
                saw_charge = True
            last = -1
            continue
        if not (i[j] < 0.0 and np.isfinite(qd[j]) and qd[j] >= 0.0
                and 0.2 < v[j] < 6.0 and np.isfinite(t[j])):
            last = -1
            continue
        if in_epoch and saw_charge:
            saw_charge = False
            if qd[j] < seg_qmax:
                span = seg_qmax - seg_qmin
                if span > best_span or (span == best_span and seg_qmax > best_qmax):
                    best_span, best_qmax, best_energy = span, seg_qmax, seg_energy
                in_epoch = False
                last = -1
        if not in_epoch:
            in_epoch = True
            saw_charge = False
            seg_qmin = qd[j]
            seg_qmax = qd[j]
            seg_energy = 0.0
            last = j
            continue
        if last >= 0 and t[j] > t[last] and qd[j] > seg_qmax:
            seg_energy += 0.5 * (v[j] + v[last]) * (qd[j] - seg_qmax)
            seg_qmax = qd[j]
        elif qd[j] > seg_qmax:
            seg_qmax = qd[j]
        last = j
    if in_epoch:
        span = seg_qmax - seg_qmin
        if span > best_span or (span == best_span and seg_qmax > best_qmax):
            best_span, best_qmax, best_energy = span, seg_qmax, seg_energy
    return best_qmax / qnom, best_energy / (qnom * vmid)


def _base_features(data, qnom, vlo, vhi):
    v, i, qc, qd, t, temp = data
    d, de, ntd = _phase(v, i, qd, t, temp, qnom, vlo, vhi, -1)
    c, ce, _ = _phase(v, i, qc, t, temp, qnom, vlo, vhi, 1)
    if de or ce:
        reasons = ("ok", "fewer_than_10", "edge_gap", "internal_gap")
        return None, f"discharge_{reasons[de]}__charge_{reasons[ce]}"
    # Single temperature channel, measured in the partial discharge segment.
    base = np.column_stack((d[:, 0], c[:, 0], d[:, 1], c[:, 1], d[:, 2]))
    if not np.isfinite(base).all() or np.max(np.abs(base)) > np.finfo(np.float16).max:
        return None, "nonfinite_or_overflow_local_feature"
    return (base.astype(np.float16), ntd >= 10), None


def _expand(base, m_temp):
    out = np.empty((*base.shape[:-1], 8), dtype=np.float16)
    out[..., BASE_CHANNELS] = base
    out[..., 2:4] = np.gradient(base[..., :2].astype(np.float32), 1 / 31, axis=-2)
    out[..., 7] = np.asarray(m_temp)[..., None]
    return out


def extract_cycle_partial_segment(cycle_dict, q_nom, v_min_spec, v_max_spec):
    try:
        q_nom, v_min_spec, v_max_spec = map(float, (q_nom, v_min_spec, v_max_spec))
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(q_nom) and q_nom > 0 and np.isfinite(v_min_spec)
            and np.isfinite(v_max_spec) and v_max_spec > v_min_spec):
        return None
    data = _arrays(cycle_dict)
    values = _base_features(data, q_nom, v_min_spec, v_max_spec)[0] if data is not None else None
    return _expand(*values) if values is not None else None


def extract_cycle_features(cycle, static_meta):
    lab = static_meta.get("lab")
    if lab:
        nameplate = cfg.resolve_nameplate(lab, static_meta.get("cell_id", ""), static_meta)
    else:
        nameplate = [static_meta.get(k, np.nan) for k in
                     ("nominal_capacity_in_Ah", "min_voltage_limit_in_V", "max_voltage_limit_in_V")]
    return extract_cycle_partial_segment(cycle, *nameplate)


def window_static_features(nameplates, width):
    """Convert measured-data-independent metadata to the shared four covariates."""
    spec = np.asarray(nameplates, dtype=np.float32)
    if spec.ndim != 2 or spec.shape[1] != 3 or not np.isfinite(spec).all():
        raise ValueError("Expected [N,3] finite [Q_nom,V_min_spec,V_max_spec] nameplates")
    if (spec[:, 0] <= 0).any() or (spec[:, 2] <= spec[:, 1]).any():
        raise ValueError("Invalid nominal capacity or voltage limits")
    lengths = np.broadcast_to(np.asarray(width, dtype=np.float32), (len(spec),))
    return np.column_stack((np.log(spec[:, 0]), spec[:, 1], spec[:, 2], lengths / 20))


def window_sequences(z_batch, diff_only=False):
    """Build a same-length batch without accessing timestamps, labels or other windows."""
    z = np.asarray(z_batch, dtype=np.float32)
    if z.ndim != 4 or z.shape[2:] != (32, 8) or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError("Expected finite [N,W,32,8] inputs with positive W")
    x_seq = np.concatenate((z, z[..., :4] - z[:, :1, :, :4]), axis=-1)
    if diff_only:
        x_seq[..., :2] = 0
    return x_seq


def window_tables(x_seq, static, diff_only=False):
    """Summarize the visible sequence. Half-segments divide the 32-point charge grid."""
    batch, width = x_seq.shape[:2]
    source = x_seq[..., :8]
    levels = source.reshape(batch, width * 32, 8)
    end_changes = (source[:, -1] - source[:, 0]).mean(axis=1)
    end_changes[:, :4] = x_seq[:, -1, :, 8:12].mean(axis=1)
    cycle_means = source.mean(axis=2)
    # The within-window voltage change retains exactly the same second
    # difference after removal of its constant first-cycle reference.
    if diff_only:
        cycle_means[:, :, :2] = x_seq[..., 8:10].mean(axis=2)
    accel = np.diff(cycle_means, n=2, axis=1)
    mean_accel = accel.mean(1) if width > 2 else np.zeros((batch, 8), dtype=np.float32)
    q25, q75 = np.quantile(levels, [0.25, 0.75], axis=1)
    # Each half: discharge V, discharge dV/du, charge V, charge dV/du.
    half_means = source.reshape(batch, width, 2, 16, 8).mean(axis=(1, 3))
    halves = half_means[:, :, [0, 2, 1, 3]].reshape(batch, 8)
    features = (levels.mean(1), levels.std(1), levels.min(1), levels.max(1),
                q25, q75, end_changes, mean_accel, halves, static)
    return np.concatenate(features, axis=1).astype(np.float32)


def build_window_features(Z_win, static_meta, diff_only=False):
    """Construct a [W,32,12] sequence and a 76-column table row from one blind window."""
    if isinstance(static_meta, dict):
        static_meta = [static_meta[k] for k in
                       ("nominal_capacity_in_Ah", "min_voltage_limit_in_V", "max_voltage_limit_in_V")]
    x_seq = window_sequences(np.asarray(Z_win)[None], diff_only)
    static = window_static_features(np.asarray(static_meta)[None], x_seq.shape[1])
    return x_seq[0], window_tables(x_seq, static, diff_only)[0]


def iter_eval_windows(cycle_numbers, W):
    cycles = np.asarray(cycle_numbers)
    if W < 1 or cycles.ndim != 1:
        raise ValueError("Expected a positive window length and a 1D cycle index")
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(cycles) != 1), len(cycles)]
    for start, stop in zip(edges[:-1], edges[1:]):
        yield from range(int(start), int(stop) - W + 1, W)


def iter_raw_cells(lab, raw_dir=None, skip=()):
    raw_dir = Path(raw_dir or cfg.RAW_DIR)
    labels = cfg.load_label_map(lab, raw_dir)
    with zipfile.ZipFile(cfg.archive_path(lab, raw_dir)) as archive:
        members = {Path(info.filename).name: info for info in archive.infolist()
                   if info.filename.endswith(".pkl") and "__MACOSX/" not in info.filename}
        if set(labels) - set(members):
            raise ValueError(f"{lab}: official labels without a matching archive member")
        for cell_id, eol in sorted(labels.items()):
            if cell_id in skip:
                continue
            GUARD.check("before_read:" + cell_id)
            with archive.open(members[cell_id]) as source:
                obj = pickle.load(source)
            yield cell_id, obj, eol
            del obj


def _cell(lab, name, obj, eol):
    group = cfg.protocol_group(lab, name, obj)
    if lab in POOL and not cfg.declared_full_dod(lab, name, obj):
        return None, {"reason": "declared_partial_DOD", "group": group}
    static = cfg.resolve_nameplate(lab, name, obj)
    if any(x is None or not np.isfinite(x) for x in static) or static[0] <= 0 or static[2] <= static[1]:
        return None, {"reason": "invalid_nameplate", "group": group}
    qnom, vlo, vhi = static
    cycles = obj["cycle_data"]
    bases, temp_mask, numbers, labels = [], [], [], []
    q_by_cycle = {}
    seen_numbers = set()
    reasons = Counter()
    for index, cycle in enumerate(cycles):
        if index % 256 == 0:
            GUARD.check("extract:" + name)
        raw_number = cycle["cycle_number"]
        number = int(raw_number)
        if raw_number != number or number in seen_numbers:
            raise ValueError(f"{name}: duplicate or non-integral cycle {raw_number!r}")
        seen_numbers.add(number)
        if number > eol:
            reasons["after_official_eol"] += 1
            continue
        data = _arrays(cycle)
        if data is None:
            reasons["invalid_signals"] += 1
            continue
        q, e = _discharge_label(data[0], data[1], data[3], data[4], qnom, (vlo + vhi) / 2)
        if np.isfinite(q) and q > 0:
            # A capacity 50 cycles later suffices for the change target,
            # even if that future cycle's discharge energy cannot be scored.
            q_by_cycle[number] = q
        if not (np.isfinite(q) and q > 0 and np.isfinite(e) and e > 0):
            reasons["invalid_labels"] += 1
            continue
        values, error = _base_features(data, qnom, vlo, vhi)
        if values is None:
            reasons[error] += 1
            continue
        base, mt = values
        bases.append(base)
        temp_mask.append(mt)
        numbers.append(number)
        labels.append([q, e, 0, np.log1p(eol - number)])
    if not numbers:
        return None, {"reason": "no_valid_cycles", "group": group, "cycles": dict(reasons)}
    order = np.argsort(numbers)
    cycle_number = np.asarray(numbers, dtype=np.int32)[order]
    y = np.asarray(labels, dtype=np.float32)[order]
    mv = np.array([int(k) + 50 in q_by_cycle for k in cycle_number])
    y[mv, 2] = [q_by_cycle[int(k)] - q_by_cycle[int(k) + 50] for k in cycle_number[mv]]
    return dict(base=np.asarray(bases)[order], temp_mask=np.asarray(temp_mask, dtype=bool)[order],
                cycle_numbers=cycle_number, Y=y, M_vel=mv, static=static), {
                    "group": group, "cycles": dict(reasons), "retained": len(y),
                    "eligible_w5": next(iter_eval_windows(cycle_number, 5), None) is not None}


def _write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temp, path)


def _process_lab(lab, parts, raw_dir):
    stage = parts / lab
    stage.mkdir(parents=True, exist_ok=True)
    skip = {p.stem for p in stage.glob("*.json")}
    expected = cfg.load_label_map(lab, raw_dir)
    for count, (cell_id, obj, eol) in enumerate(iter_raw_cells(lab, raw_dir, skip), len(skip) + 1):
        arrays, report = _cell(lab, cell_id, obj, eol)
        # Keep cell-local temporary spools to bound RAM and support interrupt recovery.
        if arrays is not None:
            with (stage / (cell_id + ".tmp")).open("wb") as fp:
                np.savez(fp, **arrays)
            os.replace(stage / (cell_id + ".tmp"), stage / (cell_id + ".npz"))
        _write_json(stage / (cell_id + ".json"), report)
        del obj, arrays
        if count % 10 == 0 or count == len(expected):
            print(f"{lab}: {count}/{len(expected)}", flush=True)


def _encode_base(base):
    # Adjacent cycles at a fixed charge-grid position have similar binary16
    # bit patterns. The modulo-2^16 predictor and byte transposition are bijective.
    bits = base.view(np.uint16).transpose(2, 1, 0).copy()
    bits[..., 1:] -= bits[..., :-1]
    return bits.view(np.uint8).reshape(5, 32, -1, 2).transpose(0, 1, 3, 2).copy()


def _decode_base(packed):
    byte_pairs = np.ascontiguousarray(packed.transpose(0, 1, 3, 2))
    delta = byte_pairs.view(np.uint16).reshape(5, 32, -1)
    np.cumsum(delta, axis=-1, dtype=np.uint16, out=delta)
    return delta.transpose(2, 1, 0).view(np.float16)


def load_cache(path):
    """Read all arrays, reconstructing the 32x8 cycle matrices on demand."""
    with np.load(path, allow_pickle=False) as packed:
        base = _decode_base(packed["base_delta_bytes"])
        result = {k: packed[k] for k in packed.files if k != "base_delta_bytes"}
    result["Z_cyc"] = _expand(base, result["m_temp"])
    return result


def _write_packed(path, arrays):
    temp = path.with_suffix(".npz.tmp")
    # NPY entries are valid NumPy arrays; ZIP/LZMA is supported by np.load.
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_LZMA, allowZip64=True) as archive:
        for name, array in arrays.items():
            GUARD.check("pack:" + name)
            with archive.open(name + ".npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.ascontiguousarray(array), allow_pickle=False)
    os.replace(temp, path)


def _assign_folds(arr, labs, external):
    """Assign design folds and record observed calibration support by lab."""
    fold_support = {}
    for mode, key in (("cv", "fold_id"), ("group", "fold_id_group")):
        fold_ids = np.full(len(arr["cell_ids"]), -1, dtype=np.int8)
        if not external:
            admitted = arr["eligible_w5"]
            if mode == "group":
                admitted = admitted & np.isin(arr["labs"], cfg.GROUP_LABS)
            eligible = np.flatnonzero(admitted)
            folds = cfg.make_folds(*(arr[k][eligible] for k in ("cell_ids", "labs", "groups")), mode)
            fold_support[mode] = []
            for i, fold in enumerate(folds):
                fold_ids[eligible[fold["outer_test"]]] = i
                cal = eligible[fold["cal_cp"]]
                fold_support[mode].append({
                    "fold": i, "n_cal_cells": fold["n_cal_cells"], "n_cal_groups": fold["n_cal_groups"],
                    "total_n_cal_groups": int(np.unique(arr["groups"][cal]).size),
                    "mondrian_finite90": fold["mondrian_finite90"],
                    "n_cal_cells_w20": {lab: int(np.sum((arr["labs"][cal] == lab) & arr["eligible_w20"][cal]))
                                        for lab in labs},
                    "n_cal_complete_cells_w5": {lab: int(np.sum((arr["labs"][cal] == lab) & arr["complete_w5"][cal]))
                                                 for lab in labs},
                    "n_cal_complete_cells_w20": {lab: int(np.sum((arr["labs"][cal] == lab) & arr["complete_w20"][cal]))
                                                  for lab in labs}})
            if (fold_ids[eligible] < 0).any():
                raise AssertionError("Missing outer fold assignment")
            if mode == "group":
                # Even an unanchorable member belongs to its protocol's design fold.
                # Eligibility is separately applied before the four-way partition.
                for group in np.unique(arr["groups"][eligible]):
                    members = arr["groups"] == group
                    observed = np.unique(fold_ids[members & arr["eligible_w5"]])
                    if len(observed) != 1:
                        raise AssertionError(f"Protocol occupies multiple folds: {group}")
                    fold_ids[members] = observed[0]
        arr[key] = fold_ids
    arr["fold_cv"] = arr["fold_id"]
    arr["fold_group"] = arr["fold_id_group"]
    return fold_support


def _assemble(labs, parts, path, external):
    keys = ("base", "temp_mask", "cycle_numbers", "Y", "M_vel", "static")
    buffers = {key: [] for key in keys}
    offsets = [0]
    ids, labs_out, groups = [], [], []
    elig, elig20, complete5, complete20 = [], [], [], []
    summaries = {}
    exclusions = []
    for lab in labs:
        first_lab_cell = len(ids)
        reasons = Counter()
        counts = Counter()
        for i, file in enumerate(sorted((parts / lab).glob("*.json"))):
            if i % 32 == 0:
                GUARD.check("assemble:" + lab)
            report = json.loads(file.read_text(encoding="utf-8"))
            counts["official"] += 1
            reasons.update(report.get("cycles", {}))
            if "reason" in report:
                exclusions.append({"lab": lab, "cell_id": file.stem, **report})
                counts[report["reason"]] += 1
                continue
            with np.load(file.with_suffix(".npz"), allow_pickle=False) as arrays:
                for key in keys:
                    buffers[key].append(arrays[key])
            has_w20 = next(iter_eval_windows(buffers["cycle_numbers"][-1], 20), None) is not None
            local_cycles = buffers["cycle_numbers"][-1]
            local_mask = buffers["M_vel"][-1]
            # Any candidate anchor with W consecutive observed cycles and an
            # exact k+50 target is usable for the complete four-target score.
            def has_joint(w):
                return bool(len(local_cycles) >= w and np.any(
                    (local_cycles[w - 1:] - local_cycles[:len(local_cycles) - w + 1] == w - 1)
                    & local_mask[w - 1:]))
            complete5.append(has_joint(5))
            complete20.append(has_joint(20))
            ids.append(file.stem)
            groups.append(report["group"])
            labs_out.append(lab)
            counts["cached_cells"] += 1
            counts["retained_cycles"] += report["retained"]
            counts["eligible_w5"] += int(report["eligible_w5"])
            counts["eligible_w20"] += int(has_w20)
            offsets.append(offsets[-1] + report["retained"])
            elig.append(report["eligible_w5"])
            elig20.append(has_w20)
        lab_groups = np.asarray(groups[first_lab_cell:])
        eligible_groups = lab_groups[np.asarray(elig[first_lab_cell:], dtype=bool)]
        n_groups = len(np.unique(lab_groups))
        targets = buffers["Y"][first_lab_cell:]
        differences = np.concatenate([100.0 * (y[:, 0].astype(np.float64) - y[:, 1])
                                      for y in targets]) if targets else np.empty(0)
        median = float(np.median(differences)) if differences.size else None
        summaries[lab] = dict(counts, unique_groups=n_groups, unique_groups_cached=n_groups,
                              unique_groups_eligible_w5=len(np.unique(eligible_groups)),
                              median_diff_pp=median,
                              iqr_diff_pp=float(np.diff(np.quantile(differences, [.25, .75]))[0])
                              if differences.size else None,
                              p95_centered_abs_diff_pp=float(np.quantile(abs(differences - median), .95))
                              if differences.size else None, cycle_exclusions=dict(reasons))
    if not ids:
        raise ValueError("No cells passed the cache requirements")
    arr = {key: (np.stack(value) if key == "static" else np.concatenate(value))
           for key, value in buffers.items()}
    del buffers
    base = arr.pop("base")
    arr["m_temp"] = arr.pop("temp_mask")
    arr.update(cell_ids=np.asarray(ids), labs=np.asarray(labs_out), groups=np.asarray(groups),
               replicate_group=np.asarray(groups), eligible_w5=np.asarray(elig), eligible_w20=np.asarray(elig20),
               complete_w5=np.asarray(complete5), complete_w20=np.asarray(complete20),
               cell_offsets=np.asarray(offsets, dtype=np.int64))
    fold_support = _assign_folds(arr, labs, external)
    arr["base_delta_bytes"] = _encode_base(base)
    if not np.array_equal(_decode_base(arr["base_delta_bytes"]).view(np.uint16), base.view(np.uint16)):
        raise AssertionError("Binary16 encoding failed bit-exact reconstruction")
    del base
    _write_packed(path, arr)
    snl_adjusted = sum((lab == "SNL" and "_15C_" in name and
                        (("_NCA_" in name and np.isclose(spec[0], 2.88)) or
                         ("_NMC_" in name and np.isclose(spec[0], 2.70))))
                       for lab, name, spec in zip(labs_out, ids, arr["static"]))
    summary = dict(filename=path.name, bytes=path.stat().st_size, labs=summaries, fold_support=fold_support,
                snl_15c_source_adjusted_nameplates=int(snl_adjusted),
                cached_cells=len(ids), retained_cycles=offsets[-1], excluded_cells=exclusions)
    if external:
        eligible = arr["eligible_w5"]
        xjtu = eligible & (arr["labs"] == "XJTU")
        satellite = np.char.startswith(arr["cell_ids"], "XJTU_Sim_satellite")
        summary["cohort_counts"] = dict(MICH=int(np.sum(eligible & (arr["labs"] == "MICH"))),
                                        XJTU_All=int(xjtu.sum()), XJTU_Satellite=int((xjtu & satellite).sum()),
                                        XJTU_FullDOD=int((xjtu & ~satellite).sum()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=cfg.RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=cfg.CACHE_DIR)
    args = parser.parse_args()
    started = time.perf_counter()
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.is_relative_to(cfg.WORKSPACE.resolve()):
        raise ValueError(f"Cache output must be inside the research workspace: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Stages are versioned by extractor, protocol code and source file metadata.
    digest = hashlib.sha256(Path(__file__).read_bytes() + Path(cfg.__file__).read_bytes())
    for name in (*POOL, *EXTERNAL, "Life labels"):
        stat = cfg.archive_path(name, args.raw_dir).stat()
        digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    parts = args.output_dir / (".build_" + digest.hexdigest()[:16])
    parts.mkdir(exist_ok=True)
    clock_file = parts / "start.json"
    if not clock_file.exists():
        _write_json(clock_file, {"wall_time": hw_guard.psutil.Process().create_time()})
    wall_start = json.loads(clock_file.read_text(encoding="utf-8"))["wall_time"]
    for lab in ("SNL", *(x for x in POOL if x != "SNL"), *EXTERNAL):
        _process_lab(lab, parts, args.raw_dir)
        GUARD.check("end:" + lab)
        gc.collect()
    main_cache = _assemble(POOL, parts, args.output_dir / "deltajoint_cache.npz", False)
    ext_cache = _assemble(EXTERNAL, parts, args.output_dir / "deltajoint_external_cache.npz", True)
    for cache in (main_cache, ext_cache):
        cache["sha256"] = hashlib.sha256((args.output_dir / cache["filename"]).read_bytes()).hexdigest()
    source_files = (Path(__file__), Path(cfg.__file__), Path(hw_guard.__file__))
    src_hash = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in source_files}
    manifest = dict(schema_version=2, fingerprint=digest.hexdigest(), final_source_sha256=src_hash,
                    cold_started_at_epoch=wall_start, cold_start_seconds=time.time() - wall_start,
                    cold_start_scope="Empty feature cache, process start to publication; OS page cache uncontrolled.",
                    invocation_seconds=time.perf_counter() - started, pool=main_cache, external=ext_cache,
                    channels=list(CHANNELS), target_names=["SOH_Q", "SOH_E", "dSOH_50", "log1p_RUL"],
                    feature_storage="local float16 bases, modulo-uint16 cycle differences and byte shuffle",
                    temperature_units="degC / 100, measured discharge segment",
                    snl_nameplate_note=("BatteryLife source metadata are retained. Its SNL converter "
                                        "assigns NMC 2.70 Ah and NCA 2.88 Ah at 15 C, versus manufacturer "
                                        "3.00 Ah and 3.20 Ah. Counts by cache are reported."),
                    groups_note=("Stanford_2 is pooled under its common cycling protocol; no resolved "
                                 "formation-family mapping is available. SDU protocol metadata do not identify "
                                 "the schedules per cell, so its cells are conservatively pooled."),
                    group_design_fold_note=("Group fold IDs mark protocol design membership, including cells "
                                            "without eligible windows. Always intersect with eligible_w5 "
                                            "before any train, val_es, cal_cp or outer_test partition."),
                    partial_segment_qc=("Each sign-separated phase requires >=10 distinct increasing measured "
                                        "charge/time coordinates in [0.15, 0.55] Qnom. Each uncovered edge "
                                        "must be <=min(1.05*median native delta Q/Qnom,0.40/9)+1e-9; "
                                        "largest internal Q/Qnom gap <=0.10. Interpolation clamps within these "
                                        "edge tolerances; no out-of-band measurements are used."),
                    energy_method=("SOH_E^mid: charge-separated primary discharge epoch (largest Ah span, "
                                   "then highest Ah); adjacent V dQ trapezoids on new capacity highs, "
                                   "normalized by Q_nom * (V_min_spec + V_max_spec) / 2."),
                    hardware=GUARD.summary_dict())
    _write_json(args.output_dir / "deltajoint_manifest.json", manifest)
    # Only remove our completed, uniquely named cell spools, after publication.
    for lab in (*POOL, *EXTERNAL):
        folder = parts / lab
        for file in folder.iterdir():
            if file.suffix in (".json", ".npz"):
                file.unlink()
        folder.rmdir()
    clock_file.unlink()
    parts.rmdir()
    print(json.dumps({k: manifest[k] for k in ("cold_start_seconds", "hardware")}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

