"""Dataset identities and label-blind, cell-level partitions for DeltaJoint."""

from __future__ import annotations

import sys

if "src.hw_guard" in sys.modules:
    sys.modules.setdefault("hw_guard", sys.modules["src.hw_guard"])
try:
    import hw_guard  # Configure thread pools before NumPy/sklearn.
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard
    sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


WORKSPACE = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("BATTERY_RAW_ROOT", "data/raw/01_BatteryLife/raw"))
CACHE_DIR = WORKSPACE / "data" / "cache_008"
LABS = ("MATR", "Stanford_2", "Tongji", "HUST", "SDU", "SNL")
GROUP_LABS = ("MATR", "HUST", "Tongji", "SNL")
EXTERNAL_LABS = ("MICH", "XJTU")
PARTITIONS = ("train", "val_es", "cal_cp", "outer_test")
FOLD_SEED = 2026
WINDOW_LENGTHS = (5, 10, 15, 20)


def archive_path(name, raw_dir=RAW_DIR):
    """Resolve the Zenodo v12 archive path, including archives reused in situ."""
    if name not in (*LABS, *EXTERNAL_LABS, "Life labels"):
        raise ValueError(f"Unknown archive {name!r}")
    manifest = Path(raw_dir).parent / "paths.json"
    mapping = json.loads(manifest.read_text(encoding="utf-8-sig"))
    file = Path(mapping[f"{name}.zip"])
    if not file.is_absolute():
        file = manifest.parent / file
    if not file.is_file():
        raise FileNotFoundError(file)
    return file


def load_label_map(lab, raw_dir=RAW_DIR):
    """Return official EOL cycle numbers keyed by the archive member basename."""
    if lab not in (*LABS, *EXTERNAL_LABS):
        raise ValueError(f"Unknown lab {lab!r}")
    with ZipFile(archive_path("Life labels", raw_dir)) as archive:
        data = json.loads(archive.read(f"Life labels/{lab}_labels.json"))
    result = {}
    for name, life in data.items():
        name = name.replace("-#", "--") if lab == "Tongji" else name
        if name in result or type(life) is not int or life <= 0:
            raise ValueError(f"Ambiguous name or invalid official EOL in {lab}: {name}")
        result[name] = life
    return result


_STATIC_SPECS = {
    # BatteryLife v12 READMEs.zip and github.com/Ruifeng-Tan/BatteryLife/
    # tree/main/process_scripts, the corresponding preprocess_<lab>.py files.
    "MATR": (1.10, 2.0, 3.6), "HUST": (1.10, 2.0, 3.6),
    "SDU": (2.40, 3.0, 4.2), "Stanford_2": (0.24, 3.0, 4.4),
    "MICH": (2.36, 3.0, 4.2), "XJTU": (2.00, 2.5, 4.2),
    # The three separately identified Tongji subdatasets (preprocess_Tongji.py).
    "Tongji1": (3.5, 2.65, 4.2), "Tongji2": (3.5, 2.5, 4.2),
    "Tongji3": (2.5, 2.5, 4.2),
    # SNL's specific 18650 models (Preger et al., doi:10.1149/1945-7111/abae37):
    # APR18650M1A, NCR18650B and LG 18650HG2. Voltage limits follow the
    # BatteryLife release. An existing low-temperature capacity takes precedence.
    "SNL_18650_LFP": (1.1, 2.0, 3.6), "SNL_18650_NCA": (3.2, 2.5, 4.2),
    "SNL_18650_NMC": (3.0, 2.0, 4.2),
}


def resolve_nameplate(lab, cell_id, metadata):
    """Use stored specifications first, then documented cohort/model defaults."""
    if lab not in (*LABS, *EXTERNAL_LABS):
        raise ValueError(f"Unknown lab {lab!r} for cell {cell_id!r}")
    key = lab
    fields = Path(cell_id).stem.split("_")
    if lab == "Tongji" and fields[0] in {"Tongji1", "Tongji2", "Tongji3"}:
        key = fields[0]
    if lab == "SNL" and fields[:2] == ["SNL", "18650"]:
        key = "_".join(fields[:3])
    defaults = _STATIC_SPECS.get(key, (math.nan,) * 3)
    values = []
    for key, fallback in zip(("nominal_capacity_in_Ah", "min_voltage_limit_in_V",
                              "max_voltage_limit_in_V"), defaults):
        raw = metadata.get(key)
        value = math.nan if raw is None else float(raw)
        values.append(fallback if math.isnan(value) else value)
    return tuple(values)


def declared_full_dod(lab, cell_id, metadata):
    """Reject explicitly shallow cycling using protocol metadata only."""
    if lab == "SNL":
        match = re.fullmatch(r"SNL_[^_]+_[^_]+_[^_]+_(\d+)-(\d+)_.+", Path(cell_id).stem)
        if not match:
            raise ValueError(f"Unrecognized SNL depth-of-discharge identity {cell_id!r}")
        if tuple(map(int, match.groups())) != (0, 100):
            return False
    interval = metadata.get("SOC_interval")
    if interval is not None and len(interval) == 2 and all(v is not None for v in interval):
        lo, hi = map(float, interval)
        if hi > 1.0:
            lo, hi = lo / 100.0, hi / 100.0
        return math.isclose(lo, 0.0, abs_tol=1e-6) and math.isclose(hi, 1.0, abs_tol=1e-6)
    return True


_PROTOCOL_FIELDS = ("rate_in_C", "current_in_A", "voltage_in_V", "power_in_W",
                    "start_voltage_in_V", "start_soc", "end_voltage_in_V", "end_soc")


def protocol_group(lab, cell_id, metadata):
    """Use set points, published protocol or replicate identifiers, never outcomes."""
    stem = Path(cell_id).stem
    if lab in EXTERNAL_LABS:
        return f"{lab}::external"
    if lab == "Tongji":
        match = re.fullmatch(r"(Tongji\d+_CY[^/]+)-(?:#|-)(\d+)", stem)
        if not match:
            raise ValueError(f"Unknown Tongji replicate naming scheme {stem!r}")
        return f"{lab}::{match.group(1)}"
    if lab == "SNL":
        match = re.fullmatch(r"(SNL_[^/]+)_[a-z]", stem)
        if not match:
            raise ValueError(f"Unknown SNL replicate naming scheme {stem!r}")
        return f"{lab}::{match.group(1)}"
    if lab == "Stanford_2":
        # BatteryLife README: all 181 share one cycling protocol.
        return f"{lab}::common_cycling_protocol"
    if lab == "SDU":
        # BatteryLife has no validated per-cell mapping for the 16 schedules
        # in its README, and standardized pickle protocol fields can be empty.
        return f"{lab}::unresolved_protocols_pooled"
    if lab not in {"MATR", "HUST"}:
        raise ValueError(f"Unknown lab {lab!r}")
    signature = []
    for direction in ("charge_protocol", "discharge_protocol"):
        stages = metadata.get(direction)
        if not stages:
            raise ValueError(f"Missing {direction} for {lab}/{stem}")
        schedule = []
        for stage in stages:
            values = []
            for field in _PROTOCOL_FIELDS:
                value = stage.get(field)
                if value is not None:
                    value = float(value)
                    # Some MATR batches encode a 10% SOC boundary as 10.
                    if field.endswith("_soc") and 1 < value <= 100:
                        value /= 100
                    value = round(value, 6)
                values.append(value)
            schedule.append(values)
        signature.append(schedule)
    payload = json.dumps(signature, allow_nan=False, separators=(",", ":"))
    return f"{lab}::{hashlib.sha256(payload.encode()).hexdigest()[:24]}"


def _lab_quotas(counts, target, maximum):
    """Proportional whole-group quotas, with at least one unit in every lab."""
    if target < len(counts) or target > np.sum(maximum) or np.any(maximum < 1):
        raise ValueError("Insufficient groups for all requested laboratory roles")
    ideal = target * counts / counts.sum()
    quotas = np.ones_like(counts)
    while quotas.sum() < target:
        lab = np.argmax(np.where(quotas < maximum, ideal - quotas, -np.inf))
        quotas[lab] += 1
    return quotas


def _group_partitions(indices, labs, groups, rng):
    """Use independent protocols for the 55/15/30 design and calibration reserve."""
    remaining = [np.unique(groups[indices][labs[indices] == lab]) for lab in GROUP_LABS]
    counts = np.array([len(names) for names in remaining])
    if np.any(counts < 3):
        raise ValueError("Each protocol laboratory needs a train, validation and calibration group")
    total = int(counts.sum())
    # At 90% family coverage Bonferroni needs 39 observed anchors per coordinate.
    # Fix a 46-group reserve in advance. No target, censoring mask or success
    # count participates; the realized fraction can exceed the nominal 30%.
    cal_target = max(46, round(0.30 * total))
    val_target = max(len(counts), round(0.15 * total))
    cal = _lab_quotas(counts, cal_target, counts - 2)
    val = _lab_quotas(counts, val_target, counts - cal - 1)
    assigned = [[], [], []]
    for i, names in enumerate(remaining):
        names = rng.permutation(names)
        a, b = cal[i], cal[i] + val[i]
        for part, subset in zip(assigned, (names[b:], names[a:b], names[:a])):
            part.extend(subset)
    return [np.sort(indices[np.isin(groups[indices], bucket)]) for bucket in assigned]


def make_folds(cell_ids, labs, groups, mode, seed=FOLD_SEED, n_splits=5):
    """Return four-way positional indices and observed Mondrian unit counts.

    Input is one row per *eligible* cell. Filter for evaluable anchors before
    calling. Group-mode counts describe support only; exchangeability of unseen
    protocols is a separate assumption. Windows are never input to this splitter.
    """
    if mode == "cv":
        mode = "exchangeable"
    if mode not in {"exchangeable", "group"}:
        raise ValueError("mode must be 'cv', 'exchangeable' or 'group'")
    ids, labs, groups = (np.asarray(column, dtype=str) for column in (cell_ids, labs, groups))
    if ids.ndim != 1 or not len(ids) or ids.shape != labs.shape or ids.shape != groups.shape:
        raise ValueError("cell_ids, labs and groups must be equally sized non-empty vectors")
    if np.isin(labs, EXTERNAL_LABS).any():
        raise ValueError("External MICH/XJTU cells cannot enter internal CV or calibration")
    if np.unique(ids).size != len(ids) or np.any(ids == "") or np.any(groups == "") or np.any(labs == ""):
        raise ValueError("Require unique non-empty cell IDs, lab names and populated groups")
    for group in np.unique(groups):
        if np.unique(labs[groups == group]).size != 1:
            raise ValueError(f"Group {group!r} spans multiple labs; qualify its identity")
    # Sort by stable identity so changing archive/manifest enumeration cannot
    # change any assignment. Index values returned still address caller rows.
    order = np.argsort(ids)
    if mode == "group":
        # The two single-protocol laboratories remain in cell CV. Their
        # inclusion here would turn a protocol fold into a laboratory holdout.
        order = order[np.isin(labs[order], GROUP_LABS)]
        if set(labs[order]) != set(GROUP_LABS):
            raise ValueError("The protocol evaluation requires all four multi-protocol laboratories")
        outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=False).split(
            order, y=labs[order], groups=groups[order])
    else:
        _, counts = np.unique(labs, return_counts=True)
        if counts.min() < n_splits:
            raise ValueError("Each exchangeable stratum needs at least n_splits cells")
        outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(order, labs[order])
    unique_labs = np.unique(labs[order])
    folds = []
    for fold_idx, (inside, outside) in enumerate(outer):
        hw_guard.GLOBAL_HW_GUARD.check(f"split:{mode}:{fold_idx}")
        remaining = order[inside]
        rng = np.random.default_rng(np.random.SeedSequence([seed, fold_idx]))
        if mode == "group":
            train, early, cal = _group_partitions(remaining, labs, groups, rng)
        else:
            parts = [[], [], []]
            for lab in unique_labs:
                rows = rng.permutation(remaining[labs[remaining] == lab])
                # Honor the 90% finite split-CP floor where a four-way
                # partition is feasible, without consulting any target.
                n_cal = min(max(9, math.floor(len(rows) * 0.25 + 0.5)), len(rows) - 2)
                n_val = min(max(1, math.floor(len(rows) * 0.15 + 0.5)), len(rows) - n_cal - 1)
                if min(n_cal, n_val, len(rows) - n_cal - n_val) <= 0:
                    raise ValueError(f"Insufficient cells for a four-way split in lab {lab}")
                parts[2].extend(rows[:n_cal])
                parts[1].extend(rows[n_cal:n_cal + n_val])
                parts[0].extend(rows[n_cal + n_val:])
            train, early, cal = [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]
        result = dict(zip(PARTITIONS, (train, early, cal, np.sort(order[outside]))))
        if any(len(indices) == 0 for indices in result.values()):
            raise ValueError(f"No non-empty whole-unit four-way allocation in fold {fold_idx}")
        if mode == "group" and any(set(labs[rows]) != set(GROUP_LABS) for rows in result.values()):
            raise ValueError(f"Missing protocol laboratory in fold {fold_idx}")
        n_cells = {str(lab): int(np.sum(labs[cal] == lab)) for lab in unique_labs}
        n_groups = {str(lab): len(np.unique(groups[cal][labs[cal] == lab])) for lab in unique_labs}
        support = n_groups if mode == "group" else n_cells
        result.update(n_cal_cells=n_cells, n_cal_groups=n_groups,
                      calibration_unit="group" if mode == "group" else "cell",
                      mondrian_finite90={lab: count >= 9 for lab, count in support.items()})
        folds.append(result)
    return folds


def make_val_oof_splits(val_cell_ids, val_groups, mode, seed):
    """Return three (fit, early-stop, hold) triples indexing validation windows.

    Hold each deployment unit out exactly once. Select the number of iterations
    on 'stop', refit on fit + stop, and make out-of-fold predictions on 'hold'.
    The same row indices can be passed to all targets and model families.
    """
    if mode not in {"cv", "exchangeable", "group"}:
        raise ValueError("Expected cv or group deployment units")
    ids, groups = np.asarray(val_cell_ids, dtype=str), np.asarray(val_groups, dtype=str)
    if ids.ndim != 1 or groups.shape != ids.shape or np.any(ids == "") or np.any(groups == ""):
        raise ValueError("Supply nonempty cell and group identities for each validation window")
    order_by_cell = np.argsort(ids)
    same_cell = ids[order_by_cell][1:] == ids[order_by_cell][:-1]
    changed_group = groups[order_by_cell][1:] != groups[order_by_cell][:-1]
    if np.any(same_cell & changed_group):
        raise ValueError("One validation cell was assigned multiple protocol identities")
    units = groups if mode == "group" else ids
    names, inverse, counts = np.unique(units, return_inverse=True, return_counts=True)
    if len(names) < 3:
        raise ValueError("Three-fold scale estimation needs at least three independent validation units")
    rng = np.random.default_rng(seed)
    # Balance independent-unit counts, then distribute long trajectories so
    # a single fold does not acquire all of the validation windows.
    order = np.lexsort((rng.random(len(names)), -counts))
    quotas = np.array([len(bucket) for bucket in np.array_split(order, 3)])
    bin_units = np.zeros(3, dtype=int)
    bin_rows = np.zeros(3, dtype=int)
    membership = np.empty(len(names), dtype=int)
    for u in order:
        b = int(np.argmin(np.where(bin_units < quotas, bin_rows, np.inf)))
        membership[u] = b
        bin_units[b] += 1
        bin_rows[b] += counts[u]
    paths = []
    for b in range(3):
        hw_guard.GLOBAL_HW_GUARD.check("validation_unit_oof")
        available = rng.permutation(np.flatnonzero(membership != b))
        n_stop = min(len(available) - 1, max(1, round(0.20 * len(available))))
        fit = np.flatnonzero(np.isin(inverse, available[n_stop:]))
        stop = np.flatnonzero(np.isin(inverse, available[:n_stop]))
        hold = np.flatnonzero(membership[inverse] == b)
        paths.append((fit, stop, hold))
    return paths


def get_four_way_split(meta, fold_idx, split_mode="cv"):
    """Select one reproducible fold from a cache mapping or cell metadata records."""
    if not isinstance(fold_idx, (int, np.integer)) or not 0 <= fold_idx < 5:
        raise ValueError("fold_idx must be an integer from 0 through 4")
    if isinstance(meta, Mapping) or hasattr(meta, "files"):
        columns = (meta["cell_ids"], meta["labs"], meta["groups"])
        eligible = meta["eligible_w5"] if "eligible_w5" in meta else np.ones(len(columns[0]), dtype=bool)
    else:
        columns = tuple([row[key] for row in meta] for key in ("cell_id", "lab", "group"))
        eligible = [row.get("eligible_w5", True) for row in meta]
    eligible = np.asarray(eligible)
    if eligible.dtype != np.bool_ or eligible.shape != (len(columns[0]),):
        raise ValueError("eligible_w5 must be a cell-level boolean vector")
    rows = np.flatnonzero(eligible)
    fold = make_folds(*(np.asarray(c)[rows] for c in columns), mode=split_mode)[fold_idx]
    for partition in PARTITIONS:
        fold[partition] = rows[fold[partition]]
    return fold


def select_calibration_anchors(cache, cal_indices, unit="cell", seed=FOLD_SEED):
    """Sample one label-blind contiguous window per eligible cell or group.

    Every feasible length in {5, 10, 15, 20} is equally likely within a selected
    cell. Within a length, each feasible window start is equally likely.
    Returned first indices address the corresponding cell's slice of cycle rows.
    """
    if unit not in {"cell", "group"}:
        raise ValueError("unit must be 'cell' or 'group'")
    ids = np.asarray(cache["cell_ids"], dtype=str)
    groups = np.asarray(cache["groups"], dtype=str)
    offsets = np.asarray(cache["cell_offsets"])
    numbers = np.asarray(cache["cycle_numbers"])
    indices = np.asarray(cal_indices)
    if indices.ndim != 1 or (indices.size and not np.issubdtype(indices.dtype, np.integer)):
        raise ValueError("cal_indices must be a vector of integer cell positions")
    if np.any(indices < 0) or np.any(indices >= len(ids)) or np.unique(indices).size != indices.size:
        raise ValueError("Invalid or repeated calibration cell position")
    if (groups.shape != ids.shape or offsets.shape != (len(ids) + 1,) or
            not np.issubdtype(offsets.dtype, np.integer) or offsets[0] != 0 or
            offsets[-1] != len(numbers) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("Invalid cell metadata or cycle offsets")
    candidates = {}
    for position, cell in enumerate(sorted(indices, key=lambda i: ids[i])):
        if position % 64 == 0:
            hw_guard.GLOBAL_HW_GUARD.check("calibration_anchor_support")
        cycles = numbers[offsets[cell]:offsets[cell + 1]]
        if not len(cycles):
            continue
        boundaries = np.r_[0, np.flatnonzero(np.diff(cycles.astype(np.int64)) != 1) + 1, len(cycles)]
        lengths = np.diff(boundaries)
        if lengths.max() >= 5:
            identity = str(ids[cell] if unit == "cell" else groups[cell])
            candidates.setdefault(identity, []).append((cell, boundaries[:-1], lengths))
    rng = np.random.default_rng(seed)
    anchors = []
    for identity, cells in sorted(candidates.items()):
        cell, starts, lengths = cells[rng.integers(len(cells))]
        feasible = [w for w in WINDOW_LENGTHS if w <= lengths.max()]
        window = int(rng.choice(feasible))
        start_counts = np.maximum(lengths - window + 1, 0).cumsum()
        draw = rng.integers(start_counts[-1])
        run = int(np.searchsorted(start_counts, draw, side="right"))
        earlier = start_counts[run - 1] if run else 0
        first = int(starts[run] + draw - earlier)
        anchors.append(dict(cell_index=int(cell), first=first, window=window, unit_id=identity))
    return anchors
