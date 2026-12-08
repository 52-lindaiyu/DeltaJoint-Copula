"""Blind cell partitions and external panels for Stage 4."""
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard

import numpy as np

from .deltajoint_config import LABS, EXTERNAL_LABS
from .showdown_windows import WindowSet, _anchor_rows, _evaluation_windows


def get_lolo_split(cache, fold_idx):
    if fold_idx not in range(len(LABS)):
        raise ValueError("Invalid held-out laboratory index")
    labs = np.asarray(cache["labs"])
    eligible = np.asarray(cache["eligible_w5"])
    if eligible.dtype != bool or not set(labs).issubset(LABS):
        raise ValueError("LOLO requires the internal eligible-cell inventory")
    split = {k: [] for k in ("train", "val_es", "cal_cp", "outer_test")}
    for lab_index, lab in enumerate(LABS):
        cells = np.flatnonzero(eligible & (labs == lab))
        cells = cells[np.argsort(cache["cell_ids"][cells], kind="stable")]
        if lab_index == fold_idx:
            split["outer_test"] = cells
            continue
        rng = np.random.default_rng(np.random.SeedSequence([2026 + fold_idx, lab_index]))
        cells = rng.permutation(cells)
        n_cal = max(9, round(.25 * len(cells)))
        n_val = max(1, round(.15 * len(cells)))
        if n_val + n_cal >= len(cells):
            raise ValueError(f"Insufficient independent cells for {lab}")
        split["cal_cp"].extend(cells[:n_cal])
        split["val_es"].extend(cells[n_cal:n_cal+n_val])
        split["train"].extend(cells[n_cal+n_val:])
    return {key: np.asarray(ids,dtype=np.int64) for key, ids in split.items()}


def take_rows(rows, indices):
    return WindowSet(rows._cache, zip_rows(rows, indices))


def zip_rows(rows, indices):
    return np.column_stack((rows.cell[indices], rows.first[indices], rows.width[indices]))


def add_external_cohorts(panels, kind, pooled, labs, satellite):
    """Slice windows without changing laboratory IDs used by Mondrian."""
    xjtu = labs == "XJTU"
    panels["external/EXTERNAL_POOLED/" + kind] = pooled
    for cohort, mask in (("MICH", labs == "MICH"), ("XJTU_All", xjtu),
                         ("XJTU_FullDOD", xjtu & ~satellite), ("XJTU_Satellite", xjtu & satellite)):
        panels[f"external/{cohort}/{kind}"] = take_rows(pooled, np.flatnonzero(mask))
    panels["external/XJTU/" + kind] = panels["external/XJTU_All/" + kind]


def external_panels(cache, seed):
    """Select windows by cell identity, cycle continuity and eligibility only."""
    labs = np.asarray(cache["labs"])
    if set(labs) != set(EXTERNAL_LABS):
        raise ValueError("Expected the two external laboratories")
    eligible = np.flatnonzero(cache["eligible_w5"])
    windows = []
    for cell in eligible:
        hw_guard.GLOBAL_HW_GUARD.check("external_window_indices")
        a,b = cache["cell_offsets"][cell:cell+2]
        rng = np.random.default_rng(np.random.SeedSequence([seed,2,int(cell)]))
        windows.extend((cell,start,w) for start,w in _evaluation_windows(cache["cycle_numbers"][a:b],rng))
    anchor_seed = int(np.random.SeedSequence([seed,4]).generate_state(1)[0])
    anchors = _anchor_rows(cache, eligible, "cell", anchor_seed)
    panels = {}
    for kind, candidates in (("all_windows", windows), ("outer_cell", anchors)):
        pooled = WindowSet(cache,candidates)
        add_external_cohorts(panels, kind, pooled, pooled.labs,
                             np.char.startswith(pooled.cell_ids, "XJTU_Sim_satellite"))
    return panels
