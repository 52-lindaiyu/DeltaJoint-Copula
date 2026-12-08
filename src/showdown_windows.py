"""Shared blind-window rows for the Phase 0 paired comparison."""
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from src import hw_guard

from functools import cached_property

import numpy as np

import step1_build_cache as builder
from src import deltajoint_config as cfg


LENGTHS = cfg.WINDOW_LENGTHS
GUARD = hw_guard.GLOBAL_HW_GUARD


class WindowSet:
    """Stable row order across models. 'first' indexes the cell-local cycle slice."""

    def __init__(self, cache, rows):
        self._cache = cache
        matrix = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
        self.cell, self.first, self.width = matrix.T
        self._start = cache["cell_offsets"][self.cell] + self.first
        self._end = self._start + self.width - 1
        self._tables = {}

    def __len__(self):
        return len(self.cell)

    @cached_property
    def labs(self):
        return self._cache["labs"][self.cell]

    @cached_property
    def groups(self):
        return self._cache["groups"][self.cell]

    @cached_property
    def cell_ids(self):
        return self._cache["cell_ids"][self.cell]

    @cached_property
    def y(self):
        return self._cache["Y"][self._end]

    @cached_property
    def mask(self):
        valid = np.ones((len(self), 4), dtype=bool)
        valid[:, 2] = self._cache["M_vel"][self._end]
        return valid

    @cached_property
    def static(self):
        return builder.window_static_features(self._cache["static"][self.cell], self.width)

    def sequence(self, indices, diff_only=False):
        indices = np.asarray(indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Expected a vector of integer row indices")
        if not len(indices):
            return np.empty((0, 0, 32, 12), dtype=np.float32)
        if indices.min() < 0 or indices.max() >= len(self):
            raise IndexError("Row outside the window set")
        w = self.width[indices[0]]
        if np.any(self.width[indices] != w):
            raise ValueError("One sequence batch must contain a single window length")
        rows = self._start[indices, None] + np.arange(w)
        return builder.window_sequences(self._cache["Z_cyc"][rows], diff_only)

    def tab(self, diff_only=False):
        """Materialize batched, portion-matched rows on first use for each ablation."""
        key = bool(diff_only)
        if key not in self._tables:
            table = np.empty((len(self), 76), dtype=np.float32)
            for w in LENGTHS:
                bucket = np.flatnonzero(self.width == w)
                for offset in range(0, len(bucket), 128):
                    GUARD.check("paired_tabular_windows")
                    rows = bucket[offset:offset + 128]
                    table[rows] = builder.window_tables(self.sequence(rows, key), self.static[rows], key)
            self._tables[key] = table
        return self._tables[key]


def _train_windows(numbers, rng, cap):
    # Random starts without replacement *within a width*. Across feasible
    # widths, round-robin allocation avoids dominance by the shortest windows.
    options = {}
    for w in LENGTHS:
        if len(numbers) >= w:
            starts = np.flatnonzero(numbers[w - 1:] - numbers[:len(numbers) - w + 1] == w - 1)
            if len(starts):
                options[w] = rng.choice(starts, min(cap, len(starts)), replace=False)
    samples = []
    widths = rng.permutation(list(options))
    for offset in range(cap):
        for w in widths:
            if offset < len(options[w]):
                samples.append((int(options[w][offset]), int(w)))
                if len(samples) == cap:
                    return samples
    return samples


def _evaluation_windows(numbers, rng):
    """Tile each contiguous run once, rotating widths; only a <5-cycle tail remains."""
    edges = np.r_[0, np.flatnonzero(np.diff(numbers) != 1) + 1, len(numbers)]
    widths = rng.permutation(LENGTHS)
    cursor = 0
    for start, stop in zip(edges[:-1], edges[1:]):
        first = int(start)
        while stop - first >= LENGTHS[0]:
            w = int(widths[cursor % len(widths)])
            cursor += 1
            if w <= stop - first:
                yield first, w
                first += w


def _anchor_rows(cache, indices, unit, seed):
    # Pass only causal indexing metadata to the common calibration/test draw.
    safe = {k: cache[k] for k in ("cell_ids", "groups", "cell_offsets", "cycle_numbers")}
    anchors = cfg.select_calibration_anchors(safe, indices, unit=unit, seed=seed)
    return [(a["cell_index"], a["first"], a["window"]) for a in anchors]


def build_fold_data(cache, fold, seed, mode, train_cap=24):
    """Partition first, then make paired rows. No outcomes participate in sampling.

    outer_test is the complete mixed-length, non-overlapping tiling. outer_cell
    and outer_group are separate matched calibration experiments, each drawing
    one window per unit. Their rows are never added to the all-window metric.
    """
    if (mode not in {"cv", "exchangeable", "group"} or
            not isinstance(train_cap, (int, np.integer)) or not 1 <= train_cap <= 128):
        raise ValueError("Expected mode cv/group and an integer training cap between 1 and 128")
    if isinstance(fold, (int, np.integer)):
        fold = cfg.get_four_way_split(cache, int(fold), mode)
    partitioned = np.concatenate([np.asarray(fold[k], dtype=np.int64) for k in cfg.PARTITIONS])
    if np.unique(partitioned).size != len(partitioned):
        raise ValueError("Repeated or shared cells in the four-way partition")
    if np.isin(cache["labs"][partitioned], cfg.EXTERNAL_LABS).any():
        raise ValueError("External cells cannot enter an internal showdown")
    if mode == "group":
        if any(set(cache["labs"][fold[k]]) != set(cfg.GROUP_LABS) for k in cfg.PARTITIONS):
            raise ValueError("A protocol-role window pool must cover the four multi-protocol laboratories")
        group_sets = [set(cache["groups"][fold[k]]) for k in cfg.PARTITIONS]
        if sum(map(len, group_sets)) != len(set.union(*group_sets)):
            raise ValueError("Protocol overlap in group-disjoint partition")
    data = {}
    for role_index, role in enumerate(("train", "val_es", "outer_test")):
        rows = []
        for j, cell in enumerate(sorted(fold[role], key=lambda i: cache["cell_ids"][i])):
            if j % 32 == 0:
                GUARD.check("paired_window_selection:" + role)
            # Per-cell RNGs keep one cell's candidate count from changing another's draw.
            rng = np.random.default_rng(np.random.SeedSequence([seed, role_index, int(cell)]))
            start, stop = cache["cell_offsets"][cell:cell + 2]
            numbers = cache["cycle_numbers"][start:stop]
            windows = (_train_windows(numbers, rng, train_cap) if role == "train"
                       else _evaluation_windows(numbers, rng))
            rows.extend((cell, first, w) for first, w in windows)
        data[role] = WindowSet(cache, rows)
    unit = "group" if mode == "group" else "cell"
    for role, indices, anchoring, stream in (
        ("cal_cp", fold["cal_cp"], unit, 3),
        ("outer_cell", fold["outer_test"], "cell", 4),
        ("outer_group", fold["outer_test"], "group", 5),
    ):
        anchor_seed = int(np.random.SeedSequence([seed, stream]).generate_state(1)[0])
        data[role] = WindowSet(cache, _anchor_rows(cache, indices, anchoring, anchor_seed))
    return data
