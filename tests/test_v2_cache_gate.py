"""Read-only acceptance of the newly built production caches."""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import hw_guard

import hashlib
import json
import unittest

import numpy as np

from src import deltajoint_config as cfg


class ProductionCache(unittest.TestCase):
    def test_manifest_eligible_groups_and_physical_bounds(self):
        folder = cfg.CACHE_DIR
        path = folder / "deltajoint_manifest.json"
        self.assertTrue(path.is_file(), f"Rebuild the production v2 cache before running this gate: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 2)
        self.assertIn("SOH_E^mid", manifest["energy_method"])
        counts = {}
        for key, filename in (("pool", "deltajoint_cache.npz"), ("external", "deltajoint_external_cache.npz")):
            hw_guard.GLOBAL_HW_GUARD.check("post_rebuild:" + key)
            info = manifest[key]
            path = folder / filename
            self.assertEqual(info["filename"], filename)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), info["sha256"])
            with np.load(path, allow_pickle=False) as data:
                y = data["Y"][:, :2].astype(np.float64)
                self.assertTrue(len(y) > 0 and np.isfinite(y).all() and (y > 0).all())
                ratio = y[:, 1] / y[:, 0]
                high, low = int(np.sum(ratio > 1.32)), int(np.sum(ratio < .70))
                counts[key] = dict(cycles=len(y), above_1_32=high, below_0_70=low,
                                   ratio_min=float(ratio.min()), ratio_max=float(ratio.max()))
                self.assertEqual((high, low), (0, 0), counts[key])
                ids, labs, groups = data["cell_ids"], data["labs"], data["groups"]
                eligible, offsets = data["eligible_w5"], data["cell_offsets"]
                self.assertEqual(eligible.dtype, bool)
                if key == "external":
                    xjtu = eligible & (labs == "XJTU")
                    sat = np.char.startswith(ids, "XJTU_Sim_satellite")
                    measured = dict(MICH=int(np.sum(eligible & (labs == "MICH"))),
                                    XJTU_All=int(xjtu.sum()), XJTU_FullDOD=int((xjtu & ~sat).sum()),
                                    XJTU_Satellite=int((xjtu & sat).sum()))
                    self.assertEqual(measured, dict(MICH=40, XJTU_All=55, XJTU_FullDOD=47, XJTU_Satellite=8))
                    self.assertEqual(measured, info["cohort_counts"])
                    continue
                expected = dict(MATR=77, HUST=56, Tongji=11, SNL=16)
                measured = {}
                lab_of_cycle = np.repeat(labs, np.diff(offsets))
                self.assertEqual(len(lab_of_cycle), len(y))
                for lab in cfg.LABS:
                    lab_cells = labs == lab
                    measured[lab] = len(np.unique(groups[lab_cells & eligible]))
                    entry = info["labs"][lab]
                    self.assertEqual(entry["unique_groups_eligible_w5"], measured[lab])
                    self.assertEqual(entry["unique_groups_cached"], len(np.unique(groups[lab_cells])))
                    obs = y[lab_of_cycle == lab]
                    diff = 100 * (obs[:, 0] - obs[:, 1])
                    median = np.median(diff)
                    for field, value in (("median_diff_pp", median),
                                         ("iqr_diff_pp", np.diff(np.quantile(diff, [.25, .75]))[0]),
                                         ("p95_centered_abs_diff_pp", np.quantile(abs(diff - median), .95))):
                        self.assertAlmostEqual(entry[field], value, places=12)
                self.assertEqual({lab: measured[lab] for lab in cfg.GROUP_LABS}, expected)
                keep = eligible & np.isin(labs, cfg.GROUP_LABS)
                self.assertEqual(len(np.unique(groups[keep])), 160)
                folds = cfg.make_folds(ids[keep], labs[keep], groups[keep], "group")
                published = info["fold_support"]["group"]
                self.assertEqual(len(published), len(folds))
                self.assertEqual(len(folds), 5)
                for index, fold in enumerate(folds):
                    self.assertEqual(len(np.unique(groups[keep][fold["cal_cp"]])), 46)
                    self.assertEqual(published[index]["total_n_cal_groups"], 46)
                    self.assertEqual(published[index]["n_cal_groups"], fold["n_cal_groups"])
                    np.testing.assert_array_equal(data["fold_group"][keep][fold["outer_test"]], index)
        print(json.dumps(dict(caches=counts, hardware=hw_guard.GLOBAL_HW_GUARD.summary_dict()),
                         allow_nan=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
