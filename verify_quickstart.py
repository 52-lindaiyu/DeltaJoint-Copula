"""Fast (<10 s) self-contained verification smoke test for DeltaJoint-Copula.

Verifies without downloading raw datasets:
  1. Exact neural parameter counts for all 5 deployed neural modules.
  2. Charge-separated HWM adjacent-trapezoid energy integration (_discharge_label).
  3. Fisher-NLL tree scale derivative & constant expected curvature (h = 2.0).
  4. All 7 conformal calibrators (Marginal, Bonferroni, GaussianEllipsoid,
     RobustEllipsoid, Copula_Global, Copula_UnitWeighted, Cohort-Registry Mondrian),
     including 100% fail-closed [-inf, +inf] abstention on unregistered laboratories.
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch

from step1_build_cache import _discharge_label, build_window_features
from src.copula_mtcp import (
    BonferroniCP,
    CopulaMTCP,
    GaussianEllipsoidCP,
    MarginalCP,
    RobustEllipsoidCP,
    UnitWeightedCopulaMTCP,
)
from src.stage4_models import _TabScale, fisher_gaussian_nll, make_model


EXPECTED_PARAMS = {
    "ResMLP_LocalDiff": 202_736,
    "GatedDeltaNet_LocalDiff": 230_101,
    "BiGRU_LocalDiff": 285_097,
    "Transformer_LocalDiff": 350_569,
    "SharedMLP_NeuralScale": 17_244,
}


def verify_parameters() -> None:
    for name in ("ResMLP_LocalDiff", "GatedDeltaNet_LocalDiff", "BiGRU_LocalDiff", "Transformer_LocalDiff"):
        model = make_model(name)
        n = model.parameter_counts()["total"]
        assert n == EXPECTED_PARAMS[name], f"{name}: got {n}, expected {EXPECTED_PARAMS[name]}"
    ns = _TabScale()
    n_ns = sum(p.numel() for p in ns.parameters())
    assert n_ns == EXPECTED_PARAMS["SharedMLP_NeuralScale"], f"NeuralScale: got {n_ns}"
    print("[OK] Exact neural parameter counts verified:", EXPECTED_PARAMS)


def verify_forward_and_features() -> None:
    torch.manual_seed(42)
    z_win = np.random.default_rng(42).normal(0.5, 0.05, size=(10, 32, 8)).astype(np.float32)
    z_win[..., 7] = 1.0
    x_seq, x_tab = build_window_features(z_win, [2.4, 3.0, 4.2], diff_only=False)
    assert x_seq.shape == (10, 32, 12) and x_tab.shape == (76,)
    x_t = torch.from_numpy(x_seq[None])
    s_t = torch.tensor([[math.log(2.4), 3.0, 4.2, 0.5]], dtype=torch.float32)
    tab_t = torch.from_numpy(x_tab[None])
    for name in ("GatedDeltaNet_LocalDiff", "BiGRU_LocalDiff", "Transformer_LocalDiff"):
        m = make_model(name).eval()
        with torch.inference_mode():
            out = m(x_t, s_t)
        assert out.mu.shape == (1, 4) and out.sigma.shape == (1, 4) and bool((out.sigma > 1e-3).all())
    rm = make_model("ResMLP_LocalDiff").eval()
    with torch.inference_mode():
        mu, sig = rm(tab_t)
    assert mu.shape == (1, 4) and sig.shape == (1, 4) and bool((sig > 1e-3).all())
    print("[OK] Blind window [W,32,12] & 76-dim tabular forward pass verified.")


def verify_hwm_label_and_fisher_nll() -> None:
    # Synthetic cycle with two discharge epochs separated by a charge pulse (no double counting)
    t = np.arange(8, dtype=np.float64)
    v = np.array([4.0, 3.8, 3.6, 4.1, 4.0, 3.9, 3.7, 3.5], dtype=np.float64)
    i = np.array([-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    qd = np.array([0.0, 0.5, 1.0, 1.0, 0.0, 0.6, 1.2, 1.8], dtype=np.float64)
    soh_q, soh_e = _discharge_label(v, i, qd, t, 2.0, 3.6)
    assert math.isclose(soh_q, 0.9, rel_tol=1e-9), f"Unexpected SOH_Q: {soh_q}"
    assert 0.80 < (soh_e / soh_q) < 1.15, f"Unexpected ratio: {soh_e / soh_q}"

    raw = np.array([0.0, 0.2, -0.3])
    res = np.array([1.0, 0.5, 2.0])
    loss, grad, hess = fisher_gaussian_nll(raw, res, base_s=0.0)
    assert np.allclose(hess, 2.0) and np.all(np.isfinite(loss)) and np.all(np.abs(grad) <= 20.0)
    print("[OK] Charge-separated HWM energy integrator and Fisher-NLL (h=2.0) verified.")


def verify_calibrators_and_mondrian_abstention() -> None:
    rng = np.random.default_rng(2026)
    n_val, n_cal, n_test = 160, 60, 40
    val_e = rng.standard_normal((n_val, 4))
    cal_e = rng.standard_normal((n_cal, 4))
    val_units = np.array([f"val_u{i % 20}" for i in range(n_val)])
    cal_units = np.array([f"cal_u{i}" for i in range(n_cal)])
    cal_labs = np.array(["LAB_A" if i < 30 else "LAB_B" for i in range(n_cal)])
    val_mask = np.ones(n_val, dtype=int)
    val_mask[::5] = 0
    cal_mask = np.ones(n_cal, dtype=int)
    cal_mask[::6] = 0

    mu = np.zeros((n_test, 4))
    sigma = np.ones((n_test, 4))
    for cls in (MarginalCP, BonferroniCP, GaussianEllipsoidCP, RobustEllipsoidCP, CopulaMTCP, UnitWeightedCopulaMTCP):
        est = cls(alpha=0.10).fit(val_e, unit_ids=val_units, mask=val_mask)
        est.calibrate(cal_e, unit_ids=cal_units, labs=cal_labs, mask=cal_mask)
        lo, hi = est.intervals(mu, sigma)
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(hi > lo)

    # Cohort-Registry Mondrian: registered labs produce finite intervals; unseen lab abstains 100%
    mon = CopulaMTCP(alpha=0.10).fit(val_e, unit_ids=val_units, mask=val_mask)
    mon.calibrate(cal_e, unit_ids=cal_units, labs=cal_labs, mask=cal_mask)
    lo_reg, hi_reg = mon.intervals(mu[:10], sigma[:10], labs=np.array(["LAB_A"] * 10))
    assert np.all(np.isfinite(lo_reg)) and np.all(np.isfinite(hi_reg))
    lo_ood, hi_ood = mon.intervals(mu[:10], sigma[:10], labs=np.array(["UNSEEN_LAB"] * 10))
    assert np.all(np.isneginf(lo_ood)) and np.all(np.isposinf(hi_ood))
    print("[OK] All 7 conformal calibrators + 100% Cohort-Registry Mondrian OOD abstention verified.")


def main() -> None:
    t0 = time.perf_counter()
    verify_parameters()
    verify_forward_and_features()
    verify_hwm_label_and_fisher_nll()
    verify_calibrators_and_mondrian_abstention()
    print(f"ALL QUICKSTART CHECKS PASSED in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
