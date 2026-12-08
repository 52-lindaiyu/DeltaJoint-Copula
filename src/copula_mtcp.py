"""Split conformal regions for four standardized, signed prediction errors.

Pass validation and calibration errors as (y - mu) / sigma. Each calibration
row represents one independently chosen anchor per unit. For group-level
inference the caller must supply actual group units. Masks project the scoring
rule onto observed coordinates; coverage pertains to that observed projection.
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

import math
import numpy as np


def _observations(errors, mask):
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 2 or errors.shape[1] != 4 or not len(errors):
        raise ValueError("expected a nonempty [units, 4] residual matrix")
    valid = np.ones(errors.shape, dtype=bool)
    if mask is not None:
        mask = np.asarray(mask)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("mask must be binary")
        if mask.shape == (len(errors),):
            valid[:, 2] = mask
        elif mask.shape == errors.shape:
            valid[:] = mask
        else:
            raise ValueError("mask must be [units] for M_vel or [units, 4]")
    if not valid.any(axis=1).all() or not np.isfinite(errors[valid]).all():
        raise ValueError("every row needs finite observations for its active targets")
    return errors, valid


def _ids(unit_ids, count, unique=False):
    ids = np.asarray(unit_ids, dtype=str)
    if ids.shape != (count,) or np.any(ids == ""):
        raise ValueError("one nonempty unit ID is required per row")
    if unique and len(np.unique(ids)) != count:
        raise ValueError("calibration needs exactly one anchor per independent unit")
    return ids


def split_quantile(scores, alpha):
    """Finite-sample corrected order statistic, including the +infinity atom."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or np.isnan(scores).any():
        raise ValueError("scores must be a one-dimensional array without NaN")
    rank = math.ceil((len(scores) + 1) * (1.0 - alpha))
    if rank > len(scores):
        return np.inf
    return np.partition(scores, rank - 1)[rank - 1]


class EmpiricalMargin:
    """Monotone midrank interpolation, with an invertible unbounded right tail."""

    def __init__(self, sample, weights=None, p_cap=None):
        sample = np.asarray(sample, dtype=np.float64)
        if sample.ndim != 1 or not sample.size or not np.isfinite(sample).all() or np.any(sample < 0):
            raise ValueError("finite nonnegative validation residuals required per target")
        if weights is None:
            x, counts = np.unique(sample, return_counts=True)
            p = (np.cumsum(counts) - (counts - 1) / 2.0) / (sample.size + 1.0)
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != sample.shape or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError("one positive finite weight per observation required")
            cap = sample.size/(sample.size+1.) if p_cap is None else float(p_cap)
            if not 0 < cap < 1:
                raise ValueError("p_cap must be strictly between zero and one")
            order = np.argsort(sample, kind="stable")
            x, starts = np.unique(sample[order], return_index=True)
            mass = np.add.reduceat(w[order]/w.sum(), starts)
            mid = np.cumsum(mass) - mass/2.
            p = cap * (mid / mid[-1])
        if x[0] > 0:
            x, p = np.r_[0.0, x], np.r_[0.0, p]
        self.x, self.p = x, p
        self.tail_scale = max(float(x[-1]), 1.0)
        if weights is not None and x[-1] > 0:
            # Equal tail probability represents equal relative overshoot even
            # when one target's largest standardized error is smaller than 1.
            self.tail_scale = float(x[-1])

    def cdf(self, x):
        x = np.asarray(x, dtype=np.float64)
        excess = np.maximum(x - self.x[-1], 0.0)
        tail = 1.0 - (1.0 - self.p[-1]) / (1.0 + excess / self.tail_scale)
        return np.where(x > self.x[-1], tail, np.interp(x, self.x, self.p))

    def inverse(self, p):
        p = np.asarray(p, dtype=np.float64)
        # Inclusive inversion of a floating-point rank, including tied tail
        # scores. Rounding into the endpoint at 1 deliberately yields infinity.
        p = np.where(p < 1, np.nextafter(p, 1.), p)
        result = np.array(np.interp(p, self.p, self.x), copy=True)
        tail = (p > self.p[-1]) & (p < 1)
        result[tail] = self.x[-1] + self.tail_scale * (p[tail] - self.p[-1]) / (1.0 - p[tail])
        return np.where(p >= 1, np.inf, result)


class _SplitCalibration:
    def __init__(self, alpha=0.10):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0,1)")
        self.alpha = float(alpha)

    def fit(self, val_errors, *, unit_ids, mask=None):
        errors, valid = _observations(val_errors, mask)
        ids = _ids(unit_ids, len(errors))
        self.validation_ids = set(ids)
        self._fit_unit_ids = ids.copy()
        self.thresholds = {}
        self._fit_validation(errors, valid)
        return self

    def _fit_validation(self, errors, valid):
        pass

    def calibrate(self, cal_errors, *, unit_ids, labs=None, mask=None):
        errors, valid = _observations(cal_errors, mask)
        ids = _ids(unit_ids, len(errors), unique=True)
        if self.validation_ids.intersection(ids):
            raise ValueError("calibration and validation unit IDs overlap")
        groups = None if labs is None else _ids(labs, len(errors))
        scores = self.scores(errors, valid)
        thresholds = {None: self._threshold(scores)}
        if groups is not None:
            for group in np.unique(groups):
                hw_guard.GLOBAL_HW_GUARD.check("calibrate_lab")
                thresholds[group] = self._threshold(scores[groups == group])
        self.thresholds = thresholds
        return self

    def _threshold(self, scores):
        return split_quantile(scores, self.alpha)

    def _cutoffs(self, n, labs):
        if None not in self.thresholds:
            raise ValueError("call calibrate before prediction")
        if labs is None:
            return np.broadcast_to(self.thresholds[None], (n,) + np.shape(self.thresholds[None]))
        groups = _ids(labs, n)
        empty = np.full_like(self.thresholds[None], np.inf, dtype=np.float64)
        return np.asarray([self.thresholds.get(group, empty) for group in groups])

    def intervals(self, mu, sigma, *, labs=None):
        mu = np.asarray(mu, dtype=np.float64)
        sigma = np.asarray(sigma, dtype=np.float64)
        if mu.ndim != 2 or mu.shape[1] != 4 or mu.shape != sigma.shape:
            raise ValueError("mu and sigma must both be [n,4]")
        if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("finite means and strictly positive finite scales required")
        half_width = sigma * self._width(self._cutoffs(len(mu), labs))
        return np.nextafter(mu - half_width, -np.inf), np.nextafter(mu + half_width, np.inf)


class CopulaMTCP(_SplitCalibration):
    def _fit_validation(self, errors, valid):
        self.margins = [EmpiricalMargin(np.abs(errors[valid[:, j], j])) for j in range(4)]

    def scores(self, errors, valid):
        ranks = np.column_stack([f.cdf(np.abs(errors[:, j])) for j, f in enumerate(self.margins)])
        return np.where(valid, ranks, -np.inf).max(axis=1)

    def _width(self, cutoffs):
        return np.column_stack([margin.inverse(cutoffs) for margin in self.margins])


class UnitWeightedCopulaMTCP(CopulaMTCP):
    """Give each unit equal observed mass in each marginal and share the tail endpoint."""

    def _fit_validation(self, errors, valid):
        self.margins = []
        cap = len(errors)/(len(errors)+1.)
        for j in range(4):
            keep = valid[:,j]
            _, idx, counts = np.unique(self._fit_unit_ids[keep], return_inverse=True, return_counts=True)
            self.margins.append(EmpiricalMargin(np.abs(errors[keep,j]), 1./counts[idx], cap))


class MarginalCP(_SplitCalibration):
    multiplicity = 1

    def scores(self, errors, valid):
        return np.where(valid, np.abs(errors), np.nan)

    def _threshold(self, scores):
        return np.array([split_quantile(col[np.isfinite(col)], self.alpha / self.multiplicity)
                         for col in scores.T])

    def _width(self, cutoffs):
        return cutoffs


class BonferroniCP(MarginalCP):
    multiplicity = 4


def _positive_definite(covariance):
    eig, basis = np.linalg.eigh(covariance)
    floor = max(1e-10, float(eig.max()) * 1e-6)
    return (basis * np.maximum(eig, floor)) @ basis.T


class GaussianEllipsoidCP(_SplitCalibration):
    """Covariance-shaped, conformally calibrated ellipsoid for signed errors.

    contains() tests the ellipsoid. intervals() returns its axis projections.
    Each mask selects a principal covariance submatrix.
    """

    def _fit_validation(self, errors, valid):
        covariance = np.zeros((4, 4))
        for j in range(4):
            hw_guard.GLOBAL_HW_GUARD.check("fit_covariance")
            if not valid[:, j].any():
                raise ValueError("each covariance coordinate needs validation observations")
            for k in range(j + 1):
                live = valid[:, j] & valid[:, k]
                if live.any():
                    covariance[j, k] = covariance[k, j] = (errors[live, j] * errors[live, k]).mean()
        self.covariance = _positive_definite(covariance)

    def scores(self, errors, valid):
        result = np.empty(len(errors))
        for columns in np.unique(valid, axis=0):
            hw_guard.GLOBAL_HW_GUARD.check("masked_ellipsoid")
            rows = (valid == columns).all(axis=1)
            residuals = errors[rows][:, columns]
            chol = np.linalg.cholesky(self.covariance[np.ix_(columns, columns)])
            result[rows] = np.linalg.norm(np.linalg.solve(chol, residuals.T), axis=0)
        return result

    def _width(self, cutoffs):
        return cutoffs[:, None] * np.sqrt(self.covariance.diagonal())

    def contains(self, standardized_errors, *, labs=None, mask=None):
        errors, valid = _observations(standardized_errors, mask)
        return self.scores(errors, valid) <= self._cutoffs(len(errors), labs)


class RobustEllipsoidCP(GaussianEllipsoidCP):
    """Validation-only robust shape with ordinary, unclipped calibration scores."""

    def _fit_validation(self, errors, valid):
        clipped = np.zeros_like(errors)
        d = np.empty(4)
        self.winsor_abs_q99 = np.empty(4)
        for j in range(4):
            observed = errors[valid[:,j],j]
            if not len(observed):
                raise ValueError("each covariance coordinate needs validation observations")
            limit = self.winsor_abs_q99[j] = np.quantile(np.abs(observed),.99)
            clipped[valid[:,j],j] = np.clip(observed,-limit,limit)
            d[j] = np.mean(clipped[valid[:,j],j]**2)
        correlation = np.eye(4)
        noise = signal = 0.
        for j in range(4):
            for k in range(j):
                live = valid[:,j] & valid[:,k]
                n = int(live.sum())
                if n < 2:
                    continue
                x,y = clipped[live,j],clipped[live,k]
                rms = np.sqrt(np.mean(x*x)) * np.sqrt(np.mean(y*y))
                if rms == 0:
                    continue
                # Uncentered standardized products have sample mean equal to
                # the pairwise cosine. Their variance/n estimates Var(R_jk).
                product = (x*y)/rms
                r = float(np.clip(product.mean(),-1.,1.))
                correlation[j,k] = correlation[k,j] = r
                noise += product.var(ddof=1)/n
                signal += r*r
        self.shrinkage_lambda = float(np.clip(noise/signal,0.,1.)) if signal > 1e-12 else 1.
        shrunk = (1-self.shrinkage_lambda)*correlation + self.shrinkage_lambda*np.eye(4)
        self.covariance = _positive_definite(shrunk * np.outer(np.sqrt(d),np.sqrt(d)))
