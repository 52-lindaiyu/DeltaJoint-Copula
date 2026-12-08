"""Two-stage, same-window-bucket fitting for the Phase 0 neural comparisons."""

from __future__ import annotations

try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard

from .deltajoint_model import HierMTGatedDeltaNet, make_single_track_baseline, use_ieee_fp32, local_curve_statistics
from . import deltajoint_config as cfg

from copy import deepcopy
from dataclasses import dataclass
import math
import time

import numpy as np
import torch
from torch.nn import functional as F


BATCH = 256
DEVICE = torch.device("cuda:0")
GLOBAL_HW_GUARD = hw_guard.GLOBAL_HW_GUARD
GPU_BUCKET_LIMIT_BYTES = 3 * 1024**3 // 2
GUARD_BATCHES = 32
POINT_WEIGHT_DECAY = 1e-2
EMA_DECAY = .992


@dataclass
class _Bucket:
    rows: torch.Tensor
    x: torch.Tensor

    moments: torch.Tensor | None = None

    def gather(self, indices, values=None):
        values = self.x if values is None else values
        if values.is_cuda:
            return values.index_select(0, indices)
        # Advanced indexing on a pinned tensor produces pageable output by default.
        batch = torch.empty((len(indices), *values.shape[1:]), dtype=values.dtype,
                            device="cpu", pin_memory=True)
        torch.index_select(values, 0, indices, out=batch)
        return batch.to(DEVICE, non_blocking=True)


def _chunks(rows):
    for start in range(0, len(rows), BATCH):
        yield rows[start:start + BATCH]


class _Rows:
    def __init__(self, part, diff_only, resident, deadline):
        self.part = part
        self.static = torch.as_tensor(part.static, device=DEVICE, dtype=torch.float32)
        self.y = torch.as_tensor(part.y, device=DEVICE, dtype=torch.float32)
        self.mask = torch.as_tensor(part.mask, device=DEVICE, dtype=torch.bool)
        if self.y.ndim != 2 or self.y.shape != self.mask.shape or self.y.shape[1] != 4:
            raise ValueError("Each window needs four labels and a matching mask")
        if self.y.shape != self.static.shape or not len(self.y):
            raise ValueError("Each partition needs nonempty, aligned labels and four static covariates")
        if not self.static.isfinite().all() or not self.y[self.mask].isfinite().all():
            raise ValueError("Nonfinite covariate or observed label")
        self.buckets = []
        for width in np.unique(part.width):
            rows = np.flatnonzero(part.width == width)
            _guard(deadline, "stage same-width neural bucket")
            x = torch.empty((len(rows), int(width), 32, 12), dtype=torch.float32,
                            device=DEVICE if resident else "cpu", pin_memory=not resident)
            for j, batch in enumerate(_chunks(rows)):
                if j and j % GUARD_BATCHES == 0:
                    _guard(deadline, "stage neural training windows")
                values = np.ascontiguousarray(part.sequence(batch, diff_only))
                x[j*BATCH:j*BATCH + len(batch)].copy_(torch.from_numpy(values))
            self.buckets.append(_Bucket(torch.as_tensor(rows, device=DEVICE), x))


def _channel_moments(buckets):
    # Variances are centred within each length before merging. Every observed
    # point in the training partition gets the same weight, including short rows.
    components = []
    for bucket in buckets:
        variance, mean = torch.var_mean(bucket.x.reshape(-1, 12), dim=0, unbiased=False)
        components.append((bucket.x.numel() // 12, mean, variance))
    n = sum(count for count, _, _ in components)
    mean = sum((count/n)*avg for count, avg, _ in components)
    var = sum((count/n)*(v + (avg-mean).square()) for count, avg, v in components)
    return mean, _nonconstant(var.sqrt())


def _nonconstant(std):
    return torch.where(std > 1e-7, std, torch.ones_like(std))


class PreparedNeural:
    """One view of train and val_es, sharing a single fp32 curve residency budget."""

    def __init__(self, train, val_es, diff_only, deadline=None, cache_features=False):
        if not torch.cuda.is_available():
            raise RuntimeError("This benchmark requires CUDA")
        use_ieee_fp32()
        _guard(deadline, "plan neural bucket residency")
        self.diff_only = bool(diff_only)
        self.cache_features = bool(cache_features)
        self.bucket_bytes = sum(int(np.sum(p.width, dtype=np.int64)) * 32 * 12 * 4
                                for p in (train, val_es))
        if self.cache_features:
            self.bucket_bytes += self.bucket_bytes // 4  # 96 moments per 384 curve values
        free, total = torch.cuda.mem_get_info(DEVICE)
        resident = (self.bucket_bytes < GPU_BUCKET_LIMIT_BYTES and
                    total - free + self.bucket_bytes < total * .88)
        self.bucket_storage = "cuda" if resident else "pinned_cpu"
        self.train = _Rows(train, self.diff_only, resident, deadline)
        mean, std = _channel_moments(self.train.buckets)
        self.x_mean, self.x_std = mean.cpu(), std.cpu()
        self.device_x_mean, self.device_x_std = mean.to(DEVICE), std.to(DEVICE)
        var, self.static_mean = torch.var_mean(self.train.static, dim=0, unbiased=False)
        self.static_std = _nonconstant(var.sqrt())
        mask, y = self.train.mask, self.train.y
        counts = mask.sum(0)
        if (counts == 0).any():
            raise ValueError("Every target needs at least one observed train label")
        self.y_mean = torch.where(mask, y, 0.).sum(0) / counts
        centered = torch.where(mask, y - self.y_mean, 0.)
        self.y_std = _nonconstant((centered.square().sum(0) / counts).sqrt())
        self._standardize(self.train, deadline)
        self.val = _Rows(val_es, self.diff_only, resident, deadline)
        self._standardize(self.val, deadline)
        if self.cache_features:
            self.train.tab = torch.as_tensor(train.tab(self.diff_only), device=DEVICE, dtype=torch.float32)
            variance, self.tab_mean = torch.var_mean(self.train.tab, dim=0, unbiased=False)
            self.tab_std = _nonconstant(variance.sqrt())
            self.train.tab = (self.train.tab-self.tab_mean)/self.tab_std
            self.val.tab = self.standardized_table(val_es)

    def standardized_table(self, part):
        x = torch.as_tensor(part.tab(self.diff_only), device=DEVICE, dtype=torch.float32)
        return (x-self.tab_mean)/self.tab_std

    def _standardize(self, rows, deadline):
        rows.static = (rows.static - self.static_mean) / self.static_std
        rows.y = torch.where(rows.mask, (rows.y-self.y_mean)/self.y_std, 0.)
        for bucket in rows.buckets:
            _guard(deadline, "standardize neural sequence bucket")
            bucket.x = self.sequence(bucket.x)
            if self.cache_features:
                shape = (*bucket.x.shape[:2], 8*bucket.x.shape[-1])
                bucket.moments = torch.empty(shape, dtype=torch.float32, device=bucket.x.device,
                                             pin_memory=not bucket.x.is_cuda)
                for start in range(0, len(bucket.x), BATCH):
                    x = bucket.x[start:start+BATCH].to(DEVICE, non_blocking=True)
                    bucket.moments[start:start+BATCH].copy_(local_curve_statistics(x))

    def sequence(self, x):
        # Input is owned and fp32, both here and when transmitted for inference.
        mean, std = (self.device_x_mean, self.device_x_std) if x.is_cuda else (self.x_mean, self.x_std)
        return x.sub_(mean).div_(std)


def prepare_neural(train, val_es, diff_only=False, *, deadline=None, cache_features=False):
    return PreparedNeural(train, val_es, diff_only, deadline, cache_features)


def _amp():
    return torch.autocast("cuda", enabled=False)


def _huber_sums(mu, target, mask):
    elements = F.huber_loss(mu, torch.where(mask, target, mu.detach()), reduction="none")
    return elements.sum(0)


def _point_loss(mu, target, mask):
    counts = mask.sum(0)
    live = counts > 0
    per_target = _huber_sums(mu, target, mask) / counts.clamp_min(1)
    return (per_target * live).sum() / live.sum().clamp_min(1)


def _val_huber(mu, target, mask):
    if (mask.sum(0) == 0).any():
        raise ValueError("Equal-target validation Huber requires observations for all four targets")
    return _point_loss(mu, target, mask)


def _learning_rate(epoch, epochs, peak):
    if epoch < 5:
        return 1e-4 + (peak - 1e-4) * epoch / 4
    progress = (epoch-4)/max(epochs-5, 1)
    return 1e-5 + 0.5*(peak-1e-5)*(1+math.cos(math.pi*progress))


def _guard(deadline, tag):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Showdown wall-clock deadline reached")
    GLOBAL_HW_GUARD.check(tag)


@torch.no_grad()
def _encode_partition(model, rows, deadline=None):
    model.eval()
    _guard(deadline, "encode frozen neural partition")
    latent = torch.empty((len(rows.y), model.read_norm.normalized_shape[0]), device=DEVICE)
    mu = torch.empty_like(rows.y)
    batches = 0
    with _amp():
        for bucket in rows.buckets:
            for start in range(0, len(bucket.rows), BATCH):
                if batches and batches % GUARD_BATCHES == 0:
                    _guard(deadline, "encode frozen neural partitions")
                batches += 1
                end = start + BATCH
                ids = bucket.rows[start:end]
                if getattr(model, "tabular", False):
                    z = model.encode_tab(rows.tab[ids])
                else:
                    moments = None if bucket.moments is None else bucket.moments[start:end].to(DEVICE)
                    z = model.encode(bucket.x[start:end].to(DEVICE, non_blocking=True), rows.static[ids], moments)
                latent[ids] = z.float()
                mu[ids] = model.point_from_latent(z).float()
    return latent, mu


def _point_batches(rows, rng):
    batches = []
    for bucket in rows.buckets:
        order = torch.as_tensor(rng.permutation(len(bucket.rows)), device=bucket.x.device)
        batches.extend((bucket, ix) for ix in _chunks(order))
    return [batches[i] for i in rng.permutation(len(batches))]


def _snapshot(module):
    # Fewer than 300k fp32 parameters; a device-local copy avoids repeated transfers.
    return {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}


def _point_fit(model, prepared, rng, epochs, patience, lr, deadline):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=POINT_WEIGHT_DECAY, fused=True)
    ema = deepcopy(model).requires_grad_(False).eval()
    for layer in ema.modules():
        if isinstance(layer, torch.nn.RNNBase):
            layer.flatten_parameters()
    # The scale head is initialized once and fitted separately against val_es.
    scale_params = set(model.scale_head.parameters())
    pairs = [(live, avg) for live, avg in zip(model.parameters(), ema.parameters())
             if live.requires_grad and live not in scale_params]
    live_params, ema_params = zip(*pairs)
    train, val = prepared.train, prepared.val
    best, best_epoch, steps = math.inf, -1, 0
    best_weights = None
    history = []
    for epoch in range(epochs):
        _guard(deadline, "neural point epoch")
        model.train()
        losses = torch.zeros(4, device=DEVICE)
        rate = _learning_rate(epoch, epochs, lr)
        optimizer.param_groups[0]["lr"] = rate
        for batch_index, (bucket, ix) in enumerate(_point_batches(train, rng)):
            if batch_index and batch_index % GUARD_BATCHES == 0:
                _guard(deadline, "neural point fit")
            rows = bucket.rows[ix.to(DEVICE)]
            optimizer.zero_grad(set_to_none=True)
            with _amp():
                if getattr(model, "tabular", False):
                    latent = model.encode_tab(train.tab[rows])
                else:
                    moments = None if bucket.moments is None else bucket.gather(ix, bucket.moments)
                    latent = model.encode(bucket.gather(ix), train.static[rows], moments)
                point = model.point_from_latent(latent)
            mask = train.mask[rows]
            sums = _huber_sums(point, train.y[rows], mask)
            counts = mask.sum(0)
            loss = (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            optimizer.step()
            losses += sums.detach()
            steps += 1
            decay = min(EMA_DECAY, (1 + steps) / (10 + steps))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, live_params, 1. - decay)
        with torch.no_grad():
            for avg, live in zip(ema.buffers(), model.buffers()):
                avg.copy_(live)
        _, val_mu = _encode_partition(ema, val, deadline)
        val_loss = _val_huber(val_mu, val.y, val.mask).item()
        train_loss = (losses / train.mask.sum(0)).mean().item()
        if not all(map(math.isfinite, (train_loss, val_loss))):
            raise FloatingPointError("Nonfinite point Huber loss")
        history.append({"epoch": epoch+1, "train_huber": train_loss, "val_huber": val_loss, "lr": rate})
        if val_loss < best:
            best, best_epoch, best_weights = val_loss, epoch, _snapshot(ema)
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_weights)
    model.eval()
    model.requires_grad_(False)
    return history, best_epoch+1, steps


def _nll(sigma, residual, mask):
    log_likelihood_cost = sigma.log() + 0.5 * (residual / sigma).square() + 0.5 * math.log(2*math.pi)
    return (log_likelihood_cost * mask).sum() / mask.sum().clamp_min(1)


def _scale_rounds(model, z, residual, mask, fit, stop, *, seed, epochs, patience, lr, deadline):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_ids = torch.as_tensor(fit, device=DEVICE)
    stop_ids = None if stop is None else torch.as_tensor(stop, device=DEVICE)
    optimizer = torch.optim.AdamW(model.scale_head.parameters(), lr=lr, weight_decay=1e-2, fused=True)
    best, best_epoch = math.inf, 0
    history = []
    for epoch in range(1, epochs+1):
        _guard(deadline, "validation-only scale-fold Gaussian NLL")
        model.scale_head.train()
        order = torch.as_tensor(rng.permutation(len(fit)), device=DEVICE)
        total = torch.zeros((), device=DEVICE)
        for rows in _chunks(fit_ids[order]):
            optimizer.zero_grad(set_to_none=True)
            sigma = model.scale_from_latent(z[rows])
            live = mask[rows]
            loss = _nll(sigma, residual[rows], live)
            loss.backward()
            optimizer.step()
            total += loss.detach() * live.sum()
        model.scale_head.eval()
        train_nll = (total / mask[fit_ids].sum()).item()
        if not math.isfinite(train_nll):
            raise FloatingPointError("Nonfinite scale-head training likelihood")
        entry = {"epoch": epoch, "train_nll": train_nll}
        if stop_ids is not None:
            with torch.no_grad():
                val_nll = _nll(model.scale_from_latent(z[stop_ids]), residual[stop_ids], mask[stop_ids]).item()
            if not math.isfinite(val_nll):
                raise FloatingPointError("Nonfinite scale-head inner stopping likelihood")
            entry["val_nll"] = val_nll
            if val_nll < best:
                best, best_epoch = val_nll, epoch
        history.append(entry)
        if stop_ids is not None and epoch-best_epoch >= patience:
            break
    return best_epoch if stop is not None else epochs, history


def _fit_scale(model, val, z, mu, mode, seed, epochs, patience, lr, deadline):
    # Only held-out point residuals from val_es enter Stage 2. Its three
    # independent-unit folds choose scale epochs without reading the hold fold.
    model.eval()
    model.scale_head.requires_grad_(True)
    initial = _snapshot(model.scale_head)
    residual = torch.where(val.mask, val.y - mu, 0.)
    groups = val.part.groups if mode == "group" else val.part.cell_ids
    splits = cfg.make_val_oof_splits(val.part.cell_ids, val.part.groups, mode, seed)
    oof = torch.full_like(mu, torch.nan)
    seen = np.zeros(len(mu), dtype=int)
    folds, rounds = [], []
    steps = 0
    for j, (fit, stop, hold) in enumerate(splits):
        fit, stop, hold = (np.asarray(ids, dtype=np.int64) for ids in (fit, stop, hold))
        units = {key: sorted(set(map(str, groups[ids]))) for key, ids in
                 (("fit_units", fit), ("stop_units", stop), ("hold_units", hold))}
        fit_units, stop_units, hold_units = (set(v) for v in units.values())
        if fit_units & stop_units or fit_units & hold_units or stop_units & hold_units:
            raise ValueError("Scale fitting, early stopping and out-of-fold units overlap")
        fold_seed = int(np.random.SeedSequence([seed, 2, j]).generate_state(1)[0])
        model.scale_head.load_state_dict(initial)
        best, curve = _scale_rounds(model,z,residual,val.mask,fit,stop,seed=fold_seed,
                                   epochs=epochs,patience=patience,lr=lr,deadline=deadline)
        develop = np.sort(np.r_[fit, stop])
        model.scale_head.load_state_dict(initial)
        _scale_rounds(model,z,residual,val.mask,develop,None,seed=fold_seed,
                      epochs=best,patience=patience,lr=lr,deadline=deadline)
        with torch.no_grad():
            ix = torch.as_tensor(hold, device=DEVICE)
            oof[ix] = model.scale_from_latent(z[ix])
        seen[hold] += 1
        steps += len(curve)*math.ceil(len(fit)/BATCH) + best*math.ceil(len(develop)/BATCH)
        rounds.append(best)
        folds.append(dict(fold=j, best_epoch=best, n_hold=len(hold), inner_history=curve, **units))
    if np.any(seen != 1) or not oof.isfinite().all() or not (oof > 0).all():
        raise AssertionError("Scale OOF predictions must cover every validation row exactly once")
    final_epochs = max(1, int(np.rint(np.mean(rounds))))
    model.scale_head.load_state_dict(initial)
    _, final_history = _scale_rounds(model,z,residual,val.mask,np.arange(len(mu)),None,seed=seed,
                                     epochs=final_epochs,patience=patience,lr=lr,deadline=deadline)
    steps += final_epochs*math.ceil(len(mu)/BATCH)
    model.scale_head.requires_grad_(False)
    model.eval()
    return oof, folds, final_history, final_epochs, steps


@dataclass
class NeuralFit:
    model: torch.nn.Module
    prepared: PreparedNeural
    history: dict
    encoded: tuple
    sigma_oof: torch.Tensor

    @torch.inference_mode()
    def predict(self, part, *, deadline=None):
        """Return physical-unit (mu,sigma) in the original partition row order."""
        self.model.eval()
        _guard(deadline, "neural predictions")
        p = self.prepared
        for data, (latent, mu) in zip((p.train, p.val), self.encoded):
            if part is data.part:
                sigma = self.sigma_oof if data is p.val else self.model.scale_from_latent(latent)
                return ((mu*p.y_std+p.y_mean).cpu().numpy(),
                        (sigma*p.y_std).cpu().numpy())
        n = len(part.width)
        out_mu, out_sigma = np.empty((n,4), np.float32), np.empty((n,4), np.float32)
        batches = 0
        for width in np.unique(part.width):
            for rows in _chunks(np.flatnonzero(part.width == width)):
                if batches and batches % GUARD_BATCHES == 0:
                    _guard(deadline, "neural predictions")
                batches += 1
                with _amp():
                    if getattr(self.model, "tabular", False):
                        tab = torch.as_tensor(part.tab(p.diff_only)[rows], device=DEVICE, dtype=torch.float32)
                        z = self.model.encode_tab((tab-p.tab_mean)/p.tab_std)
                    else:
                        raw = np.ascontiguousarray(part.sequence(rows, p.diff_only))
                        x = p.sequence(torch.as_tensor(raw, device=DEVICE, dtype=torch.float32))
                        static = torch.as_tensor(part.static[rows], device=DEVICE, dtype=torch.float32)
                        z = self.model.encode(x, (static-p.static_mean)/p.static_std)
                    mu = self.model.point_from_latent(z).float()
                # Scale training uses fp32 frozen latents, including at inference.
                sigma = self.model.scale_from_latent(z.float())
                out_mu[rows] = (mu*p.y_std+p.y_mean).cpu().numpy()
                out_sigma[rows] = (sigma*p.y_std).cpu().numpy()
        if not np.isfinite(out_mu).all() or not np.isfinite(out_sigma).all() or (out_sigma <= 0).any():
            raise FloatingPointError("Invalid neural point or scale predictions")
        return out_mu, out_sigma


def fit_neural(variant, prepared, *, seed, mode="cv", max_epochs=100, patience=18,
               scale_epochs=60, scale_patience=10, lr=1.5e-3, scale_lr=2e-3, deadline=None, model_factory=None):
    """Fit on train, stop on val_es. An optional deadline is in monotonic seconds."""
    if min(max_epochs, patience, scale_epochs, scale_patience) < 1:
        raise ValueError("Epoch counts and patience must be positive")
    if mode not in {"cv", "group"}:
        raise ValueError("mode must determine cell or protocol-group scale folds")
    use_ieee_fp32()
    if model_factory is None and variant not in {"base","woSlow","woBridge","full"}:
        raise ValueError(f"Unknown neural comparison {variant!r}")
    start = time.perf_counter()
    _guard(deadline, "initialize showdown model")
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = (model_factory() if model_factory is not None else
                 make_single_track_baseline() if variant == "base" else
                 HierMTGatedDeltaNet(eta=0 if variant == "woSlow" else None,
                                     lambda_bridge=0 if variant == "woBridge" else None)).to(DEVICE)
        hist, best, point_steps = _point_fit(model, prepared, rng, max_epochs, patience, lr, deadline)
        encoded = tuple(_encode_partition(model, rows, deadline) for rows in (prepared.train, prepared.val))
        oof, folds, scale_hist, scale_best, scale_steps = _fit_scale(
            model, prepared.val, *encoded[1], mode, seed, scale_epochs, scale_patience, scale_lr, deadline)
    history = dict(scale_oof=folds, oof_unit=mode, n_oof=3, precision="IEEE fp32",
                   scale_source="val_es only", scale_final_round_statistic="rounded mean of inner-selected epochs",
                   warmup_epochs=5, weight_decay=POINT_WEIGHT_DECAY, clip_grad_norm=1., scale_weight_decay=1e-2,
                   ema_decay=EMA_DECAY, ema_warm_start="min(decay, (1+optimizer_step)/(10+optimizer_step))",
                   point_checkpoint="minimum validation Huber evaluated on step EMA",
                   bucket_storage=prepared.bucket_storage, bucket_bytes=prepared.bucket_bytes,
                   point=hist, point_best_epoch=best, point_steps=point_steps, scale=scale_hist,
                   scale_best_epoch=scale_best, scale_steps=scale_steps, seed=int(seed), variant=variant,
                   parameters=model.parameter_counts(), train_mean=prepared.y_mean.cpu().tolist(),
                   train_std=prepared.y_std.cpu().tolist(), fit_seconds=time.perf_counter()-start,
                   batch_size=BATCH, variant_view="DiffOnly" if prepared.diff_only else "LocalDiff",
                   point_learning_rate=lr, scale_learning_rate=scale_lr,
                   val_objective="equal-target mean of train-standardized masked Huber",
                   scale_objective="observed-coordinate Gaussian NLL including log(sqrt(2*pi)), train-standardized units")
    return NeuralFit(model, prepared, history, encoded, oof.detach())
