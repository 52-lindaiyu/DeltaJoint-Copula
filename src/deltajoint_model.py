"""Native PyTorch implementation of the preregistered short-window gated delta rule.

Inputs are local cycle curves only, [batch, window, grid, channels]. The last
four channels of the default representation are within-window differences.
Each call starts with zero memory. The optional four static covariates encode
log nominal capacity, nameplate voltage limits, and relative window length.
"""

from __future__ import annotations

import sys

if 'src.hw_guard' in sys.modules:
    sys.modules.setdefault('hw_guard', sys.modules['src.hw_guard'])
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != 'hw_guard' or not __package__:
        raise
    from . import hw_guard

sys.modules.setdefault('hw_guard', hw_guard)
sys.modules.setdefault('src.hw_guard', hw_guard)

from copy import deepcopy
import math
from statistics import median
import time
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

GLOBAL_HW_GUARD = hw_guard.GLOBAL_HW_GUARD


def use_ieee_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


use_ieee_fp32()


class ModelOutput(NamedTuple):
    mu: Tensor
    sigma: Tensor


def ols_per_cycle_slope(tokens: Tensor) -> Tensor:
    """OLS slope on relative cycle indices 0..W-1, in token units per cycle."""
    if tokens.ndim != 3 or tokens.shape[1] < 1 or not tokens.is_floating_point():
        raise ValueError("Expected floating [B,W,D] tokens and a nonempty window")
    window = tokens.shape[1]
    if window == 1:
        return tokens[:, 0] * 0
    centered_time = torch.arange(window, device=tokens.device, dtype=tokens.dtype) - (window-1)/2
    weights = centered_time / centered_time.square().sum()
    return ((tokens - tokens[:, :1]) * weights[None, :, None]).sum(dim=1)


def transition_operator(key: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """Dense right-transition matrix. Gates have the key's leading dimensions."""
    identity = torch.eye(key.shape[-1], dtype=key.dtype, device=key.device)
    projector = key.unsqueeze(-1) * key.unsqueeze(-2)
    return alpha[..., None, None] * (identity - beta[..., None, None] * projector)


def delta_step(state: Tensor, key: Tensor, value: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """One rank-one update, with S[..., d_value, d_key] and vector-valued k,v."""
    decayed = state * alpha[..., None, None]
    recalled = (decayed * key.unsqueeze(-2)).sum(dim=-1)
    correction = beta.unsqueeze(-1) * (value - recalled)
    return decayed + correction.unsqueeze(-1) * key.unsqueeze(-2)


def local_curve_statistics(x: Tensor) -> Tensor:
    """Eight statistics per input channel on the current 32-point local grid."""
    if x.shape[-2] != 32 or not x.is_floating_point():
        raise ValueError("Expected a floating local curve with 32 grid positions")
    # fp32 cached inputs are already view-specific: a masked level channel
    # stays exactly zero in every statistic. Float64 remains available for QA.
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    ordered = x.sort(dim=-2).values
    # Linear quantiles of 32 samples have fractional indices 7.75 and 23.25.
    q25 = torch.lerp(ordered[..., 7, :], ordered[..., 8, :], .75)
    q75 = torch.lerp(ordered[..., 23, :], ordered[..., 24, :], .25)
    return torch.cat((x.mean(-2), x.std(-2, unbiased=False),
                      ordered[..., 0, :], ordered[..., -1, :], q25, q75,
                      x[..., :16, :].mean(-2), x[..., 16:, :].mean(-2)), dim=-1)


class LocalCurveEncoder(nn.Module):
    """Scale-specific convolutions on the positioned, 32-point local curve."""

    def __init__(self, in_channels: int = 12, dim: int = 96, diff_channels: int = 4,
                 refine_width: int | None = None):
        super().__init__()
        if not 0 < diff_channels < in_channels or dim % 2:
            raise ValueError("Invalid local channel count or token dimension")
        self.in_channels = in_channels
        width = 32
        u = torch.linspace(-1, 1, 32)
        self.register_buffer("position", torch.stack((u, u.square()), dim=-1))
        self.stem = nn.Linear(in_channels + 2, width)
        # Receptive field = 1 + 2*1 + 4*2 + 6*4 = 35 grid points.
        self.scales = nn.ModuleList([
            nn.Sequential(nn.Conv1d(width, width, kernel, dilation=dilation,
                                    padding=(kernel//2)*dilation, groups=width),
                          nn.Conv1d(width, width, 1), nn.SiLU(), nn.Dropout(.10))
            for kernel, dilation in ((3, 1), (5, 2), (7, 4))
        ])
        self.bin_pool = nn.AdaptiveAvgPool1d(4)
        self.attention = nn.Conv1d(width, 1, 1)
        self.fusion = nn.Linear(7*width, dim)
        self.moment_skip = nn.Sequential(nn.LayerNorm(8*in_channels),
                                         nn.Linear(8*in_channels, dim), nn.SiLU(),
                                         nn.Dropout(.15), nn.Linear(dim, dim))
        hidden = 2*dim if refine_width is None else refine_width
        self.refine = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.SiLU(),
                                    nn.Dropout(.15), nn.Linear(hidden, dim))

    def forward(self, x: Tensor, moments: Tensor | None = None) -> Tensor:
        if x.ndim != 4 or x.shape[2:] != (32, self.in_channels) or min(x.shape[:2]) < 1:
            raise ValueError(f"Expected nonempty [B,W,32,{self.in_channels}]")
        batch, window = x.shape[:2]
        if moments is not None and moments.shape != (batch, window, 8*self.in_channels):
            raise ValueError("Precomputed local statistics must have shape [B,W,8*C]")
        x = x.reshape(-1, 32, self.in_channels)
        position = self.position.expand(len(x), -1, -1)
        h = self.stem(torch.cat((x, position), dim=-1)).transpose(1, 2).contiguous()
        for scale in self.scales:
            h = h + scale(h)
        bins = self.bin_pool(h).flatten(1)
        variance, mean = torch.var_mean(h, dim=-1, unbiased=False)
        std = (variance+1e-8).sqrt()
        att = (h * self.attention(h).softmax(-1)).sum(-1)
        token = self.fusion(torch.cat((bins, mean, std, att), dim=-1))
        raw = local_curve_statistics(x) if moments is None else moments.reshape(batch*window, -1)
        return (token + self.refine(token) + self.moment_skip(raw)).reshape(batch, window, -1)


class _TrackProjections(nn.Module):
    def __init__(self, dim: int, heads: int, slow: bool):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.slow = slow
        self.projection = nn.Linear(dim, 3 * dim + 2 * heads)
        if slow:
            with torch.no_grad():
                self.projection.bias[-heads:].fill_(-2.0)

    def forward(self, tokens: Tensor):
        # Keep projections, gates and recurrent state in fp32 under AMP.
        # Float64 is preserved for independent numerical verification.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            projected = self.projection(tokens.to(self.projection.weight.dtype))
            width = self.dim // self.heads
            qkv, log_alpha, log_beta = projected.split((3*self.dim, self.heads, self.heads), dim=-1)
            q, k, v = qkv.reshape(*tokens.shape[:2], 3, self.heads, width).unbind(dim=2)
            q = F.normalize(q, dim=-1, eps=1e-8)
            norm = k.norm(dim=-1, keepdim=True)
            unit_axis = k.new_zeros(width)
            unit_axis[0] = 1
            k = torch.where(norm < 1e-8, unit_axis, k / norm.clamp_min(1e-8))
            # Battery §4.2 uses sigmoid projections for the decay and write gates;
            # these drive the original gated delta rule in both comparisons.
            # Leave the endpoints open even when fp32 sigmoid saturates.
            limits = torch.finfo(projected.dtype)
            alpha = log_alpha.sigmoid().clamp(limits.tiny, 1 - limits.eps / 2)
            if self.slow:
                alpha = (0.90 + 0.099 * alpha).clamp_max(0.999 - limits.eps)
            else:
                alpha = alpha.clamp_max(0.99)
            beta = log_beta.sigmoid().clamp(limits.tiny, 1 - limits.eps / 2)
            return q, k, v, alpha, beta


def _scan(signals, slow_start=None):
    query, key, value, alpha, beta = signals
    batch, window, heads, dk = key.shape
    state = key.new_zeros(batch, heads, value.shape[-1], dk)
    midpoint = max(window//2, 1)
    slow_at_mid = None
    for t in range(window):
        state = delta_step(state, key[:, t], value[:, t], alpha[:, t], beta[:, t])
        if slow_start is not None and t+1 == midpoint:
            slow_at_mid = state[:, slow_start:]
    last_query = query[:, -1].unsqueeze(-2)
    end_read = (state * last_query).sum(dim=-1)
    if slow_start is None:
        return end_read.flatten(1), None
    drift = (state[:, slow_start:] - slow_at_mid) / max(window-midpoint, 1)
    drift_read = (drift * last_query[:, slow_start:]).sum(dim=-1).flatten(1)
    return end_read.flatten(1), drift_read


def _fixed_gate(override: float | None, learned: Tensor):
    return learned.sigmoid() if override is None else override


class SingleTrackGatedDeltaNet(nn.Module):
    """Trainable rank-one baseline with the shared battery tokenizer and heads."""

    def __init__(self, in_channels: int = 12, dim: int = 96, heads: int = 6,
                 diff_channels: int = 4, refine_width: int | None = None,
                 current_width: int | None = None, future_width: int | None = None,
                 future_second_width: int | None = None):
        super().__init__()
        if dim < 2 or heads < 1 or dim % heads:
            raise ValueError('dim must be a positive multiple of heads')
        self.encoder = LocalCurveEncoder(in_channels, dim, diff_channels, refine_width)
        self.fast = _TrackProjections(dim, heads, slow=False)
        self.read_norm = nn.LayerNorm(dim)
        self.static_mlp = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 4*dim))
        self.temporal_residual = nn.Sequential(nn.Linear(3*dim, dim, bias=False), nn.Dropout(.15))
        current_width = 2*dim if current_width is None else current_width
        future_width = 2*dim if future_width is None else future_width
        future_second_width = dim//2 if future_second_width is None else future_second_width
        self.current = nn.Sequential(nn.Linear(dim, current_width), nn.SiLU(), nn.Dropout(.15), nn.Linear(current_width, dim // 2), nn.SiLU())
        self.current_head = nn.Linear(dim // 2, 2)
        self.future = nn.Sequential(nn.Linear(dim, future_width), nn.SiLU(), nn.Dropout(.15),
                                    nn.Linear(future_width, future_second_width), nn.SiLU(),
                                    nn.Linear(future_second_width, 2))
        self.scale_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
                                        nn.Dropout(.15), nn.Linear(dim, 4))

    def _readout(self, tokens: Tensor) -> Tensor:
        read, _ = _scan(self.fast(tokens))
        return self.read_norm(read)

    def film_parameters(self, static: Tensor):
        raw = self.static_mlp(static).tanh()
        gamma_t, beta_t, gamma_z, beta_z = raw.chunk(4, dim=-1)
        return .5*gamma_t, beta_t, .5*gamma_z, beta_z

    def encode(self, x: Tensor, static: Tensor | None = None, moments: Tensor | None = None) -> Tensor:
        tokens = self.encoder(x, moments)
        if static is not None:
            if static.shape != (x.shape[0], 4):
                raise ValueError("Static covariates must have shape [B,4]")
            gt, bt, gz, bz = self.film_parameters(static)
            tokens = (1 + gt[:, None]) * tokens + bt[:, None]
        summary = torch.cat((tokens[:, -1], ols_per_cycle_slope(tokens), tokens.mean(1)), dim=-1)
        latent = self._readout(tokens) + self.temporal_residual(summary)
        return latent if static is None else (1 + gz)*latent + bz


    def _future_input(self, latent: Tensor, current: Tensor, mu_current: Tensor) -> Tensor:
        return latent

    def scale_from_latent(self, latent: Tensor) -> Tensor:
        return F.softplus(self.scale_head(latent.detach())) + 1e-3

    def point_from_latent(self, latent: Tensor) -> Tensor:
        current = self.current(latent)
        mu_current = self.current_head(current)
        future_input = self._future_input(latent, current, mu_current)
        return torch.cat((mu_current, self.future(future_input)), dim=-1)

    def forward(self, x: Tensor, static: Tensor | None = None) -> ModelOutput:
        latent = self.encode(x, static)
        return ModelOutput(self.point_from_latent(latent), self.scale_from_latent(latent))

    def parameter_counts(self, *, with_static: bool = True) -> dict[str, int]:
        """Count stored and forward-active parameters, including both outputs."""
        total = sum(p.numel() for p in self.parameters())
        active = total if with_static else total - sum(p.numel() for p in self.static_mlp.parameters())
        return {'total': total, 'effective': active}


class HierMTGatedDeltaNet(SingleTrackGatedDeltaNet):
    """Dual-track estimator, ordered as Q, E, 50-cycle drop, log1p(RUL).

    Numeric zero disables a branch. None learns the associated gate.
    """

    def __init__(self, in_channels: int = 12, dim: int = 96, heads: int = 6,
                 eta: float | None = None, lambda_bridge: float | None = None,
                 diff_channels: int = 4):
        super().__init__(in_channels, dim, heads, diff_channels)
        for gate in (eta, lambda_bridge):
            if gate is not None and not 0 <= gate <= 1:
                raise ValueError('A gate override must lie in [0, 1]')
        self.eta = eta
        self.lambda_bridge = lambda_bridge
        self.slow = _TrackProjections(dim, heads, slow=True)
        packet_width = dim//2 + 3
        self.bridge = nn.Sequential(nn.LayerNorm(packet_width), nn.Dropout(.15), nn.Linear(packet_width, dim))
        self.slow_proj = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Dropout(.15))
        self.slow_norm = nn.LayerNorm(dim)
        self.eta_logit = nn.Parameter(torch.tensor(-2.0))
        self.bridge_logit = nn.Parameter(torch.tensor(-1.0))

    def _readout(self, tokens: Tensor) -> Tensor:
        if self.eta == 0:
            return super()._readout(tokens)
        # Head concatenation gives a single chronological scan for both tracks.
        fast, slow = self.fast(tokens), self.slow(tokens)
        both = tuple(torch.cat((f, s), dim=2) for f, s in zip(fast, slow))
        end, drift = _scan(both, slow_start=self.fast.heads)
        f, s = end.chunk(2, dim=-1)
        slow_change = self.slow_proj(torch.cat((s, drift), dim=-1))
        return self.read_norm(f) + _fixed_gate(self.eta, self.eta_logit)*self.slow_norm(slow_change)

    def _future_input(self, latent: Tensor, current: Tensor, mu_current: Tensor) -> Tensor:
        if self.lambda_bridge == 0:
            return latent
        packet = torch.cat((current, mu_current, mu_current[:, :1]-mu_current[:, 1:2]), dim=-1).detach()
        return latent + _fixed_gate(self.lambda_bridge, self.bridge_logit) * self.bridge(packet)

    def parameter_counts(self, *, with_static: bool = True) -> dict[str, int]:
        counts = super().parameter_counts(with_static=with_static)
        for override, logit, branch in ((self.eta, self.eta_logit, self.slow),
                                        (self.lambda_bridge, self.bridge_logit, self.bridge)):
            if override is not None:
                counts['effective'] -= logit.numel()
            if override == 0:
                counts['effective'] -= sum(p.numel() for p in branch.parameters())
        if self.eta == 0:
            counts['effective'] -= sum(p.numel() for p in self.slow_norm.parameters())
            counts['effective'] -= sum(p.numel() for p in self.slow_proj.parameters())
        return counts


def make_single_track_baseline(in_channels: int = 12, dim: int = 96, heads: int = 6,
                               diff_channels: int = 4, match_budget: bool = True) -> SingleTrackGatedDeltaNet:
    """Return a true single track with an exactly matched active point budget."""
    half = dim//2
    current_width, future_width, future_second = 2*dim, 2*dim, half
    if match_budget:
        # Only point heads change. The curve encoder, including its refinement
        # width, and the Stage-2 scale head are identical in both contenders.
        packet_width = half + 3
        slow = (dim+1)*(3*dim+2*heads) + (2*dim+1)*dim + 2*dim
        bridge = 2*packet_width + (packet_width+1)*dim
        extra = slow + bridge + 2
        current_cost = dim+1+half
        budget = 4*dim*current_cost + 3*half + extra
        candidates = []
        for second in range(half, dim+1):
            future_cost = dim+1+second
            for future in range(2*dim, budget//future_cost+1):
                current, remainder = divmod(budget-3*second-future*future_cost, current_cost)
                if remainder == 0 and current >= 2*dim:
                    candidates.append((abs(current-future), abs(second-half), current, future, second))
        if not candidates:
            raise ValueError("No exact point-head budget match for these custom dimensions")
        _, _, current_width, future_width, future_second = min(candidates)
    return SingleTrackGatedDeltaNet(in_channels, dim, heads, diff_channels,
                                    current_width=current_width, future_width=future_width,
                                    future_second_width=future_second)


DeltaJoint = HierMTGatedDeltaNet


class GatedDeltaNetReference(nn.Module):
    """Independent dense single-track implementation of the published update.

    Both paths use the battery tokenizer and readout specified in §4.2. This
    checks the original gated delta recurrence, not the language-model stack.
    Only their weights are copied; no production state-update code is reused.
    """

    def __init__(self, source: HierMTGatedDeltaNet):
        super().__init__()
        for name in ('encoder', 'fast', 'read_norm', 'static_mlp', 'temporal_residual',
                     'current', 'current_head', 'future', 'scale_head'):
            setattr(self, name, deepcopy(getattr(source, name)))

    @classmethod
    def from_joint(cls, source: HierMTGatedDeltaNet):
        return cls(source)

    def forward(self, x: Tensor, static: Tensor | None = None) -> ModelOutput:
        tokens = self.encoder(x)
        if static is not None:
            gt, bt, gz, bz = torch.tanh(self.static_mlp(static)).chunk(4, -1)
            tokens = tokens * (1 + .5*gt[:, None]) + bt[:, None]
        query, key, value, alpha, beta = self.fast(tokens)
        batch, window, heads, width = key.shape
        state = value.new_zeros(batch, heads, value.shape[-1], width)
        identity = torch.eye(width, dtype=key.dtype, device=key.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            for t in range(window):
                k = key[:, t].unsqueeze(-1)
                v = value[:, t].unsqueeze(-1)
                b = beta[:, t, :, None, None]
                a = alpha[:, t, :, None, None]
                state = a * (state @ (identity - b * (k @ k.transpose(-2, -1)))) + b * (v @ k.transpose(-2, -1))
            read = (state @ query[:, -1].unsqueeze(-1)).flatten(1)
            # Independent two-sided centred OLS calculation for the reference.
            centered = torch.arange(window, dtype=tokens.dtype, device=x.device) - (window-1)/2
            slope = ((tokens-tokens.mean(1, keepdim=True)) * centered[None, :, None]).sum(1)
            if window > 1:
                slope = slope / (window*(window*window-1)/12)
            summaries = torch.cat((tokens[:, -1], slope, tokens.mean(1)), dim=-1)
            z = self.read_norm(read) + self.temporal_residual(summaries)
            if static is not None:
                z = z*(1+.5*gz) + bz
        mu = torch.cat((self.current_head(self.current(z)), self.future(z)), dim=-1)
        return ModelOutput(mu, F.softplus(self.scale_head(z.detach())) + 1e-3)


def masked_huber(mu: Tensor, target: Tensor, mask: Tensor, train_std: Tensor) -> Tensor:
    """Censored targets may contain NaN. The caller fits scales on train only."""
    if mu.shape != target.shape or mask.shape != target.shape or mu.shape[-1] != 4:
        raise ValueError('mu, target and mask must have matching four-output shapes')
    if train_std.shape != (4,) or not bool(torch.all(torch.isfinite(train_std) & (train_std > 0))):
        raise ValueError('Four finite, positive training scales are required')
    mask = mask.bool()
    if not bool(mask.any()):
        raise ValueError('Batch has no observed targets')
    residual = (mu - torch.where(mask, target, mu.detach())) / train_std
    observed = mask.sum(0)
    per_target = F.huber_loss(residual, torch.zeros_like(residual), reduction='none').sum(0)
    return (per_target / observed.clamp_min(1))[observed > 0].mean()


def benchmark_step(repeats: int = 8, warmup: int = 3, batch_size: int = 256) -> dict:
    """Synchronized synthetic B=256,W=20 training and inference step timings.

    Reports process allocator peaks and board-level telemetry separately. No
    extrapolation is made without an actual experiment schedule and cold I/O.
    """
    if repeats < 1 or warmup < 1:
        raise ValueError('At least one warmup and one timed step are required')
    if not torch.cuda.is_available():
        raise RuntimeError('Gate 6 requires an actual CUDA device')
    GLOBAL_HW_GUARD.check('gate6 before allocation')
    device = torch.device('cuda:0')
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(3407)
        model = HierMTGatedDeltaNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn((batch_size, 20, 32, 12), device=device)
        static = x.new_tensor([math.log(2.4), 2.8, 4.2, 1.0]).expand(batch_size, 4)
        y = torch.randn((batch_size, 4), device=device)
        mask = torch.ones_like(y, dtype=torch.bool)
        mask[::4, 2] = False
        unit_scale = torch.ones(4, device=device)
        timings = []
        for idx in range(warmup + repeats):
            GLOBAL_HW_GUARD.check('gate6 before step')
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, static)
            loss = masked_huber(prediction.mu, y, mask, unit_scale)
            GLOBAL_HW_GUARD.check('gate6 forward peak')
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            GLOBAL_HW_GUARD.check('gate6 backward peak')
            if idx >= warmup:
                timings.append(elapsed)
            if not math.isfinite(loss.item()):
                raise FloatingPointError('Nonfinite synthetic benchmark loss')
        del prediction, loss
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        inference_timings = []
        with torch.inference_mode():
            for idx in range(warmup + repeats):
                GLOBAL_HW_GUARD.check('gate6 before inference')
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                prediction = model(x, static)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                GLOBAL_HW_GUARD.check('gate6 after inference')
                if idx >= warmup:
                    inference_timings.append(elapsed)
            if not all(torch.isfinite(output).all().item() for output in prediction):
                raise FloatingPointError('Nonfinite synthetic inference output')
        return {
            'batch_size': batch_size, 'window': 20, 'grid_points': 32, 'in_channels': 12,
            'parameters': sum(p.numel() for p in model.parameters()),
            'device_name': torch.cuda.get_device_name(device), 'precision': 'float32',
            'step_seconds': median(timings), 'measured_seconds': timings,
            'inference_seconds': median(inference_timings),
            'inference_measured_seconds': inference_timings,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
            'guard': GLOBAL_HW_GUARD.summary_dict(),
        }
