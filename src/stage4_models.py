"""Frozen tree means and four shared-protocol neural comparators for Stage 4."""
from __future__ import annotations

try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard
from . import showdown_neural as neural
from . import deltajoint_config as cfg
from .deltajoint_model import SingleTrackGatedDeltaNet

import math
import hashlib
import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import xgboost as xgb

from step2_phase0_showdown import TreeFit, masked_location_scale, tree_params, GAUSSIAN_LOG_ABS_CORRECTION


MODELS = (
    "LGBM_DiffOnly", "LGBM_LocalDiff", "LGBM_LocalDiff_NLLTreeScale", "LGBM_LocalDiff_NeuralScale",
    "XGB_LocalDiff", "XGB_LocalDiff_NLLTreeScale", "XGB_LocalDiff_NeuralScale", "ResMLP_LocalDiff",
    "BiGRU_LocalDiff", "Transformer_LocalDiff", "GatedDeltaNet_LocalDiff",
)
NEURAL = ("ResMLP_LocalDiff", "BiGRU_LocalDiff", "Transformer_LocalDiff", "GatedDeltaNet_LocalDiff")


class _RecurrentComparator(SingleTrackGatedDeltaNet):
    def __init__(self, family):
        super().__init__()
        del self.fast
        self.family = family
        if family == "gru":
            self.backbone = nn.GRU(96, 48, num_layers=2, bidirectional=True,
                                   dropout=.15, batch_first=True)
        else:
            block = nn.TransformerEncoderLayer(96, 6, 192, dropout=.15, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.backbone = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)

    def _readout(self, tokens):
        if self.family == "gru":
            outputs, _ = self.backbone(tokens)
            return self.read_norm(outputs[:, -1])
        # All positions are relative to this observed window; no global cycle ID.
        indices = torch.arange(tokens.shape[1], device=tokens.device, dtype=tokens.dtype)
        freq = torch.arange(0, 96, 2, device=tokens.device, dtype=tokens.dtype)
        phase = indices[:, None] * torch.exp(-math.log(10000.) * freq / 96)
        position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        return self.read_norm(self.backbone(tokens + position)[:, -1])


class _ResMLP(SingleTrackGatedDeltaNet):
    tabular = True

    def __init__(self):
        super().__init__()
        # The input already includes the four nameplate/window columns.
        del self.encoder, self.fast, self.static_mlp, self.temporal_residual
        self.input = nn.Linear(76, 192)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 88), nn.SiLU(),
                          nn.Dropout(.15), nn.Linear(88, 192)) for _ in range(3)
        ])
        self.to_latent = nn.Linear(192, 96)

    def encode_tab(self, tab):
        z = self.input(tab)
        for block in self.blocks:
            z = z + block(z)
        return self.read_norm(self.to_latent(z))

    def forward(self, tab):
        z = self.encode_tab(tab)
        return self.point_from_latent(z), self.scale_from_latent(z)

    def parameter_counts(self, **kwargs):
        n = sum(p.numel() for p in self.parameters())
        return {"total": n, "effective": n}


class _TabScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_head = nn.Sequential(nn.LayerNorm(76), nn.Linear(76, 96), nn.SiLU(),
                                        nn.Dropout(.15), nn.Linear(96, 96), nn.SiLU(),
                                        nn.Dropout(.15), nn.Linear(96, 4))

    def scale_from_latent(self, z):
        return F.softplus(self.scale_head(z.detach())) + 1e-3


def make_model(name):
    if name == "ResMLP_LocalDiff":
        return _ResMLP()
    if name == "BiGRU_LocalDiff":
        return _RecurrentComparator("gru")
    if name == "Transformer_LocalDiff":
        return _RecurrentComparator("transformer")
    if name == "GatedDeltaNet_LocalDiff":
        return SingleTrackGatedDeltaNet()
    raise ValueError(f"Unknown point backbone {name!r}")


def prepare_fold_models(train, val, *, deadline=None):
    """One pair of LocalDiff partitions; all four neural models reuse it."""
    return neural.prepare_neural(train, val, False, deadline=deadline, cache_features=True)


def _xgb_params(seed, objective):
    params = dict(objective=objective, tree_method="hist", max_depth=5, eta=.05, subsample=.9,
                  colsample_bytree=.9, reg_lambda=1., seed=int(seed), nthread=6, verbosity=0,
                  disable_default_eval_metric=True)
    if objective == "reg:pseudohubererror":
        params["huber_slope"] = 1.
    return params


def _xgb_points(x, y, mask, vx, vy, vm, seed, rounds, deadline):
    boost, train, valid = [], [], []
    for j in range(4):
        train.append(xgb.DMatrix(x[mask[:,j]], label=y[mask[:,j],j], nthread=6))
        valid.append(xgb.DMatrix(vx[vm[:,j]], label=vy[vm[:,j],j], nthread=6))
        boost.append(xgb.Booster(_xgb_params(seed+j, "reg:pseudohubererror"), [train[-1],valid[-1]]))
    best, best_round, curve = math.inf, 0, []
    for i in range(rounds):
        if i % 8 == 0:
            neural._guard(deadline, "XGBoost shared point round")
        losses = []
        for j, b in enumerate(boost):
            b.update(train[j], i)
            e = np.abs(b.predict(valid[j]) - vy[vm[:,j],j])
            losses.append(np.where(e <= 1., .5*e*e, e-.5).mean())
        loss = float(np.mean(losses))
        curve.append(loss)
        if loss < best:
            best, best_round = loss, i+1
        if i+1-best_round >= 40:
            break
    return [b[:best_round] for b in boost], best_round, curve


def _xgb_spread(x, log_abs, fit, stop, seed, rounds, deadline):
    if len(fit) == 0 or (stop is not None and not len(stop)):
        raise ValueError("A scale fit/stop subset has no observed target")
    train = xgb.DMatrix(x[fit], label=log_abs[fit], nthread=6)
    valid = None if stop is None else xgb.DMatrix(x[stop], nthread=6)
    b = xgb.Booster(_xgb_params(seed, "reg:squarederror"), [train] if valid is None else [train,valid])
    best, chosen = math.inf, 0
    for i in range(rounds):
        if i % 16 == 0:
            neural._guard(deadline, "XGBoost nested scale round")
        b.update(train, i)
        if valid is not None:
            log_sigma = b.predict(valid).astype(np.float64) + GAUSSIAN_LOG_ABS_CORRECTION
            error = np.maximum(np.exp(log_abs[stop])-1e-4, 0.)
            loss = float((log_sigma + .5*(error/np.exp(log_sigma))**2).mean())
            if loss < best:
                best, chosen = loss, i+1
            if i+1-chosen >= 40:
                break
    return b, chosen if valid is not None else rounds


class _PointTree:
    """Four native point boosters, shared by the two scale treatments."""

    def __init__(self, name, center, scale, points, best_step, spreads, threads=6):
        self.name, self.center, self.scale = name, np.asarray(center), np.asarray(scale)
        self.point, self.best_step, self.spread = points, int(best_step), spreads
        self.num_threads, self.diff = threads, name == "LGBM_DiffOnly"
        self.val = self.val_mu = self.val_sigma = None
        self.history = {}

    def _matrix(self, x):
        return xgb.DMatrix(x, nthread=self.num_threads) if self.name.startswith("XGB") else x

    def _raw(self, boosters, matrix, rounds=None):
        if self.name.startswith("XGB"):
            span = (0, rounds) if rounds else (0, 0)
            return np.column_stack([b.predict(matrix, iteration_range=span) for b in boosters])
        return np.column_stack([b.predict(matrix, num_iteration=rounds, num_threads=self.num_threads)
                                for b in boosters])

    def predict_point(self, part):
        if part is self.val:
            return self.val_mu
        return self._raw(self.point, self._matrix(part.tab(self.diff)), self.best_step)*self.scale+self.center

    def predict(self, part):
        if part is self.val:
            return self.val_mu, self.val_sigma
        return self.predict_batch(x_tab=part.tab(self.diff))

    def predict_batch(self, x_seq=None, static=None, x_tab=None):
        matrix = self._matrix(x_tab)
        mu = self._raw(self.point, matrix, self.best_step)*self.scale+self.center
        sigma = np.exp(self._raw(self.spread, matrix) + GAUSSIAN_LOG_ABS_CORRECTION)
        return mu, sigma


def _tree_fit(name, train, val, mode, seed, rounds, deadline):
    if name.startswith("LGBM"):
        prior = TreeFit(train, val, name == "LGBM_DiffOnly", mode, seed, rounds, deadline=deadline)
        model = _PointTree(name, prior.center, prior.scale, prior.point, prior.best_step, prior.spread)
        model.val, model.val_mu, model.val_sigma, model.history = val, prior.val_mu, prior.val_sigma, prior.history
        return model
    start = time.perf_counter()
    x, vx = train.tab(False), val.tab(False)
    y, vy, mask, vm = train.y, val.y, train.mask.astype(bool), val.mask.astype(bool)
    center, scale = masked_location_scale(y, mask)
    points, step, curve = _xgb_points(x, (y-center)/scale, mask, vx, (vy-center)/scale, vm, seed, rounds, deadline)
    model = _PointTree(name, center, scale, points, step, [])
    val_mu = model.predict_point(val)
    logs, oof = np.log(np.abs(vy-val_mu)+1e-4), np.full(vy.shape, np.nan)
    units = np.asarray(val.groups if mode == "group" else val.cell_ids)
    histories = []
    for j, (fit, stop, hold) in enumerate(cfg.make_val_oof_splits(val.cell_ids, val.groups, mode, seed)):
        n_rounds = []
        matrix = xgb.DMatrix(vx[hold], nthread=6)
        develop = np.sort(np.r_[fit, stop])
        for c in range(4):
            live, local_seed = vm[:, c], seed+j*4+c
            _, n = _xgb_spread(vx, logs[:,c], fit[live[fit]], stop[live[stop]], local_seed, rounds, deadline)
            refit, _ = _xgb_spread(vx, logs[:,c], develop[live[develop]], None, local_seed, n, deadline)
            oof[hold,c] = np.exp(refit.predict(matrix) + GAUSSIAN_LOG_ABS_CORRECTION)
            n_rounds.append(n)
        histories.append(dict(fit_units=np.unique(units[fit]).tolist(), stop_units=np.unique(units[stop]).tolist(),
                              hold_units=np.unique(units[hold]).tolist(), best_rounds=n_rounds))
    if not np.isfinite(oof).all() or (oof<=0).any():
        raise FloatingPointError("Incomplete or invalid XGB OOF scales")
    final = np.maximum(1, np.rint(np.mean([v["best_rounds"] for v in histories],axis=0)).astype(int))
    for c, n in enumerate(final):
        spread, _ = _xgb_spread(vx,logs[:,c],np.flatnonzero(vm[:,c]),None,seed+c,int(n),deadline)
        model.spread.append(spread)
    model.val, model.val_mu, model.val_sigma = val, val_mu, oof
    model.history = dict(point_best_iteration=step, val_huber=curve, scale_oof=histories,
                         scale_final_iterations=final.tolist(), n_jobs=6, scale_likelihood="Gaussian",
                         oof_unit=mode, n_oof=3, seconds=time.perf_counter()-start,
                         center=center.tolist(), scale=scale.tolist())
    return model


def _cpu_array(x):
    return x.detach().cpu().numpy().copy()


def _row_digest(train,val):
    digest = hashlib.sha256()
    for data in (train,val):
        for key in ("cell_ids","groups","first","width"):
            if key == "first" and not hasattr(data,key):
                continue
            values = np.asarray(getattr(data,key)).astype(str)
            digest.update(str(values.shape).encode())
            digest.update(values.tobytes())
    return digest.hexdigest()


class _TreeNeuralScale:
    def __init__(self, name, anchor, model, tab_mean, tab_std, y_std, device):
        self.name, self.anchor, self.model, self.device = name, anchor, model, torch.device(device)
        self.tab_mean, self.tab_std, self.y_std = [torch.as_tensor(a,device=self.device,dtype=torch.float32)
                                                  for a in (tab_mean,tab_std,y_std)]
        self.point, self.best_step, self.scale = anchor.point, anchor.best_step, anchor.scale
        self.val = self.val_sigma = None
        self.history = {}

    @torch.inference_mode()
    def predict(self, part):
        if part is self.val:
            return self.anchor.predict_point(part), self.val_sigma
        return self.predict_batch(x_tab=part.tab(False))

    @torch.inference_mode()
    def predict_batch(self, x_seq=None, static=None, x_tab=None):
        x = x_tab
        matrix = self.anchor._matrix(x)
        mu = self.anchor._raw(self.point, matrix, self.best_step)*self.scale+self.anchor.center
        sigma = np.empty((len(x),4), dtype=np.float32)
        for j in range(0,len(x),neural.BATCH):
            t = torch.as_tensor(x[j:j+neural.BATCH], device=self.device,dtype=torch.float32)
            s = self.model.scale_from_latent((t-self.tab_mean)/self.tab_std)
            sigma[j:j+len(s)] = (s*self.y_std).cpu().numpy()
        return mu, sigma


def _check_anchor(name, anchor, train, val, mode, seed):
    if not isinstance(anchor, _PointTree) or anchor.name != name.rsplit("_", 1)[0]:
        raise ValueError("The scale treatment needs this split's exact, already fitted LocalDiff point anchor")
    if (anchor.history.get("seed") != int(seed) or anchor.history.get("oof_unit") != mode or
            anchor.history.get("row_digest") != _row_digest(train,val)):
        raise ValueError("Frozen point fit does not match this seed, split and ordered rows")


def _tree_neural_scale(name, anchor, train, val, prepared, mode, seed, epochs, patience, deadline):
    _check_anchor(name, anchor, train, val, mode, seed)
    device = neural.DEVICE
    if prepared is None:
        tx = torch.as_tensor(train.tab(False),device=device,dtype=torch.float32)
        var, mean = torch.var_mean(tx,dim=0,unbiased=False)
        std = neural._nonconstant(var.sqrt())
        vx = (torch.as_tensor(val.tab(False),device=device,dtype=torch.float32)-mean)/std
    else:
        if prepared.train.part is not train or prepared.val.part is not val or prepared.diff_only:
            raise ValueError("Mismatched training or validation feature cache")
        mean, std, vx = prepared.tab_mean, prepared.tab_std, prepared.val.tab
    ys = torch.as_tensor(anchor.scale,device=device,dtype=torch.float32)
    yc = torch.as_tensor(anchor.center,device=device,dtype=torch.float32)
    mask = torch.as_tensor(val.mask,device=device,dtype=torch.bool)
    y = torch.as_tensor(val.y,device=device,dtype=torch.float32)
    rows = SimpleNamespace(part=val, mask=mask, y=torch.where(mask,(y-yc)/ys,0.))
    mu = (torch.as_tensor(anchor.predict_point(val),device=device,dtype=torch.float32)-yc)/ys
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        model = _TabScale().to(device)
        oof, folds, curve, chosen, steps = neural._fit_scale(
            model,rows,vx,mu,mode,seed,epochs,patience,.002,deadline)
    fit = _TreeNeuralScale(name,anchor,model,mean,std,ys,device)
    fit.val, fit.val_sigma = val, _cpu_array(oof*ys)
    fit.history = dict(point_reused=anchor.name, point_best_iteration=anchor.best_step, oof_unit=mode,
                       scale_oof=folds, n_oof=3, scale=curve, scale_best_epoch=chosen, scale_steps=steps,
                       scale_source="val_es only", scale_likelihood="Gaussian", scale_input="76 local tabular features",
                       parameters=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter()-started)
    return fit


def _log_scale(raw, base_s):
    return np.clip(np.asarray(raw, dtype=np.float64) + base_s, -6.9, 6.9)


def fisher_gaussian_nll(raw, residual, base_s):
    """Per-row Gaussian NLL, bounded gradient and expected Fisher curvature in log-SD."""
    s = _log_scale(raw, base_s)
    standardized_sq = (np.asarray(residual, dtype=np.float64) * np.exp(-s)) ** 2
    return s + .5 * standardized_sq, np.clip(1. - standardized_sq, -20., 20.), np.full_like(s, 2.)


def _fisher_spread(x, residual, fit, stop, seed, rounds, deadline, engine):
    if not len(fit) or (stop is not None and not len(stop)) or rounds < 1:
        raise ValueError("Fisher tree fit and stopping samples must contain observations")
    if not np.isfinite(residual[fit]).all() or (stop is not None and not np.isfinite(residual[stop]).all()):
        raise ValueError("Nonfinite observed standardized residual")
    rms_fit = np.sqrt(np.mean(np.square(residual[fit], dtype=np.float64)))
    base_s = float(np.clip(np.log(max(rms_fit, 1e-3)), -6.9, 6.9))

    def derivatives(raw, data):
        _, grad, hess = fisher_gaussian_nll(raw, data.get_label(), base_s)
        return grad, hess

    def metric(raw, data):
        loss, _, _ = fisher_gaussian_nll(raw, data.get_label(), base_s)
        return "gaussian_nll", float(loss.mean())

    if engine == "LGBM":
        params = tree_params(seed)
        params.update(objective="none", num_threads=params.pop("n_jobs"), boost_from_average=False)
        train = lgb.Dataset(x[fit], label=residual[fit], params=params).construct()
        if not any(train.feature_num_bin(j) for j in range(train.num_feature())):
            # A fold can have no admissible split with the frozen minimum leaf size.
            # Its exact fit-only RMS is the constant Gaussian maximum-likelihood scale.
            booster = lgb.Booster(params, train_set=train)
            booster.free_dataset()
            return booster, 1, base_s
        params["objective"] = derivatives
        valid = None if stop is None else [lgb.Dataset(x[stop], label=residual[stop], reference=train)]
        def check(env):
            if env.iteration % 16 == 0:
                neural._guard(deadline, "LightGBM Fisher scale round")
        callbacks = [check]
        if valid is not None:
            callbacks.append(lgb.early_stopping(40, first_metric_only=True, verbose=False))
        booster = lgb.train(params, train, num_boost_round=rounds, valid_sets=valid, callbacks=callbacks,
                            feval=lambda raw, data: (*metric(raw, data), False))
        chosen = booster.best_iteration if valid is not None else rounds
    else:
        params = _xgb_params(seed, "reg:squarederror")
        params["base_score"] = 0.  # All intercepts are explicit; the booster predicts only an offset.
        train = xgb.DMatrix(x[fit], label=residual[fit], nthread=6)
        valid = [] if stop is None else [(xgb.DMatrix(x[stop], label=residual[stop], nthread=6), "stop")]
        class CheckBudget(xgb.callback.TrainingCallback):
            def before_iteration(self, model, epoch, evals_log):
                if epoch % 16 == 0:
                    neural._guard(deadline, "XGBoost Fisher scale round")
                return False
        booster = xgb.train(params, train, num_boost_round=rounds, obj=derivatives, custom_metric=metric,
                            evals=valid, maximize=False, early_stopping_rounds=40 if valid else None,
                            verbose_eval=False, callbacks=[CheckBudget()])
        chosen = booster.best_iteration + 1 if valid else rounds
    return booster, int(chosen), base_s


class _TreeNLLScale:
    def __init__(self, name, anchor, spread, spread_init):
        self.name, self.anchor, self.spread = name, anchor, spread
        self.point, self.best_step, self.scale = anchor.point, anchor.best_step, anchor.scale
        self.spread_init = np.asarray(spread_init, dtype=np.float64)
        if len(spread) != 4 or self.spread_init.shape != (4,) or not np.isfinite(self.spread_init).all():
            raise ValueError("Four scale boosters and four finite explicit intercepts are required")
        self.val = self.val_sigma = None
        self.history = {}

    def predict(self, part):
        if part is self.val:
            return self.anchor.predict_point(part), self.val_sigma
        return self.predict_batch(x_tab=part.tab(False))

    def predict_batch(self, x_seq=None, static=None, x_tab=None):
        matrix = self.anchor._matrix(x_tab)
        mu = self.anchor._raw(self.point, matrix, self.best_step)*self.scale + self.anchor.center
        raw = self.anchor._raw(self.spread, matrix)
        return mu, self.scale * np.exp(_log_scale(raw, self.spread_init))


def _tree_nll_scale(name, anchor, train, val, mode, seed, rounds, deadline):
    _check_anchor(name, anchor, train, val, mode, seed)
    start = time.perf_counter()
    x = val.tab(False)
    residual = (val.y - anchor.predict_point(val)) / anchor.scale
    mask = np.asarray(val.mask, dtype=bool)
    oof = np.full(residual.shape, np.nan)
    history = []
    engine = name.split("_")[0]
    units = val.groups if mode == "group" else val.cell_ids
    for j, (fit, stop, held) in enumerate(cfg.make_val_oof_splits(val.cell_ids, val.groups, mode, seed)):
        develop = np.sort(np.r_[fit, stop])
        matrix = anchor._matrix(x[held])
        best_rounds, fit_init, refit_init = [], [], []
        for c in range(4):
            live = mask[:, c]
            fold_seed = seed + 4*j + c
            _, best, base = _fisher_spread(x, residual[:, c], fit[live[fit]], stop[live[stop]],
                                           fold_seed, rounds, deadline, engine)
            booster, _, refit_base = _fisher_spread(x, residual[:, c], develop[live[develop]], None,
                                                    fold_seed, best, deadline, engine)
            raw = anchor._raw([booster], matrix)[:, 0]
            oof[held,c] = anchor.scale[c] * np.exp(_log_scale(raw, refit_base))
            best_rounds.append(best)
            fit_init.append(base)
            refit_init.append(refit_base)
        history.append(dict(fit_units=np.unique(units[fit]).tolist(), stop_units=np.unique(units[stop]).tolist(),
                            hold_units=np.unique(units[held]).tolist(), best_rounds=best_rounds,
                            fit_spread_init=fit_init, refit_spread_init=refit_init))
    if not np.isfinite(oof).all() or (oof <= 0).any():
        raise FloatingPointError("Incomplete Fisher-tree OOF scales")
    final_rounds = np.maximum(1, np.rint(np.mean([v["best_rounds"] for v in history],axis=0)).astype(int))
    spread, bases = [], []
    for c, n in enumerate(final_rounds):
        booster, _, base = _fisher_spread(x, residual[:,c], np.flatnonzero(mask[:,c]), None,
                                         seed+c, int(n), deadline, engine)
        spread.append(booster)
        bases.append(base)
    result = _TreeNLLScale(name, anchor, spread, bases)
    result.val, result.val_sigma = val, oof
    result.history = dict(point_reused=anchor.name, point_best_iteration=anchor.best_step, seed=int(seed),
                          row_digest=anchor.history["row_digest"], oof_unit=mode, n_oof=3, scale_oof=history,
                          scale_final_iterations=final_rounds.tolist(), spread_init=bases, n_jobs=6,
                          scale_source="val_es only", scale_likelihood="Gaussian", fisher_hessian=2.,
                          standardized_log_scale_bounds=[-6.9,6.9], gradient_bounds=[-20.,20.],
                          scale=anchor.scale.tolist(), seconds=time.perf_counter()-start)
    return result


def fit_stage4(name, train, val, prepared=None, *, mode, seed, epochs=100, patience=18,
               tree_rounds=1200, anchor=None, deadline=None, scale_epochs=60, scale_patience=10):
    if name not in MODELS:
        raise ValueError(f"Unknown Stage 4 model {name!r}")
    if name.endswith("_NeuralScale"):
        return _tree_neural_scale(name,anchor,train,val,prepared,mode,seed,scale_epochs,scale_patience,deadline)
    if name.endswith("_NLLTreeScale"):
        return _tree_nll_scale(name,anchor,train,val,mode,seed,tree_rounds,deadline)
    if name not in NEURAL:
        fit = _tree_fit(name,train,val,mode,seed,tree_rounds,deadline)
        fit.history.update(seed=int(seed),row_digest=_row_digest(train,val))
        return fit
    if prepared is None or prepared.train.part is not train or prepared.val.part is not val or prepared.diff_only:
        raise ValueError("A shared LocalDiff cache for this train/validation pair is required")
    fit = neural.fit_neural(name,prepared,seed=seed,mode=mode,max_epochs=epochs,patience=patience,
                            scale_epochs=scale_epochs,scale_patience=scale_patience,deadline=deadline,
                            model_factory=lambda:make_model(name))
    fit.name = name
    return fit


def _cpu_weights(module):
    return {k: v.detach().cpu().clone() for k,v in module.state_dict().items()}


def _dump_booster(name, booster, n=None):
    if name.startswith("XGB"):
        return bytes(booster.save_raw(raw_format="ubj"))
    return booster.model_to_string(num_iteration=n)


def _load_booster(name, data, num_threads):
    if name.startswith("XGB"):
        booster = xgb.Booster(model_file=bytearray(data))
        booster.set_param({"nthread":num_threads})
        return booster
    return lgb.Booster(model_str=data)


def _tree_payload(fit, point_only=False):
    return dict(kind="tree", name=fit.name, history=fit.history, center=fit.center, scale=fit.scale,
                best_step=fit.best_step, point=[_dump_booster(fit.name,b,fit.best_step) for b in fit.point],
                spread=[] if point_only else [_dump_booster(fit.name,b) for b in fit.spread])


def export_stage4(fit):
    """Portable inference state. No cache, training rows or optimizer are serialized."""
    if isinstance(fit,_PointTree):
        return _tree_payload(fit)
    if isinstance(fit,_TreeNLLScale):
        return dict(kind="tree_nll_scale", name=fit.name, history=fit.history,
                    anchor=_tree_payload(fit.anchor,point_only=True), spread_init=fit.spread_init.copy(),
                    spread=[_dump_booster(fit.name,b) for b in fit.spread])
    if isinstance(fit,_TreeNeuralScale):
        return dict(kind="tree_neural_scale",name=fit.name, history=fit.history,
                    anchor=_tree_payload(fit.anchor,point_only=True), model=_cpu_weights(fit.model),
                    tab_mean=_cpu_array(fit.tab_mean),tab_std=_cpu_array(fit.tab_std),y_std=_cpu_array(fit.y_std))
    p = fit.prepared
    norms = {key:_cpu_array(getattr(p,key)) for key in
             ("tab_mean","tab_std","x_mean","x_std","static_mean","static_std","y_mean","y_std")}
    return dict(kind="neural", name=fit.name, model=_cpu_weights(fit.model), norms=norms, history=fit.history)


class _FrozenNeural:
    def __init__(self, state, device):
        self.name, self.history, self.device = state["name"], state["history"], torch.device(device)
        self.model = make_model(self.name).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.requires_grad_(False).eval()
        self.norms = {k:torch.as_tensor(v,device=self.device) for k,v in state["norms"].items()}

    @torch.inference_mode()
    def predict_batch(self, x_seq=None, static=None, x_tab=None):
        n = self.norms
        def tensor(x):
            return torch.as_tensor(x,dtype=torch.float32,device=self.device)
        if getattr(self.model,"tabular",False):
            z = self.model.encode_tab((tensor(x_tab)-n["tab_mean"])/n["tab_std"])
        else:
            x = (tensor(x_seq)-n["x_mean"])/n["x_std"]
            meta = (tensor(static)-n["static_mean"])/n["static_std"]
            z = self.model.encode(x,meta)
        mu = self.model.point_from_latent(z)*n["y_std"]+n["y_mean"]
        sigma = self.model.scale_from_latent(z)*n["y_std"]
        return mu.cpu().numpy(), sigma.cpu().numpy()

    def predict(self, part):
        widths = np.asarray(part.width)
        mu = np.empty((len(widths),4),dtype=np.float32)
        sigma = np.empty_like(mu)
        tabular = getattr(self.model,"tabular",False)
        tab = part.tab(False) if tabular else None
        for w in np.unique(widths):
            for ix in neural._chunks(np.flatnonzero(widths == w)):
                if tabular:
                    mu[ix], sigma[ix] = self.predict_batch(x_tab=tab[ix])
                else:
                    mu[ix], sigma[ix] = self.predict_batch(part.sequence(ix,False),part.static[ix])
        return mu,sigma


def restore_stage4(state, device="cpu", num_threads=1):
    """Restore a deployable predictor; returned scales use the final all-val head."""
    if num_threads < 1:
        raise ValueError("num_threads must be positive")
    if torch.device(device).type == "cpu":
        torch.set_num_threads(num_threads)
    name, kind = state["name"], state["kind"]
    if kind == "neural":
        return _FrozenNeural(state,device)
    if kind == "tree_nll_scale":
        parent = restore_stage4(state["anchor"],device=device,num_threads=num_threads)
        fit = _TreeNLLScale(name,parent,[_load_booster(name,b,num_threads) for b in state["spread"]],
                            state["spread_init"])
    elif kind == "tree_neural_scale":
        parent = restore_stage4(state["anchor"],device=device,num_threads=num_threads)
        model = _TabScale().to(device)
        model.load_state_dict(state["model"])
        model.requires_grad_(False).eval()
        fit = _TreeNeuralScale(name,parent,model,state["tab_mean"],state["tab_std"],state["y_std"],device)
    elif kind == "tree":
        fit = _PointTree(name,state["center"],state["scale"],[_load_booster(name,b,num_threads) for b in state["point"]],
                         state["best_step"],[_load_booster(name,b,num_threads) for b in state["spread"]],num_threads)
    else:
        raise ValueError(f"Unknown prediction-state kind {kind}")
    fit.history = state["history"]
    return fit
