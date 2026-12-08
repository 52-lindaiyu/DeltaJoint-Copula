"""Prespecified Stage 4 contrasts on intact deployment units.

Each seed/fold first reconstructs the published panel statistic from additive
unit sums. Resampling keeps all windows and all seed appearances of a unit
together. Unit membership is disjoint across held-out folds.
"""
from . import hw_guard
from .showdown_metrics import _aggregate_panels, _mean_field, _mean_region, _number, _numbers, holm_adjust

from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t


GLOBAL = "Copula_Global"
GDN = "GatedDeltaNet_LocalDiff"
LGB = "LGBM_LocalDiff"
XGB = "XGB_LocalDiff"
SCALE = "_NeuralScale"
NLL = "_NLLTreeScale"
WEIGHTED = "Copula_UnitWeighted"
PRIMARY = "primary_prespecified"
EXPLORATORY = "post_audit_exploratory"
SENSITIVITY = "fold_sensitivity_nb"
SUBSET_LABELS = {"all_folds": "All five folds (overlapping sensitivity)",
                 "confirmatory_folds_234": "Phase-0/0.5-Held-Out Verification Folds (Folds 2–4, post-remediation verification)"}
N4, RUL, DELTA, ES, W90, WIDTH = ("Norm4_RMSE","RUL_MAE_cycles","dSOH_50_RMSE",
                                   "Energy_Score","Joint_Winkler90","Geo_MPIW90")


def prespecified():
    """The locked v2 registry. A positive reference-minus-candidate effect favors the candidate."""
    plan = []
    def add(family, model, ref, metrics, method=GLOBAL, refmethod=GLOBAL):
        test = "NB_corrected_t" if family == SENSITIVITY else "cluster_bootstrap"
        for metric in metrics:
            plan.append(((model,metric,method),(ref,metric,refmethod),test,family))
    for model in (LGB,LGB+SCALE,XGB+SCALE,GDN):
        for control in ("Bonferroni","GaussianEllipsoid","RobustEllipsoid"):
            add(PRIMARY,model,model,(W90,),refmethod=control)
            add(SENSITIVITY,model,model,(W90,WIDTH),refmethod=control)
        for control in (GLOBAL,"Bonferroni","RobustEllipsoid"):
            add(EXPLORATORY,model,model,(W90,),method=WEIGHTED,refmethod=control)
    for tree in (LGB,XGB):
        for candidate,reference in ((tree+NLL,tree),(tree+SCALE,tree+NLL),(tree+SCALE,tree)):
            add(PRIMARY,candidate,reference,(ES,W90))
            add(EXPLORATORY,candidate,reference,(W90,),method=WEIGHTED,refmethod=WEIGHTED)
    mlp,gru,transformer = "ResMLP_LocalDiff","BiGRU_LocalDiff","Transformer_LocalDiff"
    add(PRIMARY,LGB,"LGBM_DiffOnly",(N4,RUL))
    add(PRIMARY,GDN,mlp,(N4,DELTA,ES,W90))
    for model in (GDN,gru):
        add(PRIMARY,LGB,model,(N4,DELTA))
    add(EXPLORATORY,gru,mlp,(N4,RUL,DELTA,ES,W90))
    add(EXPLORATORY,GDN,mlp,(RUL,))
    for model in (gru,transformer,XGB):
        add(EXPLORATORY,GDN,model,(N4,DELTA))
    add(EXPLORATORY,LGB,transformer,(N4,DELTA))
    return plan


def corrected_fold_test(differences, ratio=0.25):
    """Nadeau–Bengio approximation on seed-averaged fold effects, df=k-1."""
    d = np.asarray(differences,dtype=float)
    k = len(d)
    out = dict(n_folds=k,df=k-1,test_train_ratio=ratio,fold_effects=[_number(x) for x in d],
               gain_reference_minus_candidate=None,t=None,p_raw=None,p_raw_two_sided=None,ci95_gain=None)
    if k < 2 or not np.isfinite(d).all():
        return out
    effect = float(d.mean())
    se = float(np.sqrt((1/k+ratio)*np.var(d,ddof=1)))
    out["gain_reference_minus_candidate"] = effect
    if se == 0:
        if effect == 0:
            out.update(t=0.,p_raw=1.,p_raw_two_sided=1.,ci95_gain=[0.,0.])
        return out
    statistic = effect/se
    half = float(student_t.ppf(.975,k-1))*se
    out.update(t=statistic,p_raw=float(student_t.sf(statistic,k-1)),
               p_raw_two_sided=float(2*student_t.sf(abs(statistic),k-1)),
               ci95_gain=[effect-half,effect+half])
    return out


def _published(panel,key):
    _, metric, method = key
    if metric in (N4,RUL):
        value = panel["point"][metric]
    elif metric == DELTA:
        value = panel["point"]["RMSE_pp"][2]
    elif metric == ES:
        value = panel["probability"][metric]
    else:
        value = panel["regions"][method]["overall"][metric]
    return np.nan if value is None else float(value)


def _pack(records, panel, keys, units):
    """One repeat, common denominators first; avoid zero times infinity in BLAS."""
    first = next(iter(records.values()))
    ref = first["cell_losses"][panel]
    names = sorted(ref)
    pos = np.asarray([units[u] for u in names])
    denominators = np.array([[*ref[u]["n"],ref[u]["es_n"]] for u in names])
    pieces = [denominators]
    for run in records.values():
        raw = run["cell_losses"][panel]
        if set(raw) != set(names) or not np.array_equal(denominators,[[*raw[u]["n"],raw[u]["es_n"]] for u in names]):
            raise ValueError("Paired models differ in observed targets or evaluation units")
        ids, ref_ids = run.get("window_identity"), first.get("window_identity")
        if ids is not None and ref_ids is not None and ids != ref_ids:
            raise ValueError("Paired models do not share evaluation windows")
    layout = []
    col = 5
    for model,metric,method in keys:
        run = records[model]
        raw = [run["cell_losses"][panel][u] for u in names]
        if metric == N4:
            feature = [v["sse_z"] for v in raw]
        elif metric == DELTA:
            sd = run["report"]["train_scale"][2]
            feature = [[v["sse_z"][2]*(100*sd)**2] for v in raw]
        elif metric == RUL:
            feature = [[v["rul_abs_sum"]] for v in raw]
        elif metric == ES:
            feature = [[v["es_sum"]] for v in raw]
        elif metric == W90:
            feature = [[*v["winkler"][method]["finite_sum"],sum(v["winkler"][method]["inf_count"])] for v in raw]
        else:
            raise ValueError(metric)
        block = np.asarray(feature,dtype=float)
        if not np.isfinite(block).all():
            raise ValueError("Non-finite sufficient statistics must be recorded as explicit counts")
        pieces.append(block)
        layout.append((metric,slice(col,col+block.shape[1])))
        col += block.shape[1]
    matrix = np.zeros((len(units),col))
    matrix[pos] = np.column_stack(pieces)
    return matrix,layout


def _metrics(sums, layout):
    result = np.empty((len(sums),len(layout)))
    counts = sums[:,:4]
    with np.errstate(divide="ignore",invalid="ignore"):
        for j,(metric,cols) in enumerate(layout):
            v = sums[:,cols]
            if metric == W90:
                result[:,j] = np.where(v[:,4] > 0,np.nan,np.mean(v[:,:4]/counts,axis=1))
            elif metric == N4:
                result[:,j] = np.sqrt(np.mean(v/counts,axis=1))
            elif metric == DELTA:
                result[:,j] = np.sqrt(v[:,0]/counts[:,2])
            elif metric == RUL:
                result[:,j] = v[:,0]/counts[:,3]
            else:
                result[:,j] = v[:,0]/sums[:,4]
    return result


def _fold_draws(seed_runs, panel, keys, b, rng):
    all_names = set()
    memberships = []
    for records in seed_runs:
        member = set(next(iter(records.values()))["cell_losses"][panel])
        all_names.update(member)
        memberships.append(member)
    units = {u:i for i,u in enumerate(sorted(all_names))}
    strata = defaultdict(list)
    for u,i in units.items():
        strata[tuple(u in members for members in memberships)].append(i)
    packed = [_pack(records,panel,keys,units) for records in seed_runs]
    base = np.mean([_metrics(m.sum(axis=0,keepdims=True),layout)[0] for m,layout in packed],axis=0)
    draws = np.empty((b,len(keys)))
    for i in range(0,b,256):
        hw_guard.GLOBAL_HW_GUARD.check("stage4_paired_bootstrap")
        n = min(b-i,256)
        w = np.zeros((n,len(units)))
        for ids in strata.values():
            k = len(ids)
            w[:,ids] = rng.multinomial(k,np.full(k,1/k),size=n)
        draws[i:i+n] = np.mean([_metrics(w@m,layout) for m,layout in packed],axis=0)
    expected = np.mean([[_published(run[k[0]]["report"]["panels"][panel],k) for k in keys]
                        for run in seed_runs],axis=0)
    np.testing.assert_allclose(base,expected,rtol=1e-8,atol=1e-10,equal_nan=True,
                               err_msg="Cluster sufficient statistics disagree with the panel metric")
    return base,draws,set(units)


def _test_block(runs, regime, panel, role, b, seed):
    plan = prespecified()
    keys = sorted({k for a,c,kind,_ in plan if kind=="cluster_bootstrap" for k in (a,c)})
    positions = {k:i for i,k in enumerate(keys)}
    cohorts = defaultdict(dict)
    for r in runs:
        record = cohorts[(int(r["fold"]),int(r["seed"]))]
        if r["model"] in record:
            raise ValueError("Duplicate model / fold / seed")
        record[r["model"]] = r
    folds = sorted({f for f,_ in cohorts})
    seeds = sorted({s for _,s in cohorts})
    if folds != list(range(5)):
        raise ValueError("Stage 4 inference requires all five internal folds")
    central, samples, all_units, measured = {},{},{},{}
    for f in folds:
        by_seed = [cohorts[(f,s)] for s in seeds]
        rng = np.random.default_rng(np.random.SeedSequence([seed,f]))
        central[f],samples[f],all_units[f] = _fold_draws(by_seed,panel,keys,b,rng)
        if any(all_units[f] & u for earlier,u in all_units.items() if earlier < f):
            raise ValueError("Independent test unit appears in multiple held-out folds")
        for a,c,kind,_ in plan:
            if kind == "NB_corrected_t":
                for k in (a,c):
                    measured[f,k] = np.mean([_published(r[k[0]]["report"]["panels"][panel],k) for r in by_seed])
    tests = []
    for subset, selected in (("all_folds",folds),("confirmatory_folds_234",[2,3,4])):
        base = np.mean([central[f] for f in selected],axis=0)
        draw = np.mean([samples[f] for f in selected],axis=0)
        for a,c,kind,family in plan:
            result = dict(subset=subset,regime=regime,panel=panel,panel_role=role,
                          subset_label=SUBSET_LABELS[subset],family=family,holm_family=family,
                          candidate=a[0],reference=c[0],metric=a[1],candidate_method=a[2],
                          reference_method=c[2],test=kind,
                          n_independent_units=sum(len(all_units[f]) for f in selected),n_seeds=len(seeds))
            if kind=="NB_corrected_t":
                ca=np.array([measured[f,a] for f in selected])
                re=np.array([measured[f,c] for f in selected])
                result.update(corrected_fold_test(re-ca))
                result.update(candidate_loss=_number(ca.mean()),reference_loss=_number(re.mean()))
            else:
                ja,jc = positions[a],positions[c]
                gain = base[jc]-base[ja]
                diff = draw[:,jc]-draw[:,ja]
                good = np.isfinite(diff)
                p=two=ci=None
                if np.isfinite(gain) and good.all():
                    centered = diff-gain
                    tol=16*np.finfo(float).eps*max(1.,abs(base[ja]),abs(base[jc]))
                    p=float((1+np.sum(centered >= gain-tol))/(b+1))
                    two=float((1+np.sum(np.abs(centered) >= abs(gain)-tol))/(b+1))
                    ci=np.quantile(diff,[.025,.975]).tolist()
                result.update(candidate_loss=_number(base[ja]),reference_loss=_number(base[jc]),
                              gain_reference_minus_candidate=_number(gain),p_raw=p,p_raw_two_sided=two,
                              ci95_gain=ci,n_boot=b,n_folds=len(selected),undefined_draws=int((~good).sum()))
            tests.append(result)
    return tests


def _aggregate(runs,panel):
    result=_aggregate_panels(runs,panel)
    widths={}
    for w in ("5","10","15","20"):
        entries=[r["report"]["panels"][panel]["by_width"][w] for r in runs]
        live=[x for x in entries if x["n_rows"]]
        widths[w]=dict(n_repeats_present=len(live),n_rows=sum(x["n_rows"] for x in live),
                       point=None,Copula_Global=None)
        if live:
            point=[x["point"] for x in live]
            fields=("MAE_native","RMSE_native","MAE_pp","RMSE_pp","Norm4_RMSE",
                    "RUL_MAE_cycles","RUL_RMSE_cycles")
            widths[w]["point"]={k:_mean_field(point,k) for k in fields}
            widths[w]["Copula_Global"]=_mean_region([x["Copula_Global"] for x in live])
    result["by_width"]=widths
    return result


def _seed_sd(runs, panel):
    """Within each seed first average over the same held-out labs with equal weight."""
    by_seed = defaultdict(list)
    for r in runs:
        by_seed[int(r["seed"])].append(r)
    seeds = sorted(by_seed)
    lab_folds = sorted(r["fold"] for r in by_seed[seeds[0]])
    if len(set(lab_folds)) != len(lab_folds) or any(
            sorted(r["fold"] for r in by_seed[s]) != lab_folds for s in seeds):
        raise ValueError("LOLO dispersion requires one result per seed and the same held-out laboratories")
    means = [_aggregate(by_seed[s],panel) for s in seeds]

    def dispersion(rows, fields):
        result = {}
        for k in fields:
            values = np.asarray([r[k] for r in rows],dtype=np.float64)
            s = values.std(axis=0,ddof=1) if len(values)>1 else np.full(values.shape[1:],np.nan)
            result[k] = _number(s) if s.ndim == 0 else _numbers(s)
        return result

    region_fields = ("Joint_PICP90","Observed_Joint_PICP90","Marginal_PICP90",
                     "Geo_MPIW90","Joint_Winkler90","inf_rate","observed_inf_rate","mean_width_train_sd")
    result = dict(n_seeds=len(seeds),seed_ids=seeds,n_held_out_labs=len(lab_folds),ddof=1)
    for section in ("point","probability"):
        result[section] = dispersion([v[section] for v in means],means[0][section])
    result["regions"] = {method: {"overall":dispersion(
        [v["regions"][method]["overall"] for v in means],region_fields)} for method in means[0]["regions"]}
    result["by_width"] = {}
    for w in means[0]["by_width"]:
        entries = [v["by_width"][w] for v in means]
        # Seed means must span the same laboratories; do not drop a laboratory
        # selectively when one seed has no support at this width.
        if any(v["n_repeats_present"] != len(lab_folds) for v in entries):
            result["by_width"][w] = None
        else:
            result["by_width"][w] = dict(point=dispersion([e["point"] for e in entries],entries[0]["point"]),
                Copula_Global=dispersion([e["Copula_Global"] for e in entries],region_fields))
    return result


def summarize_stage4(runs,n_boot=10000,seed=2026):
    if n_boot<1 or not runs:
        raise ValueError("Positive bootstrap size and completed runs required")
    aggregate={"all_folds":{},"confirmatory_folds_234":{}}
    by_mode=defaultdict(list)
    for r in runs:
        by_mode[r["split_mode"]].append(r)
    tests=[]
    for mode,records in by_mode.items():
        if mode not in {"cv","group","lolo"}:
            raise ValueError(f"Unknown mode {mode}")
        models=sorted({r["model"] for r in records})
        for subset,result in aggregate.items():
            if subset!="all_folds" and mode=="lolo":
                continue
            chosen=[r for r in records if subset=="all_folds" or r["fold"] in (2,3,4)]
            result[mode]={}
            for m in models:
                arm=[r for r in chosen if r["model"]==m]
                panels=arm[0]["report"]["panels"]
                result[mode][m]={}
                for p in panels:
                    if p.startswith("external/"):
                        if subset=="all_folds" and mode=="cv":
                            result.setdefault("external",{}).setdefault(m,{})[p.split("/",1)[1]]=_aggregate(arm,p)
                    else:
                        result[mode][m][p]=_aggregate(arm,p)
                        if mode=="lolo":
                            result[mode][m][p]["seed_sd"] = _seed_sd(arm,p)
                            groups=defaultdict(list)
                            for r in arm:
                                labs=list(r["report"]["panels"][p]["regions"][GLOBAL]["by_lab"])
                                if len(labs)!=1:
                                    raise ValueError("A LOLO fit must test exactly one laboratory")
                                groups[labs[0]].append(r)
                            for lab,rs in groups.items():
                                result[mode][m][lab+"/"+p]=_aggregate(rs,p)
                                result[mode][m][lab+"/"+p]["seed_sd"] = _seed_sd(rs,p)
        if mode in {"cv","group"}:
            primary="outer_cell" if mode=="cv" else "outer_group"
            for role,panel in (("primary",primary),("secondary","all_windows")):
                tests.extend(_test_block(records,mode,panel,role,n_boot,seed))
    families=defaultdict(list)
    for t in tests:
        families[(t["subset"],t["panel_role"],t["family"])].append(t)
    for family in families.values():
        for col,new in (("p_raw","p_holm"),("p_raw_two_sided","p_holm_two_sided")):
            for record,adjusted in zip(family,holm_adjust([t[col] for t in family])):
                record[new]=adjusted
                record["holm_family_size"]=len(family)
    return dict(aggregate=aggregate,tests=tests,n_boot=n_boot,bootstrap_seed=seed,subset_labels=SUBSET_LABELS,
                families={"/".join(key):len(v) for key,v in families.items()},
                methodology="Folds 2–4 were held out in Phase 0/0.5 and are post-remediation verification. All five folds are overlapping sensitivity. Holm adjusts each of three disjoint families per subset and primary/secondary panel, pooling CV and group. Each family has separate one- and two-sided adjustments. Nulls retain family slots. Bootstrap samples independent units, paired across models and seeds within each fold. NB uses seed-averaged folds, df=k-1 and approximate test/train ratio .25. dSOH_50_RMSE is in percentage points. LOLO and external are descriptive. Repeated external cells are not independent new observations.")
