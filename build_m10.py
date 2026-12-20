"""Generate M10 clinical signal dynamics and route-calibrated survival notebook.

M10 keeps the audited M06/M08.1 feature factories and adds fold-safe signal
descriptors, landmark information accumulation, route-centred corrections,
constrained classical ensembles and a locked promotion gate.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE = ROOT / "notebooks" / "NOVARTIS_M081_DOMAIN_AWARE_RESIDUAL_SURVIVAL_MASTER.ipynb"
if not BASE.is_file():
    raise FileNotFoundError("Build M08.1 before M10.")

source_nb = json.loads(BASE.read_text())
# Retain data loading, M06 reconstruction, compact features, routes and fold-local
# model primitives. Replace every M08.1 experiment/output cell after cell 30.
cells = copy.deepcopy(source_nb["cells"][:31])


def joined(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m10-{i:03d}"
    text = joined(cell.get("source"))
    text = text.replace("Novartis M08.1 — Domain-aware residual survival master",
                        "Novartis M10 — Clinical signal dynamics and route-calibrated survival master")
    text = text.replace("NOVARTIS_M081_", "NOVARTIS_M10_")
    text = text.replace("m081_cache", "m10_cache")
    text = text.replace("M081_VERSION='1.0.0'", "M10_SHARED_VERSION='1.0.0'")
    text = text.replace("M081_VERSION", "M10_SHARED_VERSION")
    text = text.replace(
        "DEV_SEEDS=(107,) if SMOKE else ((107,509) if FAST else (107,509,907))\n"
        "SELECT_SEEDS=(811,) if SMOKE else ((811,1601) if FAST else (811,1601,4093))\n"
        "LOCKED_SEEDS=(2027,) if SMOKE else ((2027,3253) if FAST else (2027,3253,7919,10009,12011))",
        "DEV_SEEDS=(31013,) if SMOKE else ((31013,37003) if FAST else (31013,37003,43003))\n"
        "SELECT_SEEDS=(47017,) if SMOKE else ((47017,53003) if FAST else (47017,53003,59009))\n"
        "LOCKED_SEEDS=(61001,) if SMOKE else ((61001,67003) if FAST else (61001,67003,71011,73009,79001))",
    )
    text = text.replace("compact_features_", "m10_compact_features_")
    set_source(cell, text)

set_source(cells[0], r'''
# Novartis M10 — Clinical signal dynamics and route-calibrated survival master

M10 tests one evidence-driven hypothesis:

> Can clinically constrained processing of sparse, irregular Day-99 trajectories add
> stable ranking information to M08.1 without shifting availability routes out of scale?

It preserves the exact M06 reference and reconstructs the M08.1 E5 anchor inside every
fold.  The new branch extracts levels, recency, robust trends, volatility, exponentially
weighted state, clinical transitions and conditional change points from ECOG, QoL,
vital-sign and ECG records.  Day 0/30/60/99 landmark models show when information enters.

Every challenger is a small classical survival model.  Its prediction is converted to a
route-centred residual against M08.1, robustly scaled, clipped and assigned a small frozen
weight.  Development screens representations, selection freezes a primary/runner and
locked seeds only promote or reject.  Trial patients retain the conservative M06 head.

This is predictive research, not a treatment-effect or clinical-decision model.
''')

set_source(cells[2], r'''
# Setup only. Kaggle/Colab normally has most packages. If installation changes binary
# packages, RESTART the kernel and run again from the first cell.
# %pip install -q --upgrade "scikit-learn>=1.9,<1.10" "scikit-survival>=0.28,<0.29"
# %pip install -q "catboost>=1.2" "xgboost>=2.0" "lifelines>=0.30" "seaborn>=0.13"
''')


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m10-{len(cells)+1:03d}",
                  "metadata": {}, "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m10-{len(cells)+1:03d}",
                  "execution_count": None, "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 11 · Signal-processing contract

These tables are irregular clinical observations, not dense sensor waveforms.  M10 never
daily-interpolates two measurements into a pseudo-series and does not use FFT/wavelets.
Each descriptor declares the number of real observations needed.  Missingness remains
explicit.  A positive adverse delta always means deterioration when clinical direction is
known; ambiguous vital signs remain unsigned.
''')

code(r'''
from scipy.stats import theilslopes

M10_VERSION='1.0.0'
LANDMARKS=(0,30,60,99)
EWMA_TAU=(14.,30.)
CORRECTION_WEIGHTS=[.05] if SMOKE else [.025,.05,.10,.15]
SIGNAL_SPECS={
    'ecog':('ECOG','ECOGDAY','ECOG',1.),
    'hr':('VS','VSTESTDAY','HRTRATE',0.),
    'sysbp':('VS','VSTESTDAY','SYSBP',0.),
    'diabp':('VS','VSTESTDAY','DIABP',0.),
    'weight':('VS','VSTESTDAY','WEIGHT',-1.),
    'qtcf':('ECG','ECGDAY','QTCFTIME',1.),
    'ecg_hr':('ECG','ECGDAY','EGHEARTRAT',0.),
    'qol_global':('QS1','QSDAY','SCORE1',-1.),
    'qol_function':('QS1','QSDAY','SCORE2',-1.),
    'qol_symptom':('QS1','QSDAY','SCORE3',1.),
    'br_symptom':('QS2','QSDAY','SCORE4',1.),
    'br_function':('QS2','QSDAY','SCORE5',-1.),
}
print('Signal variables:',len(SIGNAL_SPECS),'| landmarks:',LANDMARKS,'| correction weights:',CORRECTION_WEIGHTS)
''')

md('''
## 12 · Irregular signal feature factory

The factory keeps one robust median per patient/day and returns four families:

- `signal_level`: observed level, landmark state, recency and coverage;
- `signal_dynamic`: adverse change, robust slope, AUC, volatility and EWMA;
- `signal_transition`: worsening/recovery and state persistence;
- `signal_change`: a one-change-point descriptor, only with at least five real days.

All calculations are patient-local and outcome-free.  Fold-local preprocessing is still
applied later before a model sees these columns.
''')

code(r'''
def _last_at(day,value,cut):
    keep=day<=cut
    return float(value[np.flatnonzero(keep)[-1]]) if keep.any() else np.nan

def _slope(day,value):
    if len(day)<2 or np.ptp(day)<=0:return np.nan
    try:return float(theilslopes(value,day)[0])
    except Exception:return float(np.polyfit(day,value,1)[0])

def _signal_rows(frame,index,day_col,value_col,prefix,direction):
    if value_col not in frame:
        return pd.DataFrame(index=index),{}
    d=frame[['USUBJID',day_col,value_col]].copy()
    d[day_col]=num(d[day_col]); d[value_col]=num(d[value_col])
    d=(d.dropna().groupby(['USUBJID',day_col],as_index=False)[value_col].median()
         .sort_values(['USUBJID',day_col]))
    rows={}; families={}
    for uid,g in d.groupby('USUBJID'):
        day=g[day_col].to_numpy(float); value=g[value_col].to_numpy(float); n=len(value)
        base=_last_at(day,value,0); latest=value[-1]; diff=np.diff(value); gap=np.diff(day)
        row={
          f'{prefix}__n':float(n),f'{prefix}__span':float(day[-1]-day[0]),
          f'{prefix}__first_day':float(day[0]),f'{prefix}__last_day':float(day[-1]),
          f'{prefix}__days_since_last':float(99-day[-1]),f'{prefix}__baseline':base,
          f'{prefix}__latest':float(latest),f'{prefix}__min':float(np.min(value)),
          f'{prefix}__max':float(np.max(value)),f'{prefix}__median':float(np.median(value)),
        }
        for cut in LANDMARKS: row[f'{prefix}__l{cut}']=_last_at(day,value,cut)
        for name in list(row): families[name]='signal_level'
        adverse=(direction*(latest-base)) if direction and np.isfinite(base) else np.nan
        auc=float(np.trapezoid(value,day)/(day[-1]-day[0])) if n>=2 and day[-1]>day[0] else np.nan
        early=day<=42; late=day>=43
        dynamic={
          f'{prefix}__delta':float(latest-base) if np.isfinite(base) else np.nan,
          f'{prefix}__adverse_delta':adverse,f'{prefix}__slope':_slope(day,value),
          f'{prefix}__early_slope':_slope(day[early],value[early]),
          f'{prefix}__late_slope':_slope(day[late],value[late]),
          f'{prefix}__auc':auc,f'{prefix}__sd':float(np.std(value,ddof=1)) if n>=2 else np.nan,
          f'{prefix}__mad':float(np.median(np.abs(value-np.median(value)))) if n>=2 else np.nan,
          f'{prefix}__mean_abs_step':float(np.mean(np.abs(diff))) if n>=2 else np.nan,
          f'{prefix}__max_abs_step':float(np.max(np.abs(diff))) if n>=2 else np.nan,
          f'{prefix}__direction_changes':float(np.sum(np.sign(diff[1:])!=np.sign(diff[:-1]))) if n>=3 else np.nan,
        }
        for tau in EWMA_TAU:
            weight=np.exp(-(99-day)/tau); dynamic[f'{prefix}__ewma{int(tau)}']=float(np.sum(weight*value)/np.sum(weight))
        dynamic[f'{prefix}__recent_minus_long']=dynamic[f'{prefix}__ewma14']-dynamic[f'{prefix}__ewma30']
        row.update(dynamic); families.update({name:'signal_dynamic' for name in dynamic})
        if direction and n>=2:
            signed=direction*diff
            transition={f'{prefix}__adverse_steps':float(np.sum(signed>0)),
                        f'{prefix}__recovery_steps':float(np.sum(signed<0)),
                        f'{prefix}__last_step_adverse':float(signed[-1]>0),
                        f'{prefix}__persistent_adverse':float(np.sum((direction*(value-base))[-2:]>0)==2) if np.isfinite(base) else np.nan}
            row.update(transition); families.update({name:'signal_transition' for name in transition})
        if n>=5:
            candidates=[]
            for k in range(2,n-1):
                left=value[:k]; right=value[k:]
                scale=np.std(value,ddof=1)+1e-6; candidates.append(((np.mean(right)-np.mean(left))/scale,k))
            magnitude,k=max(candidates,key=lambda x:abs(x[0]))
            change={f'{prefix}__change_day':float(day[k]),f'{prefix}__change_magnitude':float(magnitude),
                    f'{prefix}__change_adverse':float(direction*magnitude) if direction else np.nan,
                    f'{prefix}__days_after_change':float(99-day[k])}
            row.update(change); families.update({name:'signal_change' for name in change})
        rows[uid]=row
    out=pd.DataFrame.from_dict(rows,orient='index').reindex(index)
    # Availability flags make undefined dynamics distinguishable from a true zero.
    out[f'{prefix}__has_level']=out[f'{prefix}__n'].ge(1).astype(float) if f'{prefix}__n' in out else 0.
    out[f'{prefix}__has_slope']=out[f'{prefix}__n'].ge(2).astype(float) if f'{prefix}__n' in out else 0.
    out[f'{prefix}__has_change']=out[f'{prefix}__n'].ge(5).astype(float) if f'{prefix}__n' in out else 0.
    families.update({f'{prefix}__has_level':'signal_level',f'{prefix}__has_slope':'signal_dynamic',f'{prefix}__has_change':'signal_change'})
    return out.replace([np.inf,-np.inf],np.nan),families

def signal_matrix(tables,index):
    pieces=[]; families={}
    for prefix,(table,day_col,value_col,direction) in SIGNAL_SPECS.items():
        block,fam=_signal_rows(tables[table],index,day_col,value_col,prefix,direction)
        pieces.append(block); families.update(fam)
    out=pd.concat(pieces,axis=1)
    # Cross-signal deterioration count: no threshold mining and no outcome use.
    adverse=[c for c in out if c.endswith('__adverse_delta')]
    out['signal_domains_deteriorating']=pd.concat([(out[c]>0).where(out[c].notna()) for c in adverse],axis=1).sum(axis=1,min_count=1)
    out['signal_domains_observed']=pd.concat([out[c].notna().astype(float) for c in adverse],axis=1).sum(axis=1)
    out['signal_deterioration_fraction']=out.signal_domains_deteriorating/out.signal_domains_observed.replace(0,np.nan)
    families.update({c:'signal_transition' for c in ['signal_domains_deteriorating','signal_domains_observed','signal_deterioration_fraction']})
    return out,families

signal_cache=CACHE_DIR/f'm10_signals_{DATA_SIGNATURE[:12]}.joblib'
if RESUME and signal_cache.is_file() and not FORCE_FEATURES:
    payload=joblib.load(signal_cache); signal_train=payload['train']; signal_test=payload['test']; signal_family=payload['family']; print('Loaded signal checkpoint')
else:
    signal_train,signal_family=signal_matrix(train_tables,train.index)
    signal_test,_=signal_matrix(test_tables,test.index); signal_test=signal_test.reindex(columns=signal_train.columns)
    joblib.dump({'train':signal_train,'test':signal_test,'family':signal_family},signal_cache,compress=3)
assert signal_train.index.equals(train.index) and signal_test.index.equals(test.index)
feature_family.update(signal_family)
X_train=pd.concat([X_train,signal_train],axis=1); X_test=pd.concat([X_test,signal_test],axis=1)
signal_inventory=pd.DataFrame({'feature':signal_train.columns,'family':[signal_family.get(c) for c in signal_train],
    'coverage_%':[100*signal_train[c].notna().mean() for c in signal_train],
    'unique':[signal_train[c].nunique(dropna=True) for c in signal_train]})
display(signal_inventory.groupby('family').agg(features=('feature','size'),median_coverage=('coverage_%','median'),min_coverage=('coverage_%','min')).round(1))
''')

md('''
## 13 · Signal atlas and evolution figures

Coverage determines which transformations are credible.  The figures below show real
observation counts and direction-aligned landmark trajectories; they are descriptive and
do not choose features from the target.
''')

code(r'''
coverage=[]
for prefix in SIGNAL_SPECS:
    n=signal_train.get(f'{prefix}__n',pd.Series(0,index=train.index)).fillna(0)
    coverage.append({'signal':prefix,'patients_%':100*(n>=1).mean(),'slope_eligible_%':100*(n>=2).mean(),
                     'change_eligible_%':100*(n>=5).mean(),'median_n_observed':n[n>0].median() if (n>0).any() else 0})
signal_coverage=pd.DataFrame(coverage).sort_values('patients_%',ascending=False)
display(signal_coverage.round(1))
fig,ax=plt.subplots(figsize=(10,5)); signal_coverage.set_index('signal')[['patients_%','slope_eligible_%','change_eligible_%']].plot.bar(ax=ax,color=COLORS[:3]); ax.set_ylabel('% of registry patients'); ax.set_title('Real longitudinal information available per signal'); plt.tight_layout(); plt.show()

trajectory=[]
for prefix,(_,_,_,direction) in SIGNAL_SPECS.items():
    if not direction: continue
    for cut in LANDMARKS:
        col=f'{prefix}__l{cut}'
        for status,label in [(0,'censored'),(1,'progressed')]:
            values=signal_train.loc[event.eq(status),col]
            trajectory.append({'signal':prefix,'landmark':cut,'outcome':label,'median':values.median(),'n':values.notna().sum()})
trajectory_atlas=pd.DataFrame(trajectory)
g=sns.relplot(data=trajectory_atlas,x='landmark',y='median',hue='outcome',col='signal',col_wrap=3,kind='line',marker='o',facet_kws={'sharey':False},height=2.7)
g.fig.suptitle('Descriptive signal levels by observed outcome (not adjusted for censoring)',y=1.02); plt.show()
''')

md('''
## 14 · Fixed feature views and route compatibility

M10 evaluates representation families before model variety.  `L_landmark` uses baseline-
safe static fields plus as-of values at Day 0/30/60/99.  The broad clinical-signal view
contains the compact disease/prior panel and robust signal features, but excludes the
low-coverage change-point block.  Process features are isolated so registry workflow
signals cannot silently dominate the clinical model.
''')

code(r'''
def family_columns(name): return nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c)==name])
SIGNAL_LEVEL=family_columns('signal_level'); SIGNAL_DYNAMIC=family_columns('signal_dynamic')
SIGNAL_TRANSITION=family_columns('signal_transition'); SIGNAL_CHANGE=family_columns('signal_change')
BASE_SAFE=[c for c in BASE_COLS if c not in {'SAECOUNT','CTCCOUNT','CMCOUNT'}]
LANDMARK_COLS=[c for c in SIGNAL_LEVEL if any(c.endswith(f'__l{k}') for k in LANDMARKS)]
CLINICAL_COLS=list(dict.fromkeys(BASE_COLS+PRIOR_COLS+ECOG_COLS+SUPPORT_COLS))
SIGNAL_CORE=list(dict.fromkeys(SIGNAL_LEVEL+SIGNAL_DYNAMIC+SIGNAL_TRANSITION))
COMBINED_COLS=list(dict.fromkeys(BASE_COLS+PRIOR_COLS+SIGNAL_CORE))

MODEL_SPECS={
 'S_level':{'kind':'cox','columns':list(dict.fromkeys(BASE_SAFE+SIGNAL_LEVEL)),'routes':['complete','missing_ecog','no_prior']},
 'S_dynamics':{'kind':'cox','columns':list(dict.fromkeys(BASE_SAFE+SIGNAL_LEVEL+SIGNAL_DYNAMIC)),'routes':['complete','missing_ecog','no_prior']},
 'S_transitions':{'kind':'cox','columns':list(dict.fromkeys(BASE_SAFE+SIGNAL_LEVEL+SIGNAL_TRANSITION)),'routes':['complete','missing_ecog','no_prior']},
 'S_change':{'kind':'cox','columns':list(dict.fromkeys(BASE_SAFE+SIGNAL_LEVEL+SIGNAL_CHANGE)),'routes':['complete']},
 'L_landmark':{'kind':'cox','columns':list(dict.fromkeys(BASE_SAFE+LANDMARK_COLS)),'routes':['complete','missing_ecog','no_prior']},
 'C_clinical_signal':{'kind':'cox','columns':COMBINED_COLS,'routes':['complete','missing_ecog','no_prior']},
 'AFT_clinical_signal':{'kind':'aft','columns':COMBINED_COLS,'routes':['complete']},
 'CAT_clinical_signal':{'kind':'cat','columns':COMBINED_COLS,'routes':['complete']},
 'P_process':{'kind':'cox','columns':list(dict.fromkeys(BASE_SAFE+OBS_COLS+SIGNAL_LEVEL)),'routes':['complete','missing_ecog','no_prior'],'max_weight':.05},
}
view_inventory=pd.DataFrame([{'view':k,'kind':v['kind'],'features':len(v['columns']),'routes':','.join(v['routes'])} for k,v in MODEL_SPECS.items()])
display(view_inventory)
''')

md('''
## 15 · New frozen folds and exact M08.1 anchor

M09's locked seeds have been observed and are not reused.  M10 builds a new development,
selection and locked bank.  The anchor is reconstructed from its fold-local M06, complete,
missing-ECOG and no-prior component models, including the original fixed weights.
''')

code(r'''
M10_PHASE_SEEDS={'development':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS}
M10_FOLDS={}; m10_fold_balance=[]
for phase,seeds in M10_PHASE_SEEDS.items():
    for seed in seeds:
        splitter=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
            M10_FOLDS[phase,seed,fold]=(tr,va)
            m10_fold_balance.append({'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
              **{route:int(availability_train.iloc[va].route.eq(route).sum()) for route in ['complete','missing_ecog','no_prior','sparse']}})
m10_fold_balance=pd.DataFrame(m10_fold_balance)
display(m10_fold_balance.groupby('phase').agg(folds=('fold','size'),events_min=('events','min'),events_max=('events','max'),sparse_max=('sparse','max')))

def m10_calibrate(payload):
    tr,va,te,imp=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),'te':training_percentile(tr,te),'importance':imp}

def fit_m081_components(tr,va,seed):
    return {
      'm06':m10_calibrate(fit_m06_cox(tr,va)),
      'complete_cox':m10_calibrate(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':m10_calibrate(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':m10_calibrate(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':m10_calibrate(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':m10_calibrate(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va)),
    }

def m081_risk(components,part,routes):
    base=components['m06'][part].copy(); out=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*components['complete_cox'][part]+.25*components['complete_aft'][part]+.05*components['complete_cat'][part]
    missing=.80*base+.20*components['missing_cox'][part]
    no_prior=.80*base+.20*components['no_prior_core'][part]
    out[routes=='complete']=complete[routes=='complete']; out[routes=='missing_ecog']=missing[routes=='missing_ecog']; out[routes=='no_prior']=no_prior[routes=='no_prior']
    return out

feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
M10_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M10_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,
    'folds':N_FOLDS,'seeds':{k:list(v) for k,v in M10_PHASE_SEEDS.items()},'weights':CORRECTION_WEIGHTS,
    'specs':{k:{'kind':v['kind'],'columns':v['columns'],'routes':v['routes']} for k,v in MODEL_SPECS.items()}},sort_keys=True).encode()).hexdigest()
print('M10 run fingerprint:',M10_RUN_SIGNATURE[:16])
''')

md('''
## 16 · Fold-local model and route-centred correction

The correction learns no route offset from validation/test.  Training-fold medians centre
the candidate-minus-anchor residual within each route, and a training-fold MAD controls
its scale.  Only prespecified routes are modified; sparse and trial predictions remain on
the anchor.  This directly addresses M09's cross-route pair damage.
''')

code(r'''
def fit_spec(spec_name,tr,va,seed):
    spec=MODEL_SPECS[spec_name]; cols=safe_columns(X_train,spec['columns'],tr)
    if spec['kind']=='cox': raw=fit_custom_cox(cols,tr,va)
    elif spec['kind']=='aft': raw=fit_custom_aft(cols,tr,va,seed)
    elif spec['kind']=='cat': raw=fit_custom_cat(cols,tr,va,seed)
    else: raise ValueError(spec['kind'])
    return m10_calibrate(raw)

def centred_correction(anchor_tr,anchor_other,candidate_tr,candidate_other,routes_tr,routes_other,eligible,weight):
    routes_tr=np.asarray(routes_tr); routes_other=np.asarray(routes_other); delta_tr=np.asarray(candidate_tr)-np.asarray(anchor_tr)
    med={route:float(np.nanmedian(delta_tr[routes_tr==route])) if np.any(routes_tr==route) else 0. for route in np.unique(routes_tr)}
    centered_tr=delta_tr-np.array([med.get(r,0.) for r in routes_tr]); scale=1.4826*np.nanmedian(np.abs(centered_tr-np.nanmedian(centered_tr)))
    if not np.isfinite(scale) or scale<1e-4:scale=np.nanstd(centered_tr)+1e-4
    delta=np.asarray(candidate_other)-np.asarray(anchor_other)-np.array([med.get(r,0.) for r in routes_other])
    correction=np.clip(delta/scale,-2.5,2.5); out=np.asarray(anchor_other,float).copy()
    mask=np.isin(routes_other,list(eligible)); out[mask]=out[mask]+weight*correction[mask]
    return out,{'route_median':med,'scale':float(scale)}

def candidate_name(spec,weight): return f'{spec}__w{int(round(1000*weight)):03d}'

def summary_table(payload):
    rep=payload['repeats']; fold=payload['folds']; out=rep.groupby('candidate').pooled_c.agg(['mean','std','min','max']); out['std']=out['std'].fillna(0)
    out['mean_fold']=fold.groupby('candidate').c_index.mean(); out['worst_fold']=fold.groupby('candidate').c_index.min()
    out['stability_score']=out['mean']-.5*out['std']+.1*(out['worst_fold']-out['mean'])
    return out.sort_values('stability_score',ascending=False)
''')

md('''
## 17 · Resumable phase engine

Each fold fits M08.1 components once, then the requested signal views.  The engine stores
OOF predictions, fold/seed scores, model importance, correction scales and independently
ranked test predictions.  Checkpoint fingerprints prevent stale feature or seed reuse.
''')

code(r'''
def run_m10_phase(phase,spec_names):
    spec_names=list(spec_names); seeds=M10_PHASE_SEEDS[phase]
    candidate_names=['M06_control','M081_anchor']
    for spec in spec_names:
        allowed=[w for w in CORRECTION_WEIGHTS if w<=MODEL_SPECS[spec].get('max_weight',1.)+1e-12]
        candidate_names += [candidate_name(spec,w) for w in allowed]
    metadata={'signature':M10_RUN_SIGNATURE,'phase':phase,'specs':spec_names,'candidates':candidate_names,'seeds':list(seeds)}
    token=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:12]; checkpoint=CACHE_DIR/f'm10_{phase}_{token}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==metadata: print('Loaded',checkpoint.name); return payload
    oof={name:{seed:np.full(len(train),np.nan) for seed in seeds} for name in candidate_names}; tests={name:[] for name in candidate_names}
    folds=[]; importance=[]; corrections=[]; start=time.time()
    train_routes=availability_train.route.to_numpy(); test_routes=availability_test.route.to_numpy()
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            tr,va=M10_FOLDS[phase,seed,fold]; components=fit_m081_components(tr,va,seed*100+fold)
            anchor_tr=m081_risk(components,'tr',train_routes[tr]); anchor_va=m081_risk(components,'va',train_routes[va]); anchor_te=m081_risk(components,'te',test_routes)
            m06_va=components['m06']['va']; m06_te=components['m06']['te']
            oof['M06_control'][seed][va]=m06_va; tests['M06_control'].append(rank_study(m06_te,test_study))
            oof['M081_anchor'][seed][va]=anchor_va; tests['M081_anchor'].append(rank_study(anchor_te,test_study))
            scores={'M06_control':harrell_c(duration.iloc[va],event.iloc[va],m06_va),'M081_anchor':harrell_c(duration.iloc[va],event.iloc[va],anchor_va)}
            for spec in spec_names:
                candidate=fit_spec(spec,tr,va,seed*100+fold); eligible=MODEL_SPECS[spec]['routes']
                for weight in [w for w in CORRECTION_WEIGHTS if w<=MODEL_SPECS[spec].get('max_weight',1.)+1e-12]:
                    name=candidate_name(spec,weight)
                    pred,info=centred_correction(anchor_tr,anchor_va,candidate['tr'],candidate['va'],train_routes[tr],train_routes[va],eligible,weight)
                    pred_te,_=centred_correction(anchor_tr,anchor_te,candidate['tr'],candidate['te'],train_routes[tr],test_routes,eligible,weight)
                    # Trial is never modified; ranking is performed within study after the domain head is fixed.
                    pred_te=np.asarray(pred_te); pred_te[test_study.to_numpy()==1]=m06_te[test_study.to_numpy()==1]
                    oof[name][seed][va]=pred; tests[name].append(rank_study(pred_te,test_study)); scores[name]=harrell_c(duration.iloc[va],event.iloc[va],pred)
                    corrections.append({'phase':phase,'seed':seed,'fold':fold,'candidate':name,'scale':info['scale'],**{f'median_{k}':v for k,v in info['route_median'].items()}})
                for feature,value in candidate['importance'].items(): importance.append({'phase':phase,'seed':seed,'fold':fold,'candidate':spec,'feature':feature,'importance':float(value)})
            for name,score in scores.items():folds.append({'phase':phase,'candidate':name,'seed':seed,'fold':fold,'c_index':score,'events':int(event.iloc[va].sum())})
            print(phase,seed,fold,{k:round(v,4) for k,v in scores.items()})
    repeats=[{'phase':phase,'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,oof[name][seed])} for name in candidate_names for seed in seeds]
    payload={'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(folds),'repeats':pd.DataFrame(repeats),
             'importance':pd.DataFrame(importance),'corrections':pd.DataFrame(corrections),'elapsed_minutes':(time.time()-start)/60}
    joblib.dump(payload,checkpoint,compress=3); return payload

def subset_payload(payload,names):
    names=list(dict.fromkeys(names)); return {**payload,
      'oof':{k:v for k,v in payload['oof'].items() if k in names},'tests':{k:v for k,v in payload['tests'].items() if k in names},
      'folds':payload['folds'].loc[payload['folds'].candidate.isin(names)].copy(),
      'repeats':payload['repeats'].loc[payload['repeats'].candidate.isin(names)].copy()}

def add_fixed_ensemble(payload,name,components,weights):
    weights=np.asarray(weights,float); weights=weights/weights.sum(); seeds=payload['metadata']['seeds']
    payload['oof'][name]={seed:sum(w*payload['oof'][c][seed] for w,c in zip(weights,components)) for seed in seeds}
    # Each component has one test prediction per fold/seed in the same order.
    payload['tests'][name]=[sum(w*payload['tests'][c][i] for w,c in zip(weights,components)) for i in range(len(payload['tests'][components[0]]))]
    rows=[]
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            _,va=M10_FOLDS[payload['metadata']['phase'],seed,fold]
            rows.append({'phase':payload['metadata']['phase'],'candidate':name,'seed':seed,'fold':fold,
                         'c_index':harrell_c(duration.iloc[va],event.iloc[va],payload['oof'][name][seed][va]),'events':int(event.iloc[va].sum())})
    payload['folds']=pd.concat([payload['folds'],pd.DataFrame(rows)],ignore_index=True)
    payload['repeats']=pd.concat([payload['repeats'],pd.DataFrame([{'phase':payload['metadata']['phase'],'candidate':name,'seed':seed,
        'pooled_c':harrell_c(duration,event,payload['oof'][name][seed])} for seed in seeds])],ignore_index=True)
    return payload
''')

md('''
## 18 · Development: representation and model screening

Development selects one frozen weight per representation and advances at most three
distinct views.  The decision uses pooled-seed stability, not the best single fold.
Low-coverage change points and process features must earn advancement like every other
view; they are not assumed useful.
''')

code(r'''
development=run_m10_phase('development',MODEL_SPECS)
development_summary=summary_table(development); display(development_summary.round(4))
best_by_spec=[]
for spec in MODEL_SPECS:
    names=[name for name in development_summary.index if name.startswith(spec+'__w')]
    if names:best_by_spec.append(names[0])
advanced=(development_summary.loc[best_by_spec].sort_values('stability_score',ascending=False).index[:3].tolist())
SELECTION_SPECS=list(dict.fromkeys(name.split('__w')[0] for name in advanced))
SELECTION_FIXED=['M06_control','M081_anchor']+advanced
development_gate=[]
wide=development['folds'].pivot_table(index=['seed','fold'],columns='candidate',values='c_index')
for name in advanced:
    delta=wide[name]-wide.M081_anchor
    development_gate.append({'candidate':name,'mean_delta':delta.mean(),'win_rate':delta.gt(0).mean(),'worst_delta':delta.min()})
development_gate=pd.DataFrame(development_gate); display(development_gate.round(4))
print('Advanced fixed candidates:',advanced)
''')

md('''
## 19 · Landmark information accumulation

This analysis asks when longitudinal information becomes useful.  It fits baseline-safe
Cox models using as-of values available by Day 0, 30, 60 and 99 on development folds.
The same post-Day-99 target is used because the competition cohort is already conditioned
on remaining observed through Day 99.  These scores are diagnostic and do not tune the
locked model.
''')

code(r'''
landmark_rows=[]; landmark_oof={cut:{seed:np.full(len(train),np.nan) for seed in DEV_SEEDS} for cut in LANDMARKS}
for seed in DEV_SEEDS:
    for fold in range(1,N_FOLDS+1):
        tr,va=M10_FOLDS['development',seed,fold]
        for cut in LANDMARKS:
            cols_cut=nonconstant_columns(X_train,BASE_SAFE+[c for c in LANDMARK_COLS if c.endswith(f'__l{cut}')],tr)
            raw=fit_custom_cox(cols_cut,tr,va); pred=training_percentile(raw[0],raw[1]); landmark_oof[cut][seed][va]=pred
            landmark_rows.append({'seed':seed,'fold':fold,'landmark':cut,'features':len(cols_cut),'c_index':harrell_c(duration.iloc[va],event.iloc[va],pred)})
landmark_results=pd.DataFrame(landmark_rows)
landmark_repeats=pd.DataFrame([{'seed':seed,'landmark':cut,'pooled_c':harrell_c(duration,event,landmark_oof[cut][seed])} for cut in LANDMARKS for seed in DEV_SEEDS])
display(landmark_repeats.groupby('landmark').pooled_c.agg(['mean','std','min','max']).round(4))
fig,ax=plt.subplots(figsize=(7,4)); sns.lineplot(data=landmark_repeats,x='landmark',y='pooled_c',marker='o',errorbar='sd',ax=ax); ax.axhline(development_summary.loc['M081_anchor','mean'],ls='--',color=COLORS[4],label='M08.1 development'); ax.set_title('Incremental discrimination as Day-99 information accumulates'); ax.legend(); plt.tight_layout(); plt.show()

risk_trajectory=[]
for cut in LANDMARKS:
    avg=np.mean(np.vstack([landmark_oof[cut][s] for s in DEV_SEEDS]),axis=0)
    for status,label in [(0,'censored'),(1,'progressed')]:risk_trajectory.append({'landmark':cut,'outcome':label,'mean_oof_risk':float(np.mean(avg[event.to_numpy()==status]))})
risk_trajectory=pd.DataFrame(risk_trajectory); display(risk_trajectory.round(4))
sns.lineplot(data=risk_trajectory,x='landmark',y='mean_oof_risk',hue='outcome',marker='o'); plt.title('Cross-fitted risk evolution by observed outcome'); plt.tight_layout(); plt.show()
''')

md('''
## 20 · Selection: freeze primary, runner and one constrained ensemble

Only development-fixed feature views and weights enter selection.  A 50/50 average of the
two best fixed corrections is allowed; because each component is `anchor + small residual`,
the average remains anchor-dominated.  Selection freezes the primary and runner before
locked seeds are opened.
''')

code(r'''
selection_all=run_m10_phase('selection',SELECTION_SPECS)
selection=subset_payload(selection_all,SELECTION_FIXED)
selection_preliminary=summary_table(selection)
challenger_fixed=[name for name in selection_preliminary.index if name not in {'M06_control','M081_anchor'}]
ENSEMBLE_COMPONENTS=challenger_fixed[:2]
if len(ENSEMBLE_COMPONENTS)>=2:add_fixed_ensemble(selection,'E_constrained_top2',ENSEMBLE_COMPONENTS,[.5,.5])
selection_summary=summary_table(selection); display(selection_summary.round(4))
challengers=[name for name in selection_summary.index if name not in {'M06_control','M081_anchor'}]
SELECTED_PRIMARY=challengers[0]; SELECTED_RUNNER=challengers[1] if len(challengers)>1 else challengers[0]
print('Frozen M10 primary:',SELECTED_PRIMARY,'| runner:',SELECTED_RUNNER,'| ensemble components:',ENSEMBLE_COMPONENTS)
''')

md('''
## 21 · Locked confirmation and promotion gate

The primary must improve mean fold concordance by at least 0.0015, win at least 60% of
folds, improve at least four of five full locked seeds, avoid a seed loss worse than
-0.003, and achieve at least 80% bootstrap probability of a positive patient-level OOF
delta.  Reduced smoke/fast modes scale the required positive-seed count but are not
competition evidence.
''')

code(r'''
def components_for(name):
    if name=='E_constrained_top2':return ENSEMBLE_COMPONENTS
    return [name] if '__w' in name else []
LOCKED_FIXED=list(dict.fromkeys(['M06_control','M081_anchor']+components_for(SELECTED_PRIMARY)+components_for(SELECTED_RUNNER)))
LOCKED_SPECS=list(dict.fromkeys(name.split('__w')[0] for name in LOCKED_FIXED if '__w' in name))
locked_all=run_m10_phase('locked',LOCKED_SPECS); locked=subset_payload(locked_all,LOCKED_FIXED)
if len(ENSEMBLE_COMPONENTS)>=2 and all(c in locked['oof'] for c in ENSEMBLE_COMPONENTS):add_fixed_ensemble(locked,'E_constrained_top2',ENSEMBLE_COMPONENTS,[.5,.5])
locked_keep=list(dict.fromkeys(['M06_control','M081_anchor',SELECTED_PRIMARY,SELECTED_RUNNER]))
locked=subset_payload(locked,locked_keep); locked_summary=summary_table(locked); display(locked_summary.round(4))

def averaged_oof(payload,name,seeds):return np.mean(np.vstack([payload['oof'][name][s] for s in seeds]),axis=0)
fw=locked['folds'].pivot_table(index=['seed','fold'],columns='candidate',values='c_index'); fd=fw[SELECTED_PRIMARY]-fw.M081_anchor
rw=locked['repeats'].pivot(index='seed',columns='candidate',values='pooled_c'); sd=rw[SELECTED_PRIMARY]-rw.M081_anchor
required=max(1,math.ceil(.8*len(sd)))
promotion={'candidate':SELECTED_PRIMARY,'mean_fold_delta':float(fd.mean()),'fold_win_rate':float(fd.gt(0).mean()),
 'worst_fold_delta':float(fd.min()),'positive_seeds':int(sd.gt(0).sum()),'required_positive_seeds':required,
 'worst_seed_delta':float(sd.min()),'mean_seed_delta':float(sd.mean())}
promotion['structural_pass']=bool(promotion['mean_fold_delta']>=.0015 and promotion['fold_win_rate']>=.60 and promotion['positive_seeds']>=required and promotion['worst_seed_delta']>=-.003)
anchor_oof=averaged_oof(locked,'M081_anchor',LOCKED_SEEDS); primary_oof=averaged_oof(locked,SELECTED_PRIMARY,LOCKED_SEEDS)
rng=np.random.default_rng(10010); deltas=[]
for _ in range(BOOTSTRAPS):
    idx=rng.integers(0,len(train),len(train)); deltas.append(harrell_c(duration.iloc[idx],event.iloc[idx],primary_oof[idx])-harrell_c(duration.iloc[idx],event.iloc[idx],anchor_oof[idx]))
deltas=np.asarray(deltas,float); bootstrap_report={'mean_delta':float(np.nanmean(deltas)),'ci_low':float(np.nanquantile(deltas,.025)),
 'ci_high':float(np.nanquantile(deltas,.975)),'probability_positive':float(np.nanmean(deltas>0))}
PROMOTE_M10_REGISTRY=bool(promotion['structural_pass'] and bootstrap_report['mean_delta']>0 and bootstrap_report['probability_positive']>=.80)
PROMOTE_M10_TRIAL=False
display(pd.DataFrame([promotion])); display(pd.DataFrame([bootstrap_report])); print('PROMOTE M10 registry:',PROMOTE_M10_REGISTRY,'| trial:',PROMOTE_M10_TRIAL)
''')

md('''
## 22 · Route, pair and residual diagnostics

Overall C-index can hide a correction that improves one comparison while breaking many
others.  M10 therefore reports every availability slice and the fixed-minus-broken credit
matrix for permissible pairs.  Prediction correlation and model disagreement show whether
the challenger is genuinely complementary or merely a noisier anchor copy.
''')

code(r'''
def slice_result(label,mask):
    mask=np.asarray(mask,bool); return {'slice':label,'n':int(mask.sum()),'events':int(event[mask].sum()),
      'anchor_c':harrell_c(duration[mask],event[mask],anchor_oof[mask]),'primary_c':harrell_c(duration[mask],event[mask],primary_oof[mask])}
slice_results=[slice_result('all',np.ones(len(train),bool))]
for route in ['complete','missing_ecog','no_prior','sparse']:slice_results.append(slice_result('route_'+route,availability_train.route.eq(route)))
slice_results=pd.DataFrame(slice_results); slice_results['delta']=slice_results.primary_c-slice_results.anchor_c; display(slice_results.round(4))

pairs,_,_=permissible_pairs(duration,event,min(500000,max(PAIR_CAP,500000)),10101)
def pair_credit(risk):
    difference=np.asarray(risk)[pairs[:,0]]-np.asarray(risk)[pairs[:,1]]
    return np.where(difference>0,1.,np.where(difference==0,.5,0.))
base_credit=pair_credit(anchor_oof); new_credit=pair_credit(primary_oof); routes=availability_train.route.to_numpy()
pair_frame=pd.DataFrame({'earlier_route':routes[pairs[:,0]],'later_route':routes[pairs[:,1]],'fixed':new_credit>base_credit,'broken':new_credit<base_credit})
route_pair_matrix=pair_frame.groupby(['earlier_route','later_route']).agg(pairs=('fixed','size'),fixed=('fixed','sum'),broken=('broken','sum')).reset_index(); route_pair_matrix['net_gain']=route_pair_matrix.fixed-route_pair_matrix.broken
display(route_pair_matrix.pivot(index='earlier_route',columns='later_route',values='net_gain').fillna(0).astype(int))

patient_residual=pd.DataFrame({'USUBJID':train.index,'event':event.to_numpy(),'duration':duration.to_numpy(),'route':routes,
 'anchor_risk':anchor_oof,'primary_risk':primary_oof,'correction':primary_oof-anchor_oof}).set_index('USUBJID')
patient_residual['abs_correction']=patient_residual.correction.abs()
display(patient_residual.groupby('route').agg(n=('event','size'),mean_correction=('correction','mean'),mean_abs_correction=('abs_correction','mean')).round(4))
fig,ax=plt.subplots(1,2,figsize=(11,4)); sns.scatterplot(data=patient_residual,x='anchor_risk',y='primary_risk',hue='route',s=18,alpha=.65,ax=ax[0]); ax[0].set_title('Locked averaged OOF risks'); sns.boxplot(data=patient_residual,x='route',y='correction',ax=ax[1]); ax[1].tick_params(axis='x',rotation=20); ax[1].set_title('Route-centred correction'); plt.tight_layout(); plt.show()
''')

md('''
## 23 · Feature stability and signal evidence ledger

Coefficient sign and selection frequency are summarized across folds.  This is association
evidence only: masked variables keep masked names and no causal interpretation is made.
''')

code(r'''
importance=pd.concat([development['importance'],selection_all['importance'],locked_all['importance']],ignore_index=True)
if len(importance):
    importance['abs_importance']=importance.importance.abs(); importance['nonzero']=importance.abs_importance.gt(1e-8)
    feature_stability=importance.groupby(['candidate','feature']).agg(
       mean_importance=('importance','mean'),mean_abs_importance=('abs_importance','mean'),
       selection_frequency=('nonzero','mean'),
       sign_consistency=('importance',lambda s:max((s>0).mean(),(s<0).mean()))).reset_index()
    feature_stability=feature_stability.sort_values(['candidate','mean_abs_importance'],ascending=[True,False])
    display(feature_stability.groupby('candidate').head(15).round(4))
else: feature_stability=pd.DataFrame()

evidence_ledger=pd.DataFrame([
 {'question':'Does raw signal level add beyond M08.1?','candidate':next((x for x in development_summary.index if x.startswith('S_level__')),None)},
 {'question':'Do robust dynamics add beyond level?','candidate':next((x for x in development_summary.index if x.startswith('S_dynamics__')),None)},
 {'question':'Do state transitions help?','candidate':next((x for x in development_summary.index if x.startswith('S_transitions__')),None)},
 {'question':'Are change points learnable at observed density?','candidate':next((x for x in development_summary.index if x.startswith('S_change__')),None)},
 {'question':'Does the combined clinical-signal view help?','candidate':next((x for x in development_summary.index if x.startswith('C_clinical_signal__')),None)},
 {'question':'Does process information transport safely?','candidate':next((x for x in development_summary.index if x.startswith('P_process__')),None)},
])
evidence_ledger=evidence_ledger.merge(development_summary[['mean','stability_score']],left_on='candidate',right_index=True,how='left')
display(evidence_ledger.round(4))
''')

md('''
## 24 · Controlled domain-specific submissions

`A` is M06, `B` is M08.1, `C` is the frozen M10 primary and `D` the runner.  The primary
file uses M10 only when every locked gate passes; otherwise it is exactly `B`.  All trial
rows use M06.  The downloaded six-row placeholder is written only for schema validation
and must not be manually submitted.
''')

code(r'''
def mean_test(payload,name):return np.mean(np.vstack(payload['tests'][name]),axis=0)
def submission(pred,path):
    pred=np.asarray(pred,float); assert len(pred)==len(test) and np.isfinite(pred).all()
    frame=pd.DataFrame({'USUBJID':test.index.astype(str),'prediction':rank_study(pred,test_study)})
    assert frame.USUBJID.is_unique and set(frame.USUBJID)==set(test.index.astype(str)); frame.to_csv(path,index=False); return frame

m06_test=mean_test(locked,'M06_control'); m081_test=mean_test(locked,'M081_anchor')
primary_test=mean_test(locked,SELECTED_PRIMARY); runner_test=mean_test(locked,SELECTED_RUNNER)
registry=test_study.to_numpy()==2
for values in [m081_test,primary_test,runner_test]:values[~registry]=m06_test[~registry]
final_test=primary_test if PROMOTE_M10_REGISTRY else m081_test
paths={'A_control':OUTPUT_DIR/'submission_m10_A_m06.csv','B_M081':OUTPUT_DIR/'submission_m10_B_m081.csv',
 'C_primary':OUTPUT_DIR/'submission_m10_C_signal_primary.csv','D_runner':OUTPUT_DIR/'submission_m10_D_signal_runner.csv','primary':OUTPUT_DIR/'submission.csv'}
submissions={'A':submission(m06_test,paths['A_control']),'B':submission(m081_test,paths['B_M081']),
 'C':submission(primary_test,paths['C_primary']),'D':submission(runner_test,paths['D_runner']),'primary':submission(final_test,paths['primary'])}
submission_audit=pd.concat([frame.assign(submission=name,studytype=test_study.reindex(frame.USUBJID).to_numpy()) for name,frame in submissions.items()])
display(submission_audit.groupby(['submission','studytype']).prediction.agg(['size','nunique']))
print('Primary:', 'C_M10_registry' if PROMOTE_M10_REGISTRY else 'B_M081_registry')
if PLACEHOLDER:print('PLACEHOLDER TEST: schema validation only; rerun on hidden test before submission.')
''')

md('''
## 25 · Evidence bundle and automatic recommendation

The bundle contains enough evidence to reproduce the promotion decision without reading
notebook plots.  The recommendation is deliberately binary: promote the frozen candidate
or retain M08.1.  A failed neural/signal branch remains valuable evidence and is not tuned
against locked results.
''')

code(r'''
tables={
 'm10_signal_coverage.csv':signal_coverage,'m10_signal_inventory.csv':signal_inventory,
 'm10_landmark_folds.csv':landmark_results,'m10_landmark_repeats.csv':landmark_repeats,
 'm10_risk_trajectories.csv':risk_trajectory,'m10_fold_balance.csv':m10_fold_balance,
 'm10_development_folds.csv':development['folds'],'m10_development_repeats.csv':development['repeats'],
 'm10_selection_folds.csv':selection['folds'],'m10_selection_repeats.csv':selection['repeats'],
 'm10_locked_folds.csv':locked['folds'],'m10_locked_repeats.csv':locked['repeats'],
 'm10_development_gate.csv':development_gate,'m10_slice_results.csv':slice_results,
 'm10_pair_gain_matrix.csv':route_pair_matrix,'m10_patient_residuals.csv':patient_residual.reset_index(),
 'm10_feature_stability.csv':feature_stability,'m10_evidence_ledger.csv':evidence_ledger,
 'm10_bootstrap_deltas.csv':pd.DataFrame({'delta':deltas}),'m10_submission_audit.csv':submission_audit,
}
for name,frame in tables.items():frame.to_csv(OUTPUT_DIR/name,index=False)
manifest={'version':M10_VERSION,'run_signature':M10_RUN_SIGNATURE,'data_signature':DATA_SIGNATURE,'mode':'SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'),
 'placeholder_test':bool(PLACEHOLDER),'seeds':{k:list(v) for k,v in M10_PHASE_SEEDS.items()},'landmarks':list(LANDMARKS),
 'advanced_candidates':advanced,'selection_specs':SELECTION_SPECS,'ensemble_components':ENSEMBLE_COMPONENTS,
 'selected_primary':SELECTED_PRIMARY,'selected_runner':SELECTED_RUNNER,'promotion':promotion,'bootstrap':bootstrap_report,
 'promote_registry':PROMOTE_M10_REGISTRY,'promote_trial':False,'primary_submission':'C_M10_registry' if PROMOTE_M10_REGISTRY else 'B_M081_registry',
 'paths':{k:str(v) for k,v in paths.items()}}
(OUTPUT_DIR/'M10_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else str(x)))
print(json.dumps({'promotion':manifest['promotion'],'bootstrap':manifest['bootstrap'],'primary_submission':manifest['primary_submission']},indent=2))
print('Saved M10 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 26 · How to interpret M10 honestly

1. Compare M10 against M08.1, not against the weakest control.
2. A development win followed by selection/locked loss is selection noise, not a tuning invitation.
3. Inspect `m10_landmark_repeats.csv` to see whether Days 30, 60 or 99 add real discrimination.
4. Inspect signal coverage before interpreting change-point or slope coefficients.
5. Require positive total and cross-route pair evidence; within-route C-index alone is insufficient.
6. Do not use the six placeholder patients to estimate domain shift or choose a submission.
7. If the gate fails, submit M08.1 and retain M10 as a falsification/evidence notebook.
''')

notebook = {
    "cells": cells,
    "metadata": source_nb.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 5,
}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []

targets = [
    ROOT / "notebooks" / "NOVARTIS_M10_SIGNAL_DYNAMICS_SURVIVAL_MASTER.ipynb",
    ROOT / "Novartis M10.ipynb",
]
payload = json.dumps(notebook, ensure_ascii=False, indent=1)
for target in targets:
    target.write_text(payload)
    print("Wrote", target)
