"""Generate the M08.1 domain-aware residual survival master notebook.

The notebook deliberately reuses the audited M06/M08 data and feature factories,
then replaces the modeling and submission layers with availability-aware residual
heads, prespecified rank ensembles, three-stage validation, cache fingerprints,
and independent registry/trial promotion decisions.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE_NOTEBOOK = ROOT / "notebooks" / "NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb"
if not BASE_NOTEBOOK.is_file():
    raise FileNotFoundError("Build M08 first; its audited factories are the M08.1 foundation.")

base = json.loads(BASE_NOTEBOOK.read_text())
# Keep setup, leakage audit, M06 reproduction, compact factory, fold/metric helpers,
# model primitives and the generic CV helpers.  All M08 selection logic is replaced.
cells = copy.deepcopy(base["cells"][:23])


def source(cell):
    return "".join(cell.get("source", []))


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m081-{i:03d}"
    text = source(cell)
    text = text.replace("Novartis M08 — Compact multi-view survival master", "Novartis M08.1 — Domain-aware residual survival master")
    text = text.replace("Compact M08 feature factory", "Compact shared feature factory")
    text = text.replace("NOVARTIS_M08_", "NOVARTIS_M081_")
    text = text.replace("m08_cache", "m081_cache")
    if cell["cell_type"] == "code":
        text = text.replace("import itertools, json, math, os, platform, random, sys, time, warnings", "import hashlib, itertools, json, math, os, platform, random, sys, time, warnings")
        text = text.replace(
            "DEV_SEEDS=(107,) if SMOKE else (107,509)\nCONFIRM_SEEDS=(811,) if SMOKE else ((811,) if FAST else (811,1601,4093))",
            "DEV_SEEDS=(107,) if SMOKE else ((107,509) if FAST else (107,509,907))\n"
            "SELECT_SEEDS=(811,) if SMOKE else ((811,1601) if FAST else (811,1601,4093))\n"
            "LOCKED_SEEDS=(2027,) if SMOKE else ((2027,3253) if FAST else (2027,3253,7919,10009,12011))\n"
            "CONFIRM_SEEDS=SELECT_SEEDS",
        )
        text = text.replace(
            "print('Development:',DEV_SEEDS,'| confirmation:',CONFIRM_SEEDS,'| folds:',N_FOLDS)",
            "print('Development:',DEV_SEEDS,'| selection:',SELECT_SEEDS,'| locked:',LOCKED_SEEDS,'| folds:',N_FOLDS)",
        )
        text = text.replace(
            "feature_cache=CACHE_DIR/'compact_features.joblib'",
            "feature_cache=CACHE_DIR/f'compact_features_{DATA_SIGNATURE[:12]}.joblib'",
        )
    set_source(cell, text)

set_source(
    cells[0],
    r'''
    # Novartis M08.1 — Domain-aware residual survival master

    M08.1 preserves M08 as evidence and corrects its two weaknesses: a single global
    information pathway and a promotion rule that could replace the unsupported trial
    head.  The exact M06 model remains the common anchor.  Specialized registry heads
    may only make cross-fitted residual corrections around that anchor.

    **Architecture**

    - Stable baseline, prior-trajectory, ECOG, supportive-measurement, observation-process,
      and prespecified-interaction views.
    - Deterministic availability routing: complete, missing ECOG, no prior, and sparse.
    - Cox, AFT and a small CatBoost contribution blended on training-referenced risk ranks.
    - Development, selection and newly locked confirmation seeds with identical folds.
    - Independent `PROMOTE_REGISTRY` and `PROMOTE_TRIAL` decisions.
    - M06 trial fallback unless actual trial evidence exists.
    - Cache keys include data, feature, fold and model configuration fingerprints.

    The outcome is the censored pair $(T_i,\delta_i)$ after the Day-99 landmark.  Higher
    submitted values mean higher progression risk and shorter expected PFS.
    ''',
)

# The data signature is calculated after all input tables pass the landmark audit.
data_cell = cells[5]
set_source(
    data_cell,
    source(data_cell).rstrip()+"\n\n"
    + dedent(
        r'''

        def sha256_file(path):
            digest=hashlib.sha256()
            with open(path,'rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
            return digest.hexdigest()

        fingerprint_files=[DATA_ROOT/'train.csv',DATA_ROOT/'test.csv']
        fingerprint_files += [DATA_ROOT/split/f'{name}.csv' for split in ['train','test'] for name in TABLE_DAYS]
        DATA_SIGNATURE=hashlib.sha256('|'.join(f'{p.name}:{sha256_file(p)}' for p in fingerprint_files).encode()).hexdigest()
        print('Data fingerprint:',DATA_SIGNATURE[:16])
        ''').strip("\n"),
)


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m081-{len(cells)+1:03d}", "metadata": {},
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m081-{len(cells)+1:03d}", "execution_count": None,
                  "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 7 · M08.1 feature views and observation process

The M08 compact factory supplies baseline, prior, ECOG, QoL and vital features.  M08.1
adds only observation-process summaries and eight prespecified clinical interactions.
No automatic polynomial expansion or target-driven interaction mining is allowed.
''')
code(r'''
M081_VERSION='1.0.0'

def observation_view(tables,index):
    out=pd.DataFrame(index=index)
    last_days=[]
    for name,day_col in TABLE_DAYS.items():
        frame=tables[name].copy()
        if frame.empty:
            out[f'obs_{name.lower()}_present']=0.; out[f'obs_{name.lower()}_rows']=0.; out[f'obs_{name.lower()}_days']=0.
            out[f'obs_{name.lower()}_last_day']=np.nan
            continue
        day=num(frame[day_col]); grouped=frame.assign(__day=day).groupby('USUBJID')
        rows=grouped.size(); distinct=grouped.__day.nunique(); latest=grouped.__day.max()
        out[f'obs_{name.lower()}_present']=pd.Series(1.,index=rows.index).reindex(index).fillna(0)
        out[f'obs_{name.lower()}_rows']=rows.reindex(index).fillna(0)
        out[f'obs_{name.lower()}_days']=distinct.reindex(index).fillna(0)
        out[f'obs_{name.lower()}_last_day']=latest.reindex(index)
        last_days.append(out[f'obs_{name.lower()}_last_day'])
    present=[c for c in out if c.endswith('_present')]
    rows=[c for c in out if c.endswith('_rows')]
    days=[c for c in out if c.endswith('_days')]
    out['obs_tables_available']=out[present].sum(axis=1)
    out['obs_total_rows']=out[rows].sum(axis=1)
    out['obs_total_distinct_days']=out[days].sum(axis=1)
    out['obs_latest_clinical_day']=pd.concat(last_days,axis=1).max(axis=1)
    out['obs_days_since_last']=99-out.obs_latest_clinical_day
    return out.replace([np.inf,-np.inf],np.nan)

def interaction_view(frame):
    out=pd.DataFrame(index=frame.index)
    def series(name): return num(frame[name]) if name in frame else pd.Series(np.nan,index=frame.index)
    metaloc4=series('METALOC4'); density=series('prior_courses_per_year'); tfi=series('treatment_free_interval')
    worsen=series('ecog_any_worsening'); prior_pd=series('prior_any_progression_stop'); ecog_max=series('ecog_max')
    stage4=series('baseline_stage4'); grade=series('HISTGRAD'); sites=series('metastatic_site_count')
    short_tfi=tfi.lt(180).where(tfi.notna()).astype(float)
    out['int_metaloc4_prior_density']=metaloc4*density
    out['int_metaloc4_short_tfi']=metaloc4*short_tfi
    out['int_metaloc4_ecog_worsening']=metaloc4*worsen
    out['int_prior_pd_density']=prior_pd*density
    out['int_ecog_max_density']=ecog_max*density
    out['int_stage4_density']=stage4*density
    out['int_grade_ecog_max']=grade*ecog_max
    out['int_metastatic_count_density']=sites*density
    return out.replace([np.inf,-np.inf],np.nan)

obs_train=observation_view(train_tables,train.index); obs_test=observation_view(test_tables,test.index)
feature_family.update({col:'observation' for col in obs_train})
X_train=pd.concat([X_train,obs_train],axis=1).copy(); X_test=pd.concat([X_test,obs_test],axis=1).copy()
interaction_train=interaction_view(X_train); interaction_test=interaction_view(X_test)
feature_family.update({col:'interaction' for col in interaction_train})
X_train=pd.concat([X_train,interaction_train],axis=1).copy(); X_test=pd.concat([X_test,interaction_test],axis=1).copy()

def availability_frame(X,tables,index):
    out=pd.DataFrame(index=index)
    out['has_prior']=num(X.get('has_prior_med',pd.Series(0,index=index))).fillna(0).gt(0)
    out['has_ecog']=num(X.get('ecog_last',pd.Series(np.nan,index=index))).notna()
    out['has_qol']=num(X.get('obs_qs1_present',pd.Series(0,index=index))).fillna(0).gt(0) | num(X.get('obs_qs2_present',pd.Series(0,index=index))).fillna(0).gt(0)
    out['has_vitals']=num(X.get('obs_vs_present',pd.Series(0,index=index))).fillna(0).gt(0)
    out['route']=np.select([out.has_prior&out.has_ecog,out.has_prior&~out.has_ecog,~out.has_prior&out.has_ecog],
                           ['complete','missing_ecog','no_prior'],default='sparse')
    return out

availability_train=availability_frame(X_train,train_tables,train.index)
availability_test=availability_frame(X_test,test_tables,test.index)
availability_summary=(availability_train.assign(event=event.to_numpy()).groupby('route').agg(n=('event','size'),events=('event','sum'),event_rate=('event','mean')))
display(availability_summary.round(3))
''')

md('''
## 8 · Fixed panels and hierarchical fallback rules

Heads are trained on the full outer-training fold for stability, but use only the views
available to their route.  The specialized prediction is shrunk back toward M06.  This
is partial specialization rather than four small independent models.
''')
code(r'''
def nonconstant_columns(frame,columns,rows=None):
    view=frame.iloc[rows] if rows is not None else frame
    return list(dict.fromkeys(c for c in columns if c in frame and view[c].notna().any() and view[c].nunique(dropna=True)>1))

BASE_COLS=nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c)=='baseline'])
PRIOR_COLS=nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c)=='prior'])
ECOG_COLS=nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c)=='ecog'])
SUPPORT_COLS=nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c) in {'qol','vitals'}])
OBS_COLS=nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c)=='observation'])
INT_COLS=nonconstant_columns(X_train,[c for c in X_train if feature_family.get(c)=='interaction'])

COMPLETE_NOINT=list(dict.fromkeys(BASE_COLS+PRIOR_COLS+ECOG_COLS+OBS_COLS))
COMPLETE_COLS=list(dict.fromkeys(COMPLETE_NOINT+INT_COLS))
MISSING_ECOG_COLS=list(dict.fromkeys(BASE_COLS+PRIOR_COLS+OBS_COLS+[c for c in INT_COLS if 'ecog' not in c]))
NO_PRIOR_CORE_COLS=list(dict.fromkeys(BASE_COLS+ECOG_COLS+OBS_COLS+[c for c in INT_COLS if 'density' not in c and 'tfi' not in c and 'prior' not in c]))
NO_PRIOR_SUPPORT_COLS=list(dict.fromkeys(NO_PRIOR_CORE_COLS+SUPPORT_COLS))

panel_inventory=pd.DataFrame([
    {'panel':'complete','features':len(COMPLETE_COLS)},
    {'panel':'complete_no_interactions','features':len(COMPLETE_NOINT)},
    {'panel':'missing_ecog','features':len(MISSING_ECOG_COLS)},
    {'panel':'no_prior_core','features':len(NO_PRIOR_CORE_COLS)},
    {'panel':'no_prior_support','features':len(NO_PRIOR_SUPPORT_COLS)},
    {'panel':'m06_anchor','features':len(M06_COLUMNS)},
])
display(panel_inventory)
''')

md('''
## 9 · Fingerprinted three-stage folds

Development selects a short architecture list.  Selection seeds choose one primary and
one runner-up.  Locked seeds confirm the already selected primary; they do not retune
features or weights.
''')
code(r'''
PHASE_SEEDS={'development':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS}
ARCH_FOLDS={}; fold_balance=[]
for phase,seeds in PHASE_SEEDS.items():
    for seed in seeds:
        splitter=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
            ARCH_FOLDS[phase,seed,fold]=(tr,va)
            fold_balance.append({'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                                 'complete':int(availability_train.iloc[va].route.eq('complete').sum()),
                                 'missing_ecog':int(availability_train.iloc[va].route.eq('missing_ecog').sum()),
                                 'no_prior':int(availability_train.iloc[va].route.eq('no_prior').sum()),
                                 'sparse':int(availability_train.iloc[va].route.eq('sparse').sum())})
fold_balance=pd.DataFrame(fold_balance)
display(fold_balance.groupby('phase').agg(folds=('fold','size'),events_min=('events','min'),events_max=('events','max'),sparse_max=('sparse','max')))

feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M081_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,
    'folds':N_FOLDS,'dev':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS,'cat_iter':CAT_ITER,'aft_iter':AFT_ITER},sort_keys=True,default=list).encode()).hexdigest()
print('Run fingerprint:',RUN_SIGNATURE[:16])
''')

md('''
## 10 · Fold-local component models

Every imputer, encoder, clip boundary, scaler and model is fitted inside the outer fold.
Raw predictions are converted to percentiles of that model's outer-training predictions
before components are blended.
''')
code(r'''
def safe_columns(frame,columns,tr):
    return nonconstant_columns(frame,columns,tr)

def fit_custom_cox(columns,tr,va,alpha=.10,l1_ratio=.10):
    columns=safe_columns(X_train,columns,tr)
    state,zfit=fit_design(X_train.iloc[tr],columns)
    ztr=apply_design(state,X_train.iloc[tr]); zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    y=Surv.from_arrays(event.iloc[tr].astype(bool),duration.iloc[tr].to_numpy(float))
    model=CoxnetSurvivalAnalysis(l1_ratio=l1_ratio,alphas=[alpha],max_iter=100000,tol=1e-7).fit(zfit,y)
    coef=np.asarray(model.coef_).reshape(-1)
    importance={name:float(coef[i]) for i,name in enumerate(state.names) if i<len(coef)}
    return model.predict(ztr),model.predict(zva),model.predict(zte),importance

def fit_custom_aft(columns,tr,va,seed):
    columns=safe_columns(X_train,columns,tr)
    state,zfit=fit_design(X_train.iloc[tr],columns)
    ztr=apply_design(state,X_train.iloc[tr]); zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    dfit=xgb.DMatrix(zfit); dtr=xgb.DMatrix(ztr); dva=xgb.DMatrix(zva); dte=xgb.DMatrix(zte)
    lower=duration.iloc[tr].to_numpy(float); upper=np.where(event.iloc[tr].to_numpy(bool),lower,np.inf)
    dfit.set_float_info('label_lower_bound',lower); dfit.set_float_info('label_upper_bound',upper)
    cfg={'objective':'survival:aft','eval_metric':'aft-nloglik','aft_loss_distribution':'normal','aft_loss_distribution_scale':1.,
         'max_depth':2,'eta':.03,'min_child_weight':20,'subsample':.8,'colsample_bytree':.8,'alpha':.2,'lambda':5,
         'tree_method':'hist','nthread':2,'seed':int(seed)}
    model=xgb.train(cfg,dfit,num_boost_round=AFT_ITER,verbose_eval=False)
    raw=model.get_score(importance_type='gain')
    importance={state.names[int(k[1:])]:float(v) for k,v in raw.items() if k.startswith('f') and k[1:].isdigit() and int(k[1:])<len(state.names)}
    return -model.predict(dtr),-model.predict(dva),-model.predict(dte),importance

def fit_custom_cat(columns,tr,va,seed):
    columns=safe_columns(X_train,columns,tr)
    fit,cats,clip=cat_frame(X_train.iloc[tr],columns); train_pred,_,_=cat_frame(X_train.iloc[tr],columns,clip)
    valid,_,_=cat_frame(X_train.iloc[va],columns,clip); test_frame,_,_=cat_frame(X_test,columns,clip)
    label=np.where(event.iloc[tr].to_numpy(bool),duration.iloc[tr],-duration.iloc[tr])
    iterations=30 if SMOKE else (180 if FAST else 450)
    model=CatBoostRegressor(loss_function='Cox',iterations=iterations,depth=2,learning_rate=.03,l2_leaf_reg=20,
                            random_seed=int(seed),verbose=False,allow_writing_files=False,thread_count=2).fit(
                                Pool(fit,label,cat_features=cats),verbose=False)
    importance=dict(zip(columns,model.get_feature_importance(Pool(fit,label,cat_features=cats))))
    return model.predict(train_pred),model.predict(valid),model.predict(test_frame),importance

def calibrate_component(payload):
    tr,va,te,imp=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),'te':training_percentile(tr,te),'importance':imp}
''')

md('''
## 11 · Prespecified residual architectures

Only these architectures may compete.  `E1_stability` reflects M08's development-weight
pattern; `E2_no_cat` tests whether CatBoost diversity is worth its weakness; ablations
remove interactions or conditional supportive measurements.  Sparse patients always
remain on M06.
''')
code(r'''
CANDIDATES={
 'M06_anchor':{'complete':{'m06':1.},'lambda_complete':0.,'lambda_missing':0.,'lambda_no_prior':0.},
 'E0_equal4':{'complete':{'m06':.25,'complete_cox':.25,'complete_aft':.25,'complete_cat':.25},'lambda_complete':1.,'lambda_missing':.5,'lambda_no_prior':.5},
 'E1_stability':{'complete':{'m06':.50,'complete_cox':.20,'complete_aft':.25,'complete_cat':.05},'lambda_complete':1.,'lambda_missing':.5,'lambda_no_prior':.5},
 'E2_no_cat':{'complete':{'m06':.50,'complete_cox':.20,'complete_aft':.30},'lambda_complete':1.,'lambda_missing':.5,'lambda_no_prior':.5},
 'E3_conservative':{'complete':{'m06':.60,'complete_cox':.15,'complete_aft':.20,'complete_cat':.05},'lambda_complete':.75,'lambda_missing':.25,'lambda_no_prior':.25},
 'E4_no_interactions':{'complete':{'m06':.50,'complete_cox_noint':.20,'complete_aft_noint':.25,'complete_cat_noint':.05},'lambda_complete':1.,'lambda_missing':.5,'lambda_no_prior':.5},
 'E5_no_support':{'complete':{'m06':.50,'complete_cox':.20,'complete_aft':.25,'complete_cat':.05},'lambda_complete':1.,'lambda_missing':.5,'lambda_no_prior':.5,'no_prior_component':'no_prior_core'},
}

def normalized_blend(components,weights,part):
    available=[(name,float(weight)) for name,weight in weights.items() if name in components and weight>0]
    total=sum(weight for _,weight in available)
    return sum((weight/total)*components[name][part] for name,weight in available)

def route_candidate(name,components,part,routes):
    anchor=components['m06'][part].copy(); cfg=CANDIDATES[name]
    if name=='M06_anchor': return anchor
    final=anchor.copy()
    complete=normalized_blend(components,cfg['complete'],part)
    missing=.60*anchor+.40*components['missing_cox'][part]
    no_prior_name=cfg.get('no_prior_component','no_prior_support')
    no_prior=.60*anchor+.40*components[no_prior_name][part]
    for route,specialized,shrinkage in [
        ('complete',complete,cfg['lambda_complete']),('missing_ecog',missing,cfg['lambda_missing']),
        ('no_prior',no_prior,cfg['lambda_no_prior'])]:
        mask=np.asarray(routes)==route
        final[mask]=anchor[mask]+shrinkage*(specialized[mask]-anchor[mask])
    return final
''')

md('''
## 12 · Component-once cross-validation engine

Models are fitted once per fold and reused by every prespecified architecture.  This
makes ablations paired and prevents hyperparameter searches from multiplying compute.
Checkpoints are accepted only when their complete fingerprint matches.
''')
code(r'''
def required_components(candidate_names):
    required={'m06'}
    for name in candidate_names:
        if name=='M06_anchor': continue
        cfg=CANDIDATES[name]
        required.update(k for k,v in cfg['complete'].items() if k!='m06' and v>0)
        required.add('missing_cox')
        required.add(cfg.get('no_prior_component','no_prior_support'))
    return required

def fit_components(tr,va,seed,required):
    fitters={
      'm06':lambda:fit_m06_cox(tr,va),
      'complete_cox':lambda:fit_custom_cox(COMPLETE_COLS,tr,va),
      'complete_aft':lambda:fit_custom_aft(COMPLETE_COLS,tr,va,seed),
      'complete_cat':lambda:fit_custom_cat(COMPLETE_COLS,tr,va,seed),
      'missing_cox':lambda:fit_custom_cox(MISSING_ECOG_COLS,tr,va),
      'no_prior_support':lambda:fit_custom_cox(NO_PRIOR_SUPPORT_COLS,tr,va),
      'no_prior_core':lambda:fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va),
      'complete_cox_noint':lambda:fit_custom_cox(COMPLETE_NOINT,tr,va),
      'complete_aft_noint':lambda:fit_custom_aft(COMPLETE_NOINT,tr,va,seed),
      'complete_cat_noint':lambda:fit_custom_cat(COMPLETE_NOINT,tr,va,seed),
    }
    return {name:calibrate_component(fitters[name]()) for name in sorted(required)}

def run_architecture_phase(phase,candidate_names):
    seeds=PHASE_SEEDS[phase]; required=required_components(candidate_names)
    meta={'run_signature':RUN_SIGNATURE,'phase':phase,'seeds':list(seeds),'candidates':list(candidate_names),'required':sorted(required)}
    token=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:12]
    checkpoint=CACHE_DIR/f'm081_{phase}_{token}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==meta:
            print('Loaded fingerprinted',phase,'checkpoint',checkpoint.name); return payload
    oof={name:{seed:np.full(len(train),np.nan) for seed in seeds} for name in candidate_names}
    tests={name:[] for name in candidate_names}; trial_tests=[]; folds=[]; importance=[]
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            tr,va=ARCH_FOLDS[phase,seed,fold]; components=fit_components(tr,va,seed*100+fold,required)
            va_routes=availability_train.iloc[va].route.to_numpy(); te_routes=availability_test.route.to_numpy()
            for name in candidate_names:
                pred=route_candidate(name,components,'va',va_routes); oof[name][seed][va]=pred
                tests[name].append(route_candidate(name,components,'te',te_routes))
                folds.append({'phase':phase,'candidate':name,'seed':seed,'fold':fold,'n':len(va),
                              'events':int(event.iloc[va].sum()),'c_index':harrell_c(duration.iloc[va],event.iloc[va],pred)})
            # Diagnostic only: no trial promotion may be inferred from registry outcomes.
            trial_component='complete_cox' if 'complete_cox' in components else ('complete_cox_noint' if 'complete_cox_noint' in components else 'm06')
            trial_tests.append(.80*components['m06']['te']+.20*components[trial_component]['te'])
            for component,payload in components.items():
                for feature,value in payload['importance'].items():
                    importance.append({'phase':phase,'seed':seed,'fold':fold,'component':component,'feature':feature,'importance':float(value)})
            print(phase,seed,fold,{name:round(folds[-len(candidate_names)+i]['c_index'],4) for i,name in enumerate(candidate_names)})
    repeats=[]
    for name in candidate_names:
        for seed in seeds: repeats.append({'phase':phase,'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,oof[name][seed])})
    payload={'metadata':meta,'oof':oof,'tests':tests,'trial_tests':trial_tests,'folds':pd.DataFrame(folds),
             'repeats':pd.DataFrame(repeats),'importance':pd.DataFrame(importance)}
    joblib.dump(payload,checkpoint,compress=3); return payload

def architecture_summary(payload):
    repeats=payload['repeats']; folds=payload['folds']
    out=repeats.groupby('candidate').pooled_c.agg(['mean','std','min','max']); out['std']=out['std'].fillna(0)
    out['mean_fold']=folds.groupby('candidate').c_index.mean(); out['worst_fold']=folds.groupby('candidate').c_index.min()
    out['stability_score']=out['mean']-.5*out['std']+.10*(out['worst_fold']-out['mean'])
    return out.sort_values('stability_score',ascending=False)
''')

md('''
## 13 · Development screening

Development may remove architectures but cannot change their weights.  The three best
challengers by stability score advance; M06 always advances as the paired reference.
''')
code(r'''
development_names=list(CANDIDATES)
development=run_architecture_phase('development',development_names)
development_summary=architecture_summary(development); display(development_summary.round(4))
development_challengers=[x for x in development_summary.index if x!='M06_anchor'][:3]
SELECTION_CANDIDATES=['M06_anchor']+development_challengers
print('Advanced to selection:',SELECTION_CANDIDATES)
''')

md('''
## 14 · Selection validation

Selection chooses the primary and runner-up once.  Locked confirmation cannot change
which candidate is primary.
''')
code(r'''
selection=run_architecture_phase('selection',SELECTION_CANDIDATES)
selection_summary=architecture_summary(selection); display(selection_summary.round(4))
selection_challengers=[x for x in selection_summary.index if x!='M06_anchor']
SELECTED_PRIMARY=selection_challengers[0]
SELECTED_RUNNER_UP=selection_challengers[1] if len(selection_challengers)>1 else selection_challengers[0]
LOCKED_CANDIDATES=['M06_anchor',SELECTED_PRIMARY]+([SELECTED_RUNNER_UP] if SELECTED_RUNNER_UP!=SELECTED_PRIMARY else [])
print('Frozen before locked confirmation | primary:',SELECTED_PRIMARY,'| runner-up:',SELECTED_RUNNER_UP)
''')

md('''
## 15 · Locked confirmation and registry promotion gate

The selected primary must improve mean paired folds, win across seeds, avoid a severe
worst-seed loss, and achieve at least 0.80 bootstrap probability of a positive delta.
''')
code(r'''
locked=run_architecture_phase('locked',LOCKED_CANDIDATES)
locked_summary=architecture_summary(locked); display(locked_summary.round(4))

def mean_seed_oof(payload,name): return np.mean(np.vstack([payload['oof'][name][s] for s in PHASE_SEEDS[payload['metadata']['phase']]]),axis=0)

def promotion_gate(payload,candidate,reference='M06_anchor'):
    fold_wide=payload['folds'].pivot_table(index=['seed','fold'],columns='candidate',values='c_index')
    fold_delta=fold_wide[candidate]-fold_wide[reference]
    repeat_wide=payload['repeats'].pivot(index='seed',columns='candidate',values='pooled_c')
    seed_delta=repeat_wide[candidate]-repeat_wide[reference]
    needed=max(1,math.ceil(.80*len(seed_delta)))
    result={'candidate':candidate,'mean_fold_delta':float(fold_delta.mean()),'fold_win_rate':float(fold_delta.gt(0).mean()),
            'worst_fold_delta':float(fold_delta.min()),'positive_seeds':int(seed_delta.gt(0).sum()),'required_positive_seeds':needed,
            'worst_seed_delta':float(seed_delta.min()),'mean_seed_delta':float(seed_delta.mean())}
    result['structural_pass']=bool(result['mean_fold_delta']>=.002 and result['fold_win_rate']>=.60 and
                                   result['positive_seeds']>=needed and result['worst_seed_delta']>=-.005)
    return result

registry_gate=promotion_gate(locked,SELECTED_PRIMARY)
m06_oof=mean_seed_oof(locked,'M06_anchor'); primary_oof=mean_seed_oof(locked,SELECTED_PRIMARY)
rng=np.random.default_rng(8101); bootstrap_delta=[]
for _ in range(BOOTSTRAPS):
    idx=rng.integers(0,len(train),len(train)); base=harrell_c(duration.iloc[idx],event.iloc[idx],m06_oof[idx])
    bootstrap_delta.append(harrell_c(duration.iloc[idx],event.iloc[idx],primary_oof[idx])-base)
bootstrap_delta=np.asarray(bootstrap_delta,float)
bootstrap_report={'mean_delta':float(np.nanmean(bootstrap_delta)),'ci_low':float(np.nanquantile(bootstrap_delta,.025)),
                  'ci_high':float(np.nanquantile(bootstrap_delta,.975)),'probability_positive':float(np.nanmean(bootstrap_delta>0))}
PROMOTE_REGISTRY=bool(registry_gate['structural_pass'] and bootstrap_report['mean_delta']>0 and bootstrap_report['probability_positive']>=.80)
PROMOTE_TRIAL=False
display(pd.DataFrame([registry_gate])); display(pd.DataFrame([bootstrap_report]))
print('PROMOTE_REGISTRY:',PROMOTE_REGISTRY,'| PROMOTE_TRIAL:',PROMOTE_TRIAL)
''')

md('''
## 16 · Availability slices and pairwise correction/damage

This analysis uses the locked, already selected primary.  Long-censored high-risk cases
are not labeled false positives.  Pair diagnostics match the C-index's permissible-pair
logic directly.
''')
code(r'''
def slice_metric(name,mask):
    mask=np.asarray(mask,bool); n=int(mask.sum()); events=int(event.iloc[np.where(mask)[0]].sum()) if n else 0
    return {'slice':name,'n':n,'events':events,'m06_c':harrell_c(duration[mask],event[mask],m06_oof[mask]),
            'primary_c':harrell_c(duration[mask],event[mask],primary_oof[mask])}

slices=[slice_metric('all',np.ones(len(train),bool))]
for route in ['complete','missing_ecog','no_prior','sparse']:
    slices.append(slice_metric('route_'+route,availability_train.route.eq(route)))
for label,mask in [('age_lt3',num(train.AGEGROUP).lt(3)),('age_ge3',num(train.AGEGROUP).ge(3)),
                   ('stage4',num(train.STAGEBSL).eq(8)),('metaloc4',num(train.METALOC4).eq(1))]:
    slices.append(slice_metric(label,mask.fillna(False)))
slice_results=pd.DataFrame(slices); slice_results['delta']=slice_results.primary_c-slice_results.m06_c
display(slice_results.round(4))

pairs,_,_=permissible_pairs(duration,event,min(500000,max(PAIR_CAP,500000)),8102)
def pair_score(risk):
    diff=np.asarray(risk)[pairs[:,0]]-np.asarray(risk)[pairs[:,1]]
    return np.where(diff>0,1.,np.where(diff==0,.5,0.))
base_pair=pair_score(m06_oof); new_pair=pair_score(primary_oof)
pair_audit=pd.DataFrame({'earlier':pairs[:,0],'later':pairs[:,1],'m06':base_pair,'primary':new_pair})
pair_audit['fixed']=(pair_audit.primary>pair_audit.m06)
pair_audit['broken']=(pair_audit.primary<pair_audit.m06)
pair_audit['earlier_route']=availability_train.route.to_numpy()[pair_audit.earlier]
pair_summary=pair_audit.groupby('earlier_route').agg(pairs=('earlier','size'),fixed=('fixed','sum'),broken=('broken','sum'))
pair_summary['net_gain']=pair_summary.fixed-pair_summary.broken
display(pair_summary)
''')

md('''
## 17 · METALOC4 robustness audit

The masked site is never assigned an anatomical interpretation.  The audit checks
prevalence, outcome separation, fold stability, adjustment sensitivity and train/test
shift before accepting its predictive role.
''')
code(r'''
from lifelines import KaplanMeierFitter, CoxPHFitter

metaloc4=num(train.get('METALOC4',pd.Series(np.nan,index=train.index)))
metaloc_rows=[]
for value in [0,1]:
    mask=metaloc4.eq(value)
    metaloc_rows.append({'cohort':'train','value':value,'n':int(mask.sum()),'prevalence_%':100*mask.mean(),
                         'event_rate':event[mask].mean(),'median_observed_day':observed_time[mask].median()})
for study in sorted(test_study.unique()):
    values=num(test.loc[test_study.eq(study),'METALOC4']) if 'METALOC4' in test else pd.Series(dtype=float)
    metaloc_rows.append({'cohort':f'test_study{study}','value':1,'n':int(values.eq(1).sum()),'prevalence_%':100*values.eq(1).mean(),
                         'event_rate':np.nan,'median_observed_day':np.nan})
metaloc_audit=pd.DataFrame(metaloc_rows); display(metaloc_audit.round(3))

cox_data=pd.DataFrame({'time':duration,'event':event,'METALOC4':metaloc4,'stage4':num(train.STAGEBSL).eq(8).astype(float),
                       'age':num(train.AGEGROUP),'ecog':num(X_train.get('ecog_max')),'prior_density':num(X_train.get('prior_courses_per_year'))})
cox_data=cox_data.dropna(subset=['time','event','METALOC4'])
for col in ['age','ecog','prior_density']: cox_data[col]=cox_data[col].fillna(cox_data[col].median())
try:
    audit_cox=CoxPHFitter(penalizer=.1).fit(cox_data,duration_col='time',event_col='event')
    metaloc_hr=float(np.exp(audit_cox.params_['METALOC4'])); metaloc_p=float(audit_cox.summary.loc['METALOC4','p'])
except Exception as exc:
    metaloc_hr=np.nan; metaloc_p=np.nan; print('Adjusted METALOC4 Cox audit unavailable:',exc)
print('Adjusted METALOC4 HR:',round(metaloc_hr,3) if np.isfinite(metaloc_hr) else np.nan,'| p:',metaloc_p)

fig,ax=plt.subplots(figsize=(7,5)); km=KaplanMeierFitter()
for value,color in [(0,COLORS[0]),(1,COLORS[4])]:
    mask=metaloc4.eq(value); km.fit(duration[mask],event_observed=event[mask],label=f'METALOC4={value}').plot_survival_function(ax=ax,ci_show=True,color=color)
ax.set(title='Post-landmark PFS by masked METALOC4',xlabel='Days after Day 99',ylabel='PFS probability'); plt.show()
''')

md('''
## 18 · Feature stability and transport audit

Importance is summarized across locked folds.  Transport diagnostics are descriptive;
the six downloaded placeholders can validate schema but cannot estimate hidden shift.
''')
code(r'''
importance=locked['importance'].copy()
if len(importance):
    importance['abs_importance']=importance.importance.abs()
    feature_stability=(importance.groupby(['component','feature']).agg(mean_abs=('abs_importance','mean'),sd=('abs_importance','std'),folds=('fold','size')).reset_index()
                       .sort_values(['component','mean_abs'],ascending=[True,False]))
    display(feature_stability.groupby('component',group_keys=False).head(12).round(4))
else: feature_stability=pd.DataFrame()

def psi_stat(train_values,test_values,bins=10):
    a=pd.to_numeric(train_values,errors='coerce').dropna().to_numpy(float); b=pd.to_numeric(test_values,errors='coerce').dropna().to_numpy(float)
    if len(a)<10 or len(b)<3:return np.nan
    edges=np.unique(np.quantile(a,np.linspace(0,1,bins+1)))
    if len(edges)<3:return np.nan
    edges[0],edges[-1]=-np.inf,np.inf; pa=np.histogram(a,bins=edges)[0]/len(a); pb=np.histogram(b,bins=edges)[0]/len(b)
    pa=np.clip(pa,1e-6,None); pb=np.clip(pb,1e-6,None); return float(np.sum((pb-pa)*np.log(pb/pa)))

transport=[]
audit_cols=list(dict.fromkeys(BASE_COLS+PRIOR_COLS+ECOG_COLS+OBS_COLS+INT_COLS))
for study in sorted(test_study.unique()):
    mask=test_study.eq(study)
    for col in audit_cols:
        if col in CATEGORICAL: continue
        transport.append({'studytype':int(study),'feature':col,'family':feature_family.get(col),'train_missing':X_train[col].isna().mean(),
                          'test_missing':X_test.loc[mask,col].isna().mean(),'psi':psi_stat(X_train[col],X_test.loc[mask,col])})
transport_shift=pd.DataFrame(transport)
if PLACEHOLDER: print('PLACEHOLDER GUARD: shift statistics are schema diagnostics only.')
display(transport_shift.assign(missing_delta=lambda d:d.test_missing-d.train_missing).sort_values(['studytype','psi'],ascending=[True,False]).head(30).round(3))
''')

md('''
## 19 · Controlled domain-specific submissions

- A: M06 in both domains.
- B: selected registry head, M06 trial head — the only promotable M08.1 candidate.
- C: B plus a 20% experimental compact trial correction — diagnostic only.
- D: runner-up registry head, M06 trial head.

The primary file is B only when the registry gate passes.  The trial experiment is never
selected automatically because no trial outcomes are available.
''')
code(r'''
def mean_test(payload,name): return np.mean(np.vstack(payload['tests'][name]),axis=0)

m06_test=mean_test(locked,'M06_anchor')
selected_test=mean_test(locked,SELECTED_PRIMARY)
runner_test=mean_test(locked,SELECTED_RUNNER_UP) if SELECTED_RUNNER_UP in locked['tests'] else selected_test
trial_experimental=np.mean(np.vstack(locked['trial_tests']),axis=0)
trial_mask=test_study.eq(1).to_numpy()

risk_a=rank_study(m06_test,test_study)
risk_b=rank_study(np.where(trial_mask,m06_test,selected_test),test_study)
risk_c=rank_study(np.where(trial_mask,trial_experimental,selected_test),test_study)
risk_d=rank_study(np.where(trial_mask,m06_test,runner_test),test_study)
primary_risk=risk_b if PROMOTE_REGISTRY else risk_a
PRIMARY_NAME='B_registry' if PROMOTE_REGISTRY else 'A_M06'

sample_path=DATA_ROOT/'sample_submission.csv'
sample=pd.read_csv(sample_path,dtype={'USUBJID':'string'}) if sample_path.is_file() else pd.DataFrame({'USUBJID':test.index})
assert sample.USUBJID.notna().all() and sample.USUBJID.is_unique and set(sample.USUBJID)==set(test.index)
def write_submission(filename,risk):
    mapping=pd.Series(np.asarray(risk,float),index=test.index)
    out=pd.DataFrame({'USUBJID':sample.USUBJID,'prediction':sample.USUBJID.map(mapping)})
    assert out.USUBJID.is_unique and out.prediction.notna().all() and np.isfinite(out.prediction).all()
    path=OUTPUT_DIR/filename; out.to_csv(path,index=False); return str(path)

submission_files={
 'A_M06':write_submission('submission_m081_A_M06.csv',risk_a),
 'B_registry':write_submission('submission_m081_B_registry.csv',risk_b),
 'C_trial_experimental':write_submission('submission_m081_C_trial_experimental.csv',risk_c),
 'D_registry_runner_up':write_submission('submission_m081_D_registry_runner_up.csv',risk_d),
 'primary':write_submission('submission.csv',primary_risk),
}
prediction_audit=[]
for name,risk in {'A_M06':risk_a,'B_registry':risk_b,'C_trial_experimental':risk_c,'D_registry_runner_up':risk_d,'primary':primary_risk}.items():
    for study in sorted(test_study.unique()):
        values=risk[test_study.eq(study)]; prediction_audit.append({'submission':name,'studytype':int(study),'n':len(values),'min':values.min(),'median':np.median(values),'max':values.max(),'unique':np.unique(values).size})
display(pd.DataFrame(prediction_audit).round(4)); print('Primary:',PRIMARY_NAME); print(json.dumps(submission_files,indent=2))
''')

md('''
## 20 · Evidence ledger and reproducibility bundle

The manifest distinguishes model selection from locked confirmation and registry
promotion from unsupported trial experimentation.  Patient-level outputs should remain
private when competition rules or clinical confidentiality require it.
''')
code(r'''
OUTPUT_TABLES={
 'm081_feature_inventory.csv':pd.DataFrame({'feature':X_train.columns,'family':[feature_family.get(c) for c in X_train],
                                            'coverage_pct':[100*X_train[c].notna().mean() for c in X_train]}),
 'm081_availability_summary.csv':availability_summary.reset_index(),
 'm081_fold_balance.csv':fold_balance,
 'm081_development_folds.csv':development['folds'],
 'm081_development_repeats.csv':development['repeats'],
 'm081_selection_folds.csv':selection['folds'],
 'm081_selection_repeats.csv':selection['repeats'],
 'm081_locked_folds.csv':locked['folds'],
 'm081_locked_repeats.csv':locked['repeats'],
 'm081_slice_results.csv':slice_results,
 'm081_pair_summary.csv':pair_summary.reset_index(),
 'm081_metaloc4_audit.csv':metaloc_audit,
 'm081_transport_shift.csv':transport_shift,
}
if len(feature_stability): OUTPUT_TABLES['m081_feature_stability.csv']=feature_stability
for filename,frame in OUTPUT_TABLES.items(): frame.to_csv(OUTPUT_DIR/filename,index=False)

def clean_records(frame,index_name='candidate'):
    value=frame.reset_index().rename(columns={frame.index.name or 'index':index_name})
    return json.loads(value.replace({np.nan:None,np.inf:None,-np.inf:None}).to_json(orient='records'))

manifest={
 'version':M081_VERSION,'fingerprints':{'data':DATA_SIGNATURE,'features':feature_signature,'run':RUN_SIGNATURE},
 'data':{'train_rows':len(train),'events':int(event.sum()),'test_rows':len(test),'placeholder':PLACEHOLDER,
         'test_study_counts':{str(k):int(v) for k,v in test_study.value_counts().sort_index().items()}},
 'runtime':{'mode':'smoke' if SMOKE else ('fast' if FAST else 'full'),'folds':N_FOLDS,
            'development_seeds':list(DEV_SEEDS),'selection_seeds':list(SELECT_SEEDS),'locked_seeds':list(LOCKED_SEEDS)},
 'panels':clean_records(panel_inventory,'panel_id'),'development_summary':clean_records(development_summary),
 'selection_summary':clean_records(selection_summary),'locked_summary':clean_records(locked_summary),
 'selection':{'primary':SELECTED_PRIMARY,'runner_up':SELECTED_RUNNER_UP,'locked_candidates':LOCKED_CANDIDATES},
 'promotion':{'registry':PROMOTE_REGISTRY,'trial':PROMOTE_TRIAL,'registry_gate':registry_gate,'bootstrap':bootstrap_report,
              'primary_submission':PRIMARY_NAME},
 'submissions':submission_files,
 'guard':'Predictive ranking only. No causal treatment claims. Trial head remains M06 without labeled trial evidence.'
}
(OUTPUT_DIR/'M081_MANIFEST.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
joblib.dump({'manifest':manifest,'selected_primary':SELECTED_PRIMARY,'selected_runner_up':SELECTED_RUNNER_UP,
             'm06_oof':m06_oof,'primary_oof':primary_oof},CACHE_DIR/f'M081_FINAL_{RUN_SIGNATURE[:12]}.joblib',compress=3)
print(json.dumps(manifest['promotion'],indent=2)); print('Saved M08.1 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 21 · How to read the result honestly

1. Stop if the M06 74-feature contract is not reproduced in a full run.
2. The selected primary is frozen before locked confirmation.
3. A confidence interval crossing zero means the gain remains uncertain even if promoted.
4. Route-specific results with few events are diagnostic, not stable estimates.
5. The QoL/vital block survives only if the no-prior architecture advances.
6. CatBoost survives only if the no-Cat ablation does not win selection.
7. METALOC4 is masked predictive association, never an anatomical or causal claim.
8. The trial experiment is never the automatic primary submission.
9. Placeholder test rows validate code and schema only.
10. Before a final competition rerun, set `NOVARTIS_M081_FORCE_FEATURES=1` and
    `NOVARTIS_M081_FORCE_MODELS=1` once and archive the manifest with the submission.
''')

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "colab": {"name": "NOVARTIS_M081_DOMAIN_AWARE_RESIDUAL_SURVIVAL_MASTER.ipynb", "provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

canonical = ROOT / "notebooks" / "NOVARTIS_M081_DOMAIN_AWARE_RESIDUAL_SURVIVAL_MASTER.ipynb"
root_copy = ROOT / "Novartis M08.1.ipynb"
canonical.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
root_copy.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
print("Wrote", canonical, "and", root_copy, "with", len(cells), "cells")
