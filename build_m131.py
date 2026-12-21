"""Generate M13.1 localized dual-stratum survival master notebook."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT=Path(__file__).parent
BASE=ROOT/'notebooks'/'NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb'
if not BASE.is_file(): raise FileNotFoundError('Build M13 before M13.1.')
source_nb=json.loads(BASE.read_text())
# Keep the audited contract, shared feature factories, survival primitives, signal
# factory and frozen route/reliability definitions. Replace every M13 model cell.
cells=copy.deepcopy(source_nb['cells'][:41])


def joined(value): return ''.join(value) if isinstance(value,list) else (value or '')
def set_source(cell,value): cell['source']=dedent(value).strip('\n').splitlines(keepends=True)


for i,cell in enumerate(cells,1):
    cell['id']=f'm131-{i:03d}'
    text=joined(cell.get('source'))
    text=text.replace('NOVARTIS_M13_','NOVARTIS_M131_').replace('m13_cache','m131_cache')
    text=text.replace('m13_compact_features_','m131_compact_features_').replace('m13_signals_','m131_signals_')
    text=text.replace('M13_SHARED_VERSION','M131_SHARED_VERSION').replace("M13_VERSION='1.0.0'","M131_VERSION='1.0.0'")
    set_source(cell,text)

set_source(cells[0],r'''
# Novartis M13.1 — Localized dual-stratum decision engine

M13.1 exploits two findings and freezes everything else. Registry patients retain M08.1
except for a validated sparse-route Extra Survival Trees correction. Trial patients retain
M06 except for a validated 10% CatBoost correction whose unweighted and density-weighted
forms are compared directly.

Registry and trial branches have independent gates and are composed only after both
decisions are final. Development, selection and locked seed banks have distinct roles.
SMOKE and FAST can inspect mechanics but can never promote a challenger.
''')


def md(value):
    cells.append({'cell_type':'markdown','id':f'm131-{len(cells)+1:03d}','metadata':{},
                  'source':dedent(value).strip('\n').splitlines(keepends=True)})
def code(value):
    cells.append({'cell_type':'code','id':f'm131-{len(cells)+1:03d}','execution_count':None,'metadata':{},'outputs':[],
                  'source':dedent(value).strip('\n').splitlines(keepends=True)})


md('''
## 16 · Immutable M13.1 protocol

Development selects one sparse correction and one trial policy. Selection can only reject
the registry candidate. Locked confirmation is one-shot. Trial stress domains never vote.
All preprocessing, calibration and correction centering are outer-training local.
''')

code(r'''
from collections import Counter
from scipy.stats import spearmanr
from sksurv.ensemble import ExtraSurvivalTrees
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

M131_VERSION='1.0.0'
STAGE_SEEDS={'development':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS}
M131_FOLDS=3 if SMOKE else 5
EXTRA_ESTIMATORS=25 if SMOKE else (180 if FAST else 450)
TRIAL_MODEL_SEEDS=(13201,) if SMOKE else ((13201,13237) if FAST else (13201,13237,13259))
TRIAL_CAT_ITER=30 if SMOKE else (180 if FAST else 450)
M131_BOOTSTRAPS=30 if SMOKE else (300 if FAST else 1500)
SPARSE_CANDIDATES=['CONTROL']+[f'{form}{int(100*w):02d}' for form in ['RAW','CENTER'] for w in [.10,.20,.30]]
TRIAL_POLICIES=['CONTROL','UNWEIGHTED','WEIGHTED','SHIFT_AWARE']
print('Stages:',{k:list(v) for k,v in STAGE_SEEDS.items()},'| folds:',M131_FOLDS)
print('Sparse candidates:',SPARSE_CANDIDATES,'| trial policies:',TRIAL_POLICIES,'| trial seeds:',TRIAL_MODEL_SEEDS)
''')

md('''
## 17 · Stage-specific folds and exact M08.1

The M08.1 control is rebuilt identically in every fold. Extra Trees uses the same compact
pairwise-safe feature panel. Training-percentile calibration places both risks on a common
scale before any correction.
''')

code(r'''
STAGE_FOLDS={}; fold_balance=[]
for stage,seeds in STAGE_SEEDS.items():
  for seed in seeds:
    splitter=StratifiedKFold(M131_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
      STAGE_FOLDS[stage,seed,fold]=(tr,va)
      fold_balance.append({'stage':stage,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
        **{r:int(availability_train.iloc[va].route.eq(r).sum()) for r in ['complete','missing_ecog','no_prior','sparse']}})
fold_balance=pd.DataFrame(fold_balance)
display(fold_balance.groupby(['stage','seed']).agg(events_min=('events','min'),events_max=('events','max'),
        sparse_min=('sparse','min'),sparse_max=('sparse','max')))

def calibrate131(payload):
    tr,va,te,importance=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),
            'te':training_percentile(tr,te),'importance':importance}

def fit_m081_components131(tr,va,seed):
    return {'m06':calibrate131(fit_m06_cox(tr,va)),
      'complete_cox':calibrate131(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':calibrate131(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':calibrate131(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':calibrate131(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':calibrate131(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va))}

def m081_risk131(comp,part,routes):
    base=comp['m06'][part].copy(); out=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*comp['complete_cox'][part]+.25*comp['complete_aft'][part]+.05*comp['complete_cat'][part]
    missing=.80*base+.20*comp['missing_cox'][part]; no_prior=.80*base+.20*comp['no_prior_core'][part]
    out[routes=='complete']=complete[routes=='complete']; out[routes=='missing_ecog']=missing[routes=='missing_ecog']
    out[routes=='no_prior']=no_prior[routes=='no_prior']; return out

def fit_extra131(tr,va,seed):
    columns=safe_columns(X_train,PAIRWISE_COLS,tr); state,ztr=fit_design(X_train.iloc[tr],columns)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    y=Surv.from_arrays(event.iloc[tr].astype(bool),duration.iloc[tr].to_numpy(float))
    model=ExtraSurvivalTrees(n_estimators=EXTRA_ESTIMATORS,min_samples_leaf=max(8,len(tr)//50),
        max_features='sqrt',n_jobs=2,random_state=int(seed)).fit(ztr,y)
    return model.predict(ztr),model.predict(zva),model.predict(zte),{}
''')

md('''
## 18 · Cross-fitted sparse rescue library

Only validation/test patients classified as `sparse` are changed. Centered candidates
subtract the outer-training sparse median of `Extra − M08.1`, preserving route location.
Non-sparse predictions are asserted bit-identical to M08.1.
''')

code(r'''
def sparse_candidate(base,extra,routes,name,center=0.):
    out=base.copy(); mask=np.asarray(routes)=='sparse'
    if name=='CONTROL' or not mask.any(): return out
    form='CENTER' if name.startswith('CENTER') else 'RAW'; weight=int(name[-2:])/100
    if form=='RAW': out[mask]=(1-weight)*base[mask]+weight*extra[mask]
    else: out[mask]=base[mask]+weight*(extra[mask]-base[mask]-center)
    return out

feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
M131_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M131_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,
 'stages':{k:list(v) for k,v in STAGE_SEEDS.items()},'folds':M131_FOLDS,'sparse':SPARSE_CANDIDATES},sort_keys=True).encode()).hexdigest()
print('M13.1 fingerprint:',M131_RUN_SIGNATURE[:16])

def run_sparse_library():
    metadata={'signature':M131_RUN_SIGNATURE,'candidates':SPARSE_CANDIDATES}; checkpoint=CACHE_DIR/f'm131_sparse_{M131_RUN_SIGNATURE[:12]}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
      payload=joblib.load(checkpoint)
      if payload.get('metadata')==metadata: print('Loaded',checkpoint.name); return payload
    oof={stage:{name:{s:np.full(len(train),np.nan) for s in seeds} for name in SPARSE_CANDIDATES}
         for stage,seeds in STAGE_SEEDS.items()}
    tests={stage:{name:{s:[] for s in seeds} for name in SPARSE_CANDIDATES}
           for stage,seeds in STAGE_SEEDS.items()}
    m06_tests={stage:{s:[] for s in seeds} for stage,seeds in STAGE_SEEDS.items()}
    extra_tests={stage:{s:[] for s in seeds} for stage,seeds in STAGE_SEEDS.items()}
    rows=[]; corrections=[]; routes=availability_train.route.to_numpy(); test_routes=availability_test.route.to_numpy()
    for stage,seeds in STAGE_SEEDS.items():
      for seed in seeds:
       for fold in range(1,M131_FOLDS+1):
        tr,va=STAGE_FOLDS[stage,seed,fold]; fit_seed=seed*100+fold
        comp=fit_m081_components131(tr,va,fit_seed); extra=calibrate131(fit_extra131(tr,va,fit_seed+71))
        base_tr=m081_risk131(comp,'tr',routes[tr]); base_va=m081_risk131(comp,'va',routes[va]); base_te=m081_risk131(comp,'te',test_routes)
        sparse_tr=routes[tr]=='sparse'; center=float(np.median(extra['tr'][sparse_tr]-base_tr[sparse_tr])) if sparse_tr.any() else 0.
        corrections.append({'stage':stage,'seed':seed,'fold':fold,'sparse_train_n':int(sparse_tr.sum()),'center':center,
                            'train_correction_sd':float(np.std(extra['tr'][sparse_tr]-base_tr[sparse_tr])) if sparse_tr.any() else 0.})
        for name in SPARSE_CANDIDATES:
          va_pred=sparse_candidate(base_va,extra['va'],routes[va],name,center); te_pred=sparse_candidate(base_te,extra['te'],test_routes,name,center)
          assert np.array_equal(va_pred[routes[va]!='sparse'],base_va[routes[va]!='sparse'])
          oof[stage][name][seed][va]=va_pred; tests[stage][name][seed].append(te_pred)
          rows.append({'stage':stage,'seed':seed,'fold':fold,'candidate':name,'c_index':harrell_c(duration.iloc[va],event.iloc[va],va_pred)})
        m06_tests[stage][seed].append(comp['m06']['te']); extra_tests[stage][seed].append(extra['te'])
        print('sparse',stage,seed,fold,{n:round(rows[-len(SPARSE_CANDIDATES)+i]['c_index'],4) for i,n in enumerate(SPARSE_CANDIDATES)})
    payload={'metadata':metadata,'oof':oof,'tests':tests,'m06_tests':m06_tests,'extra_tests':extra_tests,
             'folds':pd.DataFrame(rows),'corrections':pd.DataFrame(corrections)}
    joblib.dump(payload,checkpoint,compress=3); return payload

sparse_library=run_sparse_library(); display(sparse_library['folds'].groupby(['stage','candidate']).c_index.agg(['mean','std']).round(4))
''')

md('''
## 19 · Registry development objective

The objective combines pooled C-index, within-sparse ranking, sparse-versus-nonsparse
comparable pairs and seed stability. Only development seeds choose the form and weight.
''')

code(r'''
PAIR_CAP_131=5000 if SMOKE else 250000
cross_pairs,_,_=permissible_pairs(duration,event,PAIR_CAP_131,13131)
routes=availability_train.route.to_numpy(); cross_mask=(routes[cross_pairs[:,0]]=='sparse')!=(routes[cross_pairs[:,1]]=='sparse')
cross_pairs=cross_pairs[cross_mask]

def pair_accuracy131(pred,pairs):
    if not len(pairs): return np.nan
    diff=pred[pairs[:,0]]-pred[pairs[:,1]]; return float(np.mean(np.where(diff>0,1.,np.where(diff==0,.5,0.))))

def candidate_stage_metrics(stage,name):
    rows=[]; sparse=routes=='sparse'
    for seed in STAGE_SEEDS[stage]:
      pred=sparse_library['oof'][stage][name][seed]; base=sparse_library['oof'][stage]['CONTROL'][seed]
      rows.append({'stage':stage,'candidate':name,'seed':seed,
       'pooled_c':harrell_c(duration,event,pred),'base_c':harrell_c(duration,event,base),
       'pooled_delta':harrell_c(duration,event,pred)-harrell_c(duration,event,base),
       'sparse_c':harrell_c(duration[sparse],event[sparse],pred[sparse]),
       'sparse_base_c':harrell_c(duration[sparse],event[sparse],base[sparse]),
       'sparse_delta':harrell_c(duration[sparse],event[sparse],pred[sparse])-harrell_c(duration[sparse],event[sparse],base[sparse]),
       'cross_pair_delta':pair_accuracy131(pred,cross_pairs)-pair_accuracy131(base,cross_pairs)})
    return pd.DataFrame(rows)

registry_stage_metrics=pd.concat([candidate_stage_metrics(stage,name) for stage in STAGE_SEEDS for name in SPARSE_CANDIDATES],ignore_index=True)
dev=registry_stage_metrics.loc[registry_stage_metrics.stage.eq('development')]
dev_summary=[]
for name,group in dev.groupby('candidate'):
    objective=group.pooled_delta.mean()+.30*group.sparse_delta.mean()+.15*group.cross_pair_delta.mean()-.20*group.pooled_delta.std(ddof=0)
    dev_summary.append({'candidate':name,'objective':objective,'pooled_delta':group.pooled_delta.mean(),
      'sparse_delta':group.sparse_delta.mean(),'cross_pair_delta':group.cross_pair_delta.mean(),'seed_sd':group.pooled_delta.std(ddof=0)})
registry_development=pd.DataFrame(dev_summary).sort_values('objective',ascending=False)
SELECTED_REGISTRY=registry_development.iloc[0].candidate
display(registry_development.round(5)); print('Frozen registry challenger:',SELECTED_REGISTRY)
''')

md('''
## 20 · Selection and locked registry confirmation

Selection can only reject the frozen development choice. Locked confirmation supplies the
final seed, fold, sparse-bootstrap, overall-bootstrap and cross-route evidence.
''')

code(r'''
registry_selection=registry_stage_metrics.loc[(registry_stage_metrics.stage=='selection')&(registry_stage_metrics.candidate==SELECTED_REGISTRY)].copy()
SELECTION_PASS=bool(not SMOKE and len(registry_selection) and registry_selection.pooled_delta.mean()>0 and
    (registry_selection.pooled_delta>0).mean()>=2/3 and registry_selection.sparse_delta.mean()>=.005 and
    registry_selection.cross_pair_delta.mean()>=0)

registry_locked=registry_stage_metrics.loc[(registry_stage_metrics.stage=='locked')&(registry_stage_metrics.candidate==SELECTED_REGISTRY)].copy()
fold_table=sparse_library['folds']; selected_folds=fold_table.loc[(fold_table.stage=='locked')&fold_table.candidate.isin(['CONTROL',SELECTED_REGISTRY])]
fold_pivot=selected_folds.pivot(index=['seed','fold'],columns='candidate',values='c_index').reset_index()
fold_pivot['delta']=fold_pivot[SELECTED_REGISTRY]-fold_pivot['CONTROL']

locked_pred=np.mean(np.vstack([sparse_library['oof']['locked'][SELECTED_REGISTRY][s] for s in LOCKED_SEEDS]),axis=0)
locked_base=np.mean(np.vstack([sparse_library['oof']['locked']['CONTROL'][s] for s in LOCKED_SEEDS]),axis=0)
sparse_mask=routes=='sparse'; rng=np.random.default_rng(13151); overall_boot=[]; sparse_boot=[]
for _ in range(M131_BOOTSTRAPS):
    idx=rng.choice(len(train),len(train),replace=True)
    try: overall_boot.append(harrell_c(duration.iloc[idx],event.iloc[idx],locked_pred[idx])-harrell_c(duration.iloc[idx],event.iloc[idx],locked_base[idx]))
    except Exception: pass
    si=np.flatnonzero(sparse_mask); pick=rng.choice(si,len(si),replace=True)
    try: sparse_boot.append(harrell_c(duration.iloc[pick],event.iloc[pick],locked_pred[pick])-harrell_c(duration.iloc[pick],event.iloc[pick],locked_base[pick]))
    except Exception: pass
overall_boot=np.asarray(overall_boot); sparse_boot=np.asarray(sparse_boot)

registry_gate={'selected':SELECTED_REGISTRY,'selection_pass':SELECTION_PASS,
 'mean_pooled_delta':float(registry_locked.pooled_delta.mean()),'median_seed_delta':float(registry_locked.pooled_delta.median()),
 'positive_seed_fraction':float((registry_locked.pooled_delta>0).mean()),'positive_fold_fraction':float((fold_pivot.delta>0).mean()),
 'mean_sparse_delta':float(registry_locked.sparse_delta.mean()),'mean_cross_pair_delta':float(registry_locked.cross_pair_delta.mean()),
 'sparse_bootstrap_p':float((sparse_boot>0).mean()),'overall_bootstrap_p':float((overall_boot>0).mean()),
 'overall_ci_low':float(np.quantile(overall_boot,.025)),'overall_ci_high':float(np.quantile(overall_boot,.975))}
REGISTRY_PASS=bool(not FAST and SELECTION_PASS and registry_gate['mean_pooled_delta']>=.001 and registry_gate['median_seed_delta']>0 and
 registry_gate['positive_seed_fraction']==1 and registry_gate['positive_fold_fraction']>=.65 and registry_gate['mean_sparse_delta']>=.010 and
 registry_gate['sparse_bootstrap_p']>=.85 and registry_gate['overall_bootstrap_p']>=.80 and registry_gate['mean_cross_pair_delta']>=0)
display(registry_selection.round(5)); display(registry_locked.round(5)); display(fold_pivot.round(5)); display(pd.DataFrame([registry_gate]).round(5))
print('Selection pass:',SELECTION_PASS,'| registry pass:',REGISTRY_PASS)
''')

code(r'''
registry_bootstrap=pd.concat([pd.DataFrame({'scope':'overall','delta':overall_boot}),pd.DataFrame({'scope':'sparse','delta':sparse_boot})],ignore_index=True)
correction_summary=sparse_library['corrections'].groupby('stage').agg(folds=('fold','size'),median_center=('center','median'),
    center_sd=('center','std'),median_train_correction_sd=('train_correction_sd','median')).reset_index()
fig,ax=plt.subplots(1,3,figsize=(15,4))
sns.barplot(data=registry_locked,x='seed',y='pooled_delta',ax=ax[0],color=COLORS[1]); ax[0].axhline(0,color='black'); ax[0].set_title('Locked pooled delta')
sns.barplot(data=registry_locked,x='seed',y='sparse_delta',ax=ax[1],color=COLORS[2]); ax[1].axhline(0,color='black'); ax[1].set_title('Locked sparse delta')
sns.histplot(data=registry_bootstrap,x='delta',hue='scope',element='step',fill=False,ax=ax[2]); ax[2].axvline(0,color='black'); ax[2].set_title('Patient bootstrap')
plt.tight_layout(); plt.show(); display(correction_summary.round(5))
''')

md('''
## 21 · Trial-safe panel and bounded density ratios

Study aliases and explicit observation-process columns are excluded. Prior-treatment
summaries are retained. Bisection produces weights that are simultaneously mean-one and
inside `[0.2, 5.0]` after the final operation.
''')

code(r'''
INVARIANT_EXCLUDE=set(unlearnable)|{'STUDYTYPE','THERAPY5','QRSINTERV','PRINTERV','SAECOUNT','CTCCOUNT','CMCOUNT'}
STRICT_TRIAL=[c for c in TRIAL_INVARIANT_COLS if c in X_train and c not in INVARIANT_EXCLUDE and
              not c.startswith('obs_') and not c.endswith('_pattern') and X_train[c].nunique(dropna=True)>1]
STABLE_PRIOR=[c for c in PRIOR_VIEW if c in X_train and c not in INVARIANT_EXCLUDE and
              not c.startswith('obs_') and not c.endswith('_pattern') and X_train[c].nunique(dropna=True)>1]
TRIAL_COLS=list(dict.fromkeys(STRICT_TRIAL+STABLE_PRIOR))
print('Trial panel:',len(TRIAL_COLS),'| strict:',len(STRICT_TRIAL),'| stable prior:',len(STABLE_PRIOR))

def bounded_mean_one131(raw,lower=.2,upper=5.):
    raw=np.maximum(np.asarray(raw,float),1e-10); lo,hi=0.,1.
    while np.mean(np.clip(hi*raw,lower,upper))<1.: hi*=2
    for _ in range(80):
      mid=(lo+hi)/2
      if np.mean(np.clip(mid*raw,lower,upper))<1.: lo=mid
      else: hi=mid
    w=np.clip(((lo+hi)/2)*raw,lower,upper)
    assert w.min()>=lower-1e-8 and w.max()<=upper+1e-8 and abs(w.mean()-1)<1e-7
    return w

def weighted_mv131(z,w):
    w=np.asarray(w,float); w=w/w.sum(); mean=np.sum(z*w[:,None],axis=0)
    return mean,np.sum(np.square(z-mean)*w[:,None],axis=0)

def trial_ratio(source,target,seed):
    combined=pd.concat([source[TRIAL_COLS],target[TRIAL_COLS]],ignore_index=True)
    label=np.r_[np.zeros(len(source),int),np.ones(len(target),int)]; folds=max(2,min(5,len(source),len(target)))
    oof=np.zeros(len(combined)); splitter=StratifiedKFold(folds,shuffle=True,random_state=seed)
    for tr,va in splitter.split(combined,label):
      state,ztr=fit_design(combined.iloc[tr],TRIAL_COLS); zva=apply_design(state,combined.iloc[va])
      clf=LogisticRegression(max_iter=4000,class_weight='balanced',C=.2,solver='lbfgs',random_state=seed).fit(ztr,label[tr])
      oof[va]=clf.predict_proba(zva)[:,1]
    auc=roc_auc_score(label,oof); state,z=fit_design(combined,TRIAL_COLS)
    clf=LogisticRegression(max_iter=4000,class_weight='balanced',C=.2,solver='lbfgs',random_state=seed).fit(z,label)
    p=clf.predict_proba(z[:len(source)])[:,1]; w=bounded_mean_one131(p/np.clip(1-p,1e-8,None))
    ms,vs=weighted_mv131(z[:len(source)],np.ones(len(source))); mw,vw=weighted_mv131(z[:len(source)],w); mt,vt=weighted_mv131(z[len(source):],np.ones(len(target)))
    before=(mt-ms)/np.sqrt((vt+vs)/2+1e-8); after=(mt-mw)/np.sqrt((vt+vw)/2+1e-8)
    balance=pd.DataFrame({'feature':state.names,'smd_before':before,'smd_after':after,'abs_before':abs(before),'abs_after':abs(after)})
    ess=w.sum()**2/np.square(w).sum(); report={'domain_auc':float(auc),'effective_fraction':float(ess/len(source)),
      'weight_min':float(w.min()),'weight_max':float(w.max()),'median_smd_improvement':float(1-balance.abs_after.median()/max(balance.abs_before.median(),1e-8)),
      'max_abs_smd_before':float(balance.abs_before.max()),'max_abs_smd_after':float(balance.abs_after.max())}
    return w,report,balance
''')

md('''
## 22 · Outcome-free domain bank

Domain definitions are frozen before outcomes are evaluated. Development and confirmation
labels are initial intentions; high-AUC or low-ESS domains are automatically demoted to
stress. Complete, no-prior and KMeans domains are always stress-only.
''')

code(r'''
def nvalue(name,default=0): return num(X_train.get(name,pd.Series(default,index=train.index))).fillna(default)
domain_specs={
 'reliability_bottom_quartile':('development',reliability_train.le(reliability_train.quantile(.25)).to_numpy()),
 'ecg_absent':('development',nvalue('obs_ecg_present',0).eq(0).to_numpy()),
 'low_longitudinal_density':('development',nvalue('obs_tables_available',0).le(nvalue('obs_tables_available',0).quantile(.25)).to_numpy()),
 'qol_absent':('development',nvalue('obs_qs1_present',0).eq(0).to_numpy()),
 'late_followup_absent':('confirmation',nvalue('obs_latest_clinical_day',-999).lt(60).to_numpy()),
 'qol2_absent':('confirmation',nvalue('obs_qs2_present',0).eq(0).to_numpy()),
 'repeated_ecog_absent':('confirmation',nvalue('ecog__n',0).lt(2).to_numpy()),
 'repeated_weight_absent':('confirmation',nvalue('weight__n',0).lt(2).to_numpy()),
 'complete':('stress',availability_train.route.eq('complete').to_numpy()),
 'no_prior':('stress',availability_train.route.eq('no_prior').to_numpy()),
}
domain_rows=[]
for name,(stage,mask) in domain_specs.items():
    domain_rows.append({'domain':name,'intended_stage':stage,'target_n':int(mask.sum()),'target_events':int(event[mask].sum()),
                        'source_n':int((~mask).sum()),'source_events':int(event[~mask].sum())})
domain_inventory=pd.DataFrame(domain_rows); display(domain_inventory)
''')

md('''
## 23 · Paired trial models and direct candidates

For each domain and seed, unweighted and weighted CatBoost share the exact random seed.
The notebook evaluates M06, CatBoost heads, `T0`, `TW`, and the incremental value of
weighting. Target outcomes never fit either survival model.
''')

code(r'''
def fit_trial_cat(source_idx,target,weights,seed):
    cols=safe_columns(X_train,TRIAL_COLS,source_idx); a,cats,clip=cat_frame(X_train.iloc[source_idx],cols); q,_,_=cat_frame(target,cols,clip)
    label=np.where(event.iloc[source_idx].to_numpy(bool),duration.iloc[source_idx],-duration.iloc[source_idx])
    model=CatBoostRegressor(loss_function='Cox',iterations=TRIAL_CAT_ITER,depth=3,learning_rate=.03,l2_leaf_reg=25,
        random_seed=int(seed),verbose=False,allow_writing_files=False,thread_count=2).fit(Pool(a,label,weight=weights,cat_features=cats),verbose=False)
    return model.predict(a),model.predict(q)

trial_rows=[]; trial_balance=[]; trial_cache={}
for number,(name,(intended,mask)) in enumerate(domain_specs.items()):
    target_idx=np.flatnonzero(mask); source_idx=np.flatnonzero(~mask); min_n=10 if SMOKE else 80; min_e=3 if SMOKE else 25
    if len(target_idx)<min_n or len(source_idx)<min_n or event.iloc[target_idx].sum()<min_e or event.iloc[source_idx].sum()<min_e: continue
    weights,report,balance=trial_ratio(X_train.iloc[source_idx],X_train.iloc[target_idx],13601+number*41)
    actual='stress' if intended=='stress' or report['domain_auc']>.85 or report['effective_fraction']<.40 else intended
    m06_tr,m06_target,_,_=fit_m06_cox(source_idx,target_idx); m06_target=training_percentile(m06_tr,m06_target)
    trial_balance.append(balance.assign(domain=name,stage=actual)); target=X_train.iloc[target_idx]; t=duration.iloc[target_idx]; e=event.iloc[target_idx]
    for seed in TRIAL_MODEL_SEEDS:
      u_tr,u=fit_trial_cat(source_idx,target,np.ones(len(source_idx)),seed); w_tr,w=fit_trial_cat(source_idx,target,weights,seed)
      u=training_percentile(u_tr,u); w=training_percentile(w_tr,w); t0=.90*m06_target+.10*u; tw=.90*m06_target+.10*w
      values={'CONTROL':m06_target,'UNWEIGHTED':t0,'WEIGHTED':tw,
              'SHIFT_AWARE':t0 if report['domain_auc']<.60 else (tw if report['domain_auc']<=.85 and report['effective_fraction']>=.40 else m06_target)}
      trial_cache[name,seed]={'target_idx':target_idx,'event':e.to_numpy(),'time':t.to_numpy(),'m06':m06_target,'t0':t0,'tw':tw,'policy':values}
      row={'domain':name,'intended_stage':intended,'stage':actual,'seed':seed,'target_n':len(target_idx),'events':int(e.sum()),**report,
       'm06_c':harrell_c(t,e,m06_target),'cat_unweighted_c':harrell_c(t,e,u),'cat_weighted_c':harrell_c(t,e,w),
       't0_c':harrell_c(t,e,t0),'tw_c':harrell_c(t,e,tw)}
      row.update({'t0_delta':row['t0_c']-row['m06_c'],'tw_delta':row['tw_c']-row['m06_c'],'weighting_delta':row['tw_c']-row['t0_c']})
      for policy,pred in values.items(): row[f'{policy.lower()}_delta']=harrell_c(t,e,pred)-row['m06_c']
      trial_rows.append(row)
    print(name,'=>',actual,{k:round(v,4) for k,v in report.items()})
trial_results=pd.DataFrame(trial_rows); trial_balance=pd.concat(trial_balance,ignore_index=True) if trial_balance else pd.DataFrame()
display(trial_results.round(4))
''')

md('''
## 24 · Trial policy development and confirmation

Development chooses one fixed policy by direct candidate delta. Confirmation domains and
patient bootstraps decide whether that policy can activate on hidden covariates.
''')

code(r'''
policy_rows=[]
for policy in TRIAL_POLICIES:
    col=f'{policy.lower()}_delta'; dev=trial_results.loc[trial_results.stage.eq('development')]
    values=dev.groupby(['domain','seed'])[col].first() if len(dev) else pd.Series(dtype=float)
    policy_rows.append({'policy':policy,'mean_delta':values.mean() if len(values) else 0.,'median_delta':values.median() if len(values) else 0.,
      'worst_delta':values.min() if len(values) else 0.,'positive_fraction':(values>0).mean() if len(values) else 0.})
trial_policy_development=pd.DataFrame(policy_rows).sort_values(['mean_delta','median_delta'],ascending=False)
SELECTED_TRIAL_POLICY=trial_policy_development.iloc[0].policy
if SELECTED_TRIAL_POLICY=='CONTROL': SELECTED_TRIAL_POLICY='CONTROL'
display(trial_policy_development.round(5)); print('Frozen trial policy:',SELECTED_TRIAL_POLICY)

confirm=trial_results.loc[trial_results.stage.eq('confirmation')].copy(); selected_col=f'{SELECTED_TRIAL_POLICY.lower()}_delta'
confirm_domain=confirm.groupby('domain').agg(delta=(selected_col,'mean'),seed_min=(selected_col,'min'),
    domain_auc=('domain_auc','first'),effective_fraction=('effective_fraction','first'),weight_min=('weight_min','first'),weight_max=('weight_max','first')).reset_index()
seed_confirm=confirm.groupby('seed')[selected_col].mean().reset_index(name='delta') if len(confirm) else pd.DataFrame(columns=['seed','delta'])

rng=np.random.default_rng(13751); trial_boot=[]
for _ in range(M131_BOOTSTRAPS):
    deltas=[]
    for (domain,seed),payload in trial_cache.items():
      stage=trial_results.loc[(trial_results.domain==domain)&(trial_results.seed==seed),'stage']
      if not len(stage) or stage.iloc[0]!='confirmation': continue
      n=len(payload['time']); idx=rng.choice(n,n,replace=True); policy_pred=payload['policy'][SELECTED_TRIAL_POLICY]
      try: deltas.append(harrell_c(payload['time'][idx],payload['event'][idx],policy_pred[idx])-harrell_c(payload['time'][idx],payload['event'][idx],payload['m06'][idx]))
      except Exception: pass
    if deltas: trial_boot.append(np.mean(deltas))
trial_boot=np.asarray(trial_boot,float)

trial_gate={'policy':SELECTED_TRIAL_POLICY,'confirmation_domains':int(len(confirm_domain)),
 'mean_delta':float(confirm_domain.delta.mean()) if len(confirm_domain) else 0.,'median_delta':float(confirm_domain.delta.median()) if len(confirm_domain) else 0.,
 'positive_domain_fraction':float((confirm_domain.delta>0).mean()) if len(confirm_domain) else 0.,'worst_delta':float(confirm_domain.delta.min()) if len(confirm_domain) else 0.,
 'positive_seed_fraction':float((seed_confirm.delta>0).mean()) if len(seed_confirm) else 0.,'bootstrap_p':float((trial_boot>0).mean()) if len(trial_boot) else 0.,
 'bootstrap_ci_low':float(np.quantile(trial_boot,.025)) if len(trial_boot) else np.nan,'bootstrap_ci_high':float(np.quantile(trial_boot,.975)) if len(trial_boot) else np.nan,
 'median_ess':float(confirm_domain.effective_fraction.median()) if len(confirm_domain) else 0.,'weight_min':float(confirm_domain.weight_min.min()) if len(confirm_domain) else np.nan,
 'weight_max':float(confirm_domain.weight_max.max()) if len(confirm_domain) else np.nan}
TRIAL_PSEUDO_PASS=bool(not FAST and SELECTED_TRIAL_POLICY!='CONTROL' and trial_gate['confirmation_domains']>=2 and trial_gate['mean_delta']>=.002 and
 trial_gate['median_delta']>0 and trial_gate['positive_domain_fraction']==1 and trial_gate['worst_delta']>=0 and trial_gate['positive_seed_fraction']>=2/3 and
 trial_gate['bootstrap_p']>=.85 and trial_gate['median_ess']>=.40 and trial_gate['weight_min']>=.2-1e-8 and trial_gate['weight_max']<=5+1e-8)
trial_bootstrap=pd.DataFrame({'delta':trial_boot}); display(confirm_domain.round(5)); display(seed_confirm.round(5)); display(pd.DataFrame([trial_gate]).round(5))
print('Trial pseudo pass:',TRIAL_PSEUDO_PASS)
''')

md('''
## 25 · Stress atlas

Structural routes and KMeans partitions diagnose extrapolation only. No stress result can
select a policy or satisfy a promotion condition.
''')

code(r'''
stress_results=trial_results.loc[trial_results.stage.eq('stress')].copy(); cluster_stress=[]
state,z=fit_design(X_train,TRIAL_COLS); ncomp=max(2,min(20,z.shape[1])); reduced=PCA(n_components=ncomp,random_state=13801).fit_transform(z)
labels=KMeans(n_clusters=5,n_init=20,random_state=13801).fit_predict(reduced)
if not SMOKE:
  for cluster in range(5):
    mask=labels==cluster; source_idx=np.flatnonzero(~mask); target_idx=np.flatnonzero(mask)
    if len(source_idx)<100 or len(target_idx)<100: continue
    _,report,_=trial_ratio(X_train.iloc[source_idx],X_train.iloc[target_idx],13831+cluster)
    cluster_stress.append({'domain':f'cluster_{cluster}','target_n':len(target_idx),'source_n':len(source_idx),**report})
cluster_stress=pd.DataFrame(cluster_stress); display(stress_results.round(4)); display(cluster_stress.round(4))
''')

md('''
## 26 · Hidden trial policy

The hidden trial provides covariates only. Low shift may use a validated unweighted
candidate; moderate shift with overlap may use the weighted candidate; severe shift falls
back to M06. FULL mode and pseudo-confirmation are mandatory.
''')

code(r'''
trial_mask=test_study.eq(1).to_numpy(); hidden_weights=np.ones(len(train)); hidden_balance=pd.DataFrame()
if PLACEHOLDER or trial_mask.sum()<30:
    hidden_report={'status':'skipped_placeholder','trial_n':int(trial_mask.sum()),'domain_auc':np.nan,'effective_fraction':1.,'weight_min':1.,'weight_max':1.,
                   'median_smd_improvement':0.,'max_abs_smd_before':np.nan,'max_abs_smd_after':np.nan}
else:
    hidden_weights,hidden_report,hidden_balance=trial_ratio(X_train,X_test.iloc[np.flatnonzero(trial_mask)],13901)
    hidden_report['status']='fitted'; hidden_report['trial_n']=int(trial_mask.sum())

hidden_mode='CONTROL'
if TRIAL_PSEUDO_PASS and not PLACEHOLDER:
    if hidden_report['domain_auc']<.60 and SELECTED_TRIAL_POLICY in {'UNWEIGHTED','SHIFT_AWARE'}: hidden_mode='UNWEIGHTED'
    elif hidden_report['domain_auc']<=.85 and hidden_report['effective_fraction']>=.40:
      hidden_mode='WEIGHTED' if SELECTED_TRIAL_POLICY in {'WEIGHTED','SHIFT_AWARE'} else ('UNWEIGHTED' if SELECTED_TRIAL_POLICY=='UNWEIGHTED' else 'CONTROL')
HIDDEN_PASS=bool(not FAST and hidden_mode!='CONTROL' and hidden_report['weight_min']>=.2-1e-8 and hidden_report['weight_max']<=5+1e-8 and
    (hidden_mode=='UNWEIGHTED' or (hidden_report['median_smd_improvement']>=.20 and hidden_report['max_abs_smd_after']<=hidden_report['max_abs_smd_before']+.05)))
TRIAL_PASS=bool(TRIAL_PSEUDO_PASS and HIDDEN_PASS)
display(pd.DataFrame([hidden_report]).round(4)); print('Hidden mode:',hidden_mode,'| hidden pass:',HIDDEN_PASS,'| trial pass:',TRIAL_PASS)
''')

md('''
## 27 · Full trial experts and independent stratum composer

Registry and trial gates are applied independently. The missing M13 case—M08.1 registry
plus a validated trial correction—is now a first-class submission.
''')

code(r'''
def mean_test131(stage,name):
    values=[]
    for seed in STAGE_SEEDS[stage]: values.extend(sparse_library['tests'][stage][name][seed])
    return np.mean(np.vstack(values),axis=0)
def mean_aux131(bucket,stage):
    values=[]
    for seed in STAGE_SEEDS[stage]: values.extend(bucket[stage][seed])
    return np.mean(np.vstack(values),axis=0)

m081_test=mean_test131('locked','CONTROL'); registry_rescue_test=mean_test131('locked',SELECTED_REGISTRY)
m06_test=mean_aux131(sparse_library['m06_tests'],'locked'); extra_test=mean_aux131(sparse_library['extra_tests'],'locked')
global_test=.80*m081_test+.20*extra_test

all_idx=np.arange(len(train)); unweighted_tests=[]; weighted_tests=[]
for seed in TRIAL_MODEL_SEEDS:
    u_tr,u_te=fit_trial_cat(all_idx,X_test,np.ones(len(train)),seed); w_tr,w_te=fit_trial_cat(all_idx,X_test,hidden_weights,seed)
    unweighted_tests.append(training_percentile(u_tr,u_te)); weighted_tests.append(training_percentile(w_tr,w_te))
cat_u_test=np.mean(np.vstack(unweighted_tests),axis=0); cat_w_test=np.mean(np.vstack(weighted_tests),axis=0)
t0_test=.90*m06_test+.10*cat_u_test; tw_test=.90*m06_test+.10*cat_w_test
trial_candidate=t0_test if hidden_mode=='UNWEIGHTED' else (tw_test if hidden_mode=='WEIGHTED' else m06_test)

registry_final=registry_rescue_test if REGISTRY_PASS else m081_test
trial_final=trial_candidate if TRIAL_PASS else m06_test
pred_a=m081_test.copy(); pred_a[trial_mask]=m06_test[trial_mask]
pred_b=registry_rescue_test.copy(); pred_b[trial_mask]=m06_test[trial_mask]
pred_c=m081_test.copy(); pred_c[trial_mask]=trial_candidate[trial_mask]
pred_d=registry_rescue_test.copy(); pred_d[trial_mask]=trial_candidate[trial_mask]
pred_e=global_test.copy(); pred_e[trial_mask]=m06_test[trial_mask]
final_test=registry_final.copy(); final_test[trial_mask]=trial_final[trial_mask]
primary_name='D_combined' if REGISTRY_PASS and TRIAL_PASS else ('B_registry' if REGISTRY_PASS else ('C_trial' if TRIAL_PASS else 'A_control'))

def make_submission131(pred,path):
    pred=np.asarray(pred,float); assert len(pred)==len(test) and np.isfinite(pred).all()
    frame=pd.DataFrame({'USUBJID':test.index.astype(str),'prediction':rank_study(pred,test_study)})
    assert frame.USUBJID.is_unique and set(frame.USUBJID)==set(test.index.astype(str)); frame.to_csv(path,index=False); return frame

paths={'A_control':OUTPUT_DIR/'submission_m131_A_control.csv','B_registry':OUTPUT_DIR/'submission_m131_B_registry.csv',
 'C_trial':OUTPUT_DIR/'submission_m131_C_trial.csv','D_combined':OUTPUT_DIR/'submission_m131_D_combined.csv',
 'E_global':OUTPUT_DIR/'submission_m131_E_global.csv','primary':OUTPUT_DIR/'submission.csv'}
submissions={'A':make_submission131(pred_a,paths['A_control']),'B':make_submission131(pred_b,paths['B_registry']),
 'C':make_submission131(pred_c,paths['C_trial']),'D':make_submission131(pred_d,paths['D_combined']),
 'E':make_submission131(pred_e,paths['E_global']),'primary':make_submission131(final_test,paths['primary'])}
submission_audit=pd.concat([f.assign(submission=k,studytype=test_study.reindex(f.USUBJID).to_numpy()) for k,f in submissions.items()])
display(submission_audit.groupby(['submission','studytype']).prediction.agg(['size','nunique'])); print('Primary:',primary_name)
''')

md('''
## 28 · Evidence bundle, manifest and terminal decision

Every selection table, bootstrap, stress audit, hidden-overlap report and submission is
exported. A failed locked gate is terminal for this architecture and must not be repaired
by changing thresholds on the same evidence.
''')

code(r'''
promotion_gates=pd.DataFrame([{'branch':'registry','pass':REGISTRY_PASS,**registry_gate},
                              {'branch':'trial','pass':TRIAL_PASS,'pseudo_pass':TRIAL_PSEUDO_PASS,'hidden_pass':HIDDEN_PASS,**trial_gate}])
tables={
 'm131_fold_balance.csv':fold_balance,'m131_registry_candidates.csv':registry_stage_metrics,
 'm131_registry_development.csv':registry_development,'m131_registry_selection.csv':registry_selection,
 'm131_registry_locked.csv':registry_locked,'m131_sparse_bootstrap.csv':registry_bootstrap,
 'm131_cross_route_pairs.csv':pd.DataFrame({'winner':cross_pairs[:,0],'loser':cross_pairs[:,1]}),
 'm131_sparse_corrections.csv':sparse_library['corrections'],'m131_pseudo_domains.csv':domain_inventory,
 'm131_trial_seed_results.csv':trial_results,'m131_trial_candidate_results.csv':confirm_domain,
 'm131_trial_policy_development.csv':trial_policy_development,'m131_trial_seed_confirmation.csv':seed_confirm,
 'm131_trial_bootstrap.csv':trial_bootstrap,'m131_transport_balance.csv':trial_balance,
 'm131_cluster_stress.csv':cluster_stress,'m131_hidden_overlap.csv':pd.DataFrame([hidden_report]),
 'm131_promotion_gates.csv':promotion_gates,'m131_submission_audit.csv':submission_audit,
}
for name,frame in tables.items(): frame.to_csv(OUTPUT_DIR/name,index=False)

decision={'registry_pass':REGISTRY_PASS,'selected_registry':SELECTED_REGISTRY,'selection_pass':SELECTION_PASS,
 'trial_pseudo_pass':TRIAL_PSEUDO_PASS,'selected_trial_policy':SELECTED_TRIAL_POLICY,'hidden_mode':hidden_mode,
 'hidden_pass':HIDDEN_PASS,'trial_pass':TRIAL_PASS,'primary_submission':primary_name,
 'registry_gate':registry_gate,'trial_gate':trial_gate,'hidden_report':hidden_report}
manifest={'version':M131_VERSION,'run_signature':M131_RUN_SIGNATURE,'data_signature':DATA_SIGNATURE,
 'mode':'SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'),'placeholder_test':bool(PLACEHOLDER),
 'stage_seeds':{k:list(v) for k,v in STAGE_SEEDS.items()},'trial_model_seeds':list(TRIAL_MODEL_SEEDS),
 'registry_candidates':SPARSE_CANDIDATES,'trial_policies':TRIAL_POLICIES,'decision':decision,
 'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
             'sklearn':__import__('sklearn').__version__,'sksurv':__import__('sksurv').__version__,
             'catboost':__import__('catboost').__version__,'xgboost':xgb.__version__},'paths':{k:str(v) for k,v in paths.items()}}
(OUTPUT_DIR/'M131_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else bool(x) if isinstance(x,np.bool_) else str(x)))
print(json.dumps(decision,indent=2,default=str)); print('Saved M13.1 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 29 · Reading M13.1 honestly

1. Registry rescue is valid only if its sparse benefit survives selection and locked confirmation.
2. A trial policy must beat M06 directly; improving CatBoost alone is irrelevant.
3. High-AUC, low-ESS and structural domains are stress tests, never votes.
4. Registry and trial promotion are independent because the official metric is stratified.
5. SMOKE and FAST outputs cannot promote any branch.
6. If both branches fail, M08.1 + M06 is the terminal evidence-based architecture.
''')


metadata=copy.deepcopy(source_nb.get('metadata',{}))
metadata.setdefault('kernelspec',{'display_name':'Python 3','language':'python','name':'python3'})
metadata.setdefault('language_info',{'name':'python','version':'3'})
metadata['colab']={'name':'NOVARTIS_M131_LOCALIZED_DUAL_STRATUM_MASTER.ipynb','provenance':[]}
notebook={'cells':cells,'metadata':metadata,'nbformat':4,'nbformat_minor':5}
targets=[ROOT/'Novartis M13.1.ipynb',ROOT/'notebooks'/'NOVARTIS_M131_LOCALIZED_DUAL_STRATUM_MASTER.ipynb']
for target in targets:
    target.parent.mkdir(parents=True,exist_ok=True); target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    print('Wrote',target,'with',len(cells),'cells')
