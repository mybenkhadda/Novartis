"""Generate M12 trial-transport and submission-decision master notebook."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE = ROOT / "notebooks" / "NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb"
if not BASE.is_file():
    raise FileNotFoundError("Build M11 before M12.")

source_nb = json.loads(BASE.read_text())
# Keep the audited contract, exact M06/M08.1 factories, signal factory, M11 feature
# views and route/reliability audit. Rebuild all modelling as a transport experiment.
cells = copy.deepcopy(source_nb["cells"][:41])


def joined(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m12-{i:03d}"
    text = joined(cell.get("source"))
    text = text.replace("NOVARTIS_M11_", "NOVARTIS_M12_")
    text = text.replace("m11_cache", "m12_cache")
    text = text.replace("m11_compact_features_", "m12_compact_features_")
    text = text.replace("m11_signals_", "m12_signals_")
    text = text.replace("M11_SHARED_VERSION", "M12_SHARED_VERSION")
    text = text.replace("M11_VERSION='1.0.0'", "M12_VERSION='1.0.0'")
    set_source(cell, text)

set_source(cells[0], r'''
# Novartis M12 — Trial transport and submission decision master

M12 freezes the registry architecture.  It does not search new registry features or tune
M08.1/M11 weights.  Its single question is whether target-aware weighting improves
survival ranking under reproducible covariate shifts strongly enough to justify a small
clinical-trial blend.

The adaptation recipe is validated on labeled pseudo-trial domains created without using
outcomes.  Hidden trial rows contribute covariates only.  Balanced domain-classifier odds
are normalized, clipped and renormalized exactly once.  M06 remains the automatic trial
fallback whenever pseudo-domain evidence, overlap, balance or effective sample size fails.
''')


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m12-{len(cells)+1:03d}",
                  "metadata": {}, "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m12-{len(cells)+1:03d}",
                  "execution_count": None, "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 16 · Immutable M12 configuration and invariant panel

The registry controls use M11's locked seed bank and are reconstructed rather than
selected.  The trial panel contains only shared clinical state, therapy 1–4 and compact
ECOG/weight response.  Observation counts, QRS/PR, study aliases, high-cardinality pattern
strings and broad masked families are excluded from the adaptation head.
''')

code(r'''
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from lifelines import CoxPHFitter

M12_VERSION='1.0.0'
REGISTRY_SEEDS=(179003,) if SMOKE else ((179003,181001) if FAST else (179003,181001,191021,193009,197003))
PSEUDO_SEEDS=(12013,) if (SMOKE or FAST) else (12013,12037)
N_REGISTRY_FOLDS=3 if SMOKE else 5
PSEUDO_CAT_ITER=35 if SMOKE else (180 if FAST else 350)
MIN_TARGET_N=10 if SMOKE else 80
MIN_TARGET_EVENTS=3 if SMOKE else 25
SCORED_TARGET_N=10 if SMOKE else 100
SCORED_TARGET_EVENTS=3 if SMOKE else 35

INVARIANT_EXCLUDE=set(unlearnable)|{'STUDYTYPE','THERAPY5','QRSINTERV','PRINTERV','SAECOUNT','CTCCOUNT','CMCOUNT'}
TRIAL_INVARIANT_COLS=[c for c in TRIAL_INVARIANT_COLS if c not in INVARIANT_EXCLUDE and c in X_train and X_train[c].nunique(dropna=True)>1]
# Remove composite strings and observation-process variables even if inherited from core.
TRIAL_INVARIANT_COLS=[c for c in TRIAL_INVARIANT_COLS if not c.endswith('_pattern') and not c.startswith('obs_')]
TRIAL_INVARIANT_COLS=list(dict.fromkeys(TRIAL_INVARIANT_COLS))

assert not set(unlearnable).intersection(TRIAL_INVARIANT_COLS)
assert all(c not in TRIAL_INVARIANT_COLS for c in ['THERAPY5','QRSINTERV','PRINTERV'])
print('Trial-invariant panel:',len(TRIAL_INVARIANT_COLS),'features')
display(pd.DataFrame({'feature':TRIAL_INVARIANT_COLS,'family':[feature_family.get(c,'derived') for c in TRIAL_INVARIANT_COLS],
                      'coverage_%':[100*X_train[c].notna().mean() for c in TRIAL_INVARIANT_COLS]}).groupby('family').agg(
                          features=('feature','size'),median_coverage=('coverage_%','median'),min_coverage=('coverage_%','min')).round(1))
''')

md('''
## 17 · Frozen registry reconstruction

`R0` is exact M08.1. `R1` is M11's frozen 90% M08.1 / 10% rich AFT challenger.  These
weights are never reselected in M12.  M06 remains the trial control.  Fold predictions are
independently percentile-calibrated and averaged.
''')

code(r'''
REGISTRY_FOLDS={}; registry_fold_balance=[]
for seed in REGISTRY_SEEDS:
    splitter=StratifiedKFold(N_REGISTRY_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
        REGISTRY_FOLDS[seed,fold]=(tr,va)
        registry_fold_balance.append({'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
             **{r:int(availability_train.iloc[va].route.eq(r).sum()) for r in ['complete','missing_ecog','no_prior','sparse']}})
registry_fold_balance=pd.DataFrame(registry_fold_balance); display(registry_fold_balance.groupby('seed').agg(
    events_min=('events','min'),events_max=('events','max'),sparse_min=('sparse','min'),sparse_max=('sparse','max')))

def calibrate12(payload):
    tr,va,te,imp=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),'te':training_percentile(tr,te),'importance':imp}

def fit_m081_components(tr,va,seed):
    return {
      'm06':calibrate12(fit_m06_cox(tr,va)),
      'complete_cox':calibrate12(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':calibrate12(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':calibrate12(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':calibrate12(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':calibrate12(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va)),
    }

def m081_risk(components,part,routes):
    base=components['m06'][part].copy(); out=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*components['complete_cox'][part]+.25*components['complete_aft'][part]+.05*components['complete_cat'][part]
    missing=.80*base+.20*components['missing_cox'][part]; no_prior=.80*base+.20*components['no_prior_core'][part]
    out[routes=='complete']=complete[routes=='complete']; out[routes=='missing_ecog']=missing[routes=='missing_ecog']; out[routes=='no_prior']=no_prior[routes=='no_prior']
    return out

feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
M12_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M12_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,
 'registry_seeds':list(REGISTRY_SEEDS),'pseudo_seeds':list(PSEUDO_SEEDS),'trial_panel':TRIAL_INVARIANT_COLS},sort_keys=True).encode()).hexdigest()
print('M12 run fingerprint:',M12_RUN_SIGNATURE[:16])
''')

code(r'''
def run_frozen_registry():
    metadata={'signature':M12_RUN_SIGNATURE,'seeds':list(REGISTRY_SEEDS),'folds':N_REGISTRY_FOLDS}
    checkpoint=CACHE_DIR/f"m12_registry_{M12_RUN_SIGNATURE[:12]}.joblib"
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==metadata:print('Loaded',checkpoint.name); return payload
    names=['M06','M081','M11_9010']; oof={n:{s:np.full(len(train),np.nan) for s in REGISTRY_SEEDS} for n in names}; tests={n:[] for n in names}; rows=[]
    routes=availability_train.route.to_numpy(); test_routes=availability_test.route.to_numpy()
    for seed in REGISTRY_SEEDS:
        for fold in range(1,N_REGISTRY_FOLDS+1):
            tr,va=REGISTRY_FOLDS[seed,fold]; comp=fit_m081_components(tr,va,seed*100+fold)
            m06=comp['m06']['va']; m081=m081_risk(comp,'va',routes[va]); m081_te=m081_risk(comp,'te',test_routes)
            aft=calibrate12(fit_custom_aft(RICH_COLS,tr,va,seed*100+fold+31)); m11=.90*m081+.10*aft['va']; m11_te=.90*m081_te+.10*aft['te']
            values={'M06':m06,'M081':m081,'M11_9010':m11}; test_values={'M06':comp['m06']['te'],'M081':m081_te,'M11_9010':m11_te}
            for name in names:
                oof[name][seed][va]=values[name]; tests[name].append(test_values[name]); rows.append({'model':name,'seed':seed,'fold':fold,'c_index':harrell_c(duration.iloc[va],event.iloc[va],values[name])})
            print('registry',seed,fold,{k:round(harrell_c(duration.iloc[va],event.iloc[va],v),4) for k,v in values.items()})
    repeats=pd.DataFrame([{'model':n,'seed':s,'pooled_c':harrell_c(duration,event,oof[n][s])} for n in names for s in REGISTRY_SEEDS])
    payload={'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(rows),'repeats':repeats}; joblib.dump(payload,checkpoint,compress=3); return payload

registry_result=run_frozen_registry(); display(registry_result['repeats'].groupby('model').pooled_c.agg(['mean','std','min','max']).round(4))
''')

md('''
## 18 · Outcome-free pseudo-trial domains

Deterministic observation/clinical shifts and two five-cluster invariant-feature
partitions are defined without outcomes.  Outcomes are read only after each target is
frozen.  Small targets remain diagnostic; promotion uses domains with at least 100
patients and 35 events in FULL mode.
''')

code(r'''
domain_masks={
 'low_reliability':reliability_train.le(.35).to_numpy(),
 'reliability_bottom_quartile':reliability_train.le(reliability_train.quantile(.25)).to_numpy(),
 'no_prior':availability_train.route.eq('no_prior').to_numpy(),
 'complete':availability_train.route.eq('complete').to_numpy(),
 'qol_absent':X_train.get('obs_qs1_present',pd.Series(0,index=train.index)).fillna(0).eq(0).to_numpy(),
 'late_followup_absent':X_train.get('obs_latest_clinical_day',pd.Series(np.nan,index=train.index)).fillna(-999).lt(60).to_numpy(),
}

cluster_state,cluster_z=fit_design(X_train,TRIAL_INVARIANT_COLS)
ncomp=max(2,min(cluster_z.shape[1],20)); pca=PCA(n_components=ncomp,random_state=12013).fit_transform(cluster_z)
for seed in PSEUDO_SEEDS:
    labels=KMeans(n_clusters=5,n_init=20,random_state=seed).fit_predict(pca)
    for cluster in range(5):domain_masks[f'cluster_s{seed}_{cluster}']=labels==cluster

pseudo_domains=[]
for name,mask in domain_masks.items():
    n=int(mask.sum()); events=int(event[mask].sum()); source_n=int((~mask).sum())
    pseudo_domains.append({'domain':name,'target_n':n,'target_events':events,'source_n':source_n,
        'eligible':n>=MIN_TARGET_N and events>=MIN_TARGET_EVENTS and source_n>=MIN_TARGET_N,
        'scored':n>=SCORED_TARGET_N and events>=SCORED_TARGET_EVENTS,'is_cluster':name.startswith('cluster_')})
pseudo_domain_table=pd.DataFrame(pseudo_domains); display(pseudo_domain_table)
''')

md('''
## 19 · Correct domain ratios, overlap and balance

Balanced logistic regression represents equal effective class priors, so posterior odds
are already a density-ratio estimate.  No additional source/target prior multiplier is
applied.  Ratios are mean-normalized, clipped to `[0.2, 5]`, then normalized again.
''')

code(r'''
def weighted_mean_var(z,w):
    w=np.asarray(w,float); w=w/w.sum(); mean=np.sum(z*w[:,None],axis=0); var=np.sum(np.square(z-mean)*w[:,None],axis=0); return mean,var

def smd_table(zs,zt,weights,names):
    ms,vs=weighted_mean_var(zs,np.ones(len(zs))); mw,vw=weighted_mean_var(zs,weights); mt,vt=weighted_mean_var(zt,np.ones(len(zt)))
    before=(mt-ms)/np.sqrt((vt+vs)/2+1e-8); after=(mt-mw)/np.sqrt((vt+vw)/2+1e-8)
    return pd.DataFrame({'feature':names,'smd_before':before,'smd_after':after,'abs_before':np.abs(before),'abs_after':np.abs(after)})

def domain_ratio(source_frame,target_frame,seed=12013):
    combined=pd.concat([source_frame[TRIAL_INVARIANT_COLS],target_frame[TRIAL_INVARIANT_COLS]],ignore_index=True)
    label=np.r_[np.zeros(len(source_frame),int),np.ones(len(target_frame),int)]; folds=max(2,min(5,len(target_frame),len(source_frame)))
    oof=np.zeros(len(combined)); splitter=StratifiedKFold(folds,shuffle=True,random_state=seed)
    for tr,va in splitter.split(combined,label):
        state,ztr=fit_design(combined.iloc[tr],TRIAL_INVARIANT_COLS); zva=apply_design(state,combined.iloc[va])
        clf=LogisticRegression(max_iter=4000,class_weight='balanced',C=.2,solver='liblinear',random_state=seed).fit(ztr,label[tr]); oof[va]=clf.predict_proba(zva)[:,1]
    auc=roc_auc_score(label,oof); state,z=fit_design(combined,TRIAL_INVARIANT_COLS)
    clf=LogisticRegression(max_iter=4000,class_weight='balanced',C=.2,solver='liblinear',random_state=seed).fit(z,label)
    p=clf.predict_proba(z[:len(source_frame)])[:,1]; ratio=p/np.clip(1-p,1e-6,None); ratio/=ratio.mean(); ratio=np.clip(ratio,.2,5.); ratio/=ratio.mean()
    ess=ratio.sum()**2/np.square(ratio).sum(); balance=smd_table(z[:len(source_frame)],z[len(source_frame):],ratio,state.names)
    report={'domain_auc':float(auc),'effective_n':float(ess),'effective_fraction':float(ess/len(source_frame)),
       'weight_min':float(ratio.min()),'weight_max':float(ratio.max()),'clip_low_fraction':float((ratio<=.21).mean()),
       'clip_high_fraction':float((ratio>=4.99).mean()),'median_abs_smd_before':float(balance.abs_before.median()),
       'median_abs_smd_after':float(balance.abs_after.median()),'p90_abs_smd_before':float(balance.abs_before.quantile(.9)),
       'p90_abs_smd_after':float(balance.abs_after.quantile(.9)),'max_abs_smd_before':float(balance.abs_before.max()),
       'max_abs_smd_after':float(balance.abs_after.max())}
    report['median_smd_improvement']=1-report['median_abs_smd_after']/max(report['median_abs_smd_before'],1e-8)
    return ratio,report,balance
''')

md('''
## 20 · Weighted survival heads

The invariant head is evaluated as penalized Cox and shallow CatBoost Cox.  For each
pseudo-domain the exact same source data fit unweighted and target-weighted versions;
their paired target delta measures adaptation rather than ordinary model quality.
''')

code(r'''
def fit_lifelines_head(source_idx,target_frame,weights):
    cols=safe_columns(X_train,TRIAL_INVARIANT_COLS,source_idx); state,zs=fit_design(X_train.iloc[source_idx],cols); zt=apply_design(state,target_frame)
    columns=[f'x{i:03d}' for i in range(zs.shape[1])]; fit=pd.DataFrame(zs,columns=columns); fit['duration']=duration.iloc[source_idx].to_numpy(); fit['event']=event.iloc[source_idx].to_numpy(); fit['weight']=weights
    penalizer=.5 if SMOKE else .1
    try:
        model=CoxPHFitter(penalizer=penalizer,l1_ratio=.1).fit(fit,duration_col='duration',event_col='event',weights_col='weight',robust=True,show_progress=False)
    except Exception:
        model=CoxPHFitter(penalizer=max(1.,penalizer),l1_ratio=0).fit(fit,duration_col='duration',event_col='event',weights_col='weight',robust=True,show_progress=False)
    return model.predict_log_partial_hazard(pd.DataFrame(zt,columns=columns)).to_numpy(float)

def fit_cat_head(source_idx,target_frame,weights,seed):
    cols=safe_columns(X_train,TRIAL_INVARIANT_COLS,source_idx); a,cats,clip=cat_frame(X_train.iloc[source_idx],cols); q,_,_=cat_frame(target_frame,cols,clip)
    label=np.where(event.iloc[source_idx].to_numpy(bool),duration.iloc[source_idx].to_numpy(),-duration.iloc[source_idx].to_numpy())
    model=CatBoostRegressor(loss_function='Cox',iterations=PSEUDO_CAT_ITER,depth=3,learning_rate=.03,l2_leaf_reg=25,
       random_seed=seed,verbose=False,allow_writing_files=False,thread_count=2).fit(Pool(a,label,weight=weights,cat_features=cats),verbose=False)
    return model.predict(q)

def pseudo_domain_experiment(name,mask,seed):
    target_idx=np.flatnonzero(mask); source_idx=np.flatnonzero(~mask); target=X_train.iloc[target_idx]
    weights,report,balance=domain_ratio(X_train.iloc[source_idx],target,seed)
    ones=np.ones(len(source_idx)); m06=fit_m06_cox(source_idx,target_idx)[1]
    cox_u=fit_lifelines_head(source_idx,target,ones); cox_w=fit_lifelines_head(source_idx,target,weights)
    cat_u=fit_cat_head(source_idx,target,ones,seed+11); cat_w=fit_cat_head(source_idx,target,weights,seed+17)
    cox_u=training_percentile(cox_u,cox_u); cox_w=training_percentile(cox_w,cox_w); cat_u=training_percentile(cat_u,cat_u); cat_w=training_percentile(cat_w,cat_w)
    blend_u=.5*cox_u+.5*cat_u; blend_w=.5*cox_w+.5*cat_w; t=duration.iloc[target_idx]; e=event.iloc[target_idx]
    scores={'M06':harrell_c(t,e,m06),'cox_unweighted':harrell_c(t,e,cox_u),'cox_weighted':harrell_c(t,e,cox_w),
            'cat_unweighted':harrell_c(t,e,cat_u),'cat_weighted':harrell_c(t,e,cat_w),
            'blend_unweighted':harrell_c(t,e,blend_u),'blend_weighted':harrell_c(t,e,blend_w)}
    row={'domain':name,'target_n':len(target_idx),'target_events':int(e.sum()),**report,**scores,
         'cox_adaptation_delta':scores['cox_weighted']-scores['cox_unweighted'],
         'cat_adaptation_delta':scores['cat_weighted']-scores['cat_unweighted'],
         'blend_adaptation_delta':scores['blend_weighted']-scores['blend_unweighted']}
    balance=balance.assign(domain=name); return row,balance
''')

md('''
## 21 · Pseudo-trial transfer laboratory

Every eligible target is run once under its prespecified seed.  Checkpoints save completed
domains.  Promotion is based only on large scored targets; smaller domains provide failure
diagnostics and cannot rescue a weak recipe.
''')

code(r'''
pseudo_checkpoint=CACHE_DIR/f'm12_pseudo_{M12_RUN_SIGNATURE[:12]}.joblib'
if RESUME and pseudo_checkpoint.is_file() and not FORCE_MODELS:
    cached=joblib.load(pseudo_checkpoint); pseudo_results=cached['results']; pseudo_balance=cached['balance']; print('Loaded',pseudo_checkpoint.name)
else:
    pseudo_rows=[]; balance_rows=[]
    for number,row in pseudo_domain_table.loc[pseudo_domain_table.eligible].reset_index(drop=True).iterrows():
        name=row.domain; seed=12013+number*31; result,balance=pseudo_domain_experiment(name,domain_masks[name],seed)
        result['scored']=bool(row.scored); result['is_cluster']=bool(row.is_cluster); pseudo_rows.append(result); balance_rows.append(balance)
        print(name,{k:round(result[k],4) for k in ['domain_auc','effective_fraction','cox_adaptation_delta','cat_adaptation_delta','blend_adaptation_delta']})
        joblib.dump({'results':pd.DataFrame(pseudo_rows),'balance':pd.concat(balance_rows,ignore_index=True)},pseudo_checkpoint,compress=3)
    pseudo_results=pd.DataFrame(pseudo_rows); pseudo_balance=pd.concat(balance_rows,ignore_index=True)
display(pseudo_results.round(4))
''')

md('''
## 22 · Adaptation recipe selection and transport gate

The best of weighted Cox, CatBoost or their equal blend is selected by mean paired
adaptation delta on scored pseudo-domains.  A recipe must improve at least 70% of scored
domains, lose no more than 0.004 in the worst domain and improve at least four of five
cluster holdouts per clustering seed.
''')

code(r'''
scored=pseudo_results.loc[pseudo_results.scored].copy(); recipes=['cox','cat','blend']; recipe_rows=[]
for recipe in recipes:
    delta=scored[f'{recipe}_adaptation_delta']; cluster=scored.loc[scored.is_cluster,f'{recipe}_adaptation_delta']
    recipe_rows.append({'recipe':recipe,'mean_delta':delta.mean(),'median_delta':delta.median(),'worst_delta':delta.min(),
                        'positive_fraction':delta.gt(0).mean(),'positive_domains':int(delta.gt(0).sum()),'domains':len(delta),
                        'positive_cluster_fraction':cluster.gt(0).mean() if len(cluster) else np.nan})
recipe_summary=pd.DataFrame(recipe_rows).sort_values(['mean_delta','median_delta'],ascending=False); display(recipe_summary.round(4))
SELECTED_RECIPE=recipe_summary.iloc[0].recipe; selected_row=recipe_summary.iloc[0]
PSEUDO_PASS=bool(selected_row.mean_delta>=.002 and selected_row.median_delta>0 and selected_row.positive_fraction>=.70 and
                 selected_row.worst_delta>=-.004 and (pd.isna(selected_row.positive_cluster_fraction) or selected_row.positive_cluster_fraction>=.80))
print('Selected adaptation recipe:',SELECTED_RECIPE,'| pseudo-domain pass:',PSEUDO_PASS)

fig,ax=plt.subplots(1,2,figsize=(13,4))
sns.barplot(data=pseudo_results,x='domain',y=f'{SELECTED_RECIPE}_adaptation_delta',hue='scored',ax=ax[0]); ax[0].axhline(0,color='black',lw=1); ax[0].tick_params(axis='x',rotation=75); ax[0].set_title('Paired adaptation delta')
sns.scatterplot(data=pseudo_results,x='domain_auc',y=f'{SELECTED_RECIPE}_adaptation_delta',size='effective_fraction',hue='scored',ax=ax[1]); ax[1].axhline(0,color='black',lw=1); ax[1].set_title('Shift severity versus adaptation gain')
plt.tight_layout(); plt.show()
''')

md('''
## 23 · Balance and failure analysis

Weighting should reduce standardized differences, not merely change predictions.  Love
plots show the twelve largest pre-weighting imbalances per scored pseudo-domain.  Outcome
metrics are related to domain AUC, effective sample size and residual imbalance.
''')

code(r'''
balance_summary=(pseudo_balance.groupby('domain').agg(median_before=('abs_before','median'),median_after=('abs_after','median'),
 p90_before=('abs_before',lambda s:s.quantile(.9)),p90_after=('abs_after',lambda s:s.quantile(.9)),
 max_before=('abs_before','max'),max_after=('abs_after','max'),features_over_02_before=('abs_before',lambda s:int((s>.2).sum())),
 features_over_02_after=('abs_after',lambda s:int((s>.2).sum()))).reset_index())
balance_summary['median_improvement']=1-balance_summary.median_after/balance_summary.median_before.replace(0,np.nan); display(balance_summary.round(4))

plot_domains=pseudo_results.loc[pseudo_results.scored,'domain'].head(6).tolist()
if plot_domains:
    fig,axes=plt.subplots(len(plot_domains),1,figsize=(10,3*len(plot_domains))); axes=np.atleast_1d(axes)
    for ax,name in zip(axes,plot_domains):
        block=pseudo_balance.loc[pseudo_balance.domain.eq(name)].nlargest(12,'abs_before').sort_values('abs_before')
        ax.scatter(block.smd_before,block.feature,label='before',color=COLORS[4]); ax.scatter(block.smd_after,block.feature,label='after',color=COLORS[2]); ax.axvline(0,color='black',lw=.8); ax.set_title(name); ax.legend()
    plt.tight_layout(); plt.show()
''')

md('''
## 24 · Hidden trial audit

The six-row download is a schema placeholder and is skipped.  On rerun, hidden trial
covariates receive the exact validated ratio procedure.  The transport gate requires
moderate detectable shift, at least 40% effective registry sample size, limited clipping
and at least 20% median SMD improvement.
''')

code(r'''
trial_mask=test_study.eq(1).to_numpy(); hidden_balance=pd.DataFrame(); hidden_weights=np.ones(len(train))
if PLACEHOLDER or trial_mask.sum()<30:
    hidden_report={'status':'skipped_placeholder','trial_n':int(trial_mask.sum()),'domain_auc':np.nan,'effective_n':len(train),
                   'effective_fraction':1.,'clip_high_fraction':0.,'median_smd_improvement':0.,'max_abs_smd_before':np.nan,'max_abs_smd_after':np.nan}
else:
    hidden_weights,hidden_report,hidden_balance=domain_ratio(X_train,X_test.loc[trial_mask],12091); hidden_report['status']='fitted'; hidden_report['trial_n']=int(trial_mask.sum())
HIDDEN_PASS=bool(not PLACEHOLDER and .60<=hidden_report['domain_auc']<=.85 and hidden_report['effective_fraction']>=.40 and
                 hidden_report['clip_high_fraction']<=.10 and hidden_report['median_smd_improvement']>=.20 and
                 hidden_report['max_abs_smd_after']<=hidden_report['max_abs_smd_before']+.05)
TRANSPORT_PASS=bool(PSEUDO_PASS and HIDDEN_PASS)
display(pd.DataFrame([hidden_report]).round(4)); print('Hidden overlap pass:',HIDDEN_PASS,'| final transport pass:',TRANSPORT_PASS)
if len(hidden_balance):
    top=hidden_balance.nlargest(20,'abs_before').sort_values('abs_before'); fig,ax=plt.subplots(figsize=(10,7)); ax.scatter(top.smd_before,top.feature,label='before',color=COLORS[4]); ax.scatter(top.smd_after,top.feature,label='after',color=COLORS[2]); ax.axvline(0,color='black'); ax.legend(); ax.set_title('Hidden trial Love plot'); plt.tight_layout(); plt.show()
''')

md('''
## 25 · Full weighted trial head

The selected pseudo-domain recipe is fitted once on all registry outcomes using hidden
trial density weights.  Predictions are calibrated against registry training predictions.
On the placeholder, unit weights provide only a schema check and all adapted submissions
collapse to experimental unweighted variants.
''')

code(r'''
def full_transport_predictions(weights):
    source_idx=np.arange(len(train)); target=X_test; ones=np.ones(len(train))
    cox_train_target=pd.concat([X_train,X_test],axis=0)
    # Fit separately so calibration always uses registry predictions.
    cols=safe_columns(X_train,TRIAL_INVARIANT_COLS,source_idx); state,zs=fit_design(X_train,cols); zt=apply_design(state,X_test); columns=[f'x{i:03d}' for i in range(zs.shape[1])]
    fit=pd.DataFrame(zs,columns=columns); fit['duration']=duration.to_numpy(); fit['event']=event.to_numpy(); fit['weight']=weights
    try:model=CoxPHFitter(penalizer=.1,l1_ratio=.1).fit(fit,duration_col='duration',event_col='event',weights_col='weight',robust=True,show_progress=False)
    except Exception:model=CoxPHFitter(penalizer=1.,l1_ratio=0).fit(fit,duration_col='duration',event_col='event',weights_col='weight',robust=True,show_progress=False)
    cox_tr=model.predict_log_partial_hazard(pd.DataFrame(zs,columns=columns)).to_numpy(float); cox_te=model.predict_log_partial_hazard(pd.DataFrame(zt,columns=columns)).to_numpy(float)
    a,cats,clip=cat_frame(X_train,cols); q,_,_=cat_frame(X_test,cols,clip); label=np.where(event.to_numpy(bool),duration.to_numpy(),-duration.to_numpy())
    cat=CatBoostRegressor(loss_function='Cox',iterations=PSEUDO_CAT_ITER,depth=3,learning_rate=.03,l2_leaf_reg=25,random_seed=12101,
       verbose=False,allow_writing_files=False,thread_count=2).fit(Pool(a,label,weight=weights,cat_features=cats),verbose=False)
    cat_tr=cat.predict(a); cat_te=cat.predict(q)
    return {'cox':training_percentile(cox_tr,cox_te),'cat':training_percentile(cat_tr,cat_te),
            'blend':.5*training_percentile(cox_tr,cox_te)+.5*training_percentile(cat_tr,cat_te)}

adapted_test=full_transport_predictions(hidden_weights)[SELECTED_RECIPE]
''')

md('''
## 26 · Paired submission portfolio

The portfolio isolates registry and trial decisions: `A→B` changes registry only,
`A→C` changes trial only, and `C→D` changes registry only under the adapted trial head.
Only the conservative 15% trial blend may auto-promote; 30% remains experimental.
''')

code(r'''
def mean_test(payload,name):return np.mean(np.vstack(payload['tests'][name]),axis=0)
def make_submission(pred,path):
    pred=np.asarray(pred,float); assert len(pred)==len(test) and np.isfinite(pred).all()
    frame=pd.DataFrame({'USUBJID':test.index.astype(str),'prediction':rank_study(pred,test_study)})
    assert frame.USUBJID.is_unique and set(frame.USUBJID)==set(test.index.astype(str)); frame.to_csv(path,index=False); return frame

m06_test=mean_test(registry_result,'M06'); r0_test=mean_test(registry_result,'M081'); r1_test=mean_test(registry_result,'M11_9010')
trial=test_study.eq(1).to_numpy(); t15=m06_test.copy(); t30=m06_test.copy(); t15[trial]=.85*m06_test[trial]+.15*adapted_test[trial]; t30[trial]=.70*m06_test[trial]+.30*adapted_test[trial]

pred_a=r0_test.copy(); pred_a[trial]=m06_test[trial]
pred_b=r1_test.copy(); pred_b[trial]=m06_test[trial]
pred_c=r0_test.copy(); pred_c[trial]=t15[trial]
pred_d=r1_test.copy(); pred_d[trial]=t15[trial]
pred_e=r0_test.copy(); pred_e[trial]=t30[trial]
final_test=pred_c if TRANSPORT_PASS else pred_a
paths={'A_control':OUTPUT_DIR/'submission_m12_A_control.csv','B_registry':OUTPUT_DIR/'submission_m12_B_registry.csv',
 'C_trial15':OUTPUT_DIR/'submission_m12_C_trial15.csv','D_combined':OUTPUT_DIR/'submission_m12_D_combined.csv',
 'E_trial30':OUTPUT_DIR/'submission_m12_E_trial30.csv','primary':OUTPUT_DIR/'submission.csv'}
submissions={'A':make_submission(pred_a,paths['A_control']),'B':make_submission(pred_b,paths['B_registry']),
 'C':make_submission(pred_c,paths['C_trial15']),'D':make_submission(pred_d,paths['D_combined']),
 'E':make_submission(pred_e,paths['E_trial30']),'primary':make_submission(final_test,paths['primary'])}
submission_audit=pd.concat([f.assign(submission=k,studytype=test_study.reindex(f.USUBJID).to_numpy()) for k,f in submissions.items()]); display(submission_audit.groupby(['submission','studytype']).prediction.agg(['size','nunique']))
print('Primary:','C_M081_plus_trial15' if TRANSPORT_PASS else 'A_M081_plus_M06')
if PLACEHOLDER:print('PLACEHOLDER TEST: hidden transport gate is intentionally false.')
''')

md('''
## 27 · Evidence bundle and terminal decision

Pseudo-domain outcomes, balance, hidden overlap, immutable registry controls and every
submission pairing are exported.  Failure ends the adaptation branch; it does not permit
threshold or blend tuning on the same pseudo-domains or public leaderboard.
''')

code(r'''
tables={'m12_trial_panel.csv':pd.DataFrame({'feature':TRIAL_INVARIANT_COLS}),
 'm12_registry_fold_balance.csv':registry_fold_balance,'m12_registry_folds.csv':registry_result['folds'],'m12_registry_repeats.csv':registry_result['repeats'],
 'm12_pseudo_domains.csv':pseudo_domain_table,'m12_pseudo_results.csv':pseudo_results,'m12_recipe_summary.csv':recipe_summary,
 'm12_pseudo_balance.csv':pseudo_balance,'m12_balance_summary.csv':balance_summary,'m12_hidden_balance.csv':hidden_balance,
 'm12_submission_audit.csv':submission_audit}
for name,frame in tables.items():frame.to_csv(OUTPUT_DIR/name,index=False)
decision={'pseudo_pass':PSEUDO_PASS,'hidden_pass':HIDDEN_PASS,'transport_pass':TRANSPORT_PASS,'selected_recipe':SELECTED_RECIPE,
          'pseudo_gate':recipe_summary.loc[recipe_summary.recipe.eq(SELECTED_RECIPE)].iloc[0].to_dict(),'hidden_report':hidden_report}
manifest={'version':M12_VERSION,'run_signature':M12_RUN_SIGNATURE,'data_signature':DATA_SIGNATURE,'mode':'SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'),
 'placeholder_test':bool(PLACEHOLDER),'registry_seeds':list(REGISTRY_SEEDS),'pseudo_seeds':list(PSEUDO_SEEDS),'trial_panel':TRIAL_INVARIANT_COLS,
 'decision':decision,'promote_registry':False,'promote_trial':TRANSPORT_PASS,'primary_submission':'C_M081_plus_trial15' if TRANSPORT_PASS else 'A_M081_plus_M06',
 'paths':{k:str(v) for k,v in paths.items()}}
(OUTPUT_DIR/'M12_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else bool(x) if isinstance(x,np.bool_) else str(x)))
print(json.dumps({'decision':decision,'primary_submission':manifest['primary_submission']},indent=2,default=str)); print('Saved M12 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 28 · Reading M12 honestly

1. A domain classifier measures covariate shift, not outcome risk.
2. Weighting is credible only when it improves held-out pseudo-target outcomes and balance.
3. Extreme AUC or low effective sample size indicates extrapolation, not an opportunity.
4. The hidden test contributes no labels and cannot select features or recipes.
5. A/C and B/D are paired experiments; tiny public differences remain noise.
6. If transport fails, M08.1 registry plus M06 trial is the terminal evidence-based model.
''')


metadata = copy.deepcopy(source_nb.get("metadata", {}))
metadata.setdefault("kernelspec", {"display_name": "Python 3", "language": "python", "name": "python3"})
metadata.setdefault("language_info", {"name": "python", "version": "3"})
metadata.setdefault("colab", {})["name"] = "NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb"
notebook = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}

canonical = ROOT / "notebooks" / "NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb"
root_copy = ROOT / "Novartis M12.ipynb"
payload = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
canonical.write_text(payload)
root_copy.write_text(payload)
print(f"Wrote {canonical} and {root_copy} ({len(cells)} cells)")
