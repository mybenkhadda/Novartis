"""Generate the compact survival architecture laboratory notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).parent
M03 = json.loads((ROOT / 'notebooks/NOVARTIS_M03_ADVANCED_SURVIVAL_EDA_MASTER.ipynb').read_text())
cells = []


def md(source):
    cells.append({
        'cell_type': 'markdown', 'id': f'm04-{len(cells)+1:02d}', 'metadata': {},
        'source': dedent(source).strip('\n').splitlines(keepends=True),
    })


def code(source):
    cells.append({
        'cell_type': 'code', 'id': f'm04-{len(cells)+1:02d}', 'execution_count': None,
        'metadata': {}, 'outputs': [],
        'source': dedent(source).strip('\n').splitlines(keepends=True),
    })


md('''
# Novartis M04 — Compact survival architecture laboratory

**Goal:** determine which parts of the M03 evidence atlas improve held-out progression ranking, which add noise, and which are too dependent on registry recording practice.

The experiment separates four questions:

1. Does nonlinear prior-treatment recency improve the clinical/prior core?
2. Which ECOG representation works: state, change, or time-aware transitions?
3. Do SYSBP, QoL, ECG, and prespecified interactions add incremental signal?
4. On the selected feature view, which survival model or rank blend is most reliable?

All features stop at Day 99. The target is `(PROGRESSDAY - 99, PROGRESS)`. Higher model output means higher risk and shorter expected progression-free survival. All labeled patients are registry patients, so trial performance remains unobservable. The six downloadable test rows are schema fixtures and are never used for model selection.

This is a research notebook, not the final submission. It produces aggregate results, out-of-fold diagnostics, and an automatic decision ledger without printing patient identifiers.
''')

setup = ''.join(M03['cells'][1]['source'])
setup = setup.replace("NOVARTIS_M03_SMOKE", "NOVARTIS_M04_SMOKE")
setup += dedent('''

import itertools, time
import xgboost as xgb
from sksurv.ensemble import RandomSurvivalForest

M04_SEEDS = (42,) if SMOKE else (42, 123, 2027)
DISCOVERY_SEEDS = M04_SEEDS if SMOKE else (42, 123)
CONFIRM_SEEDS = M04_SEEDS if SMOKE else (2027,)
M04_FOLDS = 3 if SMOKE else 5
XGB_ROUNDS = 35 if SMOKE else 350
RSF_TREES = 35 if SMOKE else 300
print('M04 seeds:',M04_SEEDS,'| discovery:',DISCOVERY_SEEDS,'| confirmation:',CONFIRM_SEEDS,'| folds:',M04_FOLDS,
      '| boosted rounds:',XGB_ROUNDS,'| forest trees:',RSF_TREES)
''')
code(setup)
code(''.join(M03['cells'][2]['source']))

md('''
## 1 · Rebuild the M03 patient-level atlas

The M03 feature factory is reused unchanged so that M04 tests model architecture rather than silently changing the data definition. QRS and PR are excluded because they are structurally unavailable for the trial stratum. Longitudinal changes require a recorded baseline and a recorded postbaseline value.
''')
code(''.join(M03['cells'][10]['source']))
code(''.join(M03['cells'][11]['source']))

md('''
## 2 · Add compact, hypothesis-led temporal features

M03 found prior-treatment recency and ECOG dynamics to be the most promising signals. Add fixed nonlinear recency transforms and a small ECOG transition representation. These definitions use no outcomes. Continuous-time summaries account for irregular assessment gaps and are safer than treating each visit as an equally spaced time step.
''')
code('''
X4=Xa.copy(); family4=feature_family.copy(); engineered_meta=[]

def add_feature(name,values,group,description):
    X4[name]=pd.to_numeric(values,errors='coerce').replace([np.inf,-np.inf],np.nan)
    family4[name]=group
    engineered_meta.append({'feature':name,'group':group,'description':description,
                            'coverage_%':100*X4[name].notna().mean(),'unique':X4[name].nunique(dropna=True)})

recency_sources={
    'prior_med_start':'prior_med_latest_start',
    'prior_med_end':'prior_med_latest_known_end',
    'prior_rad_start':'prior_rad_latest_start',
    'prior_surgery':'prior_surgery_latest',
}
for prefix,source in recency_sources.items():
    if source not in X4: continue
    raw=X4[source]
    recency=(-raw).clip(lower=0)
    add_feature(f'{prefix}_known',raw.notna().astype(float),'prior_engineered',f'{source} is recorded')
    add_feature(f'{prefix}_days_ago',recency,'prior_engineered',f'Days from Baseline back to {source}')
    add_feature(f'{prefix}_log_days_ago',np.log1p(recency),'prior_engineered',f'Log recency of {source}')
    for label,lo,hi in [('0_365',0,365),('366_1095',365,1095),('1096_3000',1095,3000),('gt_3000',3000,np.inf)]:
        lower=(recency>=lo) if lo==0 else (recency>lo)
        add_feature(f'{prefix}_bin_{label}',(lower&(recency<=hi)).where(raw.notna()).astype(float),
                    'prior_engineered',f'Fixed recency interval {label}')

if 'prior_med_courses' in X4:
    add_feature('has_prior_med',X4['prior_med_courses'].notna().astype(float),'prior_engineered','Any confirmed prior systemic course')
if 'prior_rad_courses' in X4:
    add_feature('has_prior_rad',X4['prior_rad_courses'].notna().astype(float),'prior_engineered','Any confirmed prior radiotherapy')
if 'prior_surgery_count' in X4:
    add_feature('has_prior_surgery',X4['prior_surgery_count'].notna().astype(float),'prior_engineered','Any confirmed prior surgery')

def ecog_transition_features(frame,index):
    day_col='ECOGDAY'; sub=frame[['USUBJID',day_col,'ECOG']].copy()
    sub[day_col]=pd.to_numeric(sub[day_col],errors='coerce'); sub['ECOG']=pd.to_numeric(sub['ECOG'],errors='coerce')
    sub=sub.dropna().groupby(['USUBJID',day_col],as_index=False)['ECOG'].max().sort_values(['USUBJID',day_col])
    rows={}
    for uid,g in sub.groupby('USUBJID',sort=False):
        d=g[day_col].to_numpy(float); v=g['ECOG'].to_numpy(float); diff=np.diff(v); gap=np.diff(d)
        span=max(float(d.max()-d.min()),1.0)
        post=np.where(d>0)[0]
        worsen=np.where(diff>0)[0]
        valid=d<=99; d2=d[valid]; v2=v[valid]
        start=max(0.0,float(d2.min())) if len(d2) else np.nan
        if len(d2) and start<99:
            keep=d2>=start; td=d2[keep]; tv=v2[keep]
            td=np.r_[td,99.0]; durations=np.diff(td)
            burden=float(np.sum(tv[:len(durations)]*durations)/(99-start)) if len(durations) else np.nan
            high=float(np.sum((tv[:len(durations)]>=2)*durations)/(99-start)) if len(durations) else np.nan
        else: burden=high=np.nan
        rows[uid]={
            'ECOG_transition_available':float(len(v)>=2),
            'ECOG_n_worsen':float((diff>0).sum()),
            'ECOG_n_improve':float((diff<0).sum()),
            'ECOG_n_stable':float((diff==0).sum()),
            'ECOG_ever_worsen':float((diff>0).any()),
            'ECOG_max_up_jump':float(diff.max()) if len(diff) else np.nan,
            'ECOG_worsen_rate_30d':float((diff>0).sum()*30/span) if len(diff) else np.nan,
            'ECOG_first_worsen_day':float(d[worsen[0]+1]) if len(worsen) else np.nan,
            'ECOG_time_weighted_burden':burden,
            'ECOG_fraction_time_ge2':high,
        }
    return pd.DataFrame.from_dict(rows,orient='index').reindex(index)

ecog_markov=ecog_transition_features(tables['ECOG'],train.index)
for col in ecog_markov:
    add_feature(col,ecog_markov[col],'ecog_markov','Time-aware ECOG transition summary')

ecog_worse=X4.get('ECOG_ECOG_risk_delta_last',pd.Series(np.nan,index=X4.index)).gt(0).where(
    X4.get('ECOG_ECOG_risk_delta_last',pd.Series(np.nan,index=X4.index)).notna())
add_feature('ECOG_valid_worsening',ecog_worse.astype(float),'ecog_markov','Latest ECOG is worse than Baseline')

for name,left,right in [
    ('METALOC4_x_ECOG_worse','METALOC4','ECOG_valid_worsening'),
    ('THERAPY1_x_ECOG_worse','THERAPY1','ECOG_valid_worsening'),
    ('THERAPY2_x_ECOG_worse','THERAPY2','ECOG_valid_worsening'),
]:
    if left in X4 and right in X4: add_feature(name,X4[left]*X4[right],'interaction','Prespecified M03 interaction')
if 'AGEGROUP' in X4:
    age_high=X4['AGEGROUP'].ge(3).where(X4['AGEGROUP'].notna()).astype(float)
    add_feature('AGEGROUP_ge3',age_high,'clinical_engineered','Age group 3 or older')
    for therapy in ['THERAPY1','THERAPY2']:
        if therapy in X4: add_feature(f'AGEGROUP_ge3_x_{therapy}',age_high*X4[therapy],'interaction','Prespecified age-treatment interaction')

engineered_meta=pd.DataFrame(engineered_meta)
display(engineered_meta.groupby('group').agg(features=('feature','size'),median_coverage=('coverage_%','median')).round(1))
print('M04 matrix:',X4.shape,'| new engineered features:',len(engineered_meta))
''')

md('''
## 3 · Freeze feature panels before model comparison

Panels are nested where possible. Raw date features are removed from the engineered-recency core so a gain measures representation rather than duplicated information. QoL and ECG are optional challenge panels. Recording-time features and structurally missing QRS/PR features are excluded from every transport-safe view.
''')
code('''
def existing(columns):
    return list(dict.fromkeys(c for c in columns if c in X4 and X4[c].nunique(dropna=True)>1))

core_raw=existing([c for c in X4 if family4[c] in {'clinical','prior'}])
raw_dates=existing(list(recency_sources.values()))
core_without_dates=[c for c in core_raw if c not in raw_dates]
recency_features=existing([c for c in X4 if family4[c]=='prior_engineered'])
core_recency=existing(core_without_dates+recency_features)

ecog_state=existing(['ECOG_ECOG_baseline','ECOG_ECOG_latest','ECOG_ECOG_extreme',
                     'ECOG_ECOG_range','ECOG_ECOG_risk_delta_last'])
ecog_transition=existing([c for c in X4 if family4[c]=='ecog_markov'])
sysbp=existing(['VS_SYSBP_baseline','VS_SYSBP_latest','VS_SYSBP_extreme','VS_SYSBP_delta'])
qol_snapshot=existing(['QS1_SCORE2_extreme','QS1_SCORE3_extreme','QS1_SCORE2_latest','QS1_SCORE3_latest',
                       'QS2_SCORE5_baseline','QS2_SCORE5_extreme'])
ecg_compact=existing(['ECG_QTCFTIME_baseline','ECG_QTCFTIME_latest','ECG_QTCFTIME_extreme',
                      'ECG_QTCFTIME_risk_delta_last','ECG_QTINTERCAT_latest'])
interactions=existing([c for c in X4 if family4[c]=='interaction'])

VIEWS={
    'core_raw':core_raw,
    'core_recency':core_recency,
    'core+ECOG_state':existing(core_recency+ecog_state),
    'core+ECOG_markov':existing(core_recency+ecog_state+ecog_transition),
    'core+ECOG+SYSBP':existing(core_recency+ecog_state+ecog_transition+sysbp),
    'core+ECOG+QoL':existing(core_recency+ecog_state+ecog_transition+qol_snapshot),
    'core+ECOG+ECG':existing(core_recency+ecog_state+ecog_transition+ecg_compact),
    'compact_full':existing(core_recency+ecog_state+ecog_transition+sysbp+interactions),
}

view_audit=[]
for name,cols in VIEWS.items():
    view_audit.append({'view':name,'features':len(cols),'median_coverage_%':100*X4[cols].notna().mean().median(),
                       'recording_features':sum(family4[c]=='recording' for c in cols),
                       'trial_structural':sum(c.startswith(('ECG_QRS','ECG_PR')) for c in cols)})
view_audit=pd.DataFrame(view_audit).set_index('view')
display(view_audit.round(1))
assert view_audit[['recording_features','trial_structural']].to_numpy().sum()==0
''')

md('''
## 4 · Survival folds and evaluation contract

Every candidate uses identical folds. Stratification combines event status with follow-up-time quartiles so event counts and observable time ranges remain balanced. The primary result is pooled out-of-fold Harrell C-index per repeat. Fold means and paired deltas are secondary stability diagnostics.
''')
code('''
duration=(days-99).astype(float)

def harrell_c(time_values,event_values,risk):
    t=np.asarray(time_values,float); e=np.asarray(event_values,bool); r=np.asarray(risk,float)
    keep=np.isfinite(t)&np.isfinite(r)
    if keep.sum()<3 or e[keep].sum()==0: return np.nan
    return float(concordance_index_censored(e[keep],t[keep],r[keep])[0])

time_bin=pd.qcut(duration.rank(method='first'),q=4,labels=False)
strata=event.astype(str)+'_'+time_bin.astype(str)
fold_plan={}
fold_balance=[]
for seed in M04_SEEDS:
    splitter=StratifiedKFold(n_splits=M04_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X4,strata),1):
        fold_plan[seed,fold]=(tr,va)
        fold_balance.append({'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                             'median_time':float(duration.iloc[va].median()),'max_time':float(duration.iloc[va].max())})
fold_balance=pd.DataFrame(fold_balance)
display(fold_balance.groupby('seed').agg(events_min=('events','min'),events_max=('events','max'),
                                         median_time_min=('median_time','min'),median_time_max=('median_time','max')).round(1))
''')

md('''
## 5 · Fold-only preprocessing and model adapters

- Coxnet receives median imputation, missing indicators, and standardization learned from the training fold.
- The boosted survival models keep native missing values.
- The survival forest receives fold-only median imputation and missing indicators.
- No model sees validation outcomes during fitting or preprocessing.
''')
code('''
def select_fold_columns(columns,tr):
    return [c for c in columns if X4.iloc[tr][c].notna().any() and X4.iloc[tr][c].nunique(dropna=True)>1]

def dense_fold(columns,tr,va,mask_columns=None,scale=True):
    selected=select_fold_columns(columns,tr)
    a=X4.iloc[tr][selected].copy(); b=X4.iloc[va][selected].copy()
    if mask_columns:
        b.loc[:,[c for c in selected if c in mask_columns]]=np.nan
    imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=False)
    az=imputer.fit_transform(a); bz=imputer.transform(b)
    names=imputer.get_feature_names_out(selected).tolist()
    if scale:
        scaler=StandardScaler(); az=scaler.fit_transform(az); bz=scaler.transform(bz)
    return az,bz,names

def raw_tree_fold(columns,tr,va,mask_columns=None):
    selected=select_fold_columns(columns,tr)
    a=X4.iloc[tr][selected].copy(); b=X4.iloc[va][selected].copy()
    if mask_columns:
        b.loc[:,[c for c in selected if c in mask_columns]]=np.nan
    return a,b,selected

def fit_predict(model_name,columns,tr,va,seed,mask_columns=None):
    started=time.time(); importance=[]
    if model_name=='coxnet':
        a,b,names=dense_fold(columns,tr,va,mask_columns,scale=True)
        y=Surv.from_arrays(event.iloc[tr].astype(bool).to_numpy(),duration.iloc[tr].to_numpy(float))
        model=CoxnetSurvivalAnalysis(l1_ratio=.1,alphas=[.1],max_iter=100000,tol=1e-7)
        model.fit(a,y); risk=model.predict(b)
        coef=np.asarray(model.coef_).reshape(len(names),-1)[:,0]
        importance=[(name,float(value)) for name,value in zip(names,coef)]
    elif model_name=='rsf':
        a,b,names=dense_fold(columns,tr,va,mask_columns,scale=False)
        y=Surv.from_arrays(event.iloc[tr].astype(bool).to_numpy(),duration.iloc[tr].to_numpy(float))
        model=RandomSurvivalForest(n_estimators=RSF_TREES,min_samples_leaf=20,min_samples_split=40,
            max_features='sqrt',n_jobs=2,random_state=seed)
        model.fit(a,y); risk=model.predict(b)
    elif model_name=='xgb_cox':
        a,b,names=raw_tree_fold(columns,tr,va,mask_columns)
        signed=np.where(event.iloc[tr].to_numpy().astype(bool),duration.iloc[tr].to_numpy(float),-duration.iloc[tr].to_numpy(float))
        model=xgb.XGBRegressor(objective='survival:cox',eval_metric='cox-nloglik',n_estimators=XGB_ROUNDS,
            max_depth=2,learning_rate=.035,min_child_weight=20,subsample=.8,colsample_bytree=.75,
            reg_alpha=.2,reg_lambda=5,n_jobs=2,random_state=seed,tree_method='hist')
        model.fit(a,signed,verbose=False); risk=model.predict(b)
        importance=[(name,float(value)) for name,value in zip(names,model.feature_importances_)]
    elif model_name=='xgb_aft':
        a,b,names=raw_tree_fold(columns,tr,va,mask_columns)
        dtrain=xgb.DMatrix(a,feature_names=names); dvalid=xgb.DMatrix(b,feature_names=names)
        lower=duration.iloc[tr].to_numpy(float); upper=np.where(event.iloc[tr].to_numpy().astype(bool),lower,np.inf)
        dtrain.set_float_info('label_lower_bound',lower); dtrain.set_float_info('label_upper_bound',upper)
        params={'objective':'survival:aft','eval_metric':'aft-nloglik','aft_loss_distribution':'normal',
                'aft_loss_distribution_scale':1.0,'max_depth':2,'eta':.035,'min_child_weight':20,
                'subsample':.8,'colsample_bytree':.75,'alpha':.2,'lambda':5,'tree_method':'hist',
                'seed':seed,'nthread':2}
        model=xgb.train(params,dtrain,num_boost_round=XGB_ROUNDS,verbose_eval=False)
        risk=-model.predict(dvalid)
        gains=model.get_score(importance_type='gain')
        importance=[(name,float(gains.get(name,0.0))) for name in names]
    else: raise ValueError(model_name)
    return np.asarray(risk,float),importance,time.time()-started
''')

md('''
## 6 · Feature-panel ablation with one stable model

Use Coxnet with fixed regularization to isolate feature value from algorithm choice. A panel must improve pooled OOF concordance across repeats and avoid a large worst-fold loss. The winning panel is selected for the nonlinear model comparison below; this is discovery evidence and will still require confirmation.
''')
code('''
panel_rows=[]; panel_oof={}
for view,columns in VIEWS.items():
    for seed in M04_SEEDS:
        oof=np.full(len(train),np.nan)
        for fold in range(1,M04_FOLDS+1):
            tr,va=fold_plan[seed,fold]
            risk,_,seconds=fit_predict('coxnet',columns,tr,va,seed)
            oof[va]=risk
            panel_rows.append({'view':view,'seed':seed,'fold':fold,
                               'fold_c':harrell_c(duration.iloc[va],event.iloc[va],risk),'seconds':seconds})
        panel_oof[view,seed]=oof
panel_folds=pd.DataFrame(panel_rows)
panel_repeat=[]
for (view,seed),risk in panel_oof.items():
    panel_repeat.append({'view':view,'seed':seed,'pooled_c':harrell_c(duration,event,risk)})
panel_repeat=pd.DataFrame(panel_repeat)
panel_pivot=panel_repeat.pivot(index='seed',columns='view',values='pooled_c')
panel_summary=panel_repeat.groupby('view').pooled_c.agg(['mean','std','min','max'])
panel_summary['discovery_mean']=panel_repeat.loc[panel_repeat.seed.isin(DISCOVERY_SEEDS)].groupby('view').pooled_c.mean()
panel_summary['confirm_mean']=panel_repeat.loc[panel_repeat.seed.isin(CONFIRM_SEEDS)].groupby('view').pooled_c.mean()
panel_deltas=panel_pivot.sub(panel_pivot['core_raw'],axis=0)
panel_summary['delta_vs_core_raw']=panel_deltas.mean()
panel_summary['discovery_delta']=panel_deltas.loc[list(DISCOVERY_SEEDS)].mean()
panel_summary['confirm_delta']=panel_deltas.loc[list(CONFIRM_SEEDS)].mean()
panel_summary['features']=[len(VIEWS[v]) for v in panel_summary.index]
panel_summary['mean_fold_seconds']=panel_folds.groupby('view').seconds.mean()
panel_summary=panel_summary.sort_values('mean',ascending=False)
display(panel_summary.round(4))

fig,ax=plt.subplots(1,2,figsize=(15,5))
order=panel_summary.index.tolist()
ax[0].boxplot([panel_folds.loc[panel_folds.view.eq(v),'fold_c'] for v in order],tick_labels=order,vert=False)
ax[0].axvline(.5,color='black',lw=1); ax[0].set(title='Feature-panel validation distributions',xlabel='Fold C-index')
deltas=panel_pivot.sub(panel_pivot['core_raw'],axis=0).mean().sort_values()
ax[1].barh(deltas.index,deltas.values,color=np.where(deltas.values>=0,COLORS[2],COLORS[4])); ax[1].axvline(0,color='black',lw=1)
ax[1].set(title='Mean paired repeat delta versus raw core',xlabel='C-index change')
plt.tight_layout(); plt.show()

SELECTED_VIEW=panel_summary.discovery_mean.idxmax()
SELECTED_COLUMNS=VIEWS[SELECTED_VIEW]
print('Selected discovery panel:',SELECTED_VIEW,'| features:',len(SELECTED_COLUMNS))
''')

md('''
## 7 · Algorithm comparison on the selected panel

Compare a linear elastic-net Cox model, shallow boosted Cox, shallow boosted AFT, and a conservative survival forest on identical folds. Hyperparameters are deliberately restrained. The purpose is to learn whether nonlinear thresholds and interactions add repeatable ranking value without a large search budget.
''')
code('''
MODELS=['coxnet','xgb_cox','xgb_aft','rsf']
model_rows=[]; model_oof={}; importance_rows=[]
for model_name in MODELS:
    for seed in M04_SEEDS:
        oof=np.full(len(train),np.nan)
        for fold in range(1,M04_FOLDS+1):
            tr,va=fold_plan[seed,fold]
            risk,importance,seconds=fit_predict(model_name,SELECTED_COLUMNS,tr,va,seed)
            oof[va]=risk
            model_rows.append({'model':model_name,'seed':seed,'fold':fold,
                               'fold_c':harrell_c(duration.iloc[va],event.iloc[va],risk),'seconds':seconds})
            if seed==42:
                for feature,value in importance:
                    importance_rows.append({'model':model_name,'fold':fold,'feature':feature,'importance':value})
        model_oof[model_name,seed]=oof
model_folds=pd.DataFrame(model_rows); importance_df=pd.DataFrame(importance_rows)
model_repeat=[]
for (model_name,seed),risk in model_oof.items():
    model_repeat.append({'model':model_name,'seed':seed,'pooled_c':harrell_c(duration,event,risk)})
model_repeat=pd.DataFrame(model_repeat)
model_summary=model_repeat.groupby('model').pooled_c.agg(['mean','std','min','max'])
model_summary['discovery_mean']=model_repeat.loc[model_repeat.seed.isin(DISCOVERY_SEEDS)].groupby('model').pooled_c.mean()
model_summary['confirm_mean']=model_repeat.loc[model_repeat.seed.isin(CONFIRM_SEEDS)].groupby('model').pooled_c.mean()
model_summary['mean_fold_seconds']=model_folds.groupby('model').seconds.mean()
model_summary=model_summary.sort_values(['discovery_mean','confirm_mean'],ascending=False)
display(model_summary.round(4))

fig,ax=plt.subplots(1,2,figsize=(14,5))
order=model_summary.index.tolist()
ax[0].boxplot([model_folds.loc[model_folds.model.eq(m),'fold_c'] for m in order],tick_labels=order)
ax[0].set(title=f'Model comparison on {SELECTED_VIEW}',ylabel='Fold C-index')
corr=pd.DataFrame({m:model_oof[m,42] for m in MODELS}).corr(method='spearman')
im=ax[1].imshow(corr,vmin=0,vmax=1,cmap='Blues')
ax[1].set_xticks(range(len(corr)),corr.columns,rotation=40,ha='right'); ax[1].set_yticks(range(len(corr)),corr.index)
ax[1].set_title('Seed-42 OOF risk complementarity'); fig.colorbar(im,ax=ax[1],label='Spearman correlation')
plt.tight_layout(); plt.show()
''')

md('''
## 8 · Leave-one-repeat-out rank blending

The competition metric depends only on within-study ranking. Convert each model's OOF scores to percentile ranks. For each held-out repeat, choose blend weights using the other repeats and evaluate the locked weights on the held-out repeat. This is more conservative than optimizing and reporting weights on the same OOF prediction set.
''')
code('''
def rank01(values):
    return pd.Series(values).rank(method='average',pct=True).to_numpy()

ranked={(m,s):rank01(model_oof[m,s]) for m in MODELS for s in M04_SEEDS}
step=.25
weight_grid=[]
units=int(round(1/step))
for parts in itertools.product(range(units+1),repeat=len(MODELS)):
    if sum(parts)==units: weight_grid.append(np.asarray(parts,float)/units)

blend_rows=[]
for holdout in M04_SEEDS:
    tune=[s for s in M04_SEEDS if s!=holdout] or [holdout]
    scored=[]
    for weights in weight_grid:
        values=[]
        for seed in tune:
            risk=sum(w*ranked[m,seed] for w,m in zip(weights,MODELS))
            values.append(harrell_c(duration,event,risk))
        scored.append(np.mean(values))
    best_weights=weight_grid[int(np.argmax(scored))]
    risk=sum(w*ranked[m,holdout] for w,m in zip(best_weights,MODELS))
    blend_rows.append({'holdout_seed':holdout,'c_index':harrell_c(duration,event,risk),
                       **{f'w_{m}':w for m,w in zip(MODELS,best_weights)}})
blend_results=pd.DataFrame(blend_rows)
equal_scores=[]
for seed in M04_SEEDS:
    equal=sum(ranked[m,seed] for m in MODELS)/len(MODELS)
    equal_scores.append(harrell_c(duration,event,equal))
display(blend_results.round(4))
print('Leave-one-repeat-out blend mean:',round(blend_results.c_index.mean(),4),
      '| equal blend mean:',round(float(np.mean(equal_scores)),4),
      '| best single mean:',round(float(model_summary.iloc[0]['mean']),4))
''')

md('''
## 9 · Risk separation and clinically readable strata

Average the best single model's OOF percentile risks across repeats, then inspect Kaplan–Meier separation. Risk groups are descriptive and are not calibrated treatment thresholds. Good ranking should produce ordered event-free curves and a meaningful spread at one year.
''')
code('''
BEST_MODEL=model_summary.discovery_mean.idxmax()
best_risk=np.mean([ranked[BEST_MODEL,s] for s in M04_SEEDS],axis=0)
risk_decile=pd.qcut(best_risk,10,labels=False,duplicates='drop')
risk_band=pd.Series(pd.cut(risk_decile,[-1,1,7,9],labels=['lowest 20%','middle 60%','highest 20%']),index=train.index)
separation=[]
fig,ax=plt.subplots(figsize=(9,5))
for color,band in zip([COLORS[2],COLORS[0],COLORS[4]],risk_band.cat.categories):
    mask=risk_band.eq(band); fit=KaplanMeierFitter(label=f'{band} (n={mask.sum()})').fit(duration[mask],event[mask])
    fit.plot(ax=ax,ci_show=False,color=color)
    separation.append({'risk_band':str(band),'n':int(mask.sum()),'events':int(event[mask].sum()),
                       'event_free_365d':float(fit.predict(365)),'event_free_730d':float(fit.predict(730))})
ax.set(title=f'OOF risk separation — {BEST_MODEL}',xlabel='Days after Day 99',ylabel='Event-free estimate',ylim=(0,1.02))
plt.tight_layout(); plt.show()
display(pd.DataFrame(separation).set_index('risk_band').round(3))
''')

md('''
## 10 · Feature importance and coefficient stability

Interpret only features that are repeatedly important across folds. Coxnet signs describe conditional linear association after standardization; boosted-model gain describes split utility. Neither establishes causation. Missing-indicator features remain visible so recording artifacts can be identified.
''')
code('''
importance_summary=[]
if len(importance_df):
    for (model_name,feature),part in importance_df.groupby(['model','feature']):
        values=part.importance.to_numpy(float)
        importance_summary.append({'model':model_name,'feature':feature,'mean_importance':values.mean(),
                                   'mean_abs_importance':np.abs(values).mean(),
                                   'nonzero_fraction':np.mean(values!=0),
                                   'sign_stability':abs(np.sign(values[values!=0]).mean()) if np.any(values!=0) else 0})
importance_summary=pd.DataFrame(importance_summary)
for model_name in [m for m in ['coxnet','xgb_cox','xgb_aft'] if m in importance_summary.model.unique()]:
    top=(importance_summary.loc[importance_summary.model.eq(model_name)]
         .sort_values('mean_abs_importance',ascending=False).head(20).sort_values('mean_abs_importance'))
    display(top.sort_values('mean_abs_importance',ascending=False).round(4))
    fig,ax=plt.subplots(figsize=(10,6))
    ax.barh(top.feature,top.mean_abs_importance,color=COLORS[1]); ax.set(title=f'{model_name}: stable fold importance',xlabel='Mean absolute importance')
    plt.tight_layout(); plt.show()
''')

md('''
## 11 · Missing-domain and transport stress tests

Refit the best model on seed-42 folds, then replace one held-out feature block with missing values. Training remains unchanged. The change in C-index measures dependence on that block under a severe availability shift. This is not a trial-score estimate, but it identifies brittle architectures.
''')
code('''
stress_blocks={
    'prior_recency':[c for c in SELECTED_COLUMNS if family4[c]=='prior_engineered' or c in raw_dates],
    'ECOG':[c for c in SELECTED_COLUMNS if family4[c] in {'ecog','ecog_markov'}],
    'SYSBP':[c for c in SELECTED_COLUMNS if c in sysbp],
    'interactions':[c for c in SELECTED_COLUMNS if family4[c]=='interaction'],
    'QoL':[c for c in SELECTED_COLUMNS if family4[c]=='qol'],
    'ECG':[c for c in SELECTED_COLUMNS if family4[c]=='ecg'],
}
stress_blocks={k:v for k,v in stress_blocks.items() if len(v)}
stress_rows=[]
for fold in range(1,M04_FOLDS+1):
    tr,va=fold_plan[42,fold]
    base,_,_=fit_predict(BEST_MODEL,SELECTED_COLUMNS,tr,va,42)
    base_c=harrell_c(duration.iloc[va],event.iloc[va],base)
    for block,columns in stress_blocks.items():
        masked,_,_=fit_predict(BEST_MODEL,SELECTED_COLUMNS,tr,va,42,mask_columns=columns)
        score=harrell_c(duration.iloc[va],event.iloc[va],masked)
        stress_rows.append({'fold':fold,'block':block,'masked_c':score,'change_vs_normal':score-base_c})
stress=pd.DataFrame(stress_rows)
stress_summary=stress.groupby('block').change_vs_normal.agg(['mean','std','min','max']).sort_values('mean')
display(stress_summary.round(4))
fig,ax=plt.subplots(figsize=(9,4))
ax.barh(stress_summary.index,stress_summary['mean'],xerr=stress_summary['std'],color=np.where(stress_summary['mean']>=0,COLORS[2],COLORS[4]))
ax.axvline(0,color='black',lw=1); ax.set(title=f'{BEST_MODEL}: held-out block-missing stress',xlabel='C-index change versus normal validation')
plt.tight_layout(); plt.show()
''')

md('''
## 12 · Failure slices

Evaluate the best OOF ranking within clinically and operationally important subgroups. Low subgroup C-index can reveal reliance on prior-history availability, ECOG follow-up, or one demographic segment. Subgroup results with few events are descriptive.
''')
code('''
slice_defs={
    'PriorMED available':X4.get('has_prior_med',pd.Series(0,index=X4.index)).eq(1),
    'PriorMED absent':X4.get('has_prior_med',pd.Series(0,index=X4.index)).eq(0),
    'Valid ECOG transition':X4.get('ECOG_transition_available',pd.Series(0,index=X4.index)).eq(1),
    'No valid ECOG transition':X4.get('ECOG_transition_available',pd.Series(0,index=X4.index)).ne(1),
    'AGEGROUP < 3':X4['AGEGROUP'].lt(3),
    'AGEGROUP >= 3':X4['AGEGROUP'].ge(3),
    'METALOC4 = 0':X4['METALOC4'].eq(0),
    'METALOC4 = 1':X4['METALOC4'].eq(1),
}
slice_rows=[]
for name,mask in slice_defs.items():
    mask=mask.fillna(False)
    slice_rows.append({'slice':name,'n':int(mask.sum()),'events':int(event[mask].sum()),
                       'c_index':harrell_c(duration[mask],event[mask],best_risk[mask]) if mask.sum()>=20 and event[mask].sum()>0 else np.nan})
slices=pd.DataFrame(slice_rows).sort_values('c_index',ascending=False)
display(slices.round(4))
fig,ax=plt.subplots(figsize=(9,4))
valid=slices.dropna().sort_values('c_index')
ax.barh(valid['slice'],valid.c_index,color=COLORS[0]); ax.axvline(.5,color='black',lw=1)
ax.set(title=f'{BEST_MODEL}: OOF concordance by slice',xlabel='Harrell C-index')
plt.tight_layout(); plt.show()
''')

md('''
## 13 · Automatic evidence ledger and next decision

The ledger distinguishes evidence from recommendation. A component is useful when its paired panel gain is positive across repeats, the selected algorithm improves or complements Coxnet, risk bands separate clearly, and missing-block stress is acceptable. A final Kaggle model still needs a locked confirmatory run and dynamic train/test feature construction.
''')
code('''
panel_decisions=panel_summary.reset_index().rename(columns={'view':'candidate','mean':'mean_c','min':'worst_repeat_c'})
panel_decisions['type']='feature_panel'
panel_decisions['decision']=np.where((panel_decisions.discovery_delta>=.002)&(panel_decisions.confirm_delta>=0),'promote',
                             np.where((panel_decisions.discovery_delta<=-.002)&(panel_decisions.confirm_delta<=0),'reject','neutral'))
model_decisions=model_summary.reset_index().rename(columns={'model':'candidate','mean':'mean_c','min':'worst_repeat_c'})
model_decisions['type']='model'; best_single=float(model_summary.loc[BEST_MODEL,'mean'])
model_decisions['decision']=np.where((model_decisions.discovery_mean>=model_summary.loc[BEST_MODEL,'discovery_mean']-.002)&
                                     (model_decisions.confirm_mean>=model_summary.loc[BEST_MODEL,'confirm_mean']-.002),'promote','challenger')
display(panel_decisions[['type','candidate','mean_c','worst_repeat_c','discovery_delta','confirm_delta','decision']].round(4))
display(model_decisions[['type','candidate','mean_c','worst_repeat_c','discovery_mean','confirm_mean','mean_fold_seconds','decision']].round(4))

best_panel_score=float(panel_summary.loc[SELECTED_VIEW,'mean']); core_score=float(panel_summary.loc['core_raw','mean'])
blend_score=float(blend_results.c_index.mean())
recommended='leave-one-repeat-out rank blend' if blend_score>best_single+.001 else BEST_MODEL
print('M04 RESULT')
print('Selected feature panel:',SELECTED_VIEW,'| mean pooled C:',round(best_panel_score,4),
      '| gain vs raw core:',round(best_panel_score-core_score,4))
print('Best single model:',BEST_MODEL,'| mean pooled C:',round(best_single,4))
print('Cross-repeat blend:',round(blend_score,4),'| recommended prediction architecture:',recommended)
print('Largest missing-block sensitivity:',stress_summary.index[0] if len(stress_summary) else 'none',
      '| mean delta:',round(float(stress_summary.iloc[0]['mean']),4) if len(stress_summary) else np.nan)
print('Next: lock promoted components, rerun untouched confirmation seeds, then build the dynamic hidden-test submission notebook.')
''')

notebook={'cells':cells,'metadata':M03['metadata'],'nbformat':4,'nbformat_minor':5}
path=ROOT/'notebooks/NOVARTIS_M04_COMPACT_SURVIVAL_ARCHITECTURE_MASTER.ipynb'
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print(path,len(cells),'cells')
