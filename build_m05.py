"""Generate the locked confirmatory survival assessment notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).parent
M04 = json.loads((ROOT/'notebooks/NOVARTIS_M04_COMPACT_SURVIVAL_ARCHITECTURE_MASTER.ipynb').read_text())
cells=[]


def md(source):
    cells.append({'cell_type':'markdown','id':f'm05-{len(cells)+1:02d}','metadata':{},
                  'source':dedent(source).strip('\n').splitlines(keepends=True)})


def code(source):
    cells.append({'cell_type':'code','id':f'm05-{len(cells)+1:02d}','execution_count':None,'metadata':{},'outputs':[],
                  'source':dedent(source).strip('\n').splitlines(keepends=True)})


md('''
# Novartis M05 — Locked confirmation and missingness-aware survival ensemble

M04 established three findings to confirm without further broad feature search:

1. Nonlinear prior-treatment recency improves the clinical/prior core.
2. A compact ECOG state block adds more than the full Markov, QoL, SYSBP, ECG, or interaction expansions.
3. Coxnet is the strongest single model; XGBoost AFT is the only consistent nonlinear blending candidate.

M05 uses new repeat seeds and explicit parent-child comparisons. It applies a one-standard-error parsimony rule, tests fixed 75/25 and 50/50 Coxnet/AFT rank blends, and evaluates fallback heads for patients without prior-treatment or repeated ECOG information.

This notebook does not tune on the six placeholder test records and does not estimate trial performance. All outputs are registry out-of-fold evidence. Higher risk means shorter expected progression-free survival after Day 99.
''')

setup=''.join(M04['cells'][1]['source']).replace('NOVARTIS_M04_SMOKE','NOVARTIS_M05_SMOKE')
setup += dedent('''

LOCKED_SEEDS=(17,) if SMOKE else (17,73,211,509,2029)
LOCKED_FOLDS=3 if SMOKE else 5
M05_XGB_ROUNDS=40 if SMOKE else 450
M05_BOOTSTRAPS=30 if SMOKE else 500
print('M05 locked seeds:',LOCKED_SEEDS,'| folds:',LOCKED_FOLDS,
      '| AFT rounds:',M05_XGB_ROUNDS,'| bootstrap replicates:',M05_BOOTSTRAPS)
''')
code(setup)
code(''.join(M04['cells'][2]['source']))

md('''
## 1 · Reproduce the feature factory exactly

M05 reuses the audited M03/M04 patient-level definitions. This prevents confirmation results from being improved by silently changing earlier features. The new candidate panels below only select or compress already justified representations.
''')
code(''.join(M04['cells'][4]['source']))
code(''.join(M04['cells'][5]['source']))
code(''.join(M04['cells'][7]['source']))

md('''
## 2 · Frozen recency and ECOG representations

Compare raw recency, log recency, fixed intervals, and the redundant M04 hybrid. Then compare minimal, compact, and full ECOG state blocks on the same hybrid recency core. Transition candidates are added one at a time so a useful Markov summary is not hidden inside an eleven-feature block.
''')
code('''
def usable(columns):
    return list(dict.fromkeys(c for c in columns if c in X4 and X4[c].nunique(dropna=True)>1))

raw_core=usable([c for c in X4 if family4[c] in {'clinical','prior'}])
raw_date_names=list(recency_sources.values())
core_no_dates=[c for c in raw_core if c not in raw_date_names]
known_flags=usable([c for c in X4 if family4[c]=='prior_engineered' and c.endswith('_known')])
presence_flags=usable(['has_prior_med','has_prior_rad','has_prior_surgery'])
log_recency=usable([c for c in X4 if family4[c]=='prior_engineered' and c.endswith('_log_days_ago')])
bin_recency=usable([c for c in X4 if family4[c]=='prior_engineered' and '_bin_' in c])
days_recency=usable([c for c in X4 if family4[c]=='prior_engineered' and c.endswith('_days_ago') and not c.endswith('_log_days_ago')])

RECENCY_VIEWS={
    'raw_core':raw_core,
    'recency_log':usable(core_no_dates+known_flags+presence_flags+log_recency),
    'recency_bins':usable(core_no_dates+known_flags+presence_flags+bin_recency),
    'recency_days':usable(core_no_dates+known_flags+presence_flags+days_recency),
    'recency_hybrid':usable(core_no_dates+known_flags+presence_flags+log_recency+bin_recency+days_recency),
}

ecog_minimal=usable(['ECOG_ECOG_baseline','ECOG_ECOG_latest','ECOG_valid_worsening'])
ecog_compact=usable(ecog_minimal+['ECOG_ECOG_extreme'])
ecog_full_state=usable(['ECOG_ECOG_baseline','ECOG_ECOG_latest','ECOG_ECOG_extreme',
                        'ECOG_ECOG_range','ECOG_ECOG_risk_delta_last'])
TRANSITION_CANDIDATES=usable(['ECOG_ever_worsen','ECOG_worsen_rate_30d','ECOG_first_worsen_day',
                              'ECOG_time_weighted_burden','ECOG_fraction_time_ge2'])
robust_ecg=usable(['ECG_QTINTERCAT_latest','ECG_QTCFTIME_extreme','ECG_QTCFTIME_risk_delta_last'])

BASE_RECENCY=RECENCY_VIEWS['recency_hybrid']
STATE_VIEWS={
    'recency_only':BASE_RECENCY,
    'ECOG_minimal':usable(BASE_RECENCY+ecog_minimal),
    'ECOG_compact':usable(BASE_RECENCY+ecog_compact),
    'ECOG_full_state':usable(BASE_RECENCY+ecog_full_state),
}
for transition in TRANSITION_CANDIDATES:
    STATE_VIEWS[f'ECOG_compact+{transition}']=usable(BASE_RECENCY+ecog_compact+[transition])
STATE_VIEWS['ECOG_compact+robust_ECG']=usable(BASE_RECENCY+ecog_compact+robust_ecg)

audit=[]
for stage,views in [('recency',RECENCY_VIEWS),('state',STATE_VIEWS)]:
    for name,columns in views.items():
        audit.append({'stage':stage,'candidate':name,'features':len(columns),
                      'median_coverage_%':100*X4[columns].notna().mean().median(),
                      'recording_fields':sum(family4[c]=='recording' for c in columns),
                      'trial_structural':sum(c.startswith(('ECG_QRS','ECG_PR')) for c in columns)})
view_audit=pd.DataFrame(audit)
display(view_audit.round(1))
assert view_audit[['recording_fields','trial_structural']].to_numpy().sum()==0
''')

md('''
## 3 · Locked repeated survival folds

These seeds were not used in M04. Event status and follow-up-time quartile are jointly stratified. All candidates share the same folds. The primary metric is pooled OOF Harrell C per repeat; fold results diagnose instability.
''')
code('''
duration=(days-99).astype(float)

def harrell_c(t,e,r):
    t=np.asarray(t,float); e=np.asarray(e,bool); r=np.asarray(r,float)
    keep=np.isfinite(t)&np.isfinite(r)
    if keep.sum()<3 or e[keep].sum()==0: return np.nan
    return float(concordance_index_censored(e[keep],t[keep],r[keep])[0])

time_bin=pd.qcut(duration.rank(method='first'),4,labels=False)
strata=event.astype(str)+'_'+time_bin.astype(str)
fold_plan={}; balance=[]
for seed in LOCKED_SEEDS:
    splitter=StratifiedKFold(n_splits=LOCKED_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X4,strata),1):
        fold_plan[seed,fold]=(tr,va)
        balance.append({'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                        'median_time':float(duration.iloc[va].median())})
display(pd.DataFrame(balance).groupby('seed').agg(events_min=('events','min'),events_max=('events','max'),
                                                      median_time_min=('median_time','min'),median_time_max=('median_time','max')).round(1))
''')

md('''
## 4 · Model adapters

Coxnet uses training-fold median imputation, explicit missing indicators, and standardization. AFT retains native missing values. Configurations are fixed before reading these confirmation outputs.
''')
code('''
def fold_columns(columns,tr):
    return [c for c in columns if X4.iloc[tr][c].notna().any() and X4.iloc[tr][c].nunique(dropna=True)>1]

def coxnet_predict(columns,tr,va,alpha=.1,l1_ratio=.1,mask=None,return_meta=False):
    cols=fold_columns(columns,tr); a=X4.iloc[tr][cols].copy(); b=X4.iloc[va][cols].copy()
    if mask: b.loc[:,[c for c in cols if c in mask]]=np.nan
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=False)
    az=imp.fit_transform(a); bz=imp.transform(b); names=imp.get_feature_names_out(cols).tolist()
    scaler=StandardScaler(); az=scaler.fit_transform(az); bz=scaler.transform(bz)
    y=Surv.from_arrays(event.iloc[tr].astype(bool).to_numpy(),duration.iloc[tr].to_numpy(float))
    model=CoxnetSurvivalAnalysis(l1_ratio=l1_ratio,alphas=[alpha],max_iter=100000,tol=1e-7)
    model.fit(az,y); risk=model.predict(bz)
    if return_meta:
        coef=np.asarray(model.coef_).reshape(len(names),-1)[:,0]
        return risk,pd.DataFrame({'feature':names,'coefficient':coef})
    return risk

def aft_predict(columns,tr,va,scale=1.0,depth=2,mask=None,return_meta=False):
    cols=fold_columns(columns,tr); a=X4.iloc[tr][cols].copy(); b=X4.iloc[va][cols].copy()
    if mask: b.loc[:,[c for c in cols if c in mask]]=np.nan
    dtrain=xgb.DMatrix(a,feature_names=cols); dvalid=xgb.DMatrix(b,feature_names=cols)
    lower=duration.iloc[tr].to_numpy(float); upper=np.where(event.iloc[tr].to_numpy(bool),lower,np.inf)
    dtrain.set_float_info('label_lower_bound',lower); dtrain.set_float_info('label_upper_bound',upper)
    params={'objective':'survival:aft','eval_metric':'aft-nloglik','aft_loss_distribution':'normal',
            'aft_loss_distribution_scale':scale,'max_depth':depth,'eta':.03,'min_child_weight':20,
            'subsample':.8,'colsample_bytree':.75,'alpha':.2,'lambda':5,'tree_method':'hist','nthread':2,
            'seed':int(tr[0]+va[0])}
    model=xgb.train(params,dtrain,num_boost_round=M05_XGB_ROUNDS,verbose_eval=False)
    risk=-model.predict(dvalid)
    if return_meta:
        gain=model.get_score(importance_type='gain')
        return risk,pd.DataFrame({'feature':cols,'gain':[gain.get(c,0.0) for c in cols]})
    return risk

def evaluate_candidates(candidates,predictor,label):
    rows=[]; oof={}
    for name,columns in candidates.items():
        for seed in LOCKED_SEEDS:
            pred=np.full(len(train),np.nan); started=time.time()
            for fold in range(1,LOCKED_FOLDS+1):
                tr,va=fold_plan[seed,fold]; risk=predictor(columns,tr,va); pred[va]=risk
                rows.append({'stage':label,'candidate':name,'seed':seed,'fold':fold,
                             'fold_c':harrell_c(duration.iloc[va],event.iloc[va],risk)})
            oof[name,seed]=pred
    fold_df=pd.DataFrame(rows)
    repeat_df=pd.DataFrame([{'stage':label,'candidate':n,'seed':s,'pooled_c':harrell_c(duration,event,p)}
                            for (n,s),p in oof.items()])
    return fold_df,repeat_df,oof

def summarize(repeat_df,fold_df,parent=None):
    summary=repeat_df.groupby('candidate').pooled_c.agg(['mean','std','min','max'])
    summary['std']=summary['std'].fillna(0.0)
    summary['se']=summary['std']/np.sqrt(len(LOCKED_SEEDS))
    summary['features']=[len((RECENCY_VIEWS|STATE_VIEWS).get(c,FINAL_VIEWS.get(c,[]))) for c in summary.index]
    if parent:
        piv=repeat_df.pivot(index='seed',columns='candidate',values='pooled_c')
        summary['mean_delta_vs_parent']=piv.sub(piv[parent],axis=0).mean()
        summary['repeat_win_fraction']=piv.drop(columns=parent).gt(piv[parent],axis=0).mean().reindex(summary.index)
        summary['worst_repeat_delta']=piv.sub(piv[parent],axis=0).min()
        summary.loc[parent,['mean_delta_vs_parent','repeat_win_fraction','worst_repeat_delta']]=[0,0,0]
    summary['worst_fold']=fold_df.groupby('candidate').fold_c.min()
    return summary.sort_values('mean',ascending=False)

FINAL_VIEWS={}
''')

md('''
## 5 · Confirmation A: recency representation

The parent is the raw core. A recency representation must improve mean pooled C, win most repeats, and avoid a worse tail. The one-standard-error rule then favors the smallest representation statistically indistinguishable from the best.
''')
code('''
rec_fold,rec_repeat,rec_oof=evaluate_candidates(RECENCY_VIEWS,lambda c,tr,va:coxnet_predict(c,tr,va),label='recency')
FINAL_VIEWS.update(RECENCY_VIEWS)
rec_summary=summarize(rec_repeat,rec_fold,parent='raw_core')
display(rec_summary.round(4))
best_rec=rec_summary.index[0]; threshold=rec_summary.loc[best_rec,'mean']-rec_summary.loc[best_rec,'se']
promotion=(rec_summary['mean_delta_vs_parent']>0)&(rec_summary['repeat_win_fraction']>=.6)&(rec_summary['worst_repeat_delta']>=0)
promotion.loc['raw_core']=True
eligible=rec_summary.loc[(rec_summary['mean']>=threshold)&promotion].sort_values(['features','mean'],ascending=[True,False])
if eligible.empty: eligible=rec_summary.loc[['raw_core']]
SELECTED_RECENCY=eligible.index[0]
print('Best recency mean:',best_rec,'| one-SE threshold:',round(threshold,4),
      '| parsimonious selection:',SELECTED_RECENCY)

fig,ax=plt.subplots(1,2,figsize=(14,5))
order=rec_summary.index.tolist()
ax[0].boxplot([rec_fold.loc[rec_fold.candidate.eq(c),'fold_c'] for c in order],tick_labels=order,vert=False)
ax[0].set(title='Locked recency comparison',xlabel='Fold C-index')
ax[1].barh(rec_summary.index,rec_summary.mean_delta_vs_parent,color=np.where(rec_summary.mean_delta_vs_parent>=0,COLORS[2],COLORS[4]))
ax[1].axvline(0,color='black'); ax[1].set(title='Paired repeat gain versus raw core',xlabel='C-index change')
plt.tight_layout(); plt.show()
''')

md('''
## 6 · Confirmation B: compressed ECOG and individual transition candidates

Rebase every ECOG candidate on the recency representation selected above. Parent-child gains are now measured against `recency_only`, and transition features are evaluated one at a time.
''')
code('''
selected_base=RECENCY_VIEWS[SELECTED_RECENCY]
CONFIRM_STATE_VIEWS={
    'recency_only':selected_base,
    'ECOG_minimal':usable(selected_base+ecog_minimal),
    'ECOG_compact':usable(selected_base+ecog_compact),
    'ECOG_full_state':usable(selected_base+ecog_full_state),
}
for transition in TRANSITION_CANDIDATES:
    CONFIRM_STATE_VIEWS[f'ECOG_compact+{transition}']=usable(selected_base+ecog_compact+[transition])
CONFIRM_STATE_VIEWS['ECOG_compact+robust_ECG']=usable(selected_base+ecog_compact+robust_ecg)
FINAL_VIEWS.update(CONFIRM_STATE_VIEWS)
state_fold,state_repeat,state_oof=evaluate_candidates(CONFIRM_STATE_VIEWS,lambda c,tr,va:coxnet_predict(c,tr,va),label='ecog')
state_summary=summarize(state_repeat,state_fold,parent='recency_only')
display(state_summary.round(4))
best_state=state_summary.index[0]; threshold=state_summary.loc[best_state,'mean']-state_summary.loc[best_state,'se']
promotion=(state_summary['mean_delta_vs_parent']>0)&(state_summary['repeat_win_fraction']>=.6)&(state_summary['worst_repeat_delta']>=0)
promotion.loc['recency_only']=True
eligible=state_summary.loc[(state_summary['mean']>=threshold)&promotion].sort_values(['features','mean'],ascending=[True,False])
if eligible.empty: eligible=state_summary.loc[['recency_only']]
SELECTED_STATE=eligible.index[0]; SELECTED_COLUMNS=CONFIRM_STATE_VIEWS[SELECTED_STATE]
print('Best ECOG candidate:',best_state,'| one-SE selection:',SELECTED_STATE,'| features:',len(SELECTED_COLUMNS))

fig,ax=plt.subplots(figsize=(11,6))
plot=state_summary.sort_values('mean_delta_vs_parent')
ax.barh(plot.index,plot.mean_delta_vs_parent,color=np.where(plot.mean_delta_vs_parent>=0,COLORS[2],COLORS[4]))
ax.axvline(0,color='black'); ax.set(title='Locked ECOG/transition marginal value',xlabel='Mean pooled C change versus recency-only')
plt.tight_layout(); plt.show()
''')

md('''
## 7 · Confirmation C: Cox regularization and AFT challenger

Use the selected feature view to compare three Coxnet penalties and three restrained AFT configurations. Selection is based on mean repeat performance with worst-repeat and runtime constraints.
''')
code('''
MODEL_CONFIGS={
    'cox_a003':('cox',{'alpha':.03,'l1_ratio':.1}),
    'cox_a010':('cox',{'alpha':.10,'l1_ratio':.1}),
    'cox_a030':('cox',{'alpha':.30,'l1_ratio':.1}),
    'aft_d2_s075':('aft',{'depth':2,'scale':.75}),
    'aft_d2_s100':('aft',{'depth':2,'scale':1.0}),
    'aft_d3_s100':('aft',{'depth':3,'scale':1.0}),
}
model_rows=[]; model_oof={}; model_seconds=[]
for name,(kind,params) in MODEL_CONFIGS.items():
    for seed in LOCKED_SEEDS:
        pred=np.full(len(train),np.nan); started=time.time()
        for fold in range(1,LOCKED_FOLDS+1):
            tr,va=fold_plan[seed,fold]; before=time.time()
            risk=coxnet_predict(SELECTED_COLUMNS,tr,va,**params) if kind=='cox' else aft_predict(SELECTED_COLUMNS,tr,va,**params)
            pred[va]=risk; model_seconds.append({'candidate':name,'seconds':time.time()-before})
            model_rows.append({'candidate':name,'seed':seed,'fold':fold,
                               'fold_c':harrell_c(duration.iloc[va],event.iloc[va],risk)})
        model_oof[name,seed]=pred
model_fold=pd.DataFrame(model_rows)
model_repeat=pd.DataFrame([{'candidate':n,'seed':s,'pooled_c':harrell_c(duration,event,p)} for (n,s),p in model_oof.items()])
FINAL_VIEWS.update({name:SELECTED_COLUMNS for name in MODEL_CONFIGS})
model_summary=summarize(model_repeat,model_fold)
model_summary['mean_fold_seconds']=pd.DataFrame(model_seconds).groupby('candidate').seconds.mean()
display(model_summary.round(4))
BEST_COX=model_summary.loc[[c for c in model_summary.index if c.startswith('cox')]].index[0]
BEST_AFT=model_summary.loc[[c for c in model_summary.index if c.startswith('aft')]].index[0]
print('Locked Cox candidate:',BEST_COX,'| locked AFT candidate:',BEST_AFT)
''')

md('''
## 8 · Fixed rank blends

Evaluate only the blends justified by M04: 75/25, 50/50, and 85/15 Coxnet/AFT. Weights are fixed across all locked repeats. A blend is promoted only when its repeat-level gain over Coxnet is positive and stable.
''')
code('''
def rank01(values): return pd.Series(values).rank(method='average',pct=True).to_numpy()

BLENDS={'cox_only':(1,0),'cox75_aft25':(.75,.25),'cox50_aft50':(.5,.5),'cox85_aft15':(.85,.15)}
blend_oof={}; blend_rows=[]
for name,(wc,wa) in BLENDS.items():
    for seed in LOCKED_SEEDS:
        risk=wc*rank01(model_oof[BEST_COX,seed])+wa*rank01(model_oof[BEST_AFT,seed])
        blend_oof[name,seed]=risk
        blend_rows.append({'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,risk)})
blend_repeat=pd.DataFrame(blend_rows)
blend_pivot=blend_repeat.pivot(index='seed',columns='candidate',values='pooled_c')
blend_summary=blend_repeat.groupby('candidate').pooled_c.agg(['mean','std','min','max'])
blend_summary['std']=blend_summary['std'].fillna(0.0)
blend_summary['delta_vs_cox']=blend_pivot.sub(blend_pivot.cox_only,axis=0).mean()
blend_summary['repeat_win_fraction']=blend_pivot.drop(columns='cox_only').gt(blend_pivot.cox_only,axis=0).mean().reindex(blend_summary.index)
blend_summary['worst_repeat_delta']=blend_pivot.sub(blend_pivot.cox_only,axis=0).min()
blend_summary.loc['cox_only',['delta_vs_cox','repeat_win_fraction','worst_repeat_delta']]=[0,0,0]
blend_summary=blend_summary.sort_values('mean',ascending=False)
display(blend_summary.round(4))
blend_gate=(blend_summary.delta_vs_cox>0)&(blend_summary.repeat_win_fraction>=.6)&(blend_summary.worst_repeat_delta>=0)
promoted_blends=blend_summary.loc[blend_gate]
BEST_BLEND=promoted_blends.index[0] if len(promoted_blends) else 'cox_only'
print('Promoted fixed blend:',BEST_BLEND)
''')

md('''
## 9 · Missingness-aware heads

M04 performance fell sharply when PriorMED or repeated ECOG information was unavailable. Compare the full model with two fallback heads: a common clinical/ECOG head without detailed prior history, and a no-ECOG head. Fixed availability-dependent blends are evaluated entirely out of fold.
''')
code('''
clinical_common=usable([c for c in X4 if family4[c] in {'clinical','coded'}]+ecog_compact)
no_ecog=usable([c for c in SELECTED_COLUMNS if c not in ecog_minimal+ecog_compact+ecog_full_state+TRANSITION_CANDIDATES])
HEADS={'full':SELECTED_COLUMNS,'common_no_prior':clinical_common,'fallback_no_ecog':no_ecog}
head_oof={}
best_cox_params=MODEL_CONFIGS[BEST_COX][1]
for head,columns in HEADS.items():
    for seed in LOCKED_SEEDS:
        pred=np.full(len(train),np.nan)
        for fold in range(1,LOCKED_FOLDS+1):
            tr,va=fold_plan[seed,fold]; pred[va]=coxnet_predict(columns,tr,va,**best_cox_params)
        head_oof[head,seed]=rank01(pred)

has_prior=X4.get('has_prior_med',pd.Series(0,index=X4.index)).eq(1).to_numpy()
has_ecog=X4.get('ECOG_transition_available',pd.Series(0,index=X4.index)).eq(1).to_numpy()
adaptive_rows=[]; adaptive_oof={}
for seed in LOCKED_SEEDS:
    full=head_oof['full',seed]; common=head_oof['common_no_prior',seed]; fallback=head_oof['fallback_no_ecog',seed]
    candidates={
        'full_head':full,
        'full75_common25':.75*full+.25*common,
        'prior_adaptive':np.where(has_prior,.85*full+.15*common,.50*full+.50*common),
        'prior_ecog_adaptive':np.where(has_prior,.85*full+.15*common,.50*full+.50*common),
    }
    candidates['prior_ecog_adaptive']=np.where(has_ecog,candidates['prior_ecog_adaptive'],
                                                .50*candidates['prior_ecog_adaptive']+.50*fallback)
    for name,risk in candidates.items():
        adaptive_oof[name,seed]=risk
        adaptive_rows.append({'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,risk)})
adaptive_repeat=pd.DataFrame(adaptive_rows)
adaptive_pivot=adaptive_repeat.pivot(index='seed',columns='candidate',values='pooled_c')
adaptive_summary=adaptive_repeat.groupby('candidate').pooled_c.agg(['mean','std','min','max'])
adaptive_summary['std']=adaptive_summary['std'].fillna(0.0)
adaptive_summary['delta_vs_full']=adaptive_pivot.sub(adaptive_pivot.full_head,axis=0).mean()
adaptive_summary['repeat_win_fraction']=adaptive_pivot.drop(columns='full_head').gt(adaptive_pivot.full_head,axis=0).mean().reindex(adaptive_summary.index)
adaptive_summary['worst_repeat_delta']=adaptive_pivot.sub(adaptive_pivot.full_head,axis=0).min()
adaptive_summary.loc['full_head',['delta_vs_full','repeat_win_fraction','worst_repeat_delta']]=[0,0,0]
adaptive_summary=adaptive_summary.sort_values('mean',ascending=False)
display(adaptive_summary.round(4))
head_gate=(adaptive_summary.delta_vs_full>0)&(adaptive_summary.repeat_win_fraction>=.6)&(adaptive_summary.worst_repeat_delta>=0)
promoted_heads=adaptive_summary.loc[head_gate]
BEST_HEAD=promoted_heads.index[0] if len(promoted_heads) else 'full_head'
print('Promoted availability head:',BEST_HEAD)
''')

md('''
## 10 · Paired bootstrap of the final candidates

Average OOF percentile risks across repeats and bootstrap patients. The distribution of paired C-index differences quantifies whether a small blend or fallback gain is consistent enough to matter. A promoted alternative must also have at least 75% bootstrap probability of beating Cox.
''')
code('''
risk_candidates={
    'cox':np.mean([rank01(model_oof[BEST_COX,s]) for s in LOCKED_SEEDS],axis=0),
    'fixed_blend':np.mean([blend_oof[BEST_BLEND,s] for s in LOCKED_SEEDS],axis=0),
    'availability_head':np.mean([adaptive_oof[BEST_HEAD,s] for s in LOCKED_SEEDS],axis=0),
}
rng=np.random.default_rng(505); boot=[]
for _ in range(M05_BOOTSTRAPS):
    idx=rng.choice(len(train),len(train),replace=True)
    scores={name:harrell_c(duration.iloc[idx],event.iloc[idx],risk[idx]) for name,risk in risk_candidates.items()}
    boot.append({'blend_minus_cox':scores['fixed_blend']-scores['cox'],
                 'head_minus_cox':scores['availability_head']-scores['cox']})
boot=pd.DataFrame(boot)
bootstrap_summary=pd.DataFrame({
    'comparison':['fixed blend − Cox','availability head − Cox'],
    'mean_delta':[boot.blend_minus_cox.mean(),boot.head_minus_cox.mean()],
    'low_95':[boot.blend_minus_cox.quantile(.025),boot.head_minus_cox.quantile(.025)],
    'high_95':[boot.blend_minus_cox.quantile(.975),boot.head_minus_cox.quantile(.975)],
    'probability_positive':[(boot.blend_minus_cox>0).mean(),(boot.head_minus_cox>0).mean()],
})
display(bootstrap_summary.round(4))
''')

md('''
## 11 · Risk separation and failure slices

Use the best confirmed architecture to inspect one- and two-year survival separation and performance in the slices that failed in M04. Improvements in missing-data slices matter only if overall concordance is preserved.
''')
code('''
promoted_architectures={'cox':model_summary.loc[BEST_COX,'mean']}
blend_boot_ok=bool(bootstrap_summary.loc[bootstrap_summary.comparison.eq('fixed blend − Cox'),'probability_positive'].iloc[0]>=.75)
head_boot_ok=bool(bootstrap_summary.loc[bootstrap_summary.comparison.eq('availability head − Cox'),'probability_positive'].iloc[0]>=.75)
if BEST_BLEND!='cox_only' and blend_boot_ok:
    promoted_architectures['fixed_blend']=blend_summary.loc[BEST_BLEND,'mean']
if BEST_HEAD!='full_head' and head_boot_ok:
    promoted_architectures['availability_head']=adaptive_summary.loc[BEST_HEAD,'mean']
FINAL_KIND=max(promoted_architectures,key=promoted_architectures.get)
final_risk=risk_candidates[FINAL_KIND]
decile=pd.qcut(final_risk,10,labels=False,duplicates='drop')
band=pd.Series(pd.cut(decile,[-1,1,7,9],labels=['lowest 20%','middle 60%','highest 20%']),index=train.index)
sep=[]; fig,ax=plt.subplots(figsize=(9,5))
for color,name in zip([COLORS[2],COLORS[0],COLORS[4]],band.cat.categories):
    mask=band.eq(name); km=KaplanMeierFitter(label=f'{name} (n={mask.sum()})').fit(duration[mask],event[mask]); km.plot(ax=ax,ci_show=False,color=color)
    sep.append({'band':str(name),'n':int(mask.sum()),'events':int(event[mask].sum()),
                'event_free_365d':float(km.predict(365)),'event_free_730d':float(km.predict(730))})
ax.set(title=f'M05 OOF risk separation — {FINAL_KIND}',xlabel='Days after Day 99',ylabel='Event-free estimate',ylim=(0,1.02))
plt.tight_layout(); plt.show(); display(pd.DataFrame(sep).set_index('band').round(3))

slices={
    'PriorMED available':has_prior,'PriorMED absent':~has_prior,
    'Valid ECOG transition':has_ecog,'No valid ECOG transition':~has_ecog,
    'AGEGROUP < 3':X4.AGEGROUP.lt(3).to_numpy(),'AGEGROUP >= 3':X4.AGEGROUP.ge(3).to_numpy(),
    'METALOC4 = 0':X4.METALOC4.eq(0).to_numpy(),'METALOC4 = 1':X4.METALOC4.eq(1).to_numpy(),
}
slice_rows=[]
for name,mask in slices.items():
    slice_rows.append({'slice':name,'n':int(mask.sum()),'events':int(event.iloc[np.where(mask)[0]].sum()),
                       'c_index':harrell_c(duration.iloc[np.where(mask)[0]],event.iloc[np.where(mask)[0]],final_risk[mask])})
slices_df=pd.DataFrame(slice_rows).sort_values('c_index',ascending=False)
display(slices_df.round(4))
''')

md('''
## 12 · Final transport stress and stable interpretation

Mask prior recency, ECOG, and optional ECG in held-out folds for the final Cox model. Then summarize coefficient sign stability. A transport-safe model should retain useful ranking after any one measurement block disappears.
''')
code('''
stress_blocks={
    'prior_recency':[c for c in SELECTED_COLUMNS if family4[c]=='prior_engineered'],
    'ECOG':[c for c in SELECTED_COLUMNS if family4[c] in {'ecog','ecog_markov'}],
    'ECG':[c for c in SELECTED_COLUMNS if family4[c]=='ecg'],
}
stress_blocks={k:v for k,v in stress_blocks.items() if v}
stress=[]; coef_rows=[]
for seed in LOCKED_SEEDS:
    for fold in range(1,LOCKED_FOLDS+1):
        tr,va=fold_plan[seed,fold]
        base,coef=coxnet_predict(SELECTED_COLUMNS,tr,va,return_meta=True,**best_cox_params)
        base_c=harrell_c(duration.iloc[va],event.iloc[va],base)
        coef['seed']=seed; coef['fold']=fold; coef_rows.append(coef)
        for block,columns in stress_blocks.items():
            risk=coxnet_predict(SELECTED_COLUMNS,tr,va,mask=columns,**best_cox_params)
            stress.append({'seed':seed,'fold':fold,'block':block,
                           'change_vs_normal':harrell_c(duration.iloc[va],event.iloc[va],risk)-base_c})
stress=pd.DataFrame(stress); stress_summary=stress.groupby('block').change_vs_normal.agg(['mean','std','min','max'])
display(stress_summary.sort_values('mean').round(4))

coef=pd.concat(coef_rows,ignore_index=True)
coef_summary=(coef.groupby('feature').coefficient.agg(['mean','std',lambda x:np.abs(x).mean(),
                                                       lambda x:(x!=0).mean(),lambda x:abs(np.sign(x[x!=0]).mean()) if (x!=0).any() else 0]))
coef_summary.columns=['mean_coefficient','sd','mean_abs','nonzero_fraction','sign_stability']
display(coef_summary.sort_values('mean_abs',ascending=False).head(30).round(4))
''')

md('''
## 13 · Locked decision record

Promote a component only if it improves mean repeat concordance, wins most repeats, has a non-negative worst-repeat tradeoff, reaches 75% paired-bootstrap probability of improvement, and does not depend on a trial-incompatible field. The final output below is the configuration to carry into the submission notebook; no further feature search should occur on these confirmation results.
''')
code('''
decision={
    'selected_recency':SELECTED_RECENCY,
    'selected_ecog_view':SELECTED_STATE,
    'feature_count':len(SELECTED_COLUMNS),
    'best_cox_config':BEST_COX,
    'best_aft_config':BEST_AFT,
    'best_fixed_blend':BEST_BLEND,
    'best_missingness_head':BEST_HEAD,
    'blend_bootstrap_probability_positive':float(bootstrap_summary.loc[bootstrap_summary.comparison.eq('fixed blend − Cox'),'probability_positive'].iloc[0]),
    'head_bootstrap_probability_positive':float(bootstrap_summary.loc[bootstrap_summary.comparison.eq('availability head − Cox'),'probability_positive'].iloc[0]),
    'final_architecture':FINAL_KIND,
    'cox_mean_c':float(model_summary.loc[BEST_COX,'mean']),
    'blend_mean_c':float(blend_summary.loc[BEST_BLEND,'mean']),
    'head_mean_c':float(adaptive_summary.loc[BEST_HEAD,'mean']),
    'worst_stress_block':stress_summary['mean'].idxmin() if len(stress_summary) else None,
    'worst_stress_delta':float(stress_summary['mean'].min()) if len(stress_summary) else None,
}
display(pd.Series(decision,name='M05 locked decision').to_frame())
print('Carry this frozen decision into M06. Do not tune on the six placeholder patients.')
''')

notebook={'cells':cells,'metadata':M04['metadata'],'nbformat':4,'nbformat_minor':5}
path=ROOT/'notebooks/NOVARTIS_M05_LOCKED_CONFIRMATORY_ENSEMBLE_MASTER.ipynb'
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print(path,len(cells),'cells')
