"""Generate M11 domain-robust survival rank ensemble master notebook."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE = ROOT / "notebooks" / "NOVARTIS_M101_SIGNAL_ATTRIBUTION_ROUTE_MASTER.ipynb"
if not BASE.is_file():
    raise FileNotFoundError("Build M10.1 before M11.")

source_nb = json.loads(BASE.read_text())
# Keep the audited contract, M06/M08.1 factories and irregular-signal factory.
# Everything after the signal atlas is rebuilt around the M11 hypotheses.
cells = copy.deepcopy(source_nb["cells"][:37])


def joined(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m11-{i:03d}"
    text = joined(cell.get("source"))
    text = text.replace("NOVARTIS_M101_", "NOVARTIS_M11_")
    text = text.replace("m101_cache", "m11_cache")
    text = text.replace("m101_compact_features_", "m11_compact_features_")
    text = text.replace("m101_signals_", "m11_signals_")
    text = text.replace("M101_SHARED_VERSION", "M11_SHARED_VERSION")
    text = text.replace("M101_VERSION='1.0.0'", "M11_VERSION='1.0.0'")
    text = text.replace(
        "DEV_SEEDS=(83003,) if SMOKE else ((83003,89009) if FAST else (83003,89009,97001))\n"
        "SELECT_SEEDS=(101003,) if SMOKE else ((101003,103001) if FAST else (101003,103001,107021))\n"
        "LOCKED_SEEDS=(109001,) if SMOKE else ((109001,113011) if FAST else (109001,113011,127003,131009,137029))",
        "DEV_SEEDS=(149011,) if SMOKE else ((149011,151007) if FAST else (149011,151007,157001))\n"
        "SELECT_SEEDS=(163003,) if SMOKE else ((163003,167009) if FAST else (163003,167009,173021))\n"
        "LOCKED_SEEDS=(179003,) if SMOKE else ((179003,181001) if FAST else (179003,181001,191021,193009,197003))",
    )
    set_source(cell, text)

set_source(cells[0], r'''
# Novartis M11 — Domain-robust survival rank ensemble master

M10.1 established that compact early physiology contains only a small residual signal.
M11 therefore freezes M06, M08.1, M10 and M10.1 and changes the question: can diverse
survival objectives improve registry ranking without damaging sparse patients, and can
unlabelled hidden trial covariates support a conservative study-shift head?

The notebook uses new development, selection and locked seeds.  Ensemble weights are
searched only in development on a coarse simplex, frozen in selection and opened once in
locked confirmation.  Reliability is continuous rather than a hard route switch.  The
trial adaptation is always experimental and never auto-promotes without trial outcomes.
''')


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m11-{len(cells)+1:03d}",
                  "metadata": {}, "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m11-{len(cells)+1:03d}",
                  "execution_count": None, "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 14 · Clinically coherent feature views

The views are deliberately compact.  The clinical core is the transportable fallback;
the rich view adds confirmed prior treatment, compact longitudinal response and a small
observation-reliability block.  The trial view excludes study aliases, QRS/PR and rare
coded families.  No Fourier, wavelet, Markov or neural sequence representation is used.
''')

code(r'''
M11_VERSION='1.0.0'
CORE_PREFIXES=['ecog','weight','hr','sysbp','diabp']
QOL_PREFIXES=['qol_global','qol_function','qol_symptom','br_symptom','br_function']

def existing(names):return nonconstant_columns(X_train,[c for c in names if c in X_train])
def prefixed(prefixes,suffixes):return existing([f'{p}__{s}' for p in prefixes for s in suffixes])

early_train=pd.DataFrame(index=train.index); early_test=pd.DataFrame(index=test.index)
for prefix in CORE_PREFIXES:
    for destination,source in [(early_train,signal_train),(early_test,signal_test)]:
        l0=source.get(f'{prefix}__l0'); l30=source.get(f'{prefix}__l30'); l60=source.get(f'{prefix}__l60')
        destination[f'{prefix}__early_delta']=l30-l0
        destination[f'{prefix}__mid_delta']=l60-l30
        destination[f'{prefix}__early_observed']=(l0.notna()&l30.notna()).astype(float)
feature_family.update({c:'m11_early' for c in early_train})
X_train=pd.concat([X_train,early_train],axis=1); X_test=pd.concat([X_test,early_test],axis=1)

BASE_SAFE=[c for c in BASE_COLS if c not in {'SAECOUNT','CTCCOUNT','CMCOUNT'} and c not in unlearnable]
CLINICAL_CORE=existing(BASE_SAFE)
PRIOR_VIEW=existing(PRIOR_COLS)
LONGITUDINAL_COMPACT=list(dict.fromkeys(
    prefixed(['ecog','weight'],['baseline','l30','latest','adverse_delta','slope','persistent_adverse'])+
    prefixed(['hr','sysbp','diabp'],['baseline','l30','latest','slope','sd'])+
    prefixed(QOL_PREFIXES,['baseline','latest'])+
    prefixed(['qtcf'],['latest','max','delta','n'])+
    existing([c for c in early_train if c.endswith(('early_delta','mid_delta'))])
))
RELIABILITY_COLS=existing(OBS_COLS+prefixed(CORE_PREFIXES,['n','span','last_day','days_since_last']))
RICH_COLS=list(dict.fromkeys(CLINICAL_CORE+PRIOR_VIEW+LONGITUDINAL_COMPACT+RELIABILITY_COLS))
PAIRWISE_COLS=list(dict.fromkeys(CLINICAL_CORE+PRIOR_VIEW+LONGITUDINAL_COMPACT))
FROZEN_M10_COLS=list(dict.fromkeys(CLINICAL_CORE+
    existing([c for c in signal_train if signal_family.get(c)=='signal_level'])+
    existing([c for c in signal_train if signal_family.get(c)=='signal_change'])))
FROZEN_M101_COLS=list(dict.fromkeys(CLINICAL_CORE+LONGITUDINAL_COMPACT))
TRIAL_INVARIANT_COLS=list(dict.fromkeys(CLINICAL_CORE+
    prefixed(['ecog','weight'],['baseline','l30','latest'])+
    existing([c for c in early_train if c.startswith(('ecog__','weight__')) and c.endswith('early_delta')])))

def reliability_score(frame):
    def s(name,default=np.nan):return num(frame.get(name,pd.Series(default,index=frame.index)))
    q=.25*s('ecog__n',0).fillna(0).ge(2).astype(float)
    q+=.20*s('weight__n',0).fillna(0).ge(2).astype(float)
    q+=.15*((s('obs_qs1_present',0).fillna(0)>0)|(s('obs_qs2_present',0).fillna(0)>0)).astype(float)
    q+=.15*s('obs_ecg_present',0).fillna(0).gt(0).astype(float)
    q+=.15*s('obs_latest_clinical_day',-999).fillna(-999).ge(60).astype(float)
    q+=.10*s('obs_tables_available',0).fillna(0).ge(5).astype(float)
    return q.clip(0,1)

reliability_train=reliability_score(X_train); reliability_test=reliability_score(X_test)
panel_inventory=pd.DataFrame([
 {'panel':'clinical_core','features':len(CLINICAL_CORE)},
 {'panel':'prior_view','features':len(PRIOR_VIEW)},
 {'panel':'longitudinal_compact','features':len(LONGITUDINAL_COMPACT)},
 {'panel':'reliability','features':len(RELIABILITY_COLS)},
 {'panel':'rich','features':len(RICH_COLS)},
 {'panel':'pairwise','features':len(PAIRWISE_COLS)},
 {'panel':'trial_invariant','features':len(TRIAL_INVARIANT_COLS)},
])
display(panel_inventory)
display(pd.DataFrame({'reliability':reliability_train,'route':availability_train.route}).groupby('route').reliability.agg(['size','mean','std','min','max']).round(3))
''')

md('''
## 15 · Clinical absence versus observation missingness

No PriorMED record is a clinical phenotype as well as a possible capture limitation.  It
is retained as a predictive view but is not used as a reliability reward.  Hard routing is
kept only inside the frozen M08.1 anchor; M11 blends continuously by observation quality.
''')

code(r'''
route_audit=(availability_train.assign(event=event.to_numpy(),time=duration.to_numpy(),reliability=reliability_train.to_numpy())
             .groupby('route').agg(n=('event','size'),events=('event','sum'),event_rate=('event','mean'),
                                   median_time=('time','median'),mean_reliability=('reliability','mean')).reset_index())
display(route_audit.round(3))
fig,ax=plt.subplots(1,2,figsize=(12,4))
sns.boxplot(data=pd.DataFrame({'route':availability_train.route,'reliability':reliability_train}),x='route',y='reliability',ax=ax[0])
ax[0].set_title('Observation reliability by frozen route'); ax[0].tick_params(axis='x',rotation=25)
sns.barplot(data=route_audit,x='route',y='event_rate',ax=ax[1],color=COLORS[1]); ax[1].set_title('Event rate: route is also clinical phenotype'); ax[1].tick_params(axis='x',rotation=25)
plt.tight_layout(); plt.show()
''')

md('''
## 16 · New three-stage folds and frozen controls

All earlier seeds are retired.  The exact M08.1 architecture is reconstructed inside each
outer fold.  M10 and M10.1 are frozen controls in every phase, including locked validation.
''')

code(r'''
M11_PHASE_SEEDS={'development':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS}
M11_FOLDS={}; m11_fold_balance=[]
for phase,seeds in M11_PHASE_SEEDS.items():
    for seed in seeds:
        splitter=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
            M11_FOLDS[phase,seed,fold]=(tr,va)
            m11_fold_balance.append({'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                'reliability_mean':float(reliability_train.iloc[va].mean()),
                **{r:int(availability_train.iloc[va].route.eq(r).sum()) for r in ['complete','missing_ecog','no_prior','sparse']}})
m11_fold_balance=pd.DataFrame(m11_fold_balance)
display(m11_fold_balance.groupby('phase').agg(folds=('fold','size'),events_min=('events','min'),events_max=('events','max'),
                                               reliability_min=('reliability_mean','min'),reliability_max=('reliability_mean','max')))

def calibrate11(payload):
    tr,va,te,imp=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),'te':training_percentile(tr,te),'importance':imp}

def fit_m081_components(tr,va,seed):
    return {
      'm06':calibrate11(fit_m06_cox(tr,va)),
      'complete_cox':calibrate11(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':calibrate11(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':calibrate11(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':calibrate11(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':calibrate11(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va)),
    }

def m081_risk(components,part,routes):
    base=components['m06'][part].copy(); out=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*components['complete_cox'][part]+.25*components['complete_aft'][part]+.05*components['complete_cat'][part]
    missing=.80*base+.20*components['missing_cox'][part]; no_prior=.80*base+.20*components['no_prior_core'][part]
    out[routes=='complete']=complete[routes=='complete']; out[routes=='missing_ecog']=missing[routes=='missing_ecog']; out[routes=='no_prior']=no_prior[routes=='no_prior']
    return out

feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
M11_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M11_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,'folds':N_FOLDS,
  'seeds':{k:list(v) for k,v in M11_PHASE_SEEDS.items()},'panels':{'core':CLINICAL_CORE,'rich':RICH_COLS,'pairwise':PAIRWISE_COLS,'trial':TRIAL_INVARIANT_COLS}},sort_keys=True).encode()).hexdigest()
print('M11 run fingerprint:',M11_RUN_SIGNATURE[:16])
''')

md('''
## 17 · Diverse survival rank sources

The base library contains a clinical-core Cox model, rich Cox/AFT/CatBoost models and a
pairwise permissible-pair ranker.  All predictions are calibrated to outer-training
percentiles before blending.  The pairwise learner never sees validation outcomes.
''')

code(r'''
BASE_MODELS=['M06_control','M081_anchor','CORE_COX','RICH_COX','RICH_AFT','RICH_CAT','PAIRWISE','INVARIANT_COX','FROZEN_M10','FROZEN_M101']
BLEND_MODELS=['M081_anchor','CORE_COX','RICH_COX','RICH_AFT','RICH_CAT','PAIRWISE','FROZEN_M101']

def fit_linear_pairwise(columns,tr,va,seed):
    columns=safe_columns(X_train,columns,tr); state,ztr=fit_design(X_train.iloc[tr],columns)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    cap=min(PAIR_CAP,3000 if SMOKE else (60000 if FAST else 120000))
    pairs,_,balanced=permissible_pairs(duration.iloc[tr],event.iloc[tr],cap,seed)
    diff=(ztr[pairs[:,0]]-ztr[pairs[:,1]]).astype(np.float32,copy=False)
    rng=np.random.default_rng(seed); flip=rng.random(len(diff))<.5; diff[flip]*=-1
    label=(~flip).astype(int)
    model=LogisticRegression(C=.10,penalty='l2',solver='liblinear',max_iter=3000,random_state=seed)
    model.fit(diff,label,sample_weight=balanced)
    coef=np.asarray(model.coef_).reshape(-1); importance={name:float(coef[i]) for i,name in enumerate(state.names) if i<len(coef)}
    return ztr@coef,zva@coef,zte@coef,importance

def corrected_anchor(anchor_tr,anchor_other,cand_tr,cand_other,routes_tr,routes_other,kind):
    routes_tr=np.asarray(routes_tr); routes_other=np.asarray(routes_other); delta_tr=np.asarray(cand_tr)-np.asarray(anchor_tr)
    if kind=='m10':
        centered=[]; medians={}
        for route in np.unique(routes_tr):
            mask=routes_tr==route; medians[route]=float(np.median(delta_tr[mask])); centered.extend((delta_tr[mask]-medians[route]).tolist())
    else:
        mask=routes_tr=='complete'; medians={'complete':float(np.median(delta_tr[mask]))}; centered=(delta_tr[mask]-medians['complete']).tolist()
    centered=np.asarray(centered,float); scale=1.4826*np.median(np.abs(centered-np.median(centered)))
    if not np.isfinite(scale) or scale<1e-4:scale=np.std(centered)+1e-4
    correction=np.zeros(len(anchor_other)); mask=routes_other=='complete'; delta=np.asarray(cand_other)-np.asarray(anchor_other)
    correction[mask]=np.clip((delta[mask]-medians.get('complete',0))/scale,-2.5,2.5)
    return np.asarray(anchor_other)+.025*correction

def fit_m11_bases(tr,va,seed):
    routes=availability_train.route.to_numpy(); test_routes=availability_test.route.to_numpy()
    comp=fit_m081_components(tr,va,seed)
    anchor={'tr':m081_risk(comp,'tr',routes[tr]),'va':m081_risk(comp,'va',routes[va]),'te':m081_risk(comp,'te',test_routes),'importance':{}}
    out={'M06_control':comp['m06'],'M081_anchor':anchor}
    out['CORE_COX']=calibrate11(fit_custom_cox(CLINICAL_CORE,tr,va,alpha=.10,l1_ratio=.10))
    out['RICH_COX']=calibrate11(fit_custom_cox(RICH_COLS,tr,va,alpha=.10,l1_ratio=.10))
    out['RICH_AFT']=calibrate11(fit_custom_aft(RICH_COLS,tr,va,seed+11))
    out['RICH_CAT']=calibrate11(fit_custom_cat(RICH_COLS,tr,va,seed+17))
    out['PAIRWISE']=calibrate11(fit_linear_pairwise(PAIRWISE_COLS,tr,va,seed+23))
    out['INVARIANT_COX']=calibrate11(fit_custom_cox(TRIAL_INVARIANT_COLS,tr,va,alpha=.10,l1_ratio=.10))
    m10=calibrate11(fit_custom_cox(FROZEN_M10_COLS,tr,va,alpha=.10,l1_ratio=.10))
    m101=calibrate11(fit_custom_cox(FROZEN_M101_COLS,tr,va,alpha=.10,l1_ratio=.10))
    out['FROZEN_M10']={'importance':m10['importance']}
    out['FROZEN_M101']={'importance':m101['importance']}
    for part,rr in [('tr',routes[tr]),('va',routes[va]),('te',test_routes)]:
        out['FROZEN_M10'][part]=corrected_anchor(anchor['tr'],anchor[part],m10['tr'],m10[part],routes[tr],rr,'m10')
        out['FROZEN_M101'][part]=corrected_anchor(anchor['tr'],anchor[part],m101['tr'],m101[part],routes[tr],rr,'m101')
    return out
''')

md('''
## 18 · Resumable base-library engine

Each fold fits the shared M08.1 components once, then all M11 sources.  Test predictions
remain separated by seed and fold so every later blend is a pure algebraic transformation;
selection never refits or retunes a base learner.
''')

code(r'''
def run_m11_phase(phase):
    seeds=M11_PHASE_SEEDS[phase]; metadata={'signature':M11_RUN_SIGNATURE,'phase':phase,'seeds':list(seeds)}
    token=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:12]; checkpoint=CACHE_DIR/f'm11_{phase}_{token}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==metadata:print('Loaded',checkpoint.name); return payload
    oof={m:{s:np.full(len(train),np.nan) for s in seeds} for m in BASE_MODELS}
    tests={m:{s:[] for s in seeds} for m in BASE_MODELS}; folds=[]; importance=[]; start=time.time()
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            tr,va=M11_FOLDS[phase,seed,fold]; fitted=fit_m11_bases(tr,va,seed*100+fold); scores={}
            for name in BASE_MODELS:
                oof[name][seed][va]=fitted[name]['va']; tests[name][seed].append(np.asarray(fitted[name]['te'],float))
                score=harrell_c(duration.iloc[va],event.iloc[va],fitted[name]['va']); scores[name]=score
                for feature,value in fitted[name].get('importance',{}).items():
                    importance.append({'phase':phase,'seed':seed,'fold':fold,'model':name,'feature':feature,'importance':float(value)})
                folds.append({'phase':phase,'model':name,'seed':seed,'fold':fold,'c_index':score,'events':int(event.iloc[va].sum())})
            print(phase,seed,fold,{k:round(v,4) for k,v in scores.items()})
    repeats=[{'phase':phase,'model':name,'seed':seed,'pooled_c':harrell_c(duration,event,oof[name][seed])}
             for name in BASE_MODELS for seed in seeds]
    payload={'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(folds),'repeats':pd.DataFrame(repeats),
             'importance':pd.DataFrame(importance),'elapsed_minutes':(time.time()-start)/60}
    joblib.dump(payload,checkpoint,compress=3); return payload

def base_summary(payload):
    rep=payload['repeats']; fold=payload['folds']; out=rep.groupby('model').pooled_c.agg(['mean','std','min','max']); out['std']=out['std'].fillna(0)
    out['mean_fold']=fold.groupby('model').c_index.mean(); out['worst_fold']=fold.groupby('model').c_index.min()
    out['stability_score']=out['mean']-.5*out['std']+.1*(out['worst_fold']-out['mean'])
    return out.sort_values('stability_score',ascending=False)

development=run_m11_phase('development'); display(base_summary(development).round(4))
''')

md('''
## 19 · Diversity, residual value and negative controls

Standalone performance is insufficient: a model is useful only if it adds discordant
correct pairs to M08.1.  Correlation and paired fold deltas identify redundant sources.
The invariant Cox model is diagnostic and is never automatically used for trial patients.
''')

code(r'''
def averaged_oof(payload,name,seeds):return np.mean(np.vstack([payload['oof'][name][s] for s in seeds]),axis=0)
dev_avg=pd.DataFrame({m:averaged_oof(development,m,DEV_SEEDS) for m in BASE_MODELS},index=train.index)
fig,ax=plt.subplots(figsize=(10,8)); sns.heatmap(dev_avg.corr(method='spearman'),vmin=.5,vmax=1,cmap='viridis',annot=True,fmt='.2f',ax=ax); ax.set_title('OOF rank correlation'); plt.tight_layout(); plt.show()
wide=development['folds'].pivot_table(index=['seed','fold'],columns='model',values='c_index')
diversity=[]
for model in BASE_MODELS:
    delta=wide[model]-wide.M081_anchor
    diversity.append({'model':model,'mean_delta':delta.mean(),'fold_win_rate':delta.gt(0).mean(),'worst_delta':delta.min(),
                      'positive_seeds':int(delta.groupby(level=0).mean().gt(0).sum()),
                      'spearman_with_anchor':dev_avg[model].corr(dev_avg.M081_anchor,method='spearman')})
diversity=pd.DataFrame(diversity).sort_values('mean_delta',ascending=False); display(diversity.round(4))
''')

md('''
## 20 · Development-only coarse rank ensemble search

Weights lie on a 0.10 simplex.  M08.1 must keep at least 30%, pairwise may use at most
20%, and frozen M10.1 at most 10%.  The top three distinct global blends advance together
with prespecified conservative blends.  Soft variants interpolate from clinical core at
low reliability to the learned blend at high reliability.
''')

code(r'''
def compositions(total,k,prefix=()):
    if k==1:yield prefix+(total,); return
    for value in range(total+1):yield from compositions(total-value,k-1,prefix+(value,))

def apply_spec(base,spec,reliability):
    rich=sum(spec['weights'].get(m,0)*np.asarray(base[m],float) for m in BLEND_MODELS)
    if spec['mode']=='global':return rich
    q=np.asarray(reliability,float); lam=float(spec['lambda'])
    stable=(1-q)*np.asarray(base['CORE_COX'])+q*np.asarray(base['M081_anchor'])
    return stable+lam*q*(rich-stable)

def seed_base(payload,seed,part='oof'):
    if part=='oof':return {m:payload['oof'][m][seed] for m in BASE_MODELS}
    return {m:np.mean(np.vstack(payload['tests'][m][seed]),axis=0) for m in BASE_MODELS}

def score_spec(payload,seeds,spec):
    values=[]
    for seed in seeds:
        pred=apply_spec(seed_base(payload,seed),spec,reliability_train); values.append(harrell_c(duration,event,pred))
    return np.asarray(values,float)

grid=[]
for integer_weights in compositions(10,len(BLEND_MODELS)):
    weights=dict(zip(BLEND_MODELS,np.asarray(integer_weights)/10))
    if weights['M081_anchor']<.30 or weights['PAIRWISE']>.20 or weights['FROZEN_M101']>.10:continue
    spec={'name':'grid_'+'_'.join(map(str,integer_weights)),'mode':'global','lambda':1.,'weights':weights}
    values=score_spec(development,DEV_SEEDS,spec); anchor=np.array([harrell_c(duration,event,development['oof']['M081_anchor'][s]) for s in DEV_SEEDS])
    grid.append({**spec,'mean':values.mean(),'std':values.std(ddof=1) if len(values)>1 else 0.,'min':values.min(),
                 'mean_delta':np.mean(values-anchor),'positive_seeds':int(np.sum(values>anchor)),'stability':values.mean()-.5*(values.std(ddof=1) if len(values)>1 else 0.)})
grid=sorted(grid,key=lambda x:(x['stability'],x['mean_delta']),reverse=True)
top_global=[]
for row in grid:
    vector=np.array(list(row['weights'].values()))
    if not top_global or all(np.abs(vector-np.array(list(x['weights'].values()))).sum()>=.4 for x in top_global):top_global.append(row)
    if len(top_global)==3:break

prespecified=[
 {'name':'prespec_conservative','mode':'global','lambda':1.,'weights':{'M081_anchor':.70,'CORE_COX':.10,'RICH_COX':.10,'RICH_AFT':.05,'RICH_CAT':0.,'PAIRWISE':.05,'FROZEN_M101':0.}},
 {'name':'prespec_diverse','mode':'global','lambda':1.,'weights':{'M081_anchor':.50,'CORE_COX':.10,'RICH_COX':.15,'RICH_AFT':.10,'RICH_CAT':.05,'PAIRWISE':.10,'FROZEN_M101':0.}},
]
SELECTION_SPECS=[]
for rank,row in enumerate(top_global,1):
    base={'name':f'dev_rank{rank}','mode':'global','lambda':1.,'weights':row['weights']}; SELECTION_SPECS.append(base)
    for lam in [.50,.75]:SELECTION_SPECS.append({**base,'name':f'dev_rank{rank}_soft{int(100*lam)}','mode':'soft','lambda':lam})
SELECTION_SPECS+=prespecified
dev_specs=[]
for spec in SELECTION_SPECS:
    values=score_spec(development,DEV_SEEDS,spec); anchor=np.array([harrell_c(duration,event,development['oof']['M081_anchor'][s]) for s in DEV_SEEDS])
    dev_specs.append({'candidate':spec['name'],'mean_c':values.mean(),'sd':values.std(ddof=1) if len(values)>1 else 0.,'mean_delta':np.mean(values-anchor),'positive_seeds':int(np.sum(values>anchor))})
development_ensemble=pd.DataFrame(dev_specs).sort_values(['mean_c','mean_delta'],ascending=False); display(development_ensemble.round(4))
display(pd.DataFrame([{'candidate':s['name'],'mode':s['mode'],'lambda':s['lambda'],**s['weights']} for s in SELECTION_SPECS]).fillna(0))
''')

md('''
## 21 · Independent selection and frozen ensemble

Only development-frozen specifications are evaluated.  Selection chooses one primary and
one runner by seed-pooled mean minus a stability penalty.  No selection seed is reused in
the locked bank.
''')

code(r'''
selection=run_m11_phase('selection')
selection_rows=[]
for spec in SELECTION_SPECS:
    values=score_spec(selection,SELECT_SEEDS,spec); anchor=np.array([harrell_c(duration,event,selection['oof']['M081_anchor'][s]) for s in SELECT_SEEDS])
    selection_rows.append({'candidate':spec['name'],'mean':values.mean(),'std':values.std(ddof=1) if len(values)>1 else 0.,'min':values.min(),
                           'mean_delta':np.mean(values-anchor),'positive_seeds':int(np.sum(values>anchor)),
                           'stability':values.mean()-.5*(values.std(ddof=1) if len(values)>1 else 0.)})
selection_ensemble=pd.DataFrame(selection_rows).sort_values(['stability','mean_delta'],ascending=False); display(selection_ensemble.round(4))
spec_map={s['name']:s for s in SELECTION_SPECS}; SELECTED_PRIMARY=selection_ensemble.iloc[0].candidate; SELECTED_RUNNER=selection_ensemble.iloc[1].candidate
PRIMARY_SPEC=spec_map[SELECTED_PRIMARY]; RUNNER_SPEC=spec_map[SELECTED_RUNNER]
print('Frozen primary:',SELECTED_PRIMARY,'| runner:',SELECTED_RUNNER)
''')

md('''
## 22 · Locked confirmation and promotion gate

Locked seeds are opened once.  Promotion requires material mean effect, fold and seed
consistency, bootstrap support, positive pair gain and no clinically important route or
low-reliability deterioration.  Frozen M10/M10.1 controls are always reported.
''')

code(r'''
locked=run_m11_phase('locked')

def spec_predictions(payload,seeds,spec):
    return {s:apply_spec(seed_base(payload,s),spec,reliability_train) for s in seeds}
locked_specs={SELECTED_PRIMARY:PRIMARY_SPEC,SELECTED_RUNNER:RUNNER_SPEC}
locked_pred={name:spec_predictions(locked,LOCKED_SEEDS,spec) for name,spec in locked_specs.items()}
locked_rows=[]
for name,preds in locked_pred.items():
    for seed,pred in preds.items():locked_rows.append({'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,pred)})
for model in ['M06_control','M081_anchor','FROZEN_M10','FROZEN_M101']:
    for seed in LOCKED_SEEDS:locked_rows.append({'candidate':model,'seed':seed,'pooled_c':harrell_c(duration,event,locked['oof'][model][seed])})
locked_ensemble=pd.DataFrame(locked_rows); display(locked_ensemble.groupby('candidate').pooled_c.agg(['mean','std','min','max']).round(4))

anchor_oof=averaged_oof(locked,'M081_anchor',LOCKED_SEEDS)
primary_oof=np.mean(np.vstack([locked_pred[SELECTED_PRIMARY][s] for s in LOCKED_SEEDS]),axis=0)

def slice_result(label,mask):
    mask=np.asarray(mask,bool)
    if mask.sum()<12 or event[mask].sum()<3:return {'slice':label,'n':int(mask.sum()),'events':int(event[mask].sum()),'anchor_c':np.nan,'primary_c':np.nan,'delta':np.nan}
    a=harrell_c(duration[mask],event[mask],anchor_oof[mask]); b=harrell_c(duration[mask],event[mask],primary_oof[mask])
    return {'slice':label,'n':int(mask.sum()),'events':int(event[mask].sum()),'anchor_c':a,'primary_c':b,'delta':b-a}

stress_masks={'all':np.ones(len(train),bool),'low_reliability':reliability_train.le(.35),'high_reliability':reliability_train.ge(.65),
 'qol_absent':X_train.get('obs_qs1_present',pd.Series(0,index=train.index)).fillna(0).eq(0),
 'late_followup_absent':X_train.get('obs_latest_clinical_day',pd.Series(np.nan,index=train.index)).fillna(-999).lt(60)}
for route in ['complete','missing_ecog','no_prior','sparse']:stress_masks['route_'+route]=availability_train.route.eq(route)
stress_results=pd.DataFrame([slice_result(k,v) for k,v in stress_masks.items()]); display(stress_results.round(4))

pairs,_,_=permissible_pairs(duration,event,min(500000,max(PAIR_CAP,500000)),11011)
def pair_credit(risk):
    d=np.asarray(risk)[pairs[:,0]]-np.asarray(risk)[pairs[:,1]]; return np.where(d>0,1.,np.where(d==0,.5,0.))
base_credit=pair_credit(anchor_oof); new_credit=pair_credit(primary_oof); routes=availability_train.route.to_numpy()
pair_frame=pd.DataFrame({'earlier_route':routes[pairs[:,0]],'later_route':routes[pairs[:,1]],'fixed':new_credit>base_credit,'broken':new_credit<base_credit})
route_pair_matrix=pair_frame.groupby(['earlier_route','later_route']).agg(pairs=('fixed','size'),fixed=('fixed','sum'),broken=('broken','sum')).reset_index(); route_pair_matrix['net_gain']=route_pair_matrix.fixed-route_pair_matrix.broken
PAIR_NET=int(route_pair_matrix.net_gain.sum()); display(route_pair_matrix.pivot(index='earlier_route',columns='later_route',values='net_gain').fillna(0).astype(int)); print('Total pair net:',PAIR_NET)

primary_seed=np.array([harrell_c(duration,event,locked_pred[SELECTED_PRIMARY][s]) for s in LOCKED_SEEDS])
anchor_seed=np.array([harrell_c(duration,event,locked['oof']['M081_anchor'][s]) for s in LOCKED_SEEDS]); seed_delta=primary_seed-anchor_seed
fold_delta=[]
for seed in LOCKED_SEEDS:
    for fold in range(1,N_FOLDS+1):
        _,va=M11_FOLDS['locked',seed,fold]
        fold_delta.append(harrell_c(duration.iloc[va],event.iloc[va],locked_pred[SELECTED_PRIMARY][seed][va])-harrell_c(duration.iloc[va],event.iloc[va],locked['oof']['M081_anchor'][seed][va]))
fold_delta=np.asarray(fold_delta)
rng=np.random.default_rng(11011); boot=[]
for _ in range(BOOTSTRAPS):
    ev=np.flatnonzero(event.to_numpy()==1); ce=np.flatnonzero(event.to_numpy()==0)
    idx=np.concatenate([rng.choice(ev,len(ev),replace=True),rng.choice(ce,len(ce),replace=True)])
    boot.append(harrell_c(duration.iloc[idx],event.iloc[idx],primary_oof[idx])-harrell_c(duration.iloc[idx],event.iloc[idx],anchor_oof[idx]))
boot=np.asarray(boot,float); bootstrap_report={'mean_delta':float(np.nanmean(boot)),'ci_low':float(np.nanquantile(boot,.025)),'ci_high':float(np.nanquantile(boot,.975)),'probability_positive':float(np.nanmean(boot>0))}
required=max(1,math.ceil(.8*len(LOCKED_SEEDS)))
route_floor=stress_results.loc[stress_results['slice'].isin(['route_complete','route_missing_ecog','route_no_prior','route_sparse']),'delta'].dropna().min()
stress_floor=stress_results.loc[stress_results['slice'].isin(['low_reliability','qol_absent','late_followup_absent']),'delta'].dropna().min()
promotion={'candidate':SELECTED_PRIMARY,'mean_seed_delta':float(seed_delta.mean()),'mean_fold_delta':float(fold_delta.mean()),'fold_win_rate':float((fold_delta>0).mean()),
 'positive_seeds':int((seed_delta>0).sum()),'required_positive_seeds':required,'worst_seed_delta':float(seed_delta.min()),'pair_net_gain':PAIR_NET,
 'route_floor':float(route_floor),'stress_floor':float(stress_floor)}
promotion['structural_pass']=bool(promotion['mean_seed_delta']>=.0015 and promotion['mean_fold_delta']>=.0015 and promotion['fold_win_rate']>=.60 and
 promotion['positive_seeds']>=required and promotion['worst_seed_delta']>=-.002 and PAIR_NET>0 and route_floor>=-.001 and stress_floor>=-.001)
PROMOTE_REGISTRY=bool(promotion['structural_pass'] and bootstrap_report['probability_positive']>=.85)
display(pd.DataFrame([promotion]).round(5)); display(pd.DataFrame([bootstrap_report]).round(5)); print('PROMOTE M11 registry:',PROMOTE_REGISTRY)
''')

md('''
## 23 · Base-feature stability and ensemble ablation

Feature coefficients or gains are summarized only within the same model family.  Ablation
removes one weighted component at a time from the selected ensemble and renormalizes the
remaining weights; this identifies genuine complementarity rather than raw importance.
''')

code(r'''
importance=pd.concat([development['importance'],selection['importance'],locked['importance']],ignore_index=True)
importance['abs_importance']=importance.importance.abs()
feature_stability=(importance.groupby(['model','feature']).agg(mean_importance=('importance','mean'),sd=('importance','std'),
 mean_abs=('abs_importance','mean'),frequency=('importance','size'),sign_consistency=('importance',lambda s:max((s>0).mean(),(s<0).mean()))).reset_index())
display(feature_stability.sort_values(['model','mean_abs'],ascending=[True,False]).groupby('model').head(12).round(4))

ablation=[]
for removed,weight in PRIMARY_SPEC['weights'].items():
    if weight<=0:continue
    weights={k:(0 if k==removed else v) for k,v in PRIMARY_SPEC['weights'].items()}; total=sum(weights.values()); weights={k:v/total for k,v in weights.items()}
    spec={**PRIMARY_SPEC,'name':'without_'+removed,'weights':weights}
    pred=np.mean(np.vstack([apply_spec(seed_base(locked,s),spec,reliability_train) for s in LOCKED_SEEDS]),axis=0)
    ablation.append({'removed':removed,'weight':weight,'c_index':harrell_c(duration,event,pred),'delta_vs_full':harrell_c(duration,event,pred)-harrell_c(duration,event,primary_oof)})
ablation=pd.DataFrame(ablation).sort_values('delta_vs_full'); display(ablation.round(5))
''')

md('''
## 24 · Hidden-trial covariate-shift audit

On the six-row placeholder the audit is skipped.  During rerun, a fold-local logistic
domain classifier distinguishes registry training patients from hidden trial covariates
using only invariant features.  Density ratios are clipped and reported with effective
sample size.  No trial outcome is fabricated or inferred.
''')

code(r'''
def domain_shift_weights():
    trial_mask=test_study.eq(1).to_numpy(); ntrial=int(trial_mask.sum())
    if PLACEHOLDER or ntrial<30:return np.ones(len(train)),{'status':'skipped_placeholder','trial_n':ntrial,'domain_auc':np.nan,'effective_n':len(train)}
    combined=pd.concat([X_train[TRIAL_INVARIANT_COLS],X_test.loc[trial_mask,TRIAL_INVARIANT_COLS]],axis=0,ignore_index=True)
    label=np.r_[np.zeros(len(train),int),np.ones(ntrial,int)]; folds=min(5,ntrial); oof=np.zeros(len(combined))
    split=StratifiedKFold(folds,shuffle=True,random_state=11011)
    for tr,va in split.split(combined,label):
        state,ztr=fit_design(combined.iloc[tr],TRIAL_INVARIANT_COLS); zva=apply_design(state,combined.iloc[va])
        model=LogisticRegression(max_iter=3000,class_weight='balanced',C=.2).fit(ztr,label[tr]); oof[va]=model.predict_proba(zva)[:,1]
    auc=roc_auc_score(label,oof); state,z=fit_design(combined,TRIAL_INVARIANT_COLS)
    model=LogisticRegression(max_iter=3000,class_weight='balanced',C=.2).fit(z,label); p=model.predict_proba(z[:len(train)])[:,1]
    ratio=(p/(1-p+1e-6))*(len(train)/ntrial); ratio=np.clip(ratio,.2,5.); ratio/=ratio.mean(); effective=ratio.sum()**2/np.square(ratio).sum()
    return ratio,{'status':'fitted','trial_n':ntrial,'domain_auc':float(auc),'effective_n':float(effective),'weight_min':float(ratio.min()),'weight_max':float(ratio.max())}

domain_weights,domain_report=domain_shift_weights(); display(pd.DataFrame([domain_report]).round(4))
fig,ax=plt.subplots(figsize=(8,3)); sns.histplot(domain_weights,bins=30,ax=ax,color=COLORS[1]); ax.set_title('Clipped registry-to-trial density ratios'); plt.tight_layout(); plt.show()

def fit_weighted_trial_head(weights):
    cols=safe_columns(X_train,TRIAL_INVARIANT_COLS,np.arange(len(train))); a,cats,clip=cat_frame(X_train,cols); q,_,_=cat_frame(X_test,cols,clip)
    label=np.where(event.to_numpy(bool),duration.to_numpy(),-duration.to_numpy()); iterations=40 if SMOKE else (220 if FAST else 500)
    model=CatBoostRegressor(loss_function='Cox',iterations=iterations,depth=3,learning_rate=.03,l2_leaf_reg=25,
        random_seed=11011,verbose=False,allow_writing_files=False,thread_count=2).fit(Pool(a,label,weight=weights,cat_features=cats),verbose=False)
    return training_percentile(model.predict(a),model.predict(q))

adapted_trial_test=fit_weighted_trial_head(domain_weights)
''')

md('''
## 25 · Controlled submissions

`A` and `B` are frozen controls. `C` changes registry only. `D` and `E` add 15% and 30%
experimental trial adaptation.  The primary submission can promote `C`, never `D/E`.
All scores are ranked independently within study type exactly as the evaluation permits.
''')

code(r'''
def mean_test_model(payload,name):
    values=[]
    for seed in payload['metadata']['seeds']:values.extend(payload['tests'][name][seed])
    return np.mean(np.vstack(values),axis=0)

def ensemble_test(payload,spec):
    values=[]
    for seed in payload['metadata']['seeds']:
        base=seed_base(payload,seed,'test'); values.append(apply_spec(base,spec,reliability_test))
    return np.mean(np.vstack(values),axis=0)

def make_submission(pred,path):
    pred=np.asarray(pred,float); assert len(pred)==len(test) and np.isfinite(pred).all()
    frame=pd.DataFrame({'USUBJID':test.index.astype(str),'prediction':rank_study(pred,test_study)})
    assert frame.USUBJID.is_unique and set(frame.USUBJID)==set(test.index.astype(str)); frame.to_csv(path,index=False); return frame

m06_test=mean_test_model(locked,'M06_control'); m081_test=mean_test_model(locked,'M081_anchor'); m11_test=ensemble_test(locked,PRIMARY_SPEC)
trial=test_study.eq(1).to_numpy(); registry=~trial
registry_challenger=m11_test.copy(); registry_challenger[trial]=m06_test[trial]
trial15=registry_challenger.copy(); trial15[trial]=.85*m06_test[trial]+.15*adapted_trial_test[trial]
trial30=registry_challenger.copy(); trial30[trial]=.70*m06_test[trial]+.30*adapted_trial_test[trial]
final_test=registry_challenger if PROMOTE_REGISTRY else m081_test.copy(); final_test[trial]=m06_test[trial]
paths={'A_M06':OUTPUT_DIR/'submission_m11_A_m06.csv','B_M081':OUTPUT_DIR/'submission_m11_B_m081.csv',
 'C_registry':OUTPUT_DIR/'submission_m11_C_registry.csv','D_trial15':OUTPUT_DIR/'submission_m11_D_trial15.csv',
 'E_trial30':OUTPUT_DIR/'submission_m11_E_trial30.csv','primary':OUTPUT_DIR/'submission.csv'}
submissions={'A':make_submission(m06_test,paths['A_M06']),'B':make_submission(m081_test,paths['B_M081']),
 'C':make_submission(registry_challenger,paths['C_registry']),'D':make_submission(trial15,paths['D_trial15']),
 'E':make_submission(trial30,paths['E_trial30']),'primary':make_submission(final_test,paths['primary'])}
submission_audit=pd.concat([f.assign(submission=k,studytype=test_study.reindex(f.USUBJID).to_numpy()) for k,f in submissions.items()])
display(submission_audit.groupby(['submission','studytype']).prediction.agg(['size','nunique']))
print('Primary:','C_M11_registry' if PROMOTE_REGISTRY else 'B_M081_registry')
if PLACEHOLDER:print('PLACEHOLDER TEST: trial adaptation was intentionally skipped; rerun scoring receives the hidden cohort.')
''')

md('''
## 26 · Evidence bundle and immutable decision

Every candidate, weight, slice, pair result and domain diagnostic is exported.  A failed
locked gate ends M11; it does not authorize new weights on the locked seeds.  Trial blends
remain controlled leaderboard probes even when the registry challenger promotes.
''')

code(r'''
tables={'m11_panel_inventory.csv':panel_inventory,'m11_route_audit.csv':route_audit,'m11_fold_balance.csv':m11_fold_balance,
 'm11_development_base_folds.csv':development['folds'],'m11_development_base_repeats.csv':development['repeats'],
 'm11_development_diversity.csv':diversity,'m11_development_ensembles.csv':development_ensemble,
 'm11_selection_ensembles.csv':selection_ensemble,'m11_locked_ensembles.csv':locked_ensemble,'m11_stress_slices.csv':stress_results,
 'm11_pair_gain_matrix.csv':route_pair_matrix,'m11_feature_stability.csv':feature_stability,'m11_ablation.csv':ablation,
 'm11_bootstrap_deltas.csv':pd.DataFrame({'delta':boot}),'m11_submission_audit.csv':submission_audit}
for name,frame in tables.items():frame.to_csv(OUTPUT_DIR/name,index=False)
manifest={'version':M11_VERSION,'run_signature':M11_RUN_SIGNATURE,'data_signature':DATA_SIGNATURE,
 'mode':'SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'),'placeholder_test':bool(PLACEHOLDER),
 'seeds':{k:list(v) for k,v in M11_PHASE_SEEDS.items()},'selected_primary':SELECTED_PRIMARY,'selected_runner':SELECTED_RUNNER,
 'primary_spec':PRIMARY_SPEC,'promotion':promotion,'bootstrap':bootstrap_report,'domain_report':domain_report,
 'promote_registry':PROMOTE_REGISTRY,'promote_trial':False,'primary_submission':'C_M11_registry' if PROMOTE_REGISTRY else 'B_M081_registry',
 'paths':{k:str(v) for k,v in paths.items()}}
(OUTPUT_DIR/'M11_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else str(x)))
print(json.dumps({'primary':SELECTED_PRIMARY,'promotion':promotion,'bootstrap':bootstrap_report,'domain':domain_report,'primary_submission':manifest['primary_submission']},indent=2))
print('Saved M11 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 27 · Reading M11 honestly

1. Base-model diversity matters only when paired OOF rank improves over M08.1.
2. A soft blend is useful only if low-reliability and cross-route pair damage are controlled.
3. The trial domain classifier measures shift, not progression risk.
4. Density weighting cannot create trial labels; D/E remain experiments.
5. A sub-threshold locked gain is not repaired by public-leaderboard tuning.
6. If M11 fails, M08.1 remains the evidence-based primary architecture.
''')


metadata = copy.deepcopy(source_nb.get("metadata", {}))
metadata.setdefault("kernelspec", {"display_name": "Python 3", "language": "python", "name": "python3"})
metadata.setdefault("language_info", {"name": "python", "version": "3"})
metadata.setdefault("colab", {})["name"] = "NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb"
notebook = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}

canonical = ROOT / "notebooks" / "NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb"
root_copy = ROOT / "Novartis M11.ipynb"
payload = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
canonical.write_text(payload)
root_copy.write_text(payload)
print(f"Wrote {canonical} and {root_copy} ({len(cells)} cells)")
