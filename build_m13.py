"""Generate M13 nested OOF survival-library and sparse-ensemble master notebook."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE = ROOT / "notebooks" / "NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb"
if not BASE.is_file():
    raise FileNotFoundError("Build M12 before M13.")

source_nb = json.loads(BASE.read_text())
# Keep the audited data contract, exact M06/M08.1 factories, signal factory and
# route/reliability definitions. Rebuild every modelling and decision cell.
cells = copy.deepcopy(source_nb["cells"][:41])


def joined(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m13-{i:03d}"
    text = joined(cell.get("source"))
    text = text.replace("NOVARTIS_M12_", "NOVARTIS_M13_")
    text = text.replace("m12_cache", "m13_cache")
    text = text.replace("m12_compact_features_", "m13_compact_features_")
    text = text.replace("m12_signals_", "m13_signals_")
    text = text.replace("M12_SHARED_VERSION", "M13_SHARED_VERSION")
    text = text.replace("M12_VERSION='1.0.0'", "M13_VERSION='1.0.0'")
    set_source(cell, text)

set_source(cells[0], r'''
# Novartis M13 — Nested OOF survival library and sparse rank ensemble

M13 is a score-oriented confirmatory milestone. It freezes M08.1 and M06, fits a
small library of genuinely different survival learners on identical folds, measures
which comparable-pair errors they correct, and selects at most three rank sources by
leave-one-seed-out nested validation.

The ensemble is promoted only when its held-out seed, fold, route and patient-bootstrap
evidence all pass. The trial branch repairs M12's comparison and weight-bound defects,
evaluates the actual M06-plus-transport blend, and remains fail-closed without trial
labels. No public-leaderboard score is used anywhere in selection.
''')


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m13-{len(cells)+1:03d}",
                  "metadata": {}, "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m13-{len(cells)+1:03d}",
                  "execution_count": None, "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 16 · Immutable M13 protocol and candidate inventory

Every candidate uses the same outer folds. FULL mode contains five independent locked
seeds; FAST contains two and SMOKE executes one seed only to verify mechanics. Candidate
families are prespecified and deliberately shallow for 1,146 patients.
''')

code(r'''
from collections import Counter
from scipy.stats import spearmanr
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, ExtraSurvivalTrees
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

M13_VERSION='1.0.0'
ENSEMBLE_SEEDS=(179003,) if SMOKE else ((179003,181001) if FAST else (179003,181001,191021,193009,197003))
N_OUTER_FOLDS=3 if SMOKE else 5
TREE_ESTIMATORS=25 if SMOKE else (180 if FAST else 450)
M13_CAT_ITER=30 if SMOKE else (180 if FAST else 450)
M13_AFT_ITER=30 if SMOKE else (180 if FAST else 450)
M13_PAIR_ITER=25 if SMOKE else (150 if FAST else 350)
M13_PAIR_CAP=2500 if SMOKE else (75000 if FAST else 250000)
M13_BOOTSTRAPS=25 if SMOKE else (300 if FAST else 1500)

MODEL_NAMES=['M06','M081','COX_CORE','COX_RICH','AFT_RICH','CAT_RICH','GBSA_RICH','EXTRA_RICH','XGB_COX','PAIR_RICH']
MODEL_FAMILY={'M06':'linear_anchor','M081':'route_ensemble','COX_CORE':'linear','COX_RICH':'linear',
              'AFT_RICH':'aft','CAT_RICH':'boosting','GBSA_RICH':'boosting',
              'EXTRA_RICH':'forest','XGB_COX':'boosting','PAIR_RICH':'pairwise'}
print('Candidates:',len(MODEL_NAMES),'| seeds:',ENSEMBLE_SEEDS,'| folds:',N_OUTER_FOLDS)
display(pd.DataFrame({'model':MODEL_NAMES,'family':[MODEL_FAMILY[m] for m in MODEL_NAMES]}))
''')

md('''
## 17 · Frozen folds and exact M08.1 reconstruction

M08.1 is rebuilt from its component factories rather than loaded from mutable notebook
state. Every component is percentile-calibrated using outer-training predictions only.
''')

code(r'''
OUTER_FOLDS={}; fold_balance=[]
for seed in ENSEMBLE_SEEDS:
    splitter=StratifiedKFold(N_OUTER_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
        OUTER_FOLDS[seed,fold]=(tr,va)
        fold_balance.append({'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
            **{r:int(availability_train.iloc[va].route.eq(r).sum()) for r in ['complete','missing_ecog','no_prior','sparse']}})
fold_balance=pd.DataFrame(fold_balance)
display(fold_balance.groupby('seed').agg(events_min=('events','min'),events_max=('events','max'),
        sparse_min=('sparse','min'),sparse_max=('sparse','max')))

def calibrate13(payload):
    tr,va,te,importance=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),
            'te':training_percentile(tr,te),'importance':importance}

def fit_m081_components13(tr,va,seed):
    return {
      'm06':calibrate13(fit_m06_cox(tr,va)),
      'complete_cox':calibrate13(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':calibrate13(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':calibrate13(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':calibrate13(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':calibrate13(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va)),
    }

def m081_risk13(components,part,routes):
    base=components['m06'][part].copy(); out=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*components['complete_cox'][part]+.25*components['complete_aft'][part]+.05*components['complete_cat'][part]
    missing=.80*base+.20*components['missing_cox'][part]
    no_prior=.80*base+.20*components['no_prior_core'][part]
    out[routes=='complete']=complete[routes=='complete']
    out[routes=='missing_ecog']=missing[routes=='missing_ecog']
    out[routes=='no_prior']=no_prior[routes=='no_prior']
    return out
''')

md('''
## 18 · Complementary survival learners

The library spans proportional hazards, AFT, categorical boosting, gradient boosting,
survival forests and direct permissible-pair ranking. A failed experimental learner falls
back to M06 for that fold and is recorded; it can therefore never gain from a failure.
''')

code(r'''
def fit_sksurv_ensemble(kind,columns,tr,va,seed):
    columns=safe_columns(X_train,columns,tr); state,ztr=fit_design(X_train.iloc[tr],columns)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    y=Surv.from_arrays(event.iloc[tr].astype(bool),duration.iloc[tr].to_numpy(float))
    if kind=='gbsa':
        model=GradientBoostingSurvivalAnalysis(loss='coxph',learning_rate=.03,n_estimators=TREE_ESTIMATORS,
            max_depth=2,min_samples_leaf=max(8,len(tr)//60),subsample=.8,random_state=int(seed))
    else:
        model=ExtraSurvivalTrees(n_estimators=TREE_ESTIMATORS,min_samples_leaf=max(8,len(tr)//50),
            max_features='sqrt',n_jobs=2,random_state=int(seed))
    model.fit(ztr,y)
    try: imp=model.feature_importances_
    except (AttributeError,NotImplementedError): imp=np.zeros(len(state.names))
    importance={n:float(imp[i]) for i,n in enumerate(state.names) if i<len(imp)}
    return model.predict(ztr),model.predict(zva),model.predict(zte),importance

def fit_xgb_cox13(columns,tr,va,seed):
    columns=safe_columns(X_train,columns,tr); state,ztr=fit_design(X_train.iloc[tr],columns)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    label=np.where(event.iloc[tr].to_numpy(bool),duration.iloc[tr].to_numpy(float),-duration.iloc[tr].to_numpy(float))
    dtr=xgb.DMatrix(ztr,label=label); dva=xgb.DMatrix(zva); dte=xgb.DMatrix(zte)
    cfg={'objective':'survival:cox','eval_metric':'cox-nloglik','max_depth':2,'eta':.03,
         'min_child_weight':20,'subsample':.8,'colsample_bytree':.8,'alpha':.2,'lambda':8,
         'tree_method':'hist','nthread':2,'seed':int(seed)}
    model=xgb.train(cfg,dtr,num_boost_round=M13_AFT_ITER,verbose_eval=False)
    raw=model.get_score(importance_type='gain')
    importance={state.names[int(k[1:])]:float(v) for k,v in raw.items()
                if k.startswith('f') and k[1:].isdigit() and int(k[1:])<len(state.names)}
    return model.predict(dtr),model.predict(dva),model.predict(dte),importance

def fit_cat13(columns,tr,va,seed):
    columns=safe_columns(X_train,columns,tr); a,cats,clip=cat_frame(X_train.iloc[tr],columns)
    b,_,_=cat_frame(X_train.iloc[va],columns,clip); q,_,_=cat_frame(X_test,columns,clip)
    label=np.where(event.iloc[tr].to_numpy(bool),duration.iloc[tr].to_numpy(),-duration.iloc[tr].to_numpy())
    model=CatBoostRegressor(loss_function='Cox',iterations=M13_CAT_ITER,depth=3,learning_rate=.03,
       l2_leaf_reg=25,random_seed=int(seed),verbose=False,allow_writing_files=False,thread_count=2).fit(
           Pool(a,label,cat_features=cats),verbose=False)
    return model.predict(a),model.predict(b),model.predict(q),dict(zip(columns,model.get_feature_importance()))

def fit_aft13(columns,tr,va,seed):
    old=AFT_ITER
    # Dedicated implementation keeps M13's computational contract independent of inherited globals.
    columns=safe_columns(X_train,columns,tr); state,ztr=fit_design(X_train.iloc[tr],columns)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    dtr=xgb.DMatrix(ztr); dva=xgb.DMatrix(zva); dte=xgb.DMatrix(zte)
    lower=duration.iloc[tr].to_numpy(float); upper=np.where(event.iloc[tr].to_numpy(bool),lower,np.inf)
    dtr.set_float_info('label_lower_bound',lower); dtr.set_float_info('label_upper_bound',upper)
    cfg={'objective':'survival:aft','eval_metric':'aft-nloglik','aft_loss_distribution':'normal',
         'aft_loss_distribution_scale':1.,'max_depth':2,'eta':.03,'min_child_weight':20,
         'subsample':.8,'colsample_bytree':.8,'alpha':.2,'lambda':5,'tree_method':'hist','nthread':2,'seed':int(seed)}
    model=xgb.train(cfg,dtr,num_boost_round=M13_AFT_ITER,verbose_eval=False)
    raw=model.get_score(importance_type='gain')
    importance={state.names[int(k[1:])]:float(v) for k,v in raw.items()
                if k.startswith('f') and k[1:].isdigit() and int(k[1:])<len(state.names)}
    return -model.predict(dtr),-model.predict(dva),-model.predict(dte),importance

def fit_pair13(columns,tr,va,seed):
    # A linear pair-difference learner avoids CatBoostRanker's native crash on small
    # groups while optimizing the exact permissible ordering contract.
    columns=safe_columns(X_train,columns,tr); state,ztr=fit_design(X_train.iloc[tr],columns)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    pairs,equal,_=permissible_pairs(duration.iloc[tr],event.iloc[tr],M13_PAIR_CAP,int(seed))
    diff=ztr[pairs[:,0]]-ztr[pairs[:,1]]
    design=np.vstack([diff,-diff]); label=np.r_[np.ones(len(diff),int),np.zeros(len(diff),int)]
    weights=np.r_[equal,equal]
    model=LogisticRegression(C=.10,penalty='l2',solver='liblinear',max_iter=4000,random_state=int(seed)).fit(design,label,sample_weight=weights)
    coef=model.coef_.reshape(-1); importance={n:float(coef[i]) for i,n in enumerate(state.names) if i<len(coef)}
    return ztr@coef,zva@coef,zte@coef,importance
''')

md('''
## 19 · OOF prediction library

All predictions are outer-fold OOF. Test predictions are calibrated against the matching
outer-training predictions before fold/seed averaging. Checkpoints are fingerprinted by
data, feature panel, seed bank and candidate list.
''')

code(r'''
feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
M13_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M13_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,
 'seeds':list(ENSEMBLE_SEEDS),'folds':N_OUTER_FOLDS,'models':MODEL_NAMES},sort_keys=True).encode()).hexdigest()
print('M13 run fingerprint:',M13_RUN_SIGNATURE[:16])

def run_library13():
    metadata={'signature':M13_RUN_SIGNATURE,'models':MODEL_NAMES}
    checkpoint=CACHE_DIR/f'm13_library_{M13_RUN_SIGNATURE[:12]}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==metadata: print('Loaded',checkpoint.name); return payload
    oof={m:{s:np.full(len(train),np.nan) for s in ENSEMBLE_SEEDS} for m in MODEL_NAMES}
    tests={m:{s:[] for s in ENSEMBLE_SEEDS} for m in MODEL_NAMES}; rows=[]; failures=[]; importances=[]
    routes=availability_train.route.to_numpy(); test_routes=availability_test.route.to_numpy()
    for seed in ENSEMBLE_SEEDS:
      for fold in range(1,N_OUTER_FOLDS+1):
        tr,va=OUTER_FOLDS[seed,fold]; fit_seed=seed*100+fold
        comp=fit_m081_components13(tr,va,fit_seed)
        base={'M06':comp['m06'],
              'M081':{'tr':m081_risk13(comp,'tr',routes[tr]),'va':m081_risk13(comp,'va',routes[va]),
                      'te':m081_risk13(comp,'te',test_routes),'importance':{}}}
        specs={
          'COX_CORE':lambda:calibrate13(fit_custom_cox(CLINICAL_CORE,tr,va,alpha=.10,l1_ratio=.10)),
          'COX_RICH':lambda:calibrate13(fit_custom_cox(RICH_COLS,tr,va,alpha=.15,l1_ratio=.20)),
          'AFT_RICH':lambda:calibrate13(fit_aft13(RICH_COLS,tr,va,fit_seed+11)),
          'CAT_RICH':lambda:calibrate13(fit_cat13(RICH_COLS,tr,va,fit_seed+17)),
          'GBSA_RICH':lambda:calibrate13(fit_sksurv_ensemble('gbsa',PAIRWISE_COLS,tr,va,fit_seed+23)),
          'EXTRA_RICH':lambda:calibrate13(fit_sksurv_ensemble('extra',PAIRWISE_COLS,tr,va,fit_seed+29)),
          'XGB_COX':lambda:calibrate13(fit_xgb_cox13(RICH_COLS,tr,va,fit_seed+31)),
          'PAIR_RICH':lambda:calibrate13(fit_pair13(PAIRWISE_COLS,tr,va,fit_seed+37)),
        }
        fitted=dict(base)
        for name,fn in specs.items():
            try: fitted[name]=fn()
            except Exception as exc:
                failures.append({'model':name,'seed':seed,'fold':fold,'error':repr(exc)[:300]})
                fitted[name]={k:base['M06'][k].copy() if k in {'tr','va','te'} else {} for k in ['tr','va','te','importance']}
        for name in MODEL_NAMES:
            pred=fitted[name]; oof[name][seed][va]=pred['va']; tests[name][seed].append(pred['te'])
            score=harrell_c(duration.iloc[va],event.iloc[va],pred['va'])
            rows.append({'model':name,'family':MODEL_FAMILY[name],'seed':seed,'fold':fold,'c_index':score})
            for feature,value in sorted(pred.get('importance',{}).items(),key=lambda x:abs(x[1]),reverse=True)[:30]:
                importances.append({'model':name,'seed':seed,'fold':fold,'feature':feature,'importance':float(value)})
        print('library',seed,fold,{m:round(rows[-len(MODEL_NAMES)+i]['c_index'],4) for i,m in enumerate(MODEL_NAMES)})
        joblib.dump({'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(rows),
                     'failures':pd.DataFrame(failures),'importance':pd.DataFrame(importances)},checkpoint,compress=3)
    repeats=pd.DataFrame([{'model':m,'seed':s,'pooled_c':harrell_c(duration,event,oof[m][s])}
                          for m in MODEL_NAMES for s in ENSEMBLE_SEEDS])
    payload={'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(rows),'repeats':repeats,
             'failures':pd.DataFrame(failures),'importance':pd.DataFrame(importances)}
    joblib.dump(payload,checkpoint,compress=3); return payload

library=run_library13(); display(library['repeats'].groupby('model').pooled_c.agg(['mean','std','min','max']).sort_values('mean',ascending=False).round(4))
print('Model failures:',len(library['failures'])); display(library['failures'].head(20))
''')

md('''
## 20 · Diversity, comparable-pair rescue and redundancy

A candidate is useful only when it corrects M08.1 errors without introducing too many
new ones. Correlation, pair rescue and route slices are calculated from seed-averaged OOF
predictions; they describe candidates but do not choose final weights.
''')

code(r'''
mean_oof={m:np.mean(np.vstack([library['oof'][m][s] for s in ENSEMBLE_SEEDS]),axis=0) for m in MODEL_NAMES}
oof_frame=pd.DataFrame(mean_oof,index=train.index)
corr=oof_frame.corr(method='spearman')
display(corr.round(3));
fig,ax=plt.subplots(figsize=(10,8)); sns.heatmap(corr,vmin=.5,vmax=1,cmap='viridis',annot=True,fmt='.2f',ax=ax); ax.set_title('OOF rank correlation'); plt.tight_layout(); plt.show()

pairs,_,_=permissible_pairs(duration,event,min(250000,PAIR_CAP if SMOKE else 250000),13131)
base_correct=mean_oof['M081'][pairs[:,0]]>mean_oof['M081'][pairs[:,1]]
diversity=[]
for name in MODEL_NAMES:
    correct=mean_oof[name][pairs[:,0]]>mean_oof[name][pairs[:,1]]
    diversity.append({'model':name,'family':MODEL_FAMILY[name],
      'mean_c':library['repeats'].loc[library['repeats'].model.eq(name),'pooled_c'].mean(),
      'spearman_m081':spearmanr(mean_oof['M081'],mean_oof[name]).statistic,
      'pair_accuracy':correct.mean(),'rescued_m081_errors':np.mean((~base_correct)&correct),
      'introduced_errors':np.mean(base_correct&(~correct)),'net_pair_rescue':np.mean((~base_correct)&correct)-np.mean(base_correct&(~correct))})
diversity=pd.DataFrame(diversity).sort_values(['net_pair_rescue','mean_c'],ascending=False); display(diversity.round(4))
''')

code(r'''
route_rows=[]
for name in MODEL_NAMES:
  for route in ['complete','missing_ecog','no_prior','sparse']:
    mask=availability_train.route.eq(route).to_numpy()
    if mask.sum()>=10 and event[mask].sum()>=3:
      route_rows.append({'model':name,'route':route,'n':int(mask.sum()),'events':int(event[mask].sum()),
                         'c_index':harrell_c(duration[mask],event[mask],mean_oof[name][mask])})
route_scores=pd.DataFrame(route_rows); route_pivot=route_scores.pivot(index='model',columns='route',values='c_index')
display(route_pivot.round(4))

winner=pairs[:,0]; loser=pairs[:,1]
base_ok=mean_oof['M081'][winner]>mean_oof['M081'][loser]
pair_rescue=[]
for name in [m for m in MODEL_NAMES if m not in {'M06','M081'}]:
    ok=mean_oof[name][winner]>mean_oof[name][loser]
    for label,mask in [('corrected',(~base_ok)&ok),('introduced',base_ok&(~ok))]:
      if mask.any():
        indices=winner[mask]; bands=pd.qcut(duration.iloc[winner],3,labels=['early','middle','late'],duplicates='drop').astype(str)
        temp=pd.DataFrame({'model':name,'effect':label,'route':availability_train.route.iloc[indices].to_numpy(),
                           'time_band':np.asarray(bands)[mask]})
        pair_rescue.append(temp.groupby(['model','effect','route','time_band']).size().rename('pairs').reset_index())
pair_rescue=pd.concat(pair_rescue,ignore_index=True) if pair_rescue else pd.DataFrame()
display(pair_rescue.sort_values('pairs',ascending=False).head(40))
''')

md('''
## 21 · Candidate eligibility and sparse recipe grid

Eligibility removes severely weak or essentially duplicate models. Recipes always retain
M08.1, use nonnegative weights, contain at most three sources and cap any challenger at
40%. The objective is expressed entirely as delta from M08.1.
''')

code(r'''
def recipe_signature(weights):
    return '+'.join(sorted(k for k,v in weights.items() if v>1e-9))

def development_eligible(seeds):
    base=np.mean([harrell_c(duration,event,library['oof']['M081'][s]) for s in seeds])
    rows=[]
    for name in MODEL_NAMES:
      if name=='M081': continue
      values=[harrell_c(duration,event,library['oof'][name][s]) for s in seeds]
      ref=np.mean(np.vstack([library['oof']['M081'][s] for s in seeds]),axis=0)
      pred=np.mean(np.vstack([library['oof'][name][s] for s in seeds]),axis=0)
      correlation=spearmanr(ref,pred).statistic if np.std(pred)>1e-10 else np.nan
      rows.append({'model':name,'mean_c':float(np.mean(values)),'correlation':correlation})
    table=pd.DataFrame(rows); pool=table.loc[(table.mean_c>=base-.020)&table.correlation.notna()&(table.correlation<.995),'model'].tolist()
    if not pool: pool=table.loc[table.correlation.notna()].nlargest(4,'mean_c').model.tolist()
    return pool,table

def make_recipes(pool):
    recipes=[{'M081':1.0}]
    for a in pool:
        for w in [.10,.20,.30,.40]: recipes.append({'M081':1-w,a:w})
    for a,b in itertools.combinations(pool,2):
        for wa in [.10,.20,.30]:
          for wb in [.10,.20,.30]:
            if wa+wb<=.50: recipes.append({'M081':1-wa-wb,a:wa,b:wb})
    return recipes

descriptive_eligible,eligibility_table=development_eligible(list(ENSEMBLE_SEEDS))
print('Descriptive all-seed challengers:',descriptive_eligible,'| diagnostic recipes:',len(make_recipes(descriptive_eligible)))

def blend_from(weights,seed,indices=None):
    pred=sum(w*library['oof'][m][seed] for m,w in weights.items())
    return pred if indices is None else pred[indices]

def route_delta_for(weights,seeds):
    values=[]
    for route in ['complete','missing_ecog','no_prior','sparse']:
      mask=availability_train.route.eq(route).to_numpy()
      if mask.sum()<10 or event[mask].sum()<3: continue
      ds=[]
      for seed in seeds:
        ds.append(harrell_c(duration[mask],event[mask],blend_from(weights,seed)[mask])-harrell_c(
                  duration[mask],event[mask],library['oof']['M081'][seed][mask]))
      values.append(float(np.mean(ds)))
    return min(values) if values else 0.

def score_recipe(weights,seeds):
    deltas=[]
    for seed in seeds:
        deltas.append(harrell_c(duration,event,blend_from(weights,seed))-harrell_c(duration,event,library['oof']['M081'][seed]))
    complexity=sum(v>1e-9 for v in weights.values())
    return float(np.mean(deltas)+.25*route_delta_for(weights,seeds)-.20*np.std(deltas)-.0002*(complexity-1))
''')

md('''
## 22 · Leave-one-seed-out nested selection

Each outer seed is evaluated with a recipe selected without that seed. FULL mode therefore
provides five honest held-out decisions. SMOKE has one seed and is explicitly marked as a
mechanical, non-confirmatory run.
''')

code(r'''
nested_rows=[]; nested_predictions=[]
for heldout in ENSEMBLE_SEEDS:
    development=[s for s in ENSEMBLE_SEEDS if s!=heldout]
    if not development: development=[heldout]
    eligible_dev,eligibility_dev=development_eligible(development); recipes_dev=make_recipes(eligible_dev)
    scores=np.asarray([score_recipe(w,development) for w in recipes_dev]); best=int(np.argmax(scores)); weights=recipes_dev[best]
    pred=blend_from(weights,heldout); base=library['oof']['M081'][heldout]
    delta=harrell_c(duration,event,pred)-harrell_c(duration,event,base)
    route_delta=route_delta_for(weights,[heldout])
    nested_rows.append({'heldout_seed':heldout,'development_seeds':str(development),'eligible':json.dumps(eligible_dev),'recipe':recipe_signature(weights),
                        'weights':json.dumps(weights,sort_keys=True),'development_objective':scores[best],
                        'heldout_c':harrell_c(duration,event,pred),'heldout_delta':delta,'worst_route_delta':route_delta})
    nested_predictions.append(pred)
nested_results=pd.DataFrame(nested_rows); display(nested_results.round(5))

counts=Counter(nested_results.recipe); modal_signature=sorted(counts,key=lambda k:(-counts[k],-nested_results.loc[nested_results.recipe.eq(k),'development_objective'].mean(),k))[0]
modal_rows=nested_results.loc[nested_results.recipe.eq(modal_signature)]
modal_weights=[]
for payload in modal_rows.weights: modal_weights.append(json.loads(payload))
FINAL_WEIGHTS={m:float(np.mean([w.get(m,0.) for w in modal_weights])) for m in MODEL_NAMES}
FINAL_WEIGHTS={m:w for m,w in FINAL_WEIGHTS.items() if w>1e-9}; total=sum(FINAL_WEIGHTS.values()); FINAL_WEIGHTS={m:w/total for m,w in FINAL_WEIGHTS.items()}
RECIPE_STABILITY=counts[modal_signature]/len(nested_results)
print('Final sparse recipe:',FINAL_WEIGHTS,'| stability:',round(RECIPE_STABILITY,3))
''')

md('''
## 23 · Locked promotion evidence

Promotion uses held-out seed predictions, held-out fold wins, route safety and a patient
bootstrap. A tiny mean gain cannot compensate for unstable seeds or a damaged route.
''')

code(r'''
seed_delta=nested_results.heldout_delta.to_numpy(float)
fold_deltas=[]
for row,pred in zip(nested_rows,nested_predictions):
    seed=row['heldout_seed']; base=library['oof']['M081'][seed]
    weights=json.loads(row['weights'])
    for fold in range(1,N_OUTER_FOLDS+1):
        _,va=OUTER_FOLDS[seed,fold]
        fold_deltas.append({'seed':seed,'fold':fold,'delta':harrell_c(duration.iloc[va],event.iloc[va],pred[va])-harrell_c(
            duration.iloc[va],event.iloc[va],base[va]),'recipe':recipe_signature(weights)})
fold_deltas=pd.DataFrame(fold_deltas)

nested_oof=np.mean(np.vstack(nested_predictions),axis=0)
base_oof=np.mean(np.vstack([library['oof']['M081'][s] for s in ENSEMBLE_SEEDS]),axis=0)
rng=np.random.default_rng(13013); boot=[]
for _ in range(M13_BOOTSTRAPS):
    idx=rng.choice(len(train),len(train),replace=True)
    try: boot.append(harrell_c(duration.iloc[idx],event.iloc[idx],nested_oof[idx])-harrell_c(duration.iloc[idx],event.iloc[idx],base_oof[idx]))
    except Exception: pass
boot=np.asarray(boot,float)

route_final=[]
for route in ['complete','missing_ecog','no_prior','sparse']:
    mask=availability_train.route.eq(route).to_numpy()
    if mask.sum()>=10 and event[mask].sum()>=3:
      route_final.append({'route':route,'n':int(mask.sum()),'events':int(event[mask].sum()),
        'base_c':harrell_c(duration[mask],event[mask],base_oof[mask]),
        'ensemble_c':harrell_c(duration[mask],event[mask],nested_oof[mask])})
route_final=pd.DataFrame(route_final); route_final['delta']=route_final.ensemble_c-route_final.base_c

registry_gate={'mean_seed_delta':float(seed_delta.mean()),'median_seed_delta':float(np.median(seed_delta)),
 'positive_seed_fraction':float((seed_delta>0).mean()),'positive_fold_fraction':float((fold_deltas.delta>0).mean()),
 'bootstrap_p_positive':float((boot>0).mean()) if len(boot) else 0.,
 'bootstrap_ci_low':float(np.quantile(boot,.025)) if len(boot) else np.nan,
 'bootstrap_ci_high':float(np.quantile(boot,.975)) if len(boot) else np.nan,
 'worst_route_delta':float(route_final.delta.min()),'recipe_stability':float(RECIPE_STABILITY)}
REGISTRY_PASS=bool(not FAST and registry_gate['mean_seed_delta']>=.002 and registry_gate['median_seed_delta']>0 and
    registry_gate['positive_seed_fraction']>=.80 and registry_gate['positive_fold_fraction']>=.65 and
    registry_gate['bootstrap_p_positive']>=.90 and registry_gate['worst_route_delta']>=-.003 and RECIPE_STABILITY>=.40)
display(pd.DataFrame([registry_gate]).round(5)); display(fold_deltas.round(5)); display(route_final.round(5))
print('Registry ensemble pass:',REGISTRY_PASS)
''')

code(r'''
fig,ax=plt.subplots(1,3,figsize=(15,4))
sns.barplot(data=nested_results,x='heldout_seed',y='heldout_delta',ax=ax[0],color=COLORS[1]); ax[0].axhline(0,color='black'); ax[0].set_title('Nested seed deltas')
sns.barplot(data=fold_deltas,x='seed',y='delta',ax=ax[1],color=COLORS[2]); ax[1].axhline(0,color='black'); ax[1].set_title('Held-out fold deltas')
sns.barplot(data=route_final,x='route',y='delta',ax=ax[2],color=COLORS[5]); ax[2].axhline(0,color='black'); ax[2].tick_params(axis='x',rotation=25); ax[2].set_title('Route deltas')
plt.tight_layout(); plt.show()
''')

md('''
## 24 · Residual pair atlas and feature explanation

The final nested OOF ranking is compared with M08.1 pair by pair. Corrected and introduced
pairs are summarized by route, event horizon and standardized winner features.
''')

code(r'''
winner=pairs[:,0]; loser=pairs[:,1]
base_ok=base_oof[winner]>base_oof[loser]; ensemble_ok=nested_oof[winner]>nested_oof[loser]
effect=np.where((~base_ok)&ensemble_ok,'corrected',np.where(base_ok&(~ensemble_ok),'introduced','unchanged'))
pair_atlas=pd.DataFrame({'winner':train.index[winner].astype(str),'loser':train.index[loser].astype(str),'effect':effect,
 'winner_route':availability_train.route.iloc[winner].to_numpy(),'winner_time':duration.iloc[winner].to_numpy(),
 'base_margin':base_oof[winner]-base_oof[loser],'ensemble_margin':nested_oof[winner]-nested_oof[loser]})
pair_atlas['time_band']=pd.qcut(pair_atlas.winner_time,3,labels=['early','middle','late'],duplicates='drop').astype(str)
pair_effect_summary=pair_atlas.groupby(['effect','winner_route','time_band']).size().rename('pairs').reset_index()
display(pair_effect_summary.sort_values('pairs',ascending=False).head(40))

explain_cols=[c for c in CLINICAL_CORE+LONGITUDINAL_COMPACT+PRIOR_VIEW if c in X_train and c not in CATEGORICAL][:80]
state,z=fit_design(X_train,explain_cols); corrected_winners=np.unique(winner[effect=='corrected']); introduced_winners=np.unique(winner[effect=='introduced'])
feature_effect=[]
for label,idx in [('corrected',corrected_winners),('introduced',introduced_winners)]:
    if len(idx):
      mean=np.nanmean(z[idx],axis=0)
      for name,value in zip(state.names,mean): feature_effect.append({'effect':label,'feature':name,'standardized_mean':float(value)})
feature_effect=pd.DataFrame(feature_effect)
if len(feature_effect):
    pivot=feature_effect.pivot(index='feature',columns='effect',values='standardized_mean').fillna(0)
    pivot['contrast']=pivot.get('corrected',0)-pivot.get('introduced',0)
    feature_contrast=pivot.reindex(pivot.contrast.abs().sort_values(ascending=False).index).reset_index()
else: feature_contrast=pd.DataFrame()
display(feature_contrast.head(30).round(4))
''')

md('''
## 25 · Corrected transport falsification

This is a terminal secondary branch. Final density weights are simultaneously mean-one
and bounded. Weighted and unweighted CatBoost use the same seed. Natural domains select
nothing: they evaluate the exact 90% M06 / 10% transported candidate. KMeans partitions
are retained only as overlap stress diagnostics.
''')

code(r'''
INVARIANT_EXCLUDE=set(unlearnable)|{'STUDYTYPE','THERAPY5','QRSINTERV','PRINTERV','SAECOUNT','CTCCOUNT','CMCOUNT'}
STRICT_TRIAL_COLS=[c for c in TRIAL_INVARIANT_COLS if c in X_train and c not in INVARIANT_EXCLUDE and
                   not c.endswith('_pattern') and not c.startswith('obs_') and X_train[c].nunique(dropna=True)>1]
STABLE_PRIOR=[c for c in PRIOR_VIEW if c in X_train and c not in INVARIANT_EXCLUDE and
              not c.startswith('obs_') and not c.endswith('_pattern') and X_train[c].nunique(dropna=True)>1]
TRANSPORT_COLS=list(dict.fromkeys(STRICT_TRIAL_COLS+STABLE_PRIOR))
print('Transport panel:',len(TRANSPORT_COLS),'| strict:',len(STRICT_TRIAL_COLS),'| stable prior:',len(STABLE_PRIOR))

def bounded_mean_one(raw,lower=.2,upper=5.):
    raw=np.asarray(raw,float); raw=np.maximum(raw,1e-10)
    lo,hi=0.,1.
    while np.mean(np.clip(hi*raw,lower,upper))<1.: hi*=2
    for _ in range(80):
        mid=(lo+hi)/2
        if np.mean(np.clip(mid*raw,lower,upper))<1.: lo=mid
        else: hi=mid
    weights=np.clip(((lo+hi)/2)*raw,lower,upper)
    assert lower-1e-8<=weights.min() and weights.max()<=upper+1e-8 and abs(weights.mean()-1)<1e-7
    return weights

def weighted_mean_var13(z,w):
    w=np.asarray(w,float); w=w/w.sum(); mean=np.sum(z*w[:,None],axis=0)
    return mean,np.sum(np.square(z-mean)*w[:,None],axis=0)

def balance13(zs,zt,w,names):
    ms,vs=weighted_mean_var13(zs,np.ones(len(zs))); mw,vw=weighted_mean_var13(zs,w); mt,vt=weighted_mean_var13(zt,np.ones(len(zt)))
    before=(mt-ms)/np.sqrt((vt+vs)/2+1e-8); after=(mt-mw)/np.sqrt((vt+vw)/2+1e-8)
    return pd.DataFrame({'feature':names,'smd_before':before,'smd_after':after,'abs_before':abs(before),'abs_after':abs(after)})

def transport_ratio(source,target,seed):
    combined=pd.concat([source[TRANSPORT_COLS],target[TRANSPORT_COLS]],ignore_index=True)
    label=np.r_[np.zeros(len(source),int),np.ones(len(target),int)]; folds=max(2,min(5,len(source),len(target)))
    oof=np.zeros(len(combined)); splitter=StratifiedKFold(folds,shuffle=True,random_state=seed)
    for tr,va in splitter.split(combined,label):
      state,ztr=fit_design(combined.iloc[tr],TRANSPORT_COLS); zva=apply_design(state,combined.iloc[va])
      clf=LogisticRegression(max_iter=4000,class_weight='balanced',C=.2,solver='lbfgs',random_state=seed).fit(ztr,label[tr])
      oof[va]=clf.predict_proba(zva)[:,1]
    auc=roc_auc_score(label,oof); state,z=fit_design(combined,TRANSPORT_COLS)
    clf=LogisticRegression(max_iter=4000,class_weight='balanced',C=.2,solver='lbfgs',random_state=seed).fit(z,label)
    p=clf.predict_proba(z[:len(source)])[:,1]; weights=bounded_mean_one(p/np.clip(1-p,1e-8,None))
    bal=balance13(z[:len(source)],z[len(source):],weights,state.names); ess=weights.sum()**2/np.square(weights).sum()
    report={'domain_auc':float(auc),'effective_fraction':float(ess/len(source)),'weight_min':float(weights.min()),'weight_max':float(weights.max()),
      'median_smd_improvement':float(1-bal.abs_after.median()/max(bal.abs_before.median(),1e-8)),
      'max_abs_smd_before':float(bal.abs_before.max()),'max_abs_smd_after':float(bal.abs_after.max())}
    return weights,report,bal
''')

code(r'''
def transport_cat(source_idx,target_frame,weights,seed):
    cols=safe_columns(X_train,TRANSPORT_COLS,source_idx); a,cats,clip=cat_frame(X_train.iloc[source_idx],cols)
    q,_,_=cat_frame(target_frame,cols,clip); label=np.where(event.iloc[source_idx].to_numpy(bool),duration.iloc[source_idx],-duration.iloc[source_idx])
    model=CatBoostRegressor(loss_function='Cox',iterations=M13_CAT_ITER,depth=3,learning_rate=.03,l2_leaf_reg=25,
        random_seed=int(seed),verbose=False,allow_writing_files=False,thread_count=2).fit(Pool(a,label,weight=weights,cat_features=cats),verbose=False)
    return model.predict(a),model.predict(q)

natural_masks={
 'reliability_bottom_quartile':reliability_train.le(reliability_train.quantile(.25)).to_numpy(),
 'no_prior':availability_train.route.eq('no_prior').to_numpy(),
 'complete':availability_train.route.eq('complete').to_numpy(),
 'qol_absent':X_train.get('obs_qs1_present',pd.Series(0,index=train.index)).fillna(0).eq(0).to_numpy(),
 'late_followup_absent':X_train.get('obs_latest_clinical_day',pd.Series(np.nan,index=train.index)).fillna(-999).lt(60).to_numpy(),
}
confirmatory_domains={'reliability_bottom_quartile','complete','qol_absent','late_followup_absent'}
transport_rows=[]; transport_balance=[]
for number,(name,mask) in enumerate(natural_masks.items()):
    target_idx=np.flatnonzero(mask); source_idx=np.flatnonzero(~mask)
    min_n=10 if SMOKE else 100; min_events=3 if SMOKE else 35
    if (len(target_idx)<min_n or len(source_idx)<min_n or event.iloc[target_idx].sum()<min_events or
        event.iloc[source_idx].sum()<min_events): continue
    seed=13201+number*37; weights,report,bal=transport_ratio(X_train.iloc[source_idx],X_train.iloc[target_idx],seed)
    m06_tr,m06_target,_,_=fit_m06_cox(source_idx,target_idx); m06_target=training_percentile(m06_tr,m06_target)
    cat_u_tr,cat_u=transport_cat(source_idx,X_train.iloc[target_idx],np.ones(len(source_idx)),seed)
    cat_w_tr,cat_w=transport_cat(source_idx,X_train.iloc[target_idx],weights,seed)
    cat_u=training_percentile(cat_u_tr,cat_u); cat_w=training_percentile(cat_w_tr,cat_w)
    candidate=.90*m06_target+.10*cat_w; t=duration.iloc[target_idx]; e=event.iloc[target_idx]
    row={'domain':name,'confirmatory':name in confirmatory_domains,'target_n':len(target_idx),'events':int(e.sum()),**report,
      'm06_c':harrell_c(t,e,m06_target),'cat_unweighted_c':harrell_c(t,e,cat_u),'cat_weighted_c':harrell_c(t,e,cat_w),
      'weighting_delta':harrell_c(t,e,cat_w)-harrell_c(t,e,cat_u),
      'candidate_c':harrell_c(t,e,candidate),'candidate_delta':harrell_c(t,e,candidate)-harrell_c(t,e,m06_target)}
    transport_rows.append(row); transport_balance.append(bal.assign(domain=name)); print(name,{k:round(row[k],4) for k in ['domain_auc','effective_fraction','weighting_delta','candidate_delta']})
transport_results=pd.DataFrame(transport_rows); transport_balance=pd.concat(transport_balance,ignore_index=True) if transport_balance else pd.DataFrame()
display(transport_results.round(4))

confirmed=transport_results.loc[transport_results.confirmatory] if len(transport_results) else pd.DataFrame()
delta=confirmed.candidate_delta if len(confirmed) else pd.Series(dtype=float)
TRANSPORT_PSEUDO_PASS=bool(not FAST and len(delta)>=3 and delta.mean()>=.002 and delta.median()>0 and (delta>0).mean()>=.70 and delta.min()>=-.004 and
    confirmed.effective_fraction.median()>=.40 and confirmed.weight_max.max()<=5.000001)
print('Corrected pseudo-transport pass:',TRANSPORT_PSEUDO_PASS)

# Outcome-free KMeans partitions are extrapolation diagnostics only; they never vote.
cluster_stress=[]
if not SMOKE:
    state,z=fit_design(X_train,TRANSPORT_COLS); ncomp=max(2,min(20,z.shape[1])); reduced=PCA(n_components=ncomp,random_state=13501).fit_transform(z)
    labels=KMeans(n_clusters=5,n_init=20,random_state=13501).fit_predict(reduced)
    for cluster in range(5):
      mask=labels==cluster; source_idx=np.flatnonzero(~mask); target_idx=np.flatnonzero(mask)
      if len(source_idx)<100 or len(target_idx)<100: continue
      _,report,_=transport_ratio(X_train.iloc[source_idx],X_train.iloc[target_idx],13531+cluster)
      cluster_stress.append({'domain':f'cluster_{cluster}','target_n':len(target_idx),'source_n':len(source_idx),**report})
cluster_stress=pd.DataFrame(cluster_stress); display(cluster_stress.round(4))
''')

md('''
## 26 · Hidden trial overlap and fail-closed trial prediction

The hidden trial contributes covariates only. A transport head activates only when both
the corrected labeled pseudo-domain gate and hidden overlap diagnostics pass.
''')

code(r'''
trial_mask=test_study.eq(1).to_numpy(); hidden_weights=np.ones(len(train)); hidden_balance=pd.DataFrame()
if PLACEHOLDER or trial_mask.sum()<30:
    hidden_report={'status':'skipped_placeholder','trial_n':int(trial_mask.sum()),'domain_auc':np.nan,'effective_fraction':1.,
                   'weight_min':1.,'weight_max':1.,'median_smd_improvement':0.,'max_abs_smd_before':np.nan,'max_abs_smd_after':np.nan}
else:
    hidden_weights,hidden_report,hidden_balance=transport_ratio(X_train,X_test.iloc[np.flatnonzero(trial_mask)],13331)
    hidden_report['status']='fitted'; hidden_report['trial_n']=int(trial_mask.sum())
HIDDEN_PASS=bool(not FAST and not PLACEHOLDER and .60<=hidden_report['domain_auc']<=.85 and hidden_report['effective_fraction']>=.40 and
    hidden_report['weight_max']<=5.000001 and hidden_report['median_smd_improvement']>=.20 and
    hidden_report['max_abs_smd_after']<=hidden_report['max_abs_smd_before']+.05)
TRIAL_PASS=bool(TRANSPORT_PSEUDO_PASS and HIDDEN_PASS)
display(pd.DataFrame([hidden_report]).round(4)); print('Hidden pass:',HIDDEN_PASS,'| final trial pass:',TRIAL_PASS)

all_idx=np.arange(len(train)); transported_tr,transported_test=transport_cat(all_idx,X_test,hidden_weights,13411)
transported_test=training_percentile(transported_tr,transported_test)
''')

md('''
## 27 · Test ensemble, paired submissions and automatic decision

The portfolio isolates registry and trial changes. `submission.csv` promotes only a branch
whose relevant gate passed; otherwise it is exactly M08.1 for registry and M06 for trial.
''')

code(r'''
def mean_model_test(name):
    values=[]
    for seed in ENSEMBLE_SEEDS: values.extend(library['tests'][name][seed])
    return np.mean(np.vstack(values),axis=0)

model_test={m:mean_model_test(m) for m in MODEL_NAMES}
ensemble_test=sum(w*model_test[m] for m,w in FINAL_WEIGHTS.items())
m081_test=model_test['M081']; m06_test=model_test['M06']
conservative_test=.70*m081_test+.30*ensemble_test
trial10=m06_test.copy(); trial10[trial_mask]=.90*m06_test[trial_mask]+.10*transported_test[trial_mask]

pred_a=m081_test.copy(); pred_a[trial_mask]=m06_test[trial_mask]
pred_b=ensemble_test.copy(); pred_b[trial_mask]=m06_test[trial_mask]
pred_c=ensemble_test.copy(); pred_c[trial_mask]=trial10[trial_mask]
pred_d=conservative_test.copy(); pred_d[trial_mask]=m06_test[trial_mask]
if REGISTRY_PASS and TRIAL_PASS: final_test=pred_c; primary_name='C_ensemble_plus_trial10'
elif REGISTRY_PASS: final_test=pred_b; primary_name='B_registry_ensemble'
else: final_test=pred_a; primary_name='A_M081_plus_M06'

def make_submission13(pred,path):
    pred=np.asarray(pred,float); assert len(pred)==len(test) and np.isfinite(pred).all()
    frame=pd.DataFrame({'USUBJID':test.index.astype(str),'prediction':rank_study(pred,test_study)})
    assert frame.USUBJID.is_unique and set(frame.USUBJID)==set(test.index.astype(str)); frame.to_csv(path,index=False); return frame

paths={'A_control':OUTPUT_DIR/'submission_m13_A_control.csv','B_registry':OUTPUT_DIR/'submission_m13_B_registry.csv',
       'C_full':OUTPUT_DIR/'submission_m13_C_full.csv','D_conservative':OUTPUT_DIR/'submission_m13_D_conservative.csv',
       'primary':OUTPUT_DIR/'submission.csv'}
submissions={'A':make_submission13(pred_a,paths['A_control']),'B':make_submission13(pred_b,paths['B_registry']),
             'C':make_submission13(pred_c,paths['C_full']),'D':make_submission13(pred_d,paths['D_conservative']),
             'primary':make_submission13(final_test,paths['primary'])}
submission_audit=pd.concat([f.assign(submission=k,studytype=test_study.reindex(f.USUBJID).to_numpy()) for k,f in submissions.items()])
display(submission_audit.groupby(['submission','studytype']).prediction.agg(['size','nunique']))
print('Primary:',primary_name)
''')

md('''
## 28 · Evidence bundle and terminal interpretation

Every selection input, held-out result, error slice, transport diagnostic and submission
decision is exported. A failed gate is a terminal result, not an invitation to tune on the
same locked evidence.
''')

code(r'''
tables={
 'm13_fold_balance.csv':fold_balance,'m13_library_folds.csv':library['folds'],'m13_library_repeats.csv':library['repeats'],
 'm13_model_failures.csv':library['failures'],'m13_importance.csv':library['importance'],'m13_diversity.csv':diversity,
 'm13_rank_correlation.csv':corr.reset_index(names='model'),'m13_route_scores.csv':route_scores,'m13_pair_rescue.csv':pair_rescue,
 'm13_nested_results.csv':nested_results,'m13_fold_deltas.csv':fold_deltas,'m13_route_final.csv':route_final,
 'm13_pair_atlas.csv':pair_atlas,'m13_pair_effect_summary.csv':pair_effect_summary,'m13_feature_contrast.csv':feature_contrast,
 'm13_transport_results.csv':transport_results,'m13_transport_balance.csv':transport_balance,'m13_cluster_stress.csv':cluster_stress,'m13_hidden_balance.csv':hidden_balance,
 'm13_submission_audit.csv':submission_audit,
}
for name,frame in tables.items(): frame.to_csv(OUTPUT_DIR/name,index=False)

decision={'registry_pass':REGISTRY_PASS,'trial_pseudo_pass':TRANSPORT_PSEUDO_PASS,'hidden_pass':HIDDEN_PASS,'trial_pass':TRIAL_PASS,
          'primary_submission':primary_name,'final_weights':FINAL_WEIGHTS,'registry_gate':registry_gate,'hidden_report':hidden_report}
manifest={'version':M13_VERSION,'run_signature':M13_RUN_SIGNATURE,'data_signature':DATA_SIGNATURE,
 'mode':'SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'),'placeholder_test':bool(PLACEHOLDER),
 'models':MODEL_NAMES,'seeds':list(ENSEMBLE_SEEDS),'decision':decision,'paths':{k:str(v) for k,v in paths.items()}}
(OUTPUT_DIR/'M13_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else bool(x) if isinstance(x,np.bool_) else str(x)))
print(json.dumps(decision,indent=2,default=str)); print('Saved M13 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 29 · Reading M13 honestly

1. Standalone strength does not guarantee ensemble value; pair rescue and nested gain do.
2. A recipe selected on a held-out seed is invalid; M13 always excludes that seed first.
3. The transport candidate must beat M06 directly. Improving a weak transport head is not enough.
4. Cluster stress tests diagnose extrapolation but cannot vote in promotion.
5. If the registry gate fails, M08.1 remains the evidence-based ceiling of this model library.
6. If the trial gate fails, M06 remains the terminal trial model.
7. Public-leaderboard fluctuations must not be used to retune weights or gates.
''')


metadata = copy.deepcopy(source_nb.get("metadata", {}))
metadata.setdefault("kernelspec", {"display_name": "Python 3", "language": "python", "name": "python3"})
metadata.setdefault("language_info", {"name": "python", "version": "3"})
metadata["colab"] = {"name": "NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb", "provenance": []}
notebook = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}

targets = [ROOT / "Novartis M13.ipynb", ROOT / "notebooks" / "NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb"]
for target in targets:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print("Wrote", target, "with", len(cells), "cells")
