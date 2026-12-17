"""Generate a self-contained Day-99 survival comparison notebook."""
import json
from pathlib import Path
from textwrap import dedent

root = Path(__file__).parent
m01 = json.loads((root/'notebooks/NOVARTIS_M01_DAY99_EDA_MASTER.ipynb').read_text())
cells=[]
def md(s): cells.append({'cell_type':'markdown','id':f'm02-{len(cells)+1:02d}',
    'metadata':{},'source':dedent(s).strip('\n').splitlines(keepends=True)})
def code(s): cells.append({'cell_type':'code','id':f'm02-{len(cells)+1:02d}',
    'execution_count':None,'metadata':{},'outputs':[],
    'source':dedent(s).strip('\n').splitlines(keepends=True)})

md('''
# Novartis M02 — Day-99 risk update: clinical history and early change

**Question:** Which information beyond clinical and prior-treatment history reliably changes the ranking of subsequent progression? All labeled patients are registry (`STUDYTYPE=2`), so the trial half of the competition metric remains unvalidated. This notebook is an experiment, not a submission. It runs independently of M01 on Kaggle or Colab with the competition input attached.

We compare fixed, prespecified feature views on identical folds using (1) penalized Cox for a compact survival model and (2) a conservative survival forest for nonlinear effects. We never use `USUBJID`, post-Day-99 measurements, `PROGRESS`, or `PROGRESSDAY` as predictors. All preprocessing is fit on training patients inside each fold. Results describe predictive association, not treatment effects.

**Dependencies:** Install `requirements-m02.txt` before running this notebook. On Kaggle/Colab Python 3.13, `scikit-survival 0.28.x` requires `scikit-learn 1.9.x`. Installing or upgrading scikit-learn inside a running kernel can leave old and new modules loaded together (for example, `check_rich_support` cannot be imported). With internet enabled, run the following in a separate setup cell, **restart the notebook session/kernel**, then run all cells from the top:

```python
%pip install --no-cache-dir --force-reinstall --no-deps 'scikit-learn>=1.9,<1.10'
%pip install --no-cache-dir --upgrade 'scikit-survival>=0.28,<0.29' 'lifelines>=0.30'
```

The reinstall command is needed only when scikit-learn is already broken. An offline competition scoring notebook needs all dependencies packaged in advance; this research notebook does not submit.
''')

code(''.join(m01['cells'][1]['source']))
code(''.join(m01['cells'][3]['source']))

md('''
## 1 · Correct the meaning of early change

M01 gave `latest - baseline = 0` to some patients with no postbaseline measurement. Here a change is **missing unless a recorded value exists both on/before Day 0 and after Day 0**. A baseline-only patient retains baseline and observation features, but cannot enter a “stable” group. The same rule applies to ECOG, QoL, vitals, and ECG.

The underlying patient-level clinical and prior-treatment features are the M01 definitions, reproduced here to keep this notebook self-contained. Trial-only alias columns are excluded; QRS and PR intervals are excluded from all views because trial ECG lacks them.
''')
feature_source=''.join(m01['cells'][9]['source'])
old="""            base = nonmissing.loc[nonmissing[day_col]<=0].groupby('USUBJID')[col].last()
            last = whole.last()
            add(f'{table}_{col}_baseline',base,'trajectory')
            add(f'{table}_{col}_latest',last,'trajectory')
            add(f'{table}_{col}_delta',last-base,'trajectory')"""
new="""            base = nonmissing.loc[nonmissing[day_col]<=0].groupby('USUBJID')[col].last()
            post = nonmissing.loc[nonmissing[day_col]>0].groupby('USUBJID')[col].last()
            last = whole.last()
            add(f'{table}_{col}_baseline',base,'trajectory')
            add(f'{table}_{col}_latest',last,'trajectory')
            add(f'{table}_{col}_postbaseline',post,'trajectory')
            add(f'{table}_{col}_delta',post-base,'trajectory')"""
assert old in feature_source
feature_source=feature_source.replace(old,new)
old_weight="100*(derived['VS_WEIGHT_latest']/derived['VS_WEIGHT_baseline']-1)"
assert old_weight in feature_source
feature_source=feature_source.replace(old_weight,"100*(derived['VS_WEIGHT_postbaseline']/derived['VS_WEIGHT_baseline']-1)")
feature_source=feature_source.replace("{'VS_WEIGHT_baseline','VS_WEIGHT_latest'}.issubset(derived)",
                                     "{'VS_WEIGHT_baseline','VS_WEIGHT_postbaseline'}.issubset(derived)")
feature_source=feature_source.replace("    return numeric.replace([np.inf,-np.inf],np.nan), family",
                                     "    return numeric.replace([np.inf,-np.inf],np.nan), family")
code(feature_source)

code('''
X, source_family = build_features(train,tables)
assert X.index.equals(train.index) and not X.columns.duplicated().any()
assert not any(c in X for c in ['PROGRESS','PROGRESSDAY','STUDYTYPE','THERAPY5'])

def domain_family(c):
    if c.endswith(('_observed','_distinct_days','_last_day')): return 'recording'
    if c.startswith('ECOG_'): return 'ecog'
    if c.startswith(('QS1_','QS2_')): return 'qol'
    if c.startswith('VS_'): return 'vitals'
    if c.startswith('ECG_'): return 'ecg'
    return source_family[c]
family={c:domain_family(c) for c in X}
drop=[c for c in X if c.startswith(('ECG_QRSINTERV','ECG_PRINTERV'))]
X=X.drop(columns=drop); family={c:v for c,v in family.items() if c in X}

valid_ecog=X.get('ECOG_ECOG_delta',pd.Series(np.nan,index=X.index))
observed_ecog=X.get('ECOG_distinct_days',pd.Series(np.nan,index=X.index))
print('ECOG: valid baseline-to-postbaseline change:',int(valid_ecog.notna().sum()),
      '| multiple assessment days:',int(observed_ecog.ge(2).sum()))
display(pd.DataFrame({'features':pd.Series(family).value_counts(),
                      'median_missing_%':X.isna().mean().groupby(pd.Series(family)).median().mul(100).round(1)}))
''')

md('''
## 2 · Seven explicit hypotheses

We test an unchanged clinical/prior core, one domain at a time, and an intentionally rich view. The rich view is a diagnostic for overfitting, not the preferred final model. With only ~1,146 labeled patients, adding every sparse detail can reduce ranking quality. `recording` is measured separately; a low availability-only score does not prove that measurement practice is harmless in combination with other fields.
''')
code('''
CORE={'clinical','prior'}
VIEWS={
 'core':CORE,
 'core+ECOG':CORE|{'ecog'},
 'core+QoL':CORE|{'qol'},
 'core+vitals':CORE|{'vitals'},
 'core+ECG':CORE|{'ecg'},
 'core+counts':CORE|{'coded'},
 'rich_all':CORE|{'ecog','qol','vitals','ecg','coded','recording'},
 'recording_only':{'recording'},
}
for name,groups in VIEWS.items():
    print(f'{name:<18} {sum(family[c] in groups for c in X):>3} candidate columns')
''')

md('''
## 3 · Censoring-aware comparison on identical patient folds

The primary metric matches the competition's within-study Harrell C-index: higher score means earlier progression. The Cox elastic-net regularization is prespecified (`penalizer=.1`, `l1_ratio=.5`) rather than selected on the same validation folds. The forest uses relatively large leaves. Both get fold-only median imputation; Cox also gets fold-only standardization. All candidates share each fold. The full run uses 3 seeds × 5 folds; `NOVARTIS_M02_SMOKE=1` reduces it for an execution check.

We compare **paired changes to core**. Folds across seeds overlap, so their standard deviation is a stability description, not an independent-samples confidence interval. Report no trial score from these results.
''')
code('''
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
try:
    from sklearn.pipeline import Pipeline  # exercises the same import that failed in Kaggle
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
except ImportError as exc:
    raise RuntimeError(
        'scikit-learn/scikit-survival imports are inconsistent. In an internet-enabled '
        'setup cell run: %pip install --no-cache-dir --force-reinstall --no-deps '
        "'scikit-learn>=1.9,<1.10' ; then %pip install --no-cache-dir --upgrade "
        "'scikit-survival>=0.28,<0.29' 'lifelines>=0.30'. "
        'Restart the kernel/session and rerun this notebook from the first cell. '
        'See the dependency section above.'
    ) from exc

def harrell_c(t,e,r):
    t=np.asarray(t,float); e=np.asarray(e,bool); r=np.asarray(r,float)
    assert np.isfinite(r).all()
    pairs=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    i,j=np.where(pairs)
    if not len(i): return np.nan
    return float(np.mean(r[i]>r[j])+.5*np.mean(r[i]==r[j]))

def prepare(tr,va,columns,mask_group=None):
    a=X.iloc[tr][columns].copy(); b=X.iloc[va][columns].copy()
    selected=[c for c in columns if a[c].notna().any() and a[c].nunique(dropna=False)>1]
    if not selected: return None
    a=a[selected]; b=b[selected]
    if mask_group:
        for c in selected:
            if family[c]==mask_group: b[c]=np.nan
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    a=pd.DataFrame(imp.fit_transform(a),columns=selected,index=a.index)
    b=pd.DataFrame(imp.transform(b),columns=selected,index=b.index)
    informative=[c for c in selected if a[c].nunique()>1]
    if not informative: return None
    a=a[informative]; b=b[informative]
    scale=StandardScaler()
    a_scaled=pd.DataFrame(scale.fit_transform(a),columns=informative,index=a.index)
    b_scaled=pd.DataFrame(scale.transform(b),columns=informative,index=b.index)
    return a,b,a_scaled,b_scaled

def fit_risk(model_name,tr,va,columns,seed,mask_group=None,trees=100):
    prepared=prepare(tr,va,columns,mask_group)
    if prepared is None: return None
    a,b,az,bz=prepared
    if model_name=='cox':
        fit=az.copy()
        fit['duration']=(days.iloc[tr].to_numpy()-99)
        fit['event']=event.iloc[tr].to_numpy()
        m=CoxPHFitter(penalizer=.1,l1_ratio=.5)
        m.fit(fit,duration_col='duration',event_col='event',show_progress=False)
        risk=m.predict_log_partial_hazard(bz).to_numpy().ravel()
    elif model_name=='forest':
        y=Surv.from_arrays(event.iloc[tr].to_numpy().astype(bool),
                           (days.iloc[tr].to_numpy()-99).astype(float))
        m=RandomSurvivalForest(n_estimators=trees,min_samples_leaf=20,
            min_samples_split=40,max_features='sqrt',n_jobs=2,random_state=seed)
        m.fit(a,y); risk=m.predict(b)
    else: raise ValueError(model_name)
    return risk

smoke=os.getenv('NOVARTIS_M02_SMOKE')=='1'
seeds=(42,) if smoke else (42,123,2027)
n_splits=3 if smoke else 5
trees=30 if smoke else 100
models={'cox':list(VIEWS), 'forest':['core','core+ECOG','core+QoL','rich_all']}
rows=[]; fold_indices={}
for seed in seeds:
    splitter=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X,event),1):
        fold_indices[seed,fold]=(tr,va)
        for model_name,views in models.items():
            for view in views:
                columns=[c for c in X if family[c] in VIEWS[view]]
                risk=fit_risk(model_name,tr,va,columns,seed,trees=trees)
                if risk is None: continue
                rows.append({'model':model_name,'view':view,'seed':seed,'fold':fold,
                             'c_index':harrell_c(days.iloc[va],event.iloc[va],risk),
                             'events_valid':int(event.iloc[va].sum())})
results=pd.DataFrame(rows)
display(results.groupby(['model','view'])['c_index'].agg(['mean','std','min','max']).round(4))
paired=results.pivot(index=['model','seed','fold'],columns='view',values='c_index')
delta=paired.sub(paired['core'],axis=0)
display(delta.groupby(level='model').agg(['mean','median']).round(4))
print('Study 1 has no labels; all values above are registry CV only.')
''')

md('''
## 4 · Robustness to missing measurement domains

For a fixed fitted view, mask an entire domain in validation and apply training-fold imputation. Compare its C-index with normal validation on identical patients. This is a *stress test*, not an estimate of the true clinical-trial C-index: study-specific patient selection and outcome relations remain unknown. Masking is performed on held-out data only, after the training fold is fixed.
''')
code('''
stress=[]
view='rich_all'; columns=[c for c in X if family[c] in VIEWS[view]]
for (seed,fold),(tr,va) in fold_indices.items():
    reference=fit_risk('cox',tr,va,columns,seed,trees=trees)
    c_ref=harrell_c(days.iloc[va],event.iloc[va],reference)
    for group in ['ecog','qol','vitals','ecg','recording']:
        perturbed=fit_risk('cox',tr,va,columns,seed,mask_group=group,trees=trees)
        stress.append({'seed':seed,'fold':fold,'masked':group,
                       'c_index':harrell_c(days.iloc[va],event.iloc[va],perturbed),
                       'change_vs_unmasked':harrell_c(days.iloc[va],event.iloc[va],perturbed)-c_ref})
display(pd.DataFrame(stress).groupby('masked')[['c_index','change_vs_unmasked']].agg(['mean','min','max']).round(4))
''')

md('''
## 5 · Decision record

1. Prefer a feature group only if its **paired** gain is stable across seeds, fold event counts are adequate, and missing-block tests do not reveal brittle dependence.
2. Compare Cox and forest on the **same view and folds**. Greater complexity has to earn its place; a single best fold is not a selection criterion.
3. A Kaplan–Meier difference or Cox coefficient is an association. Prior therapy choice, censoring, and visit timing can confound clinical interpretation.
4. Do not tune to the six synthetic test records. Never claim `STUDYTYPE=1` validation; the competition scores it separately with equal weight.
5. Next, freeze the winning feature definitions, rerun a small confirmatory CV, then build a Kaggle submission notebook that reads the hidden test dynamically. Keep outputs out of GitHub.
''')

nb={'cells':cells,'metadata':m01['metadata'],'nbformat':4,'nbformat_minor':5}
path=root/'notebooks/NOVARTIS_M02_RISK_UPDATE_MASTER.ipynb'
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(path,len(cells),'cells')
