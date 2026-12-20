"""Generate M08 compact multi-view survival master notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT=Path(__file__).parent
cells=[]
def md(source):
    cells.append({'cell_type':'markdown','id':f'm08-{len(cells)+1:03d}','metadata':{},
                  'source':dedent(source).strip('\n').splitlines(keepends=True)})
def code(source):
    cells.append({'cell_type':'code','id':f'm08-{len(cells)+1:03d}','execution_count':None,
                  'metadata':{},'outputs':[],
                  'source':dedent(source).strip('\n').splitlines(keepends=True)})

md(r'''
# Novartis M08 — Compact multi-view survival master

M08 is a clean restart after M07 showed that prior-treatment tempo adds signal while the 695-feature trajectory expansion reduces concordance. The notebook never assumes that a larger feature space or a more complex learner is better.

**Primary hypothesis**

> A compact baseline + treatment-tempo + ECOG representation, learned with CatBoost Cox and anchored by the exact M06 Cox reference, will generalize better than M07's broad representation.

**Experimental contract**

- Development seeds choose feature blocks and hyperparameters.
- Confirmation seeds remain untouched until the architecture is frozen.
- Every challenger uses the same patient folds and exact Harrell metric.
- M06 is reproduced inside this notebook before any candidate is promoted.
- Expensive stages are checkpointed and resumable.
- A new architecture becomes primary only when it beats M06 under paired confirmation evidence.

The target is the censored outcome $(T_i,\delta_i)$. Higher prediction means earlier progression. All features are limited to Day 99.
''')

md('''
## 0 · Environment and execution modes

`FAST` checks the complete pipeline with fewer iterations. `FULL` runs development and confirmation. `SMOKE` is reserved for repository tests. If survival imports fail on Python 3.13, install the compatible versions, restart the kernel, and run from the beginning.
''')
code('''
# Setup only; after installation RESTART the kernel.
# %pip install -q --upgrade "scikit-learn>=1.9,<1.10" "scikit-survival>=0.28,<0.29" \
#     "catboost>=1.2" "xgboost>=2.0" "lifelines>=0.30" "seaborn>=0.13"
''')
code('''
from pathlib import Path
from dataclasses import dataclass
import itertools, json, math, os, platform, random, sys, time, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from scipy.stats import ks_2samp

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.linear_model import CoxnetSurvivalAnalysis
from catboost import CatBoostRegressor, CatBoostRanker, Pool
import xgboost as xgb

warnings.filterwarnings('ignore',category=FutureWarning)
pd.set_option('display.max_columns',120); pd.set_option('display.max_rows',120)
sns.set_theme(style='whitegrid',context='notebook')
COLORS=['#183B56','#2F80ED','#27AE60','#F2C94C','#EB5757','#9B51E0']
TABLE_DAYS={'VS':'VSTESTDAY','ECOG':'ECOGDAY','ECG':'ECGDAY','QS1':'QSDAY','QS2':'QSDAY',
            'PriorMED':'PTMEDSTARTDAY','PriorRAD':'RADIOSTARTDAY','PriorSUR':'SURGERYDAY'}

def locate_data():
    options=[os.getenv('NOVARTIS_DATA_DIR'),'/kaggle/input/competitions/novartis-breastcancer',
             '/kaggle/input/novartis-breastcancer','/content/drive/MyDrive/Novartis/data','./data']
    for value in filter(None,options):
        path=Path(value).expanduser()
        if (path/'train.csv').is_file() and (path/'test.csv').is_file() and (path/'train'/'ECOG.csv').is_file(): return path
    raise FileNotFoundError('Set NOVARTIS_DATA_DIR to the folder containing train.csv, test.csv, train/ and test/.')

DATA_ROOT=locate_data()
SMOKE=os.getenv('NOVARTIS_M08_SMOKE')=='1'
FAST=SMOKE or os.getenv('NOVARTIS_M08_FAST')=='1'
RESUME=os.getenv('NOVARTIS_M08_RESUME','1')=='1'
FORCE_FEATURES=os.getenv('NOVARTIS_M08_FORCE_FEATURES','0')=='1'
FORCE_MODELS=os.getenv('NOVARTIS_M08_FORCE_MODELS','0')=='1'
DEV_SEEDS=(107,) if SMOKE else (107,509)
CONFIRM_SEEDS=(811,) if SMOKE else ((811,) if FAST else (811,1601,4093))
N_FOLDS=3 if SMOKE else 5
CAT_ITER=35 if SMOKE else (250 if FAST else 800)
AFT_ITER=35 if SMOKE else (250 if FAST else 500)
PAIR_ITER=35 if SMOKE else (200 if FAST else 400)
PAIR_CAP=3000 if SMOKE else (100000 if FAST else 300000)
BOOTSTRAPS=30 if SMOKE else (300 if FAST else 1500)
OUTPUT_DIR=Path(os.getenv('NOVARTIS_OUTPUT_DIR') or ('/kaggle/working' if Path('/kaggle/working').is_dir() else './outputs'))
CACHE_DIR=OUTPUT_DIR/'m08_cache'; OUTPUT_DIR.mkdir(parents=True,exist_ok=True); CACHE_DIR.mkdir(parents=True,exist_ok=True)
np.random.seed(808); random.seed(808)
print('Data:',DATA_ROOT,'| mode:','SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'))
print('Development:',DEV_SEEDS,'| confirmation:',CONFIRM_SEEDS,'| folds:',N_FOLDS)
print('Resume:',RESUME,'| output:',OUTPUT_DIR,'| Python:',platform.python_version())
''')

md('''
## 1 · Data contract and leakage firewall

Blank prior-treatment dates are legitimate. Nonblank feature dates must be numeric and no later than Day 99. Test size and identifiers are always read dynamically.
''')
code('''
def read_indexed(path,targets=False):
    frame=pd.read_csv(path,dtype={'USUBJID':'string'}).set_index('USUBJID',verify_integrity=True)
    assert frame.index.notna().all() and frame.index.str.fullmatch(r'[0-9a-f]{16}').all(),path
    if targets: assert {'PROGRESS','PROGRESSDAY','STUDYTYPE'}.issubset(frame.columns)
    else: assert not {'PROGRESS','PROGRESSDAY'}.intersection(frame.columns)
    return frame

def parse_day(series,label):
    raw=series.astype('string').str.strip().replace('',pd.NA); value=pd.to_numeric(raw,errors='coerce')
    bad=raw.notna()&value.isna()
    if bad.any(): raise ValueError(f'{label}: nonnumeric values {raw[bad].head(3).tolist()}')
    if value.dropna().gt(99).any(): raise ValueError(f'{label}: date after Day 99')
    return value

train=read_indexed(DATA_ROOT/'train.csv',True); test=read_indexed(DATA_ROOT/'test.csv',False)
event=pd.to_numeric(train.PROGRESS,errors='raise').astype(int)
observed_time=pd.to_numeric(train.PROGRESSDAY,errors='raise').astype(float)
duration=observed_time-99.0
test_study=pd.to_numeric(test.STUDYTYPE,errors='raise').astype(int)
assert event.isin([0,1]).all() and duration.gt(0).all() and train.STUDYTYPE.eq(2).all()
assert test_study.isin([1,2]).all(); PLACEHOLDER=len(test)<=10
for label,frame in [('train',train),('test',test)]:
    for col in [c for c in frame if c.endswith('DAY') and c!='PROGRESSDAY']: parse_day(frame[col],f'{label}.{col}')

def load_tables(split,index):
    out={}; rows=[]
    for name,day_col in TABLE_DAYS.items():
        frame=pd.read_csv(DATA_ROOT/split/f'{name}.csv',dtype={'USUBJID':'string'})
        assert {'USUBJID',day_col}.issubset(frame.columns) and frame.USUBJID.isin(index).all()
        day=parse_day(frame[day_col],f'{split}/{name}.{day_col}')
        for col in [c for c in frame if c.endswith('DAY') and c!=day_col]: parse_day(frame[col],f'{split}/{name}.{col}')
        out[name]=frame; visits=frame.groupby('USUBJID')[day_col].nunique()
        rows.append({'split':split,'table':name,'rows':len(frame),'patients':frame.USUBJID.nunique(),
                     'coverage_%':100*frame.USUBJID.nunique()/max(len(index),1),'patients_2plus_days':int((visits>=2).sum()),
                     'missing_primary_day':int(day.isna().sum()),'day_min':day.min(),'day_max':day.max()})
    return out,rows

train_tables,audit_a=load_tables('train',train.index); test_tables,audit_b=load_tables('test',test.index)
table_audit=pd.DataFrame(audit_a+audit_b)
print(f'Train {len(train):,} | events {event.sum():,} | censored {(1-event).sum():,}')
print('Test',len(test),'| study',test_study.value_counts().sort_index().to_dict(),'| placeholder',PLACEHOLDER)
display(table_audit.pivot(index='table',columns='split',values=['rows','patients','coverage_%']).round(1))
''')
code('''
# Learnability is assessed from labeled training, never from placeholder prevalence.
base_train=train.drop(columns=['PROGRESS','PROGRESSDAY'])
assert set(base_train.columns).issubset(test.columns)
unlearnable=[]
for col in base_train.columns.intersection(test.columns):
    if col=='STUDYTYPE': continue
    tr=pd.to_numeric(base_train[col],errors='coerce'); te=pd.to_numeric(test[col],errors='coerce')
    if tr.nunique(dropna=False)<=1 and te.nunique(dropna=False)>1: unlearnable.append(col)
print('Train-constant/test-active aliases:',len(unlearnable))
if unlearnable: display(pd.DataFrame({'excluded_alias':unlearnable}).head(100))
''')

md('''
## 2 · Exact M06 reference feature factory

The reference is reconstructed independently of the new compact features. In a full competition run its panel must contain 74 features; otherwise the notebook stops rather than comparing against a moving baseline.
''')
code('''
def num(series): return pd.to_numeric(series,errors='coerce').replace([np.inf,-np.inf],np.nan)

def m06_base_features(patient,tables):
    index=patient.index; out={}; family={}
    def add(name,value,group): out[name]=value.reindex(index) if isinstance(value,pd.Series) else pd.Series(value,index=index); family[name]=group
    baseline=['AGEGROUP','MENOSTAT','STAGEINIT','STAGEBSL','META','LOC','HISTGRAD','MHCOUNT','SAECOUNT','CTCCOUNT','CMCOUNT','AEACNRIB']
    baseline += [f'METALOC{i}' for i in range(1,7)]+[f'RECSTATUS{i}' for i in range(1,4)]+[f'THERAPY{i}' for i in range(1,5)]
    for col in baseline:
        if col in patient:
            value=num(patient[col]); value=value.replace(99,np.nan) if col=='HISTGRAD' else value
            add(col,value,'coded' if col in {'MHCOUNT','SAECOUNT','CTCCOUNT','CMCOUNT'} else 'clinical')
    sites=[f'METALOC{i}' for i in range(1,7) if f'METALOC{i}' in out]
    if sites: add('metastatic_site_count',pd.concat([out[c] for c in sites],axis=1).sum(axis=1,min_count=1),'clinical')
    if {'STAGEINIT','STAGEBSL'}.issubset(out): add('stage_delta',out['STAGEBSL']-out['STAGEINIT'],'clinical')
    if 'STAGEINITDAY' in patient: add('days_since_initial_stage',-num(patient.STAGEINITDAY),'clinical')

    med=tables['PriorMED'].copy()
    if len(med):
        g=med.groupby('USUBJID'); add('prior_med_courses',g.size(),'prior')
        if 'PTMEDNAM' in med: add('prior_med_classes',g.PTMEDNAM.nunique(),'prior')
        for col,key in [('PTMEDSTARTDAY','prior_med_latest_start'),('PTMEDENDDAY','prior_med_latest_known_end'),('PTMEDBRESP','prior_med_worst_recorded_response')]:
            if col in med:
                v=num(med[col]); add(key,v.groupby(med.USUBJID).max(),'prior')
        if 'PTMEDREAS' in med:
            v=num(med.PTMEDREAS); add('prior_med_known_progression_stop',v.eq(1).where(v.notna()).groupby(med.USUBJID).max(),'prior')
        if {'PTMEDSTARTDAY','PTMEDENDDAY'}.issubset(med):
            v=num(med.PTMEDENDDAY)-num(med.PTMEDSTARTDAY); add('prior_med_longest_known_duration',v.groupby(med.USUBJID).max(),'prior')
    rad=tables['PriorRAD'].copy()
    if len(rad):
        g=rad.groupby('USUBJID'); add('prior_rad_courses',g.size(),'prior')
        if 'RADIOSTARTDAY' in rad: add('prior_rad_latest_start',num(rad.RADIOSTARTDAY).groupby(rad.USUBJID).max(),'prior')
        if 'RADIOLOC' in rad:
            add('prior_rad_distinct_sites',g.RADIOLOC.nunique(),'prior')
            for i in range(1,7): add(f'prior_rad_site_{i}',rad.RADIOLOC.eq(i).groupby(rad.USUBJID).max().astype(float),'prior')
    sur=tables['PriorSUR'].copy()
    if len(sur):
        g=sur.groupby('USUBJID'); add('prior_surgery_count',g.size(),'prior')
        if 'SURGERYDAY' in sur: add('prior_surgery_latest',num(sur.SURGERYDAY).groupby(sur.USUBJID).max(),'prior')
        if 'SURGERYRESIDIS' in sur:
            v=num(sur.SURGERYRESIDIS); add('prior_surgery_known_residual',v.eq(1).where(v.isin([0,1])).groupby(sur.USUBJID).max(),'prior')

    measurements={'ECOG':['ECOG'],'VS':['WEIGHT','HEIGHT','HRTRATE','DIABP','SYSBP'],
                  'ECG':['QTCFTIME','QTINTERCAT','QRSINTERV','PRINTERV'],
                  'QS1':['SCORE1','SCORE2','SCORE3'],'QS2':['SCORE4','SCORE5']}
    for table,columns in measurements.items():
        frame=tables[table].copy(); day_col=TABLE_DAYS[table]
        if frame.empty: continue
        frame[day_col]=num(frame[day_col]); g=frame.groupby('USUBJID')
        add(f'{table}_observed',pd.Series(1.,index=g.size().index),'recording'); add(f'{table}_distinct_days',g[day_col].nunique(),'recording'); add(f'{table}_last_day',g[day_col].max(),'recording')
        for col in columns:
            if col not in frame: continue
            sub=frame[['USUBJID',day_col,col]].copy(); sub[col]=num(sub[col])
            daily=(sub.groupby(['USUBJID',day_col],as_index=False)[col].agg('max' if col=='ECOG' else 'median').sort_values(['USUBJID',day_col]))
            valid=daily.dropna(subset=[col])
            if valid.empty: continue
            whole=valid.groupby('USUBJID')[col]; base=valid.loc[valid[day_col]<=0].groupby('USUBJID')[col].last(); post=valid.loc[valid[day_col]>0].groupby('USUBJID')[col].last()
            add(f'{table}_{col}_baseline',base,'trajectory'); add(f'{table}_{col}_latest',whole.last(),'trajectory'); add(f'{table}_{col}_postbaseline',post,'trajectory'); add(f'{table}_{col}_delta',post-base,'trajectory')
            if col!='HEIGHT':
                adverse='min' if col in {'SCORE1','SCORE2','SCORE5','WEIGHT'} else 'max'; add(f'{table}_{col}_extreme',whole.agg(adverse),'trajectory')
        if table=='VS' and {'VS_WEIGHT_baseline','VS_WEIGHT_postbaseline'}.issubset(out): add('VS_weight_pct_change',100*(out['VS_WEIGHT_postbaseline']/out['VS_WEIGHT_baseline']-1),'trajectory')
    for prefix,count in [('SAESOC_','SAECOUNT'),('CTCSOC_','CTCCOUNT'),('MHSOC_','MHCOUNT'),('CMATC_','CMCOUNT')]:
        columns=[c for c in patient if c.startswith(prefix)]
        if not columns: continue
        block=patient[columns].apply(pd.to_numeric,errors='coerce'); add(prefix+'n_groups',(block.fillna(0)>0).sum(axis=1),'coded'); add(prefix+'coded_total',block.sum(axis=1,min_count=1),'coded')
        if count in patient: add(prefix+'positive_uncoded',((num(patient[count])>0)&block.isna().all(axis=1)).astype(float),'coded')
    return pd.DataFrame(out,index=index).apply(pd.to_numeric,errors='coerce'),family
''')
code('''
def m06_advanced(tables,index):
    out={}; family={}; specs={'ECOG':{'ECOG':1},'VS':{'WEIGHT':-1,'HRTRATE':1,'DIABP':1,'SYSBP':1},'ECG':{'QTCFTIME':1,'QTINTERCAT':1},'QS1':{'SCORE1':-1,'SCORE2':-1,'SCORE3':1},'QS2':{'SCORE4':1,'SCORE5':-1}}
    fmap={'ECOG':'ecog','VS':'vitals','ECG':'ecg','QS1':'qol','QS2':'qol'}
    for table,columns in specs.items():
        frame=tables[table].copy(); day_col=TABLE_DAYS[table]; frame[day_col]=num(frame[day_col]); frame=frame.dropna(subset=[day_col])
        for col,direction in columns.items():
            if col not in frame: continue
            sub=frame[['USUBJID',day_col,col]].copy(); sub[col]=num(sub[col]); sub=(sub.dropna(subset=[col]).groupby(['USUBJID',day_col],as_index=False)[col].median().sort_values(['USUBJID',day_col]))
            base=sub.loc[sub[day_col]<=0].groupby('USUBJID')[col].last(); post=sub.loc[sub[day_col]>0]; first=post.groupby('USUBJID')[col].first(); last=post.groupby('USUBJID')[col].last(); whole=sub.groupby('USUBJID')[col]
            values={f'{table}_{col}_first_post':first,f'{table}_{col}_variability':whole.std(),f'{table}_{col}_range':whole.max()-whole.min(),f'{table}_{col}_risk_delta_first':direction*(first-base),f'{table}_{col}_risk_delta_last':direction*(last-base)}
            slopes={}
            for uid,g in sub.groupby('USUBJID',sort=False):
                if g[day_col].nunique()>=2:
                    x=g[day_col].to_numpy(float); y=g[col].to_numpy(float); slopes[uid]=np.polyfit(x-x.mean(),y,1)[0]*30*direction
            values[f'{table}_{col}_risk_slope_30d']=pd.Series(slopes,dtype=float)
            for key,value in values.items(): out[key]=value.reindex(index); family[key]=fmap[table]
    return pd.DataFrame(out,index=index),family

def m06_ecog_transitions(frame,index):
    sub=frame[['USUBJID','ECOGDAY','ECOG']].copy(); sub.ECOGDAY=num(sub.ECOGDAY); sub.ECOG=num(sub.ECOG)
    sub=(sub.dropna().groupby(['USUBJID','ECOGDAY'],as_index=False).ECOG.max().sort_values(['USUBJID','ECOGDAY'])); rows={}
    for uid,g in sub.groupby('USUBJID',sort=False):
        day=g.ECOGDAY.to_numpy(float); value=g.ECOG.to_numpy(float); delta=np.diff(value); span=max(float(day.max()-day.min()),1.); worse=np.where(delta>0)[0]
        rows[uid]={'ECOG_transition_available':float(len(value)>=2),'ECOG_ever_worsen':float((delta>0).any()),'ECOG_worsen_rate_30d':float((delta>0).sum()*30/span) if len(delta) else np.nan,'ECOG_first_worsen_day':float(day[worse[0]+1]) if len(worse) else np.nan}
    return pd.DataFrame.from_dict(rows,orient='index').reindex(index)

def m06_matrix(patient,tables):
    base,family=m06_base_features(patient,tables); base=base.drop(columns=[c for c in base if c.startswith(('ECG_QRSINTERV','ECG_PRINTERV'))])
    advanced,af=m06_advanced(tables,patient.index); X=base.join(advanced[[c for c in advanced if c not in base]],how='left'); family.update({c:g for c,g in af.items() if c in X})
    def add(name,value,group): X[name]=num(value); family[name]=group
    recency={'prior_med_start':'prior_med_latest_start','prior_med_end':'prior_med_latest_known_end','prior_rad_start':'prior_rad_latest_start','prior_surgery':'prior_surgery_latest'}
    for prefix,source in recency.items():
        if source not in X: continue
        raw=X[source]; days=(-raw).clip(lower=0); add(f'{prefix}_known',raw.notna().astype(float),'prior_engineered'); add(f'{prefix}_days_ago',days,'prior_engineered'); add(f'{prefix}_log_days_ago',np.log1p(days),'prior_engineered')
        for label,lo,hi in [('0_365',0,365),('366_1095',365,1095),('1096_3000',1095,3000),('gt_3000',3000,np.inf)]:
            lower=days.ge(lo) if lo==0 else days.gt(lo); add(f'{prefix}_bin_{label}',(lower&days.le(hi)).where(raw.notna()).astype(float),'prior_engineered')
    for name,source in [('has_prior_med','prior_med_courses'),('has_prior_rad','prior_rad_courses'),('has_prior_surgery','prior_surgery_count')]:
        if source in X: add(name,X[source].notna().astype(float),'prior_engineered')
    transitions=m06_ecog_transitions(tables['ECOG'],patient.index)
    for col in transitions: add(col,transitions[col],'ecog_markov')
    delta=X.get('ECOG_ECOG_risk_delta_last',pd.Series(np.nan,index=X.index)); add('ECOG_valid_worsening',delta.gt(0).where(delta.notna()).astype(float),'ecog_markov')
    return X.replace([np.inf,-np.inf],np.nan),family,recency
''')
code('''
M06_train,m06_family,m06_recency=m06_matrix(train,train_tables); M06_test,_,_=m06_matrix(test,test_tables); M06_test=M06_test.reindex(columns=M06_train.columns)
def usable(frame,columns): return list(dict.fromkeys(c for c in columns if c in frame and frame[c].nunique(dropna=True)>1))
raw_core=usable(M06_train,[c for c in M06_train if m06_family.get(c) in {'clinical','prior'}]); raw_dates=list(m06_recency.values()); core=[c for c in raw_core if c not in raw_dates]
known=usable(M06_train,[c for c in M06_train if m06_family.get(c)=='prior_engineered' and c.endswith('_known')]); presence=usable(M06_train,['has_prior_med','has_prior_rad','has_prior_surgery'])
log_recency=usable(M06_train,[c for c in M06_train if m06_family.get(c)=='prior_engineered' and c.endswith('_log_days_ago')]); bins=usable(M06_train,[c for c in M06_train if m06_family.get(c)=='prior_engineered' and '_bin_' in c]); daysago=usable(M06_train,[c for c in M06_train if m06_family.get(c)=='prior_engineered' and c.endswith('_days_ago') and not c.endswith('_log_days_ago')])
hybrid=usable(M06_train,core+known+presence+log_recency+bins+daysago); ecog=usable(M06_train,['ECOG_ECOG_baseline','ECOG_ECOG_latest','ECOG_valid_worsening','ECOG_ECOG_extreme'])
M06_COLUMNS=usable(M06_train,hybrid+ecog+['ECOG_worsen_rate_30d'])
print('M06 reference matrix:',M06_train.shape,'| panel:',len(M06_COLUMNS))
if not SMOKE: assert len(M06_COLUMNS)==74,'M06 feature contract changed; stop before comparison.'
''')

md('''
## 3 · Compact M08 feature factory

Categorical identities remain categorical for CatBoost and are one-hot encoded for Cox. No arbitrary pattern code is treated as a continuous measurement. The factory intentionally limits each longitudinal variable to clinically interpretable summaries.
''')
code('''
def cat_string(frame,columns):
    return frame[columns].fillna('__MISSING__').astype('string').agg('|'.join,axis=1)

def compact_baseline(patient):
    X=pd.DataFrame(index=patient.index); family={}; categorical=[]
    numeric=['AGEGROUP','STAGEINIT','STAGEBSL','STAGEINITDAY','META','LOC','HISTGRAD','SAECOUNT','CTCCOUNT','MHCOUNT','CMCOUNT']
    numeric += [f'METALOC{i}' for i in range(1,7)]+[f'RECSTATUS{i}' for i in range(1,4)]+[f'THERAPY{i}' for i in range(1,5)]
    for col in numeric:
        if col in patient and col not in unlearnable: X[col]=num(patient[col]); family[col]='baseline'
    for col in ['ETHNIC','MENOSTAT','AEACNRIB']:
        if col in patient and col not in unlearnable:
            X[col]=patient[col].astype('string').fillna('__MISSING__'); family[col]='baseline'; categorical.append(col)
    if 'HISTGRAD' in X: X['histgrad_unknown']=X.HISTGRAD.eq(99).astype(float); X['HISTGRAD']=X.HISTGRAD.replace(99,np.nan); family['histgrad_unknown']='baseline'
    if {'STAGEINIT','STAGEBSL'}.issubset(X):
        X['stage_delta']=X.STAGEBSL-X.STAGEINIT; X['de_novo_stage4_proxy']=X.STAGEINIT.eq(8).astype(float); X['baseline_stage4']=X.STAGEBSL.eq(8).astype(float)
        family.update({c:'baseline' for c in ['stage_delta','de_novo_stage4_proxy','baseline_stage4']})
    if 'STAGEINITDAY' in X:
        X['diagnosis_to_baseline_days']=(-X.STAGEINITDAY).clip(lower=0); X['log_diagnosis_to_baseline']=np.log1p(X.diagnosis_to_baseline_days)
        family.update({'diagnosis_to_baseline_days':'baseline','log_diagnosis_to_baseline':'baseline'})
    sites=[c for c in [f'METALOC{i}' for i in range(1,7)] if c in X]
    if sites:
        X['metastatic_site_count']=X[sites].sum(axis=1,min_count=1); X['metastatic_pattern']=cat_string(X,sites); family.update({'metastatic_site_count':'baseline','metastatic_pattern':'baseline'}); categorical.append('metastatic_pattern')
    receptors=[c for c in [f'RECSTATUS{i}' for i in range(1,4)] if c in X]
    if receptors:
        X['receptor_positive_count']=X[receptors].sum(axis=1,min_count=1); X['receptor_pattern']=cat_string(X,receptors); family.update({'receptor_positive_count':'baseline','receptor_pattern':'baseline'}); categorical.append('receptor_pattern')
    return X,family,categorical

def compact_prior(tables,index):
    X=pd.DataFrame(index=index); family={}; categorical=[]
    def add(name,value): X[name]=value.reindex(index) if isinstance(value,pd.Series) else pd.Series(value,index=index); family[name]='prior'
    med=tables['PriorMED'].copy()
    if len(med):
        for col in [c for c in med if c!='USUBJID']: med[col]=num(med[col])
        g=med.groupby('USUBJID'); add('prior_med_courses',g.size())
        if 'PTMEDNAM' in med:
            add('prior_med_class_count',g.PTMEDNAM.nunique())
            for cls in range(1,7): add(f'prior_class_{cls}_count',med.PTMEDNAM.eq(cls).groupby(med.USUBJID).sum())
            last=(med.sort_values(['USUBJID','PTMEDSTARTDAY']).groupby('USUBJID').PTMEDNAM.last().astype('Int64').astype('string'))
            dominant=(med.groupby(['USUBJID','PTMEDNAM']).size().rename('n').reset_index().sort_values(['USUBJID','n','PTMEDNAM']).groupby('USUBJID').PTMEDNAM.last().astype('Int64').astype('string'))
            add('prior_last_class',last); add('prior_dominant_class',dominant); categorical += ['prior_last_class','prior_dominant_class']
        start=med.get('PTMEDSTARTDAY',pd.Series(np.nan,index=med.index)); end=med.get('PTMEDENDDAY',pd.Series(np.nan,index=med.index))
        earliest=start.groupby(med.USUBJID).min(); latest=start.groupby(med.USUBJID).max(); add('prior_earliest_start_recency',(-earliest).clip(lower=0)); add('prior_latest_start_recency',(-latest).clip(lower=0))
        for window in [365,730,1095]: add(f'prior_starts_last_{window}d',start.between(-window,0,inclusive='both').groupby(med.USUBJID).sum())
        known_duration=(end-start).where(end.ge(start)); add('prior_total_known_duration',known_duration.groupby(med.USUBJID).sum(min_count=1)); add('prior_longest_known_duration',known_duration.groupby(med.USUBJID).max())
        last_complete=end.where(end.le(0)).groupby(med.USUBJID).max(); add('treatment_free_interval',(-last_complete).clip(lower=0)); add('prior_ongoing_or_masked',end.isna().groupby(med.USUBJID).sum())
        span=(-earliest).clip(lower=90)/365.25; add('prior_courses_per_year',g.size()/span)
        if 'PTMEDBRESP' in med: add('prior_any_recorded_pd',med.PTMEDBRESP.eq(4).where(med.PTMEDBRESP.notna()).groupby(med.USUBJID).max())
        if 'PTMEDREAS' in med: add('prior_any_progression_stop',med.PTMEDREAS.eq(1).where(med.PTMEDREAS.notna()).groupby(med.USUBJID).max())
    rad=tables['PriorRAD'].copy()
    if len(rad):
        for col in [c for c in rad if c!='USUBJID']: rad[col]=num(rad[col])
        g=rad.groupby('USUBJID'); add('prior_rad_courses',g.size())
        if 'RADIOSTARTDAY' in rad: add('prior_rad_recency',(-g.RADIOSTARTDAY.max()).clip(lower=0))
        if 'RADIOENDDAY' in rad: add('prior_rad_end_recency',(-g.RADIOENDDAY.max()).clip(lower=0))
        if 'RADIOLOC' in rad: add('prior_rad_distinct_sites',g.RADIOLOC.nunique())
    sur=tables['PriorSUR'].copy()
    if len(sur):
        for col in [c for c in sur if c!='USUBJID']: sur[col]=num(sur[col])
        g=sur.groupby('USUBJID'); add('prior_surgery_count',g.size())
        if 'SURGERYDAY' in sur: add('prior_surgery_recency',(-g.SURGERYDAY.max()).clip(lower=0))
        if 'SURGERYRESIDIS' in sur:
            add('prior_surgery_any_residual',sur.SURGERYRESIDIS.eq(1).where(sur.SURGERYRESIDIS.isin([0,1])).groupby(sur.USUBJID).max()); add('prior_surgery_unknown_residual',sur.SURGERYRESIDIS.isin([98,99]).groupby(sur.USUBJID).max().astype(float))
    for col in categorical:
        X[col]=X[col].astype('string').fillna('__MISSING__')
    for source,flag in [('prior_med_courses','has_prior_med'),('prior_rad_courses','has_prior_rad'),('prior_surgery_count','has_prior_surgery')]:
        if source in X: X[flag]=X[source].notna().astype(float); family[flag]='prior'
    return X,family,categorical
''')
code('''
def daily_table(frame,day_col,value_col,method='median'):
    sub=frame[['USUBJID',day_col,value_col]].copy(); sub[day_col]=num(sub[day_col]); sub[value_col]=num(sub[value_col])
    return (sub.dropna().groupby(['USUBJID',day_col],as_index=False)[value_col].agg(method).sort_values(['USUBJID',day_col]))

def compact_longitudinal(tables,index):
    X=pd.DataFrame(index=index); family={}
    def add(name,value,group): X[name]=value.reindex(index); family[name]=group
    # ECOG: ordinal state and persistence only.
    daily=daily_table(tables['ECOG'],'ECOGDAY','ECOG','max')
    if len(daily):
        base=daily.loc[daily.ECOGDAY<=0].groupby('USUBJID').ECOG.last(); post=daily.loc[daily.ECOGDAY>0]; last=post.groupby('USUBJID').ECOG.last(); whole=daily.groupby('USUBJID').ECOG
        add('ecog_baseline',base,'ecog'); add('ecog_last',whole.last(),'ecog'); add('ecog_max',whole.max(),'ecog'); add('ecog_delta',last-base,'ecog')
        rows={}
        for uid,g in daily.groupby('USUBJID'):
            d=g.ECOGDAY.to_numpy(float); v=g.ECOG.to_numpy(float); b=base.get(uid,np.nan); follow=v[d>0]; delta=np.diff(v)
            rows[uid]={'ecog_followup_available':float(len(follow)>0),'ecog_any_worsening':float((follow>b).any()) if len(follow) and np.isfinite(b) else np.nan,
                       'ecog_persistent_deterioration':float(len(follow)>=2 and np.all(follow[-2:]>=b+1)) if np.isfinite(b) else np.nan,
                       'ecog_adverse_transitions':float((delta>0).sum()) if len(delta) else np.nan,'ecog_recovery_transitions':float((delta<0).sum()) if len(delta) else np.nan}
        r=pd.DataFrame.from_dict(rows,orient='index')
        for col in r: add(col,r[col],'ecog')
    # QoL: baseline, last adverse delta, persistent clinically meaningful deterioration.
    specs={'QS1':{'SCORE1':-1,'SCORE2':-1,'SCORE3':1},'QS2':{'SCORE4':1,'SCORE5':-1}}
    for table,columns in specs.items():
        frame=tables[table]; day_col='QSDAY'
        for col,direction in columns.items():
            if col not in frame: continue
            daily=daily_table(frame,day_col,col); base=daily.loc[daily[day_col]<=0].groupby('USUBJID')[col].last(); post=daily.loc[daily[day_col]>0]; last=post.groupby('USUBJID')[col].last()
            add(f'{table}_{col}_baseline',base,'qol'); add(f'{table}_{col}_last',daily.groupby('USUBJID')[col].last(),'qol'); add(f'{table}_{col}_risk_delta',direction*(last-base),'qol')
            rows={}
            for uid,g in daily.groupby('USUBJID'):
                b=base.get(uid,np.nan); follow=g.loc[g[day_col]>0,col].to_numpy(float); adverse=direction*(follow-b) if np.isfinite(b) else np.array([])
                rows[uid]={'followup':float(len(follow)>0),'persistent':float(len(adverse)>=2 and np.all(adverse[-2:]>=10)) if np.isfinite(b) else np.nan}
            r=pd.DataFrame.from_dict(rows,orient='index'); add(f'{table}_{col}_followup',r.followup,'qol'); add(f'{table}_{col}_persistent10',r.persistent,'qol')
    # Weight and selected vitals.
    vs=tables['VS']; weight=daily_table(vs,'VSTESTDAY','WEIGHT')
    if len(weight):
        base=weight.loc[weight.VSTESTDAY<=0].groupby('USUBJID').WEIGHT.last(); last=weight.groupby('USUBJID').WEIGHT.last(); minimum=weight.groupby('USUBJID').WEIGHT.min()
        add('weight_baseline',base,'vitals'); add('weight_last',last,'vitals'); add('weight_loss_pct',100*(base-minimum)/base,'vitals'); add('weight_followup',weight.loc[weight.VSTESTDAY>0].groupby('USUBJID').size().gt(0).astype(float),'vitals')
    height=daily_table(vs,'VSTESTDAY','HEIGHT') if 'HEIGHT' in vs else pd.DataFrame()
    if len(height) and 'weight_baseline' in X:
        h=height.groupby('USUBJID').HEIGHT.median(); add('bmi_baseline',X.weight_baseline/(h/100)**2,'vitals')
    for col in ['SYSBP','HRTRATE']:
        if col not in vs: continue
        d=daily_table(vs,'VSTESTDAY',col); g=d.groupby('USUBJID')[col]
        add(f'{col.lower()}_mean',g.mean(),'vitals'); add(f'{col.lower()}_last',g.last(),'vitals'); add(f'{col.lower()}_extreme',g.min() if col=='SYSBP' else g.max(),'vitals')
    return X.replace([np.inf,-np.inf],np.nan),family,[]
''')
code('''
CODE_FAMILIES={'SAESOC_':'SAECOUNT','SAEHLG_':'SAECOUNT','CTCSOC_':'CTCCOUNT','CTCHLG_':'CTCCOUNT','MHSOC_':'MHCOUNT','MHHLG_':'MHCOUNT','CMATC_':'CMCOUNT'}
def compact_coded(patient):
    X=pd.DataFrame(index=patient.index); family={}
    for prefix,total_col in CODE_FAMILIES.items():
        cols=[c for c in patient if c.startswith(prefix)]
        if not cols: continue
        block=patient[cols].apply(pd.to_numeric,errors='coerce'); total=num(patient[total_col]) if total_col in patient else pd.Series(np.nan,index=patient.index)
        block.loc[total.eq(0)]=block.loc[total.eq(0)].fillna(0); values=block.fillna(0).clip(lower=0).to_numpy(float); sums=values.sum(axis=1); p=np.divide(values,sums[:,None],out=np.zeros_like(values),where=sums[:,None]>0); terms=np.zeros_like(p); mask=p>0; terms[mask]=p[mask]*np.log(p[mask])
        for name,value in {f'{prefix}nonzero':(values>0).sum(axis=1),f'{prefix}coded_total':block.sum(axis=1,min_count=1),f'{prefix}dominant_share':np.divide(values.max(axis=1),sums,out=np.full(len(sums),np.nan),where=sums>0),f'{prefix}entropy':np.where(sums>0,-terms.sum(axis=1),np.nan),f'{prefix}positive_uncoded':((total>0)&block.isna().all(axis=1)).astype(float)}.items():
            X[name]=value; family[name]='coded'
    return X,family,[]

def compact_matrix(patient,tables):
    pieces=[]; families={}; categorical=[]
    for fn,args in [(compact_baseline,(patient,)),(compact_prior,(tables,patient.index)),(compact_longitudinal,(tables,patient.index)),(compact_coded,(patient,))]:
        frame,fam,cat=fn(*args); pieces.append(frame); families.update(fam); categorical.extend(cat)
    X=pd.concat(pieces,axis=1); assert not X.columns.duplicated().any()
    categorical=list(dict.fromkeys(c for c in categorical if c in X))
    for col in X:
        if col not in categorical: X[col]=num(X[col])
    return X,families,categorical

feature_cache=CACHE_DIR/'compact_features.joblib'
if RESUME and feature_cache.is_file() and not FORCE_FEATURES:
    payload=joblib.load(feature_cache); X_train=payload['X_train']; X_test=payload['X_test']; feature_family=payload['family']; CATEGORICAL=payload['categorical']; print('Loaded feature checkpoint')
else:
    X_train,feature_family,CATEGORICAL=compact_matrix(train,train_tables); X_test,_,_=compact_matrix(test,test_tables); X_test=X_test.reindex(columns=X_train.columns)
    joblib.dump({'X_train':X_train,'X_test':X_test,'family':feature_family,'categorical':CATEGORICAL},feature_cache,compress=3)
assert X_train.index.equals(train.index) and X_test.index.equals(test.index)
inventory=pd.DataFrame({'feature':X_train.columns,'family':[feature_family.get(c,'unknown') for c in X_train],
                        'categorical':[c in CATEGORICAL for c in X_train],'coverage_%':[100*X_train[c].notna().mean() for c in X_train],
                        'unique':[X_train[c].nunique(dropna=True) for c in X_train]})
print('Compact matrix:',X_train.shape,'| categorical:',CATEGORICAL)
display(inventory.groupby('family').agg(features=('feature','size'),median_coverage=('coverage_%','median')).round(1))
''')

md('''
## 4 · Fixed panels, folds and metrics

Panel screening is intentionally low-dimensional. Development and confirmation folds are generated from fixed seed lists and saved. Fold C-index is primary; pooled OOF uses percentiles referenced to the fitted training-risk distribution rather than the validation fold itself.
''')
code('''
def cols(group): return [c for c in X_train if feature_family.get(c)==group and (c in CATEGORICAL or X_train[c].nunique(dropna=True)>1)]
BASE_COLS=cols('baseline'); PRIOR_COLS=cols('prior'); ECOG_COLS=cols('ecog'); QOL_COLS=cols('qol'); VITAL_COLS=cols('vitals'); CODED_COLS=cols('coded')
INITIAL_PANELS={
    'P1_BASE':BASE_COLS,
    'P2_TEMPO':list(dict.fromkeys(BASE_COLS+PRIOR_COLS)),
    'P3_ECOG':list(dict.fromkeys(BASE_COLS+PRIOR_COLS+ECOG_COLS)),
}
display(pd.DataFrame([{'panel':k,'features':len(v),'categorical':len(set(v)&set(CATEGORICAL))} for k,v in INITIAL_PANELS.items()]))

def harrell_c(t,e,r):
    t=np.asarray(t,float); e=np.asarray(e,bool); r=np.asarray(r,float); keep=np.isfinite(t)&np.isfinite(r)
    if keep.sum()<3 or e[keep].sum()==0:return np.nan
    return float(concordance_index_censored(e[keep],t[keep],r[keep])[0])

def training_percentile(train_risk,other_risk):
    ref=np.sort(np.asarray(train_risk,float)); value=np.asarray(other_risk,float)
    return np.searchsorted(ref,value,side='right')/max(len(ref),1)

def rank_study(values,study):
    f=pd.DataFrame({'risk':np.asarray(values,float),'study':np.asarray(study)})
    return f.groupby('study').risk.rank(method='average',pct=True).to_numpy()

time_bin=pd.qcut(duration.rank(method='first'),4,labels=False); strata=event.astype(str)+'_'+time_bin.astype(str)
fold_plan={}; balance=[]
for phase,seeds in [('development',DEV_SEEDS),('confirmation',CONFIRM_SEEDS)]:
    for seed in seeds:
        split=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(split.split(X_train,strata),1):
            fold_plan[phase,seed,fold]=(tr,va); balance.append({'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),'median_time':duration.iloc[va].median()})
pd.DataFrame(balance).to_csv(CACHE_DIR/'fold_balance.csv',index=False)
display(pd.DataFrame(balance).groupby(['phase','seed']).agg(events_min=('events','min'),events_max=('events','max'),time_min=('median_time','min'),time_max=('median_time','max')).round(1))
''')
code('''
@dataclass
class Design:
    columns:list; numeric:list; categorical:list; lower:pd.Series; upper:pd.Series
    imputer:object; scaler:object; encoder:object; names:list

def fit_design(frame,columns):
    numeric=[c for c in columns if c not in CATEGORICAL]; categorical=[c for c in columns if c in CATEGORICAL]
    raw=frame[columns]; lower=raw[numeric].quantile(.005); upper=raw[numeric].quantile(.995)
    xnum=raw[numeric].clip(lower=lower,upper=upper,axis=1); imputer=SimpleImputer(strategy='median',add_indicator=False); znum=imputer.fit_transform(xnum); scaler=StandardScaler(); znum=scaler.fit_transform(znum)
    if categorical:
        xcat=raw[categorical].fillna('__MISSING__').astype(str); encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False,min_frequency=5); zcat=encoder.fit_transform(xcat); cat_names=list(encoder.get_feature_names_out(categorical))
    else: encoder=None; zcat=np.empty((len(raw),0)); cat_names=[]
    z=np.hstack([znum,zcat]); names=numeric+cat_names
    return Design(columns,numeric,categorical,lower,upper,imputer,scaler,encoder,names),z

def apply_design(state,frame):
    raw=frame[state.columns]; xnum=raw[state.numeric].clip(lower=state.lower,upper=state.upper,axis=1); znum=state.scaler.transform(state.imputer.transform(xnum))
    zcat=state.encoder.transform(raw[state.categorical].fillna('__MISSING__').astype(str)) if state.encoder is not None else np.empty((len(raw),0))
    return np.hstack([znum,zcat])

def cat_frame(frame,columns,reference=None):
    out=frame[columns].copy(); cats=[c for c in columns if c in CATEGORICAL]
    for col in cats: out[col]=out[col].fillna('__MISSING__').astype(str)
    numeric=[c for c in columns if c not in cats]
    if reference is None:
        lower=out[numeric].quantile(.005); upper=out[numeric].quantile(.995); reference=(lower,upper)
    lower,upper=reference; out[numeric]=out[numeric].clip(lower=lower,upper=upper,axis=1)
    return out,cats,reference
''')

md('''
## 5 · Model primitives

All functions return training, validation and test risk so validation/test scores can be mapped to the training distribution. CatBoost receives real categorical columns. The AFT model uses post-landmark duration. PairLogit supports both official equal pair weighting and the M07 balanced variant.
''')
code('''
def fit_cox_model(train_frame,test_frame,columns,tr,va,alpha=.10,l1_ratio=.10):
    state,ztr=fit_design(train_frame.iloc[tr],columns); zva=apply_design(state,train_frame.iloc[va]); zte=apply_design(state,test_frame)
    y=Surv.from_arrays(event.iloc[tr].astype(bool),duration.iloc[tr].to_numpy(float)); model=CoxnetSurvivalAnalysis(l1_ratio=l1_ratio,alphas=[alpha],max_iter=100000,tol=1e-7).fit(ztr,y)
    coef=np.asarray(model.coef_).reshape(-1); importance={name:float(coef[i]) for i,name in enumerate(state.names) if i<len(coef)}
    return model.predict(ztr),model.predict(zva),model.predict(zte),importance

def fit_m06_cox(tr,va,alpha=.10,l1_ratio=.10):
    cols=[c for c in M06_COLUMNS if M06_train.iloc[tr][c].notna().any() and M06_train.iloc[tr][c].nunique(dropna=True)>1]
    a=M06_train.iloc[tr][cols]; b=M06_train.iloc[va][cols]; q=M06_test[cols]; imp=SimpleImputer(strategy='median',add_indicator=True); za=imp.fit_transform(a); zb=imp.transform(b); zq=imp.transform(q); scale=StandardScaler(); za=scale.fit_transform(za); zb=scale.transform(zb); zq=scale.transform(zq)
    y=Surv.from_arrays(event.iloc[tr].astype(bool),duration.iloc[tr]); model=CoxnetSurvivalAnalysis(l1_ratio=l1_ratio,alphas=[alpha],max_iter=100000,tol=1e-7).fit(za,y)
    return model.predict(za),model.predict(zb),model.predict(zq),{}

def fit_cat_cox(columns,tr,va,params):
    a,cats,clip=cat_frame(X_train.iloc[tr],columns); b,_,_=cat_frame(X_train.iloc[va],columns,clip); q,_,_=cat_frame(X_test,columns,clip)
    label=np.where(event.iloc[tr].to_numpy(bool),duration.iloc[tr],-duration.iloc[tr])
    cfg=dict(loss_function='Cox',iterations=CAT_ITER,random_seed=int(params.get('seed',808)),verbose=False,allow_writing_files=False,thread_count=2,od_type='Iter',od_wait=80)
    cfg.update({k:v for k,v in params.items() if k!='seed'})
    # Inner early stopping chooses iteration count; the locked count is refit on all outer-training patients.
    inner_splits=3 if len(a)<200 else 5
    inner=StratifiedKFold(inner_splits,shuffle=True,random_state=int(params.get('seed',808))); itrain,ieval=next(inner.split(a,strata.iloc[tr]))
    tuner=CatBoostRegressor(**cfg)
    tuner.fit(Pool(a.iloc[itrain],label[itrain],cat_features=cats),eval_set=Pool(a.iloc[ieval],label[ieval],cat_features=cats),verbose=False,use_best_model=True)
    best_iteration=tuner.get_best_iteration(); best_iteration=CAT_ITER if best_iteration is None or best_iteration<0 else max(25,best_iteration+1)
    final_cfg={k:v for k,v in cfg.items() if k not in {'od_type','od_wait'}}; final_cfg['iterations']=best_iteration
    model=CatBoostRegressor(**final_cfg).fit(Pool(a,label,cat_features=cats),verbose=False)
    importance=dict(zip(columns,model.get_feature_importance(Pool(a,label,cat_features=cats))))
    return model.predict(a),model.predict(b),model.predict(q),importance

def fit_aft(columns,tr,va,params=None):
    state,ztr=fit_design(X_train.iloc[tr],columns); zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    dtr=xgb.DMatrix(ztr); dva=xgb.DMatrix(zva); dte=xgb.DMatrix(zte); lower=duration.iloc[tr].to_numpy(float); upper=np.where(event.iloc[tr].to_numpy(bool),lower,np.inf); dtr.set_float_info('label_lower_bound',lower); dtr.set_float_info('label_upper_bound',upper)
    cfg={'objective':'survival:aft','eval_metric':'aft-nloglik','aft_loss_distribution':'normal','aft_loss_distribution_scale':1.,'max_depth':2,'eta':.03,'min_child_weight':20,'subsample':.8,'colsample_bytree':.8,'alpha':.2,'lambda':5,'tree_method':'hist','nthread':2,'seed':808}; cfg.update(params or {})
    model=xgb.train(cfg,dtr,num_boost_round=AFT_ITER,verbose_eval=False)
    raw_importance=model.get_score(importance_type='gain'); importance={state.names[int(k[1:])]:float(v) for k,v in raw_importance.items() if k.startswith('f') and k[1:].isdigit() and int(k[1:])<len(state.names)}
    return -model.predict(dtr),-model.predict(dva),-model.predict(dte),importance

def permissible_pairs(t,e,cap,seed):
    t=np.asarray(t,float); e=np.asarray(e,bool); pairs=[]
    for i in range(len(t)):
        for j in range(i+1,len(t)):
            if e[i] and e[j] and t[i]!=t[j]: pairs.append((i,j) if t[i]<t[j] else (j,i))
            elif e[i] and not e[j] and t[i]<t[j]: pairs.append((i,j))
            elif e[j] and not e[i] and t[j]<t[i]: pairs.append((j,i))
    pairs=np.asarray(pairs,dtype=np.int64); rng=np.random.default_rng(seed)
    if len(pairs)>cap:pairs=pairs[rng.choice(len(pairs),cap,replace=False)]
    counts=pd.Series(pairs[:,0]).value_counts(); balanced=np.array([1/max(counts[w],1) for w in pairs[:,0]],float); balanced*=len(balanced)/balanced.sum()
    return pairs,np.ones(len(pairs)),balanced

def fit_pairwise(columns,tr,va,params,weighting='equal'):
    a,cats,clip=cat_frame(X_train.iloc[tr],columns); b,_,_=cat_frame(X_train.iloc[va],columns,clip); q,_,_=cat_frame(X_test,columns,clip); pairs,equal,balanced=permissible_pairs(duration.iloc[tr],event.iloc[tr],PAIR_CAP,int(params.get('seed',808))); weights=equal if weighting=='equal' else balanced
    pool=Pool(a,group_id=np.zeros(len(a),dtype=int),pairs=pairs,pairs_weight=weights,cat_features=cats); cfg=dict(loss_function='PairLogit',iterations=PAIR_ITER,depth=3,learning_rate=.04,l2_leaf_reg=15,random_seed=int(params.get('seed',808)),verbose=False,allow_writing_files=False,thread_count=2); model=CatBoostRanker(**cfg).fit(pool,verbose=False)
    return model.predict(a),model.predict(b),model.predict(q),dict(zip(columns,model.get_feature_importance(pool)))
''')

md('''
## 6 · Generic cross-validation engine and checkpoints

Every outer fold saves raw C-index and training-referenced OOF/test risk. The same engine is used for M06 and all challengers. Checkpoints contain no model interpretation claim; they only prevent repeated fitting.
''')
code('''
def run_cv(name,phase,seeds,fit_fn,checkpoint=None,force=False):
    if checkpoint and RESUME and checkpoint.is_file() and not force:
        payload=joblib.load(checkpoint); print('Loaded',name,'from',checkpoint.name); return payload
    oof={seed:np.full(len(train),np.nan) for seed in seeds}; test_ranks=[]; folds=[]; importance=[]
    start=time.time()
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            tr,va=fold_plan[phase,seed,fold]; train_risk,val_risk,test_risk,imp=fit_fn(tr,va,seed*100+fold)
            calibrated=training_percentile(train_risk,val_risk); oof[seed][va]=calibrated
            test_ranks.append(rank_study(training_percentile(train_risk,test_risk),test_study))
            folds.append({'candidate':name,'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),'c_index':harrell_c(duration.iloc[va],event.iloc[va],val_risk)})
            for feature,value in imp.items(): importance.append({'candidate':name,'phase':phase,'seed':seed,'fold':fold,'feature':feature,'importance':float(value)})
            print(name,phase,seed,fold,'C=',round(folds[-1]['c_index'],4))
    repeats=[{'candidate':name,'phase':phase,'seed':seed,'pooled_c':harrell_c(duration,event,oof[seed])} for seed in seeds]
    payload={'name':name,'phase':phase,'oof':oof,'test_ranks':test_ranks,'folds':pd.DataFrame(folds),'repeats':pd.DataFrame(repeats),'importance':pd.DataFrame(importance),'elapsed_minutes':(time.time()-start)/60}
    if checkpoint: joblib.dump(payload,checkpoint,compress=3)
    return payload

def result_summary(results):
    folds=pd.concat([r['folds'] for r in results],ignore_index=True); repeats=pd.concat([r['repeats'] for r in results],ignore_index=True)
    summary=(repeats.groupby('candidate').pooled_c.agg(['mean','std','min','max']).sort_values('mean',ascending=False)); summary['mean_fold_c']=folds.groupby('candidate').c_index.mean().reindex(summary.index); summary['worst_fold']=folds.groupby('candidate').c_index.min().reindex(summary.index)
    return folds,repeats,summary

def paired_gate(folds,candidate,reference,min_gain=.002):
    wide=folds.pivot_table(index=['seed','fold'],columns='candidate',values='c_index'); delta=wide[candidate]-wide[reference]
    seed_delta=delta.groupby(level=0).mean()
    return {'candidate':candidate,'reference':reference,'mean_delta':delta.mean(),'wins_%':100*delta.gt(0).mean(),'worst_delta':delta.min(),'positive_seeds':int(seed_delta.gt(0).sum()),'n_seeds':len(seed_delta),
            'passed':bool(delta.mean()>=min_gain and delta.gt(0).mean()>=.60 and seed_delta.gt(0).all() and seed_delta.min()>=-.003)}
''')

md('''
## 7 · Stage A — reproduce M06 and screen the compact core

The first decision is representation, not algorithm. P1–P3 use the same Cox configuration as M06. P3 is adopted only when compact ECOG passes the development gate relative to P2.
''')
code('''
stage_a=[]
stage_a.append(run_cv('P0_M06','development',DEV_SEEDS,lambda tr,va,s:fit_m06_cox(tr,va),CACHE_DIR/'dev_P0_M06.joblib',FORCE_MODELS))
for panel,columns in INITIAL_PANELS.items():
    stage_a.append(run_cv(panel,'development',DEV_SEEDS,lambda tr,va,s,cols=columns:fit_cox_model(X_train,X_test,cols,tr,va),CACHE_DIR/f'dev_{panel}.joblib',FORCE_MODELS))
stage_a_folds,stage_a_repeats,stage_a_summary=result_summary(stage_a); display(stage_a_summary.round(4))
ecog_gate=paired_gate(stage_a_folds,'P3_ECOG','P2_TEMPO'); CORE_NAME='P3_ECOG' if ecog_gate['passed'] else 'P2_TEMPO'; CORE_COLUMNS=INITIAL_PANELS[CORE_NAME]
display(pd.DataFrame([ecog_gate])); print('Locked development core:',CORE_NAME,'|',len(CORE_COLUMNS),'features')
''')

md('''
## 8 · Stage B — test QoL, vitals and coded summaries one block at a time

Each block competes against the locked core. Passing blocks are combined once and retested; they are not automatically included because of clinical plausibility.
''')
code('''
ADDON_PANELS={
    f'{CORE_NAME}+QOL':list(dict.fromkeys(CORE_COLUMNS+QOL_COLS)),
    f'{CORE_NAME}+VITALS':list(dict.fromkeys(CORE_COLUMNS+VITAL_COLS)),
    f'{CORE_NAME}+CODED':list(dict.fromkeys(CORE_COLUMNS+CODED_COLS)),
}
stage_b=[next(r for r in stage_a if r['name']==CORE_NAME)]
for panel,columns in ADDON_PANELS.items():
    stage_b.append(run_cv(panel,'development',DEV_SEEDS,lambda tr,va,s,cols=columns:fit_cox_model(X_train,X_test,cols,tr,va),CACHE_DIR/f'dev_{panel.replace("+","_")}.joblib',FORCE_MODELS))
stage_b_folds,stage_b_repeats,stage_b_summary=result_summary(stage_b); display(stage_b_summary.round(4))
addon_gates=[paired_gate(stage_b_folds,name,CORE_NAME) for name in ADDON_PANELS]; display(pd.DataFrame(addon_gates))
passed_blocks=[]
for gate,(name,columns) in zip(addon_gates,ADDON_PANELS.items()):
    if gate['passed']: passed_blocks += [c for c in columns if c not in CORE_COLUMNS]
FINAL_COLUMNS=list(dict.fromkeys(CORE_COLUMNS+passed_blocks)); FINAL_NAME='P7_COMPACT_FULL' if passed_blocks else CORE_NAME
if passed_blocks:
    final_panel_result=run_cv(FINAL_NAME,'development',DEV_SEEDS,lambda tr,va,s:fit_cox_model(X_train,X_test,FINAL_COLUMNS,tr,va),CACHE_DIR/'dev_P7_COMPACT_FULL.joblib',FORCE_MODELS)
else: final_panel_result=next(r for r in stage_a if r['name']==CORE_NAME)
print('Final development panel:',FINAL_NAME,'| features:',len(FINAL_COLUMNS),'| passed additions:',sorted(set(feature_family[c] for c in passed_blocks)))
''')

md('''
## 9 · Stage C — tune Cox and CatBoost only on the locked panel

The search is deliberately small. Hyperparameters are chosen from development seeds and never changed after confirmation begins. AFT provides objective diversity. PairLogit is activated automatically only when CatBoost approaches the M06 development reference, or explicitly via `NOVARTIS_M08_PAIRWISE=1`.
''')
code('''
COX_CONFIGS=[{'alpha':a,'l1_ratio':l} for a in ([.10] if SMOKE else [.03,.10,.30]) for l in ([.10] if SMOKE else [.05,.10,.30,.70])]
CAT_CONFIGS=[{'depth':2,'learning_rate':.03,'l2_leaf_reg':10},{'depth':3,'learning_rate':.03,'l2_leaf_reg':20},{'depth':4,'learning_rate':.02,'l2_leaf_reg':30}]
if SMOKE: CAT_CONFIGS=CAT_CONFIGS[:1]
model_dev=[next(r for r in stage_a if r['name']=='P0_M06')]
for i,cfg in enumerate(COX_CONFIGS):
    model_dev.append(run_cv(f'cox_{i}','development',DEV_SEEDS,lambda tr,va,s,c=cfg:fit_cox_model(X_train,X_test,FINAL_COLUMNS,tr,va,c['alpha'],c['l1_ratio']),CACHE_DIR/f'dev_cox_{i}.joblib',FORCE_MODELS))
for i,cfg in enumerate(CAT_CONFIGS):
    model_dev.append(run_cv(f'cat_{i}','development',DEV_SEEDS,lambda tr,va,s,c=cfg:fit_cat_cox(FINAL_COLUMNS,tr,va,{**c,'seed':s}),CACHE_DIR/f'dev_cat_{i}.joblib',FORCE_MODELS))
model_dev.append(run_cv('aft_compact','development',DEV_SEEDS,lambda tr,va,s:fit_aft(FINAL_COLUMNS,tr,va,{'seed':s}),CACHE_DIR/'dev_aft.joblib',FORCE_MODELS))
dev_folds,dev_repeats,dev_summary=result_summary(model_dev); display(dev_summary.round(4))
best_cox_name=dev_summary.loc[[x for x in dev_summary.index if x.startswith('cox_')]].index[0]; best_cat_name=dev_summary.loc[[x for x in dev_summary.index if x.startswith('cat_')]].index[0]
best_cox_cfg=COX_CONFIGS[int(best_cox_name.split('_')[1])]; best_cat_cfg=CAT_CONFIGS[int(best_cat_name.split('_')[1])]
print('Locked Cox:',best_cox_name,best_cox_cfg,'| CatBoost:',best_cat_name,best_cat_cfg)
''')
code('''
m06_dev=float(dev_summary.loc['P0_M06','mean']); cat_dev=float(dev_summary.loc[best_cat_name,'mean'])
RUN_PAIRWISE=os.getenv('NOVARTIS_M08_PAIRWISE','auto')=='1' or (os.getenv('NOVARTIS_M08_PAIRWISE','auto')=='auto' and cat_dev>=m06_dev-.01)
pair_dev=[]
if RUN_PAIRWISE:
    for weighting in ['equal','balanced']:
        pair_dev.append(run_cv(f'pair_{weighting}','development',DEV_SEEDS,lambda tr,va,s,w=weighting:fit_pairwise(FINAL_COLUMNS,tr,va,{'seed':s},w),CACHE_DIR/f'dev_pair_{weighting}.joblib',FORCE_MODELS))
    pair_folds,pair_repeats,pair_summary=result_summary(pair_dev); display(pair_summary.round(4)); best_pair_name=pair_summary.index[0]
else:
    best_pair_name=None; print('Pairwise skipped: compact CatBoost did not approach M06 or override was not enabled.')
''')

md('''
## 10 · Development-only ensemble selection

Risk weights are selected leave-one-development-seed-out on a coarse nonnegative simplex. If selected weights do not improve held-out development seeds over equal averaging, the notebook uses equal weights. Confirmation remains untouched.
''')
code('''
dev_map={r['name']:r for r in model_dev}
if pair_dev:
    dev_map.update({r['name']:r for r in pair_dev})
REGISTRY_MODELS=['P0_M06',best_cox_name,best_cat_name,'aft_compact']+([best_pair_name] if best_pair_name else [])

def simplex(n,units=10,prefix=()):
    if n==1: return [prefix+(units,)]
    out=[]
    for value in range(units+1): out.extend(simplex(n-1,units-value,prefix+(value,)))
    return out

def choose_weights(results,names,seeds):
    grid=[np.asarray(x,float)/10 for x in simplex(len(names),10)]; choices=[]; held=[]
    for hold in seeds:
        train_seeds=[s for s in seeds if s!=hold] or [hold]; scored=[]
        for w in grid:
            score=np.mean([harrell_c(duration,event,sum(wi*results[n]['oof'][s] for wi,n in zip(w,names))) for s in train_seeds]); scored.append((score,w))
        w=max(scored,key=lambda x:x[0])[1]; selected=harrell_c(duration,event,sum(wi*results[n]['oof'][hold] for wi,n in zip(w,names))); equal=harrell_c(duration,event,np.mean([results[n]['oof'][hold] for n in names],axis=0)); choices.append(w); held.append({'seed':hold,'selected_c':selected,'equal_c':equal,'weights':w})
    final=np.median(np.vstack(choices),axis=0); final=final/final.sum(); held_frame=pd.DataFrame(held)
    if held_frame.selected_c.mean()<held_frame.equal_c.mean()+.001: final=np.repeat(1/len(names),len(names))
    return final,held_frame

REGISTRY_WEIGHTS,dev_blend_check=choose_weights(dev_map,REGISTRY_MODELS,DEV_SEEDS)
print('Locked registry weights:',dict(zip(REGISTRY_MODELS,np.round(REGISTRY_WEIGHTS,3)))); display(dev_blend_check)
''')

md('''
## 11 · Untouched confirmation

All feature and hyperparameter decisions are now frozen. M06 and each challenger are evaluated on seeds 811, 1601 and 4093 using identical folds. No confirmation result changes the architecture; it only determines promotion or rejection.
''')
code('''
confirm=[]
confirm.append(run_cv('P0_M06','confirmation',CONFIRM_SEEDS,lambda tr,va,s:fit_m06_cox(tr,va),CACHE_DIR/'confirm_P0_M06.joblib',FORCE_MODELS))
confirm.append(run_cv(best_cox_name,'confirmation',CONFIRM_SEEDS,lambda tr,va,s:fit_cox_model(X_train,X_test,FINAL_COLUMNS,tr,va,best_cox_cfg['alpha'],best_cox_cfg['l1_ratio']),CACHE_DIR/'confirm_cox.joblib',FORCE_MODELS))
confirm.append(run_cv(best_cat_name,'confirmation',CONFIRM_SEEDS,lambda tr,va,s:fit_cat_cox(FINAL_COLUMNS,tr,va,{**best_cat_cfg,'seed':s}),CACHE_DIR/'confirm_cat.joblib',FORCE_MODELS))
confirm.append(run_cv('aft_compact','confirmation',CONFIRM_SEEDS,lambda tr,va,s:fit_aft(FINAL_COLUMNS,tr,va,{'seed':s}),CACHE_DIR/'confirm_aft.joblib',FORCE_MODELS))
if best_pair_name:
    weighting=best_pair_name.replace('pair_',''); confirm.append(run_cv(best_pair_name,'confirmation',CONFIRM_SEEDS,lambda tr,va,s,w=weighting:fit_pairwise(FINAL_COLUMNS,tr,va,{'seed':s},w),CACHE_DIR/'confirm_pair.joblib',FORCE_MODELS))
confirm_map={r['name']:r for r in confirm}; confirm_folds,confirm_repeats,confirm_summary=result_summary(confirm); display(confirm_summary.round(4))
''')
code('''
def blended_payload(name,results,names,weights,phase,seeds):
    oof={s:sum(w*results[n]['oof'][s] for w,n in zip(weights,names)) for s in seeds}
    fold_rows=[]
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            _,va=fold_plan[phase,seed,fold]; fold_rows.append({'candidate':name,'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),'c_index':harrell_c(duration.iloc[va],event.iloc[va],oof[seed][va])})
    # All result test lists use the same seed/fold order.
    test_ranks=[rank_study(sum(w*results[n]['test_ranks'][i] for w,n in zip(weights,names)),test_study) for i in range(len(next(iter(results.values()))['test_ranks']))]
    return {'name':name,'phase':phase,'oof':oof,'test_ranks':test_ranks,'folds':pd.DataFrame(fold_rows),'repeats':pd.DataFrame([{'candidate':name,'phase':phase,'seed':s,'pooled_c':harrell_c(duration,event,oof[s])} for s in seeds]),'importance':pd.DataFrame()}

registry_blend=blended_payload('registry_blend',confirm_map,REGISTRY_MODELS,REGISTRY_WEIGHTS,'confirmation',CONFIRM_SEEDS)
all_confirm=confirm+[registry_blend]; all_folds,all_repeats,all_summary=result_summary(all_confirm); display(all_summary.round(4))
blend_gate=paired_gate(all_folds,'registry_blend','P0_M06',min_gain=.002)
display(pd.DataFrame([blend_gate]))
''')

md('''
## 12 · Trial-safe compact head

The trial head excludes coded summaries and any registry-specific addition. It may include compact QoL/vitals only when those blocks passed development gates. It is still trained on registry labels and must be described as transport-safe, not trial-validated.
''')
code('''
passed_families=set(feature_family[c] for c in passed_blocks)
TRIAL_COLUMNS=list(dict.fromkeys(CORE_COLUMNS+([c for c in QOL_COLS if 'qol' in passed_families])+([c for c in VITAL_COLS if 'vitals' in passed_families])))
if set(TRIAL_COLUMNS)==set(FINAL_COLUMNS):
    trial_dev_map={best_cox_name:dev_map[best_cox_name],best_cat_name:dev_map[best_cat_name]}; trial_confirm_map={best_cox_name:confirm_map[best_cox_name],best_cat_name:confirm_map[best_cat_name]}
else:
    trial_dev_map={
        'trial_cox':run_cv('trial_cox','development',DEV_SEEDS,lambda tr,va,s:fit_cox_model(X_train,X_test,TRIAL_COLUMNS,tr,va,best_cox_cfg['alpha'],best_cox_cfg['l1_ratio']),CACHE_DIR/'dev_trial_cox.joblib',FORCE_MODELS),
        'trial_cat':run_cv('trial_cat','development',DEV_SEEDS,lambda tr,va,s:fit_cat_cox(TRIAL_COLUMNS,tr,va,{**best_cat_cfg,'seed':s}),CACHE_DIR/'dev_trial_cat.joblib',FORCE_MODELS)}
    trial_confirm_map={
        'trial_cox':run_cv('trial_cox','confirmation',CONFIRM_SEEDS,lambda tr,va,s:fit_cox_model(X_train,X_test,TRIAL_COLUMNS,tr,va,best_cox_cfg['alpha'],best_cox_cfg['l1_ratio']),CACHE_DIR/'confirm_trial_cox.joblib',FORCE_MODELS),
        'trial_cat':run_cv('trial_cat','confirmation',CONFIRM_SEEDS,lambda tr,va,s:fit_cat_cox(TRIAL_COLUMNS,tr,va,{**best_cat_cfg,'seed':s}),CACHE_DIR/'confirm_trial_cat.joblib',FORCE_MODELS)}
TRIAL_MODELS=list(trial_dev_map); TRIAL_WEIGHTS,trial_blend_check=choose_weights(trial_dev_map,TRIAL_MODELS,DEV_SEEDS)
trial_blend=blended_payload('trial_blend',trial_confirm_map,TRIAL_MODELS,TRIAL_WEIGHTS,'confirmation',CONFIRM_SEEDS)
print('Trial panel:',len(TRIAL_COLUMNS),'features | weights:',dict(zip(TRIAL_MODELS,np.round(TRIAL_WEIGHTS,3)))); display(trial_blend_check)
''')

md('''
## 13 · Paired uncertainty and promotion decision

Patient bootstrap uses confirmation OOF predictions averaged across seeds. Promotion requires the prespecified fold gate, positive average confirmation gain, and at least 80% bootstrap probability of beating M06. Failure safely retains M06 as primary.
''')
code('''
def mean_oof(result): return np.mean([result['oof'][s] for s in CONFIRM_SEEDS],axis=0)
m06_oof=mean_oof(confirm_map['P0_M06']); blend_oof=mean_oof(registry_blend); trial_oof=mean_oof(trial_blend)
rng=np.random.default_rng(808); deltas=[]
for _ in range(BOOTSTRAPS):
    idx=rng.choice(len(train),len(train),replace=True); base=harrell_c(duration.iloc[idx],event.iloc[idx],m06_oof[idx])
    deltas.append({'registry_blend_minus_m06':harrell_c(duration.iloc[idx],event.iloc[idx],blend_oof[idx])-base,'trial_blend_minus_m06':harrell_c(duration.iloc[idx],event.iloc[idx],trial_oof[idx])-base})
bootstrap=pd.DataFrame(deltas); bootstrap_summary=pd.DataFrame([{'comparison':c,'mean_delta':bootstrap[c].mean(),'low_95':bootstrap[c].quantile(.025),'high_95':bootstrap[c].quantile(.975),'probability_positive':bootstrap[c].gt(0).mean()} for c in bootstrap]); display(bootstrap_summary.round(4))
prob=float(bootstrap.registry_blend_minus_m06.gt(0).mean()); mean_gain=float(bootstrap.registry_blend_minus_m06.mean()); PROMOTE=bool(blend_gate['passed'] and mean_gain>0 and prob>=.80)
print('PROMOTE M08:',PROMOTE,'| paired fold gate:',blend_gate['passed'],'| bootstrap Δ:',round(mean_gain,4),'| P(Δ>0):',round(prob,3))
PRIMARY_OOF=blend_oof if PROMOTE else m06_oof; PRIMARY_NAME='M08 compact ensemble' if PROMOTE else 'M06 retained reference'
''')

md('''
## 14 · Feature stability and model disagreement

Importance is aggregated only from confirmation folds. CatBoost importance and Cox coefficient magnitude are not directly comparable, so each model is normalized within fold before stability aggregation.
''')
code('''
importance_frames=[]
for result in confirm:
    frame=result['importance'].copy()
    if frame.empty: continue
    denom=frame.groupby(['candidate','seed','fold']).importance.transform(lambda x:x.abs().sum()).replace(0,np.nan); frame['normalized_importance']=frame.importance.abs()/denom; importance_frames.append(frame)
importance_all=pd.concat(importance_frames,ignore_index=True) if importance_frames else pd.DataFrame()
if len(importance_all):
    stability=(importance_all.groupby(['candidate','feature']).agg(selection_frequency=('importance','size'),median_importance=('normalized_importance','median'),mean_importance=('normalized_importance','mean'),signed_median=('importance','median')).reset_index())
    stability['fold_fraction']=stability.selection_frequency/(len(CONFIRM_SEEDS)*N_FOLDS)
    for candidate in stability.candidate.unique(): display(stability.loc[stability.candidate.eq(candidate)].sort_values(['fold_fraction','median_importance'],ascending=False).head(30).round(4).style.set_caption(candidate))
else: stability=pd.DataFrame()

model_oof={name:mean_oof(confirm_map[name]) for name in REGISTRY_MODELS}
disagreement=pd.DataFrame(model_oof,index=train.index); disagreement['std']=disagreement.std(axis=1); disagreement['range']=disagreement[REGISTRY_MODELS].max(axis=1)-disagreement[REGISTRY_MODELS].min(axis=1)
display(disagreement[['std','range']].describe().round(4))
''')

md('''
## 15 · Survival-specific residual analysis

Ordinary regression residuals are inappropriate for censored ranking. Patient residual burden is one minus the average concordance contribution across permissible pairs involving that patient. Long-censored high-risk patients are labeled disagreements, not false positives, because their event time is unknown.
''')
code('''
def pair_residuals(t,e,r):
    t=np.asarray(t,float); e=np.asarray(e,bool); r=np.asarray(r,float); total=np.zeros(len(t)); correct=np.zeros(len(t))
    for i in range(len(t)):
        for j in range(i+1,len(t)):
            earlier=later=None
            if e[i] and e[j] and t[i]!=t[j]: earlier,later=(i,j) if t[i]<t[j] else (j,i)
            elif e[i] and not e[j] and t[i]<t[j]: earlier,later=i,j
            elif e[j] and not e[i] and t[j]<t[i]: earlier,later=j,i
            if earlier is None: continue
            contribution=1. if r[earlier]>r[later] else (.5 if r[earlier]==r[later] else 0.)
            total[earlier]+=1; total[later]+=1; correct[earlier]+=contribution; correct[later]+=contribution
    return pd.DataFrame({'comparable_pairs':total,'pair_concordance':np.divide(correct,total,out=np.full(len(t),np.nan),where=total>0),'pair_error':1-np.divide(correct,total,out=np.full(len(t),np.nan),where=total>0)})

residual=pair_residuals(duration,event,PRIMARY_OOF); residual.index=train.index; residual['event']=event; residual['duration']=duration; residual['risk']=PRIMARY_OOF; residual['model_disagreement']=disagreement['std']; residual['risk_decile']=pd.qcut(PRIMARY_OOF,10,labels=False,duplicates='drop')
weighted_c=np.nansum(residual.pair_concordance*residual.comparable_pairs)/np.nansum(residual.comparable_pairs)
print(PRIMARY_NAME,'| C reconstructed:',round(weighted_c,5),'| direct:',round(harrell_c(duration,event,PRIMARY_OOF),5))

early=duration[event.eq(1)].quantile(.25); late=duration.quantile(.75); residual['failure_type']='other'; risk_series=pd.Series(PRIMARY_OOF,index=train.index)
residual.loc[event.eq(1)&duration.le(early)&risk_series.le(risk_series.quantile(.30)),'failure_type']='low-risk early event'
residual.loc[event.eq(0)&duration.ge(late)&risk_series.ge(risk_series.quantile(.70)),'failure_type']='high-risk long censor'
display(residual.groupby('failure_type').agg(n=('risk','size'),mean_error=('pair_error','mean'),median_time=('duration','median'),mean_disagreement=('model_disagreement','mean')).round(4))

fig,axes=plt.subplots(1,2,figsize=(14,5)); sns.scatterplot(data=residual,x='duration',y='risk',hue='event',size='pair_error',alpha=.65,ax=axes[0]); axes[0].set_title('OOF risk versus observed post-landmark time'); sns.boxplot(data=residual,x='risk_decile',y='pair_error',color=COLORS[1],ax=axes[1]); axes[1].set_title('Discordant-pair burden by risk decile'); plt.tight_layout(); plt.show()
''')
code('''
# Diagnostic residual screen; never fed back into M08 selection.
hard=residual.pair_error.ge(residual.pair_error.quantile(.80)); rows=[]
for col in X_train:
    if col in CATEGORICAL: continue
    a=X_train.loc[hard,col]; b=X_train.loc[~hard,col]; pooled=np.sqrt((a.var()+b.var())/2); smd=(a.mean()-b.mean())/pooled if np.isfinite(pooled) and pooled>0 else np.nan
    rows.append({'feature':col,'family':feature_family.get(col),'smd_hard_vs_other':smd,'missingness_gap_pp':100*(a.isna().mean()-b.isna().mean())})
residual_screen=pd.DataFrame(rows); residual_screen['strength']=residual_screen[['smd_hard_vs_other','missingness_gap_pp']].abs().max(axis=1); display(residual_screen.sort_values('strength',ascending=False).head(30).round(3))
''')

md('''
## 16 · Risk separation, dynamic AUC and failure slices

Kaplan–Meier curves test ordering, not individual calibration. Time-dependent AUC is secondary. Slices require at least 25 patients and five events.
''')
code('''
from lifelines import KaplanMeierFitter
band=pd.qcut(PRIMARY_OOF,[0,.2,.8,1],labels=['lowest 20%','middle 60%','highest 20%']); fig,ax=plt.subplots(figsize=(9,5)); separation=[]
for color,name in zip([COLORS[2],COLORS[0],COLORS[4]],band.categories):
    mask=band==name; km=KaplanMeierFitter(label=f'{name} (n={mask.sum()})').fit(duration[mask],event[mask]); km.plot(ax=ax,ci_show=False,color=color); separation.append({'band':str(name),'n':int(mask.sum()),'events':int(event[mask].sum()),'PFS_365':float(km.predict(365)),'PFS_730':float(km.predict(730))})
ax.set(title=f'{PRIMARY_NAME}: confirmation OOF separation',xlabel='Days after Day 99',ylabel='Progression-free estimate',ylim=(0,1.02)); plt.tight_layout(); plt.show(); display(pd.DataFrame(separation).set_index('band').round(3))

y=Surv.from_arrays(event.astype(bool),duration); horizons=[h for h in [180,365,540,730] if duration.min()<h<duration.max()]
try:
    auc,_=cumulative_dynamic_auc(y,y,PRIMARY_OOF,np.asarray(horizons,float)); display(pd.DataFrame({'horizon':horizons,'descriptive_dynamic_auc':auc}).round(4))
except Exception as exc: print('Dynamic AUC unavailable:',exc)

slices={'all':np.ones(len(train),bool),'ECOG baseline available':X_train.ecog_baseline.notna().to_numpy() if 'ecog_baseline' in X_train else np.zeros(len(train),bool),'ECOG baseline missing':X_train.ecog_baseline.isna().to_numpy() if 'ecog_baseline' in X_train else np.ones(len(train),bool),'QoL baseline available':X_train.get('QS1_SCORE1_baseline',pd.Series(np.nan,index=train.index)).notna().to_numpy(),'prior treatment available':X_train.get('has_prior_med',pd.Series(0,index=train.index)).eq(1).to_numpy(),'no prior treatment':X_train.get('has_prior_med',pd.Series(0,index=train.index)).ne(1).to_numpy(),'AGEGROUP <3':num(train.AGEGROUP).lt(3).to_numpy(),'AGEGROUP >=3':num(train.AGEGROUP).ge(3).to_numpy()}
slice_rows=[]
for name,mask in slices.items():
    idx=np.where(mask)[0]
    if len(idx)>=25 and event.iloc[idx].sum()>=5: slice_rows.append({'slice':name,'n':len(idx),'events':int(event.iloc[idx].sum()),'c_index':harrell_c(duration.iloc[idx],event.iloc[idx],PRIMARY_OOF[idx]),'pair_error':residual.pair_error.iloc[idx].mean()})
slice_results=pd.DataFrame(slice_rows).sort_values('c_index',ascending=False); display(slice_results.round(4))
''')

md('''
## 17 · Hidden-domain shift audit

The trial-safe panel is audited for coverage, PSI, KS and range shift. The six downloaded patients activate the placeholder guard. On a real hidden rerun, adversarial AUC quantifies how easily registry and test covariates can be separated without using outcomes.
''')
code('''
def psi(a,b,bins=10):
    a=num(a); b=num(b); valid=a.dropna()
    if valid.nunique()<2:return np.nan
    edges=np.unique(valid.quantile(np.linspace(0,1,bins+1))); 
    if len(edges)<3:return np.nan
    edges[0],edges[-1]=-np.inf,np.inf; ac=pd.cut(a,edges).value_counts(normalize=True,sort=False); bc=pd.cut(b,edges).value_counts(normalize=True,sort=False).reindex(ac.index,fill_value=0); pa=np.r_[ac.to_numpy()*(1-a.isna().mean()),a.isna().mean()]; pb=np.r_[bc.to_numpy()*(1-b.isna().mean()),b.isna().mean()]; pa=np.clip(pa,1e-6,None); pb=np.clip(pb,1e-6,None); return float(np.sum((pb-pa)*np.log(pb/pa)))

shift=[]
for study in sorted(test_study.unique()):
    mask=test_study.eq(study)
    for col in TRIAL_COLUMNS:
        if col in CATEGORICAL: continue
        a=X_train[col]; b=X_test.loc[mask,col]; av=a.dropna(); bv=b.dropna(); shift.append({'studytype':int(study),'feature':col,'family':feature_family.get(col),'train_coverage_%':100*a.notna().mean(),'test_coverage_%':100*b.notna().mean(),'coverage_gap_pp':100*(b.notna().mean()-a.notna().mean()),'psi':psi(a,b),'ks':ks_2samp(av,bv).statistic if len(av)>=20 and len(bv)>=20 else np.nan,'outside_range_%':100*((bv<av.min())|(bv>av.max())).mean() if len(av) and len(bv) else np.nan})
transport_shift=pd.DataFrame(shift); display(transport_shift.groupby(['studytype','family']).agg(features=('feature','size'),median_coverage_gap=('coverage_gap_pp','median'),median_psi=('psi','median'),median_ks=('ks','median')).round(3))
if PLACEHOLDER: print('PLACEHOLDER GUARD: no prevalence or transport conclusion is valid.')
else:
    domain=[]
    for study in sorted(test_study.unique()):
        cols=[c for c in TRIAL_COLUMNS if c not in CATEGORICAL]; combined=pd.concat([X_train[cols],X_test.loc[test_study.eq(study),cols]],ignore_index=True); label=np.r_[np.zeros(len(X_train)),np.ones(test_study.eq(study).sum())]; z=SimpleImputer(strategy='median',add_indicator=True).fit_transform(combined); pred=np.zeros(len(label)); split=StratifiedKFold(5,shuffle=True,random_state=808)
        for tr,va in split.split(z,label): pred[va]=LogisticRegression(C=.2,max_iter=3000).fit(z[tr],label[tr]).predict_proba(z[va])[:,1]
        domain.append({'studytype':int(study),'adversarial_auc':roc_auc_score(label,pred),'n_test':int(test_study.eq(study).sum())})
    display(pd.DataFrame(domain))
''')

md('''
## 18 · Controlled submissions

- **A**: M06 reference in both strata.
- **B**: change only the registry stratum to the M08 ensemble.
- **C**: retain B's registry score and change only the trial stratum to the trial-safe compact ensemble.
- `submission.csv`: C only when M08 passes promotion; otherwise A.

This makes leaderboard movement attributable rather than mixing registry and trial changes.
''')
code('''
def mean_test(result): return rank_study(np.mean(np.vstack(result['test_ranks']),axis=0),test_study)
m06_test=mean_test(confirm_map['P0_M06']); registry_test=mean_test(registry_blend); trial_test=mean_test(trial_blend)
mask1=test_study.eq(1).to_numpy(); risk_a=m06_test; risk_b=rank_study(np.where(mask1,m06_test,registry_test),test_study); risk_c=rank_study(np.where(mask1,trial_test,registry_test),test_study); primary=risk_c if PROMOTE else risk_a
prediction_audit=[]
for name,risk in {'A_M06':risk_a,'B_registry':risk_b,'C_two_head':risk_c,'primary':primary}.items():
    for study in sorted(test_study.unique()):
        v=risk[test_study.eq(study)]; prediction_audit.append({'submission':name,'studytype':int(study),'n':len(v),'min':v.min(),'median':np.median(v),'max':v.max(),'unique':np.unique(v).size})
display(pd.DataFrame(prediction_audit).round(4))
''')
code('''
sample_path=DATA_ROOT/'sample_submission.csv'; sample=pd.read_csv(sample_path,dtype={'USUBJID':'string'}) if sample_path.is_file() else pd.DataFrame({'USUBJID':test.index})
assert sample.USUBJID.notna().all() and sample.USUBJID.is_unique and set(sample.USUBJID)==set(test.index)
def write_submission(filename,risk):
    mapping=pd.Series(np.asarray(risk,float),index=test.index); out=pd.DataFrame({'USUBJID':sample.USUBJID,'prediction':sample.USUBJID.map(mapping)}); assert out.USUBJID.is_unique and out.prediction.notna().all() and np.isfinite(out.prediction).all(); path=OUTPUT_DIR/filename; out.to_csv(path,index=False); check=pd.read_csv(path,dtype={'USUBJID':'string'}); assert list(check)==['USUBJID','prediction'] and set(check.USUBJID)==set(test.index) and np.isfinite(check.prediction).all(); return str(path)
submission_files={'A_M06':write_submission('submission_m08_A_M06.csv',risk_a),'B_registry':write_submission('submission_m08_B_registry.csv',risk_b),'C_two_head':write_submission('submission_m08_C_two_head.csv',risk_c),'primary':write_submission('submission.csv',primary)}
print('Primary:',PRIMARY_NAME,'| files:'); print(json.dumps(submission_files,indent=2)); display(pd.read_csv(OUTPUT_DIR/'submission.csv',dtype={'USUBJID':'string'}).head())
''')

md('''
## 19 · Evidence ledger and reproducibility bundle

The manifest records every decision and whether it was made on development or confirmation data. Patient-level residual files remain in the private Kaggle output and must not be committed to the public repository.
''')
code('''
inventory.to_csv(OUTPUT_DIR/'m08_feature_inventory.csv',index=False); table_audit.to_csv(OUTPUT_DIR/'m08_table_audit.csv',index=False); stage_a_folds.to_csv(OUTPUT_DIR/'m08_stage_a_folds.csv',index=False); stage_b_folds.to_csv(OUTPUT_DIR/'m08_stage_b_folds.csv',index=False); dev_folds.to_csv(OUTPUT_DIR/'m08_development_model_folds.csv',index=False); all_folds.to_csv(OUTPUT_DIR/'m08_confirmation_folds.csv',index=False); all_repeats.to_csv(OUTPUT_DIR/'m08_confirmation_repeats.csv',index=False); bootstrap_summary.to_csv(OUTPUT_DIR/'m08_bootstrap_deltas.csv',index=False); residual.to_csv(OUTPUT_DIR/'m08_patient_pair_residuals.csv',index=True); residual_screen.to_csv(OUTPUT_DIR/'m08_residual_screen.csv',index=False); slice_results.to_csv(OUTPUT_DIR/'m08_failure_slices.csv',index=False); transport_shift.to_csv(OUTPUT_DIR/'m08_transport_shift.csv',index=False)
if len(stability): stability.to_csv(OUTPUT_DIR/'m08_feature_stability.csv',index=False)

def json_records(frame,index_name):
    clean=frame.reset_index().rename(columns={frame.index.name or 'index':index_name}); return json.loads(clean.replace({np.nan:None,np.inf:None,-np.inf:None}).to_json(orient='records'))

manifest={
    'data':{'train_rows':len(train),'events':int(event.sum()),'test_rows':len(test),'test_study_counts':{str(k):int(v) for k,v in test_study.value_counts().sort_index().items()},'placeholder':PLACEHOLDER},
    'runtime':{'mode':'smoke' if SMOKE else ('fast' if FAST else 'full'),'development_seeds':list(DEV_SEEDS),'confirmation_seeds':list(CONFIRM_SEEDS),'folds':N_FOLDS},
    'features':{'compact_total':len(X_train.columns),'m06_reference':len(M06_COLUMNS),'core_panel':CORE_NAME,'core_features':len(CORE_COLUMNS),'final_panel':FINAL_NAME,'final_features':len(FINAL_COLUMNS),'trial_features':len(TRIAL_COLUMNS),'passed_addon_families':sorted(passed_families)},
    'locked_models':{'cox_name':best_cox_name,'cox_config':best_cox_cfg,'cat_name':best_cat_name,'cat_config':best_cat_cfg,'pairwise':best_pair_name,'registry_models':REGISTRY_MODELS,'registry_weights':dict(zip(REGISTRY_MODELS,map(float,REGISTRY_WEIGHTS))),'trial_models':TRIAL_MODELS,'trial_weights':dict(zip(TRIAL_MODELS,map(float,TRIAL_WEIGHTS)))},
    'confirmation_summary':json_records(all_summary,'candidate'),'promotion':{'promoted':PROMOTE,'primary_name':PRIMARY_NAME,'fold_gate':blend_gate,'bootstrap_mean_delta':mean_gain,'bootstrap_probability_positive':prob},'submissions':submission_files,'primary_submission':'submission.csv','guard':'Predictive associations only; no trial labels and no causal treatment claims.'}
(OUTPUT_DIR/'M08_MANIFEST.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)); joblib.dump({'registry_blend':registry_blend,'trial_blend':trial_blend,'confirm_models':confirm_map,'primary_oof':PRIMARY_OOF,'manifest':manifest},CACHE_DIR/'M08_FINAL_CHECKPOINT.joblib',compress=3)
print('Saved evidence bundle and final checkpoint to',OUTPUT_DIR); print(json.dumps(manifest['promotion'],indent=2))
''')

md('''
## Reading the result honestly

1. If M06 is not reproduced, stop: the comparison is invalid.
2. A clinically plausible block that fails development gates is excluded.
3. A model that wins development but loses confirmation is rejected.
4. CatBoost importance is predictive association, not biological or treatment-effect evidence.
5. Long-censored high-risk patients are unresolved, not confirmed errors.
6. Trial-safe registry CV does not estimate trial performance.
7. The six placeholder patients validate execution only.
8. Submit A, B and C in controlled order only when competition submission capacity allows; record every score and changed component.
''')

notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'},'colab':{'name':'NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb','provenance':[]}},'nbformat':4,'nbformat_minor':5}
path=ROOT/'notebooks'/'NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb'; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)); print('Wrote',path,'with',len(cells),'cells')
