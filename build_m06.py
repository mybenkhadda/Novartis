"""Generate the M06 transport-aware fold-ensemble submission notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).parent
cells = []


def md(source):
    cells.append({
        'cell_type': 'markdown', 'id': f'm06-{len(cells)+1:02d}', 'metadata': {},
        'source': dedent(source).strip('\n').splitlines(keepends=True),
    })


def code(source):
    cells.append({
        'cell_type': 'code', 'id': f'm06-{len(cells)+1:02d}', 'execution_count': None,
        'metadata': {}, 'outputs': [],
        'source': dedent(source).strip('\n').splitlines(keepends=True),
    })


md('''
# Novartis M06 — Frozen fold ensemble, transport audit and submissions

M06 carries the M05 decision into submission code without reopening broad feature or model search.

**Frozen primary architecture**

- 74-feature clinical/prior/ECOG panel.
- Coxnet: `alpha=0.10`, `l1_ratio=0.10`.
- XGBoost AFT: depth 2, normal scale 1.0, 450 rounds.
- Final risk: 75% Cox percentile rank + 25% AFT percentile rank.

Three untouched seeds confirm the frozen architecture and provide a fold ensemble for test prediction. A transport alternative replaces visit-frequency-sensitive ECOG worsening rate with the simpler `ever_worsen` indicator. One prespecified training-time block-dropout model is diagnostic only and cannot silently replace the frozen primary submission.

The downloaded six-patient test set is synthetic. It exercises execution and schema handling but must not be interpreted as clinical-trial evidence. During rerun, files are replaced by the hidden cohort.
''')

code('''
from pathlib import Path
import json, os, re, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from scipy.stats import ks_2samp
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv import __version__ as sksurv_version
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.linear_model import CoxnetSurvivalAnalysis
import xgboost as xgb

pd.set_option('display.max_columns', 60)
warnings.filterwarnings('ignore', category=FutureWarning)
plt.style.use('seaborn-v0_8-whitegrid')
COLORS=['#183B56','#2F80ED','#27AE60','#F2C94C','#EB5757','#9B51E0']

TABLE_DAYS={'VS':'VSTESTDAY','ECOG':'ECOGDAY','ECG':'ECGDAY','QS1':'QSDAY','QS2':'QSDAY',
            'PriorMED':'PTMEDSTARTDAY','PriorRAD':'RADIOSTARTDAY','PriorSUR':'SURGERYDAY'}

def locate_data():
    choices=[os.getenv('NOVARTIS_DATA_DIR'),
             '/kaggle/input/competitions/novartis-breastcancer',
             '/kaggle/input/novartis-breastcancer',
             '/content/drive/MyDrive/Novartis/data','./data']
    for value in filter(None,choices):
        path=Path(value).expanduser()
        if (path/'train.csv').is_file() and (path/'test.csv').is_file() and (path/'train'/'ECOG.csv').is_file():
            return path
    raise FileNotFoundError('Set NOVARTIS_DATA_DIR to the folder containing train.csv, test.csv, train/ and test/.')

DATA_ROOT=locate_data()
SMOKE=os.getenv('NOVARTIS_M06_SMOKE')=='1'
M06_SEEDS=(811,) if SMOKE else (811,1601,4093)
M06_FOLDS=3 if SMOKE else 5
AFT_ROUNDS=40 if SMOKE else 450
OUTPUT_DIR=Path(os.getenv('NOVARTIS_OUTPUT_DIR') or ('/kaggle/working' if Path('/kaggle/working').is_dir() else './outputs'))
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

print('Data root:',DATA_ROOT)
print('Mode:','SMOKE execution check' if SMOKE else 'FULL frozen submission run')
print('Versions: Python',sys.version.split()[0],'| sklearn',sklearn_version,'| sksurv',sksurv_version,'| xgboost',xgb.__version__)
print('Untouched seeds:',M06_SEEDS,'| folds:',M06_FOLDS,'| AFT rounds:',AFT_ROUNDS)
''')

md('''
## 1 · Train/test contract and leakage firewall

Validate identifiers, survival outcomes and every recorded feature day. Blank prior-treatment dates are legitimate; nonblank dates must be numeric and no later than Day 99. The test size is always read dynamically.
''')

code('''
def read_indexed(path,targets=False):
    frame=pd.read_csv(path,dtype={'USUBJID':'string'}).set_index('USUBJID',verify_integrity=True)
    assert frame.index.notna().all() and frame.index.str.fullmatch(r'[0-9a-f]{16}').all(), path
    if targets: assert {'PROGRESS','PROGRESSDAY','STUDYTYPE'}.issubset(frame.columns)
    else: assert not {'PROGRESS','PROGRESSDAY'}.intersection(frame.columns)
    return frame

train=read_indexed(DATA_ROOT/'train.csv',targets=True)
test=read_indexed(DATA_ROOT/'test.csv',targets=False)
event=pd.to_numeric(train.PROGRESS,errors='raise').astype(int)
days=pd.to_numeric(train.PROGRESSDAY,errors='raise').astype(float)
duration=days-99.0
assert event.isin([0,1]).all() and np.isfinite(days).all() and (duration>0).all()
assert train.STUDYTYPE.eq(2).all()
test_study=pd.to_numeric(test.STUDYTYPE,errors='raise').astype(int)
assert test_study.isin([1,2]).all()
PLACEHOLDER=len(test)<=10

def parse_feature_day(series,field):
    raw=series.astype('string').str.strip().replace('',pd.NA)
    numeric=pd.to_numeric(raw,errors='coerce')
    bad=raw.notna()&numeric.isna()
    if bad.any(): raise ValueError(f'{field}: nonnumeric nonblank dates: {raw[bad].head(3).tolist()}')
    known=numeric.dropna().to_numpy(float)
    if not np.isfinite(known).all(): raise ValueError(f'{field}: nonfinite feature dates')
    future=numeric.gt(99).fillna(False)
    if future.any(): raise ValueError(f'{field}: {int(future.sum())} feature dates after Day 99')
    return numeric

for split_name,frame in [('train.csv',train),('test.csv',test)]:
    for col in [c for c in frame if c.endswith('DAY') and c!='PROGRESSDAY']:
        parse_feature_day(frame[col],f'{split_name}:{col}')

def load_tables(split,patient_index):
    out={}; audit=[]
    for name,day_col in TABLE_DAYS.items():
        path=DATA_ROOT/split/f'{name}.csv'
        frame=pd.read_csv(path,dtype={'USUBJID':'string'})
        assert {'USUBJID',day_col}.issubset(frame.columns), path
        assert frame.USUBJID.notna().all() and frame.USUBJID.isin(patient_index).all(), name
        day_values=parse_feature_day(frame[day_col],f'{split}/{name}.{day_col}')
        for col in [c for c in frame if c.endswith('DAY') and c!=day_col]:
            parse_feature_day(frame[col],f'{split}/{name}.{col}')
        out[name]=frame
        audit.append({'split':split,'table':name,'rows':len(frame),'patients':frame.USUBJID.nunique(),
                      'coverage_%':100*frame.USUBJID.nunique()/max(len(patient_index),1),
                      'missing_primary_day':int(day_values.isna().sum()),
                      'day_min':day_values.min(),'day_max':day_values.max()})
    return out,audit

train_tables,audit_train=load_tables('train',train.index)
test_tables,audit_test=load_tables('test',test.index)
audit=pd.DataFrame(audit_train+audit_test)

print(f'Train: {len(train):,} registry patients | {event.sum():,} events | {(1-event).sum():,} censored')
print(f'Test: {len(test):,} patients | study counts {test_study.value_counts().sort_index().to_dict()}')
print('Synthetic placeholder:',PLACEHOLDER)
display(audit.pivot(index='table',columns='split',values=['rows','patients','coverage_%']).round(1))
''')

code('''
# Schema differences are audited, not learned. All-zero train aliases cannot be estimated from labels.
train_features=train.drop(columns=['PROGRESS','PROGRESSDAY'])
common_base=train_features.columns.intersection(test.columns)
missing_in_test=sorted(set(train_features.columns)-set(test.columns))
extra_in_test=sorted(set(test.columns)-set(train_features.columns))
assert not missing_in_test, f'Test is missing train feature columns: {missing_in_test[:10]}'

unlearnable=[]
for col in common_base:
    if col=='STUDYTYPE': continue
    tr=pd.to_numeric(train_features[col],errors='coerce')
    te=pd.to_numeric(test[col],errors='coerce')
    if tr.nunique(dropna=False)<=1 and te.nunique(dropna=False)>1:
        unlearnable.append(col)
schema_audit=pd.DataFrame({'test_only_active_alias':unlearnable})
print('Extra test columns:',len(extra_in_test),'| test-active but train-constant aliases:',len(unlearnable))
if len(schema_audit): display(schema_audit.head(80))
''')

md('''
## 2 · Reproducible patient-level feature factory

Apply the same definitions independently to train and test. Feature eligibility is determined from training only. Trial-structural ECG QRS/PR variables and all unlearnable train-constant aliases are excluded.
''')

code('''
def build_features(patient,source_tables):
    index=patient.index; derived={}; family={}
    def add(key,values,group):
        derived[key]=values.reindex(index) if isinstance(values,pd.Series) else pd.Series(values,index=index)
        family[key]=group
    baseline=['AGEGROUP','MENOSTAT','STAGEINIT','STAGEBSL','META','LOC','HISTGRAD',
              'MHCOUNT','SAECOUNT','CTCCOUNT','CMCOUNT','AEACNRIB']
    baseline += [f'METALOC{i}' for i in range(1,7)]
    baseline += [f'RECSTATUS{i}' for i in range(1,4)]
    baseline += [f'THERAPY{i}' for i in range(1,5)]
    for col in baseline:
        if col in patient:
            values=pd.to_numeric(patient[col],errors='coerce')
            if col=='HISTGRAD': values=values.replace(99,np.nan)
            add(col,values,'coded' if col in {'MHCOUNT','SAECOUNT','CTCCOUNT','CMCOUNT'} else 'clinical')
    sites=[f'METALOC{i}' for i in range(1,7) if f'METALOC{i}' in derived]
    if sites: add('metastatic_site_count',pd.concat([derived[c] for c in sites],axis=1).sum(axis=1,min_count=1),'clinical')
    if {'STAGEINIT','STAGEBSL'}.issubset(derived): add('stage_delta',derived['STAGEBSL']-derived['STAGEINIT'],'clinical')
    if 'STAGEINITDAY' in patient: add('days_since_initial_stage',-pd.to_numeric(patient.STAGEINITDAY,errors='coerce'),'clinical')

    def agg_col(frame,col,method,key,group):
        if col in frame and len(frame):
            temp=frame[['USUBJID']].copy(); temp[col]=pd.to_numeric(frame[col],errors='coerce')
            add(key,temp.groupby('USUBJID')[col].agg(method),group)

    med=source_tables['PriorMED'].copy()
    if len(med):
        group=med.groupby('USUBJID'); add('prior_med_courses',group.size(),'prior')
        if 'PTMEDNAM' in med: add('prior_med_classes',group.PTMEDNAM.nunique(),'prior')
        for col,key in [('PTMEDSTARTDAY','prior_med_latest_start'),('PTMEDENDDAY','prior_med_latest_known_end'),
                        ('PTMEDBRESP','prior_med_worst_recorded_response')]:
            agg_col(med,col,'max',key,'prior')
        if 'PTMEDREAS' in med:
            reason=pd.to_numeric(med.PTMEDREAS,errors='coerce')
            add('prior_med_known_progression_stop',reason.eq(1).where(reason.notna()).groupby(med.USUBJID).max(),'prior')
        if {'PTMEDSTARTDAY','PTMEDENDDAY'}.issubset(med):
            value=pd.to_numeric(med.PTMEDENDDAY,errors='coerce')-pd.to_numeric(med.PTMEDSTARTDAY,errors='coerce')
            add('prior_med_longest_known_duration',value.groupby(med.USUBJID).max(),'prior')
    rad=source_tables['PriorRAD'].copy()
    if len(rad):
        add('prior_rad_courses',rad.groupby('USUBJID').size(),'prior')
        agg_col(rad,'RADIOSTARTDAY','max','prior_rad_latest_start','prior')
        if 'RADIOLOC' in rad:
            add('prior_rad_distinct_sites',rad.groupby('USUBJID').RADIOLOC.nunique(),'prior')
            for i in range(1,7):
                add(f'prior_rad_site_{i}',rad.RADIOLOC.eq(i).groupby(rad.USUBJID).max().astype(float),'prior')
    surgery=source_tables['PriorSUR'].copy()
    if len(surgery):
        add('prior_surgery_count',surgery.groupby('USUBJID').size(),'prior')
        agg_col(surgery,'SURGERYDAY','max','prior_surgery_latest','prior')
        if 'SURGERYRESIDIS' in surgery:
            status=pd.to_numeric(surgery.SURGERYRESIDIS,errors='coerce')
            add('prior_surgery_known_residual',status.eq(1).where(status.isin([0,1])).groupby(surgery.USUBJID).max(),'prior')

    measurements={'ECOG':['ECOG'],'VS':['WEIGHT','HEIGHT','HRTRATE','DIABP','SYSBP'],
                  'ECG':['QTCFTIME','QTINTERCAT','QRSINTERV','PRINTERV'],
                  'QS1':['SCORE1','SCORE2','SCORE3'],'QS2':['SCORE4','SCORE5']}
    for table,columns in measurements.items():
        frame=source_tables[table].copy(); day_col=TABLE_DAYS[table]
        if frame.empty: continue
        frame[day_col]=pd.to_numeric(frame[day_col],errors='coerce')
        group=frame.groupby('USUBJID')
        add(f'{table}_observed',pd.Series(1.,index=group.size().index),'recording')
        add(f'{table}_distinct_days',group[day_col].nunique(),'recording')
        add(f'{table}_last_day',group[day_col].max(),'recording')
        for col in columns:
            if col not in frame: continue
            sub=frame[['USUBJID',day_col,col]].copy(); sub[col]=pd.to_numeric(sub[col],errors='coerce')
            daily=(sub.groupby(['USUBJID',day_col],as_index=False)[col]
                     .agg('max' if col=='ECOG' else 'median').sort_values(['USUBJID',day_col]))
            nonmissing=daily.dropna(subset=[col])
            if nonmissing.empty: continue
            whole=nonmissing.groupby('USUBJID')[col]
            base=nonmissing.loc[nonmissing[day_col]<=0].groupby('USUBJID')[col].last()
            post=nonmissing.loc[nonmissing[day_col]>0].groupby('USUBJID')[col].last()
            add(f'{table}_{col}_baseline',base,'trajectory')
            add(f'{table}_{col}_latest',whole.last(),'trajectory')
            add(f'{table}_{col}_postbaseline',post,'trajectory')
            add(f'{table}_{col}_delta',post-base,'trajectory')
            if col!='HEIGHT':
                adverse='min' if col in {'SCORE1','SCORE2','SCORE5','WEIGHT'} else 'max'
                add(f'{table}_{col}_extreme',whole.agg(adverse),'trajectory')
        if table=='VS' and {'VS_WEIGHT_baseline','VS_WEIGHT_postbaseline'}.issubset(derived):
            add('VS_weight_pct_change',100*(derived['VS_WEIGHT_postbaseline']/derived['VS_WEIGHT_baseline']-1),'trajectory')

    for prefix,count in [('SAESOC_','SAECOUNT'),('CTCSOC_','CTCCOUNT'),('MHSOC_','MHCOUNT'),('CMATC_','CMCOUNT')]:
        columns=[c for c in patient if c.startswith(prefix)]
        if not columns: continue
        numeric=patient[columns].apply(pd.to_numeric,errors='coerce')
        add(prefix+'n_groups',(numeric.fillna(0)>0).sum(axis=1),'coded')
        add(prefix+'coded_total',numeric.sum(axis=1,min_count=1),'coded')
        if count in patient:
            add(prefix+'positive_uncoded',((pd.to_numeric(patient[count],errors='coerce')>0)&numeric.isna().all(axis=1)).astype(float),'coded')
    output=pd.DataFrame(derived,index=index).apply(pd.to_numeric,errors='coerce')
    return output.replace([np.inf,-np.inf],np.nan),family
''')

code('''
def advanced_longitudinal_features(source_tables,index):
    out={}; groups={}
    specs={'ECOG':{'ECOG':1},'VS':{'WEIGHT':-1,'HRTRATE':1,'DIABP':1,'SYSBP':1},
           'ECG':{'QTCFTIME':1,'QTINTERCAT':1},
           'QS1':{'SCORE1':-1,'SCORE2':-1,'SCORE3':1},'QS2':{'SCORE4':1,'SCORE5':-1}}
    family_map={'ECOG':'ecog','VS':'vitals','ECG':'ecg','QS1':'qol','QS2':'qol'}
    for table,columns in specs.items():
        frame=source_tables[table].copy(); day_col=TABLE_DAYS[table]
        frame[day_col]=pd.to_numeric(frame[day_col],errors='coerce'); frame=frame.dropna(subset=[day_col])
        if frame.empty: continue
        for col,direction in columns.items():
            if col not in frame: continue
            sub=frame[['USUBJID',day_col,col]].copy(); sub[col]=pd.to_numeric(sub[col],errors='coerce')
            sub=(sub.dropna(subset=[col]).groupby(['USUBJID',day_col],as_index=False)[col]
                 .median().sort_values(['USUBJID',day_col]))
            base=sub.loc[sub[day_col]<=0].groupby('USUBJID')[col].last()
            post=sub.loc[sub[day_col]>0]; first=post.groupby('USUBJID')[col].first(); last=post.groupby('USUBJID')[col].last()
            whole=sub.groupby('USUBJID')[col]
            values={f'{table}_{col}_first_post':first,f'{table}_{col}_variability':whole.std(),
                    f'{table}_{col}_range':whole.max()-whole.min(),
                    f'{table}_{col}_risk_delta_first':direction*(first-base),
                    f'{table}_{col}_risk_delta_last':direction*(last-base)}
            slopes={}
            for uid,g in sub.groupby('USUBJID',sort=False):
                if g[day_col].nunique()>=2:
                    x=g[day_col].to_numpy(float); y=g[col].to_numpy(float)
                    slopes[uid]=np.polyfit(x-x.mean(),y,1)[0]*30*direction
            values[f'{table}_{col}_risk_slope_30d']=pd.Series(slopes,dtype=float)
            for key,value in values.items(): out[key]=value.reindex(index); groups[key]=family_map[table]
    return pd.DataFrame(out,index=index),groups

def ecog_transition_features(frame,index):
    sub=frame[['USUBJID','ECOGDAY','ECOG']].copy()
    sub.ECOGDAY=pd.to_numeric(sub.ECOGDAY,errors='coerce'); sub.ECOG=pd.to_numeric(sub.ECOG,errors='coerce')
    sub=(sub.dropna().groupby(['USUBJID','ECOGDAY'],as_index=False).ECOG.max()
         .sort_values(['USUBJID','ECOGDAY']))
    rows={}
    for uid,g in sub.groupby('USUBJID',sort=False):
        day=g.ECOGDAY.to_numpy(float); value=g.ECOG.to_numpy(float)
        delta=np.diff(value); span=max(float(day.max()-day.min()),1.0); worsening=np.where(delta>0)[0]
        rows[uid]={'ECOG_transition_available':float(len(value)>=2),
                   'ECOG_ever_worsen':float((delta>0).any()),
                   'ECOG_worsen_rate_30d':float((delta>0).sum()*30/span) if len(delta) else np.nan,
                   'ECOG_first_worsen_day':float(day[worsening[0]+1]) if len(worsening) else np.nan}
    return pd.DataFrame.from_dict(rows,orient='index').reindex(index)

def engineer_matrix(patient,source_tables,reference_family=None):
    base,base_family=build_features(patient,source_tables)
    trial_structural=[c for c in base if c.startswith(('ECG_QRSINTERV','ECG_PRINTERV'))]
    base=base.drop(columns=trial_structural)
    source_family=base_family
    def domain(feature):
        if feature.endswith(('_observed','_distinct_days','_last_day')): return 'recording'
        if feature.startswith('ECOG_'): return 'ecog'
        if feature.startswith(('QS1_','QS2_')): return 'qol'
        if feature.startswith('VS_'): return 'vitals'
        if feature.startswith('ECG_'): return 'ecg'
        return source_family.get(feature,'unknown')
    families={c:domain(c) for c in base}
    advanced,advanced_family=advanced_longitudinal_features(source_tables,patient.index)
    matrix=base.join(advanced[[c for c in advanced if c not in base]],how='left')
    families.update({c:g for c,g in advanced_family.items() if c in matrix})

    def add(name,values,group):
        matrix[name]=pd.to_numeric(values,errors='coerce').replace([np.inf,-np.inf],np.nan); families[name]=group
    recency_sources={'prior_med_start':'prior_med_latest_start','prior_med_end':'prior_med_latest_known_end',
                     'prior_rad_start':'prior_rad_latest_start','prior_surgery':'prior_surgery_latest'}
    for prefix,source in recency_sources.items():
        if source not in matrix: continue
        raw=matrix[source]; recency=(-raw).clip(lower=0)
        add(f'{prefix}_known',raw.notna().astype(float),'prior_engineered')
        add(f'{prefix}_days_ago',recency,'prior_engineered')
        add(f'{prefix}_log_days_ago',np.log1p(recency),'prior_engineered')
        for label,lo,hi in [('0_365',0,365),('366_1095',365,1095),('1096_3000',1095,3000),('gt_3000',3000,np.inf)]:
            lower=recency.ge(lo) if lo==0 else recency.gt(lo)
            add(f'{prefix}_bin_{label}',(lower&recency.le(hi)).where(raw.notna()).astype(float),'prior_engineered')
    for name,source in [('has_prior_med','prior_med_courses'),('has_prior_rad','prior_rad_courses'),
                        ('has_prior_surgery','prior_surgery_count')]:
        if source in matrix: add(name,matrix[source].notna().astype(float),'prior_engineered')
    transitions=ecog_transition_features(source_tables['ECOG'],patient.index)
    for col in transitions: add(col,transitions[col],'ecog_markov')
    delta=matrix.get('ECOG_ECOG_risk_delta_last',pd.Series(np.nan,index=matrix.index))
    add('ECOG_valid_worsening',delta.gt(0).where(delta.notna()).astype(float),'ecog_markov')
    return matrix,families,recency_sources
''')

code('''
X_train,family6,recency_sources=engineer_matrix(train,train_tables)
X_test,_,_=engineer_matrix(test,test_tables)
X_test=X_test.reindex(columns=X_train.columns)
assert X_train.index.equals(train.index) and X_test.index.equals(test.index)
assert not X_train.columns.duplicated().any()

def usable(columns):
    return list(dict.fromkeys(c for c in columns if c in X_train and X_train[c].nunique(dropna=True)>1))

raw_core=usable([c for c in X_train if family6[c] in {'clinical','prior'}])
raw_dates=list(recency_sources.values())
core_no_dates=[c for c in raw_core if c not in raw_dates]
known_flags=usable([c for c in X_train if family6[c]=='prior_engineered' and c.endswith('_known')])
presence_flags=usable(['has_prior_med','has_prior_rad','has_prior_surgery'])
log_recency=usable([c for c in X_train if family6[c]=='prior_engineered' and c.endswith('_log_days_ago')])
bin_recency=usable([c for c in X_train if family6[c]=='prior_engineered' and '_bin_' in c])
days_recency=usable([c for c in X_train if family6[c]=='prior_engineered' and c.endswith('_days_ago') and not c.endswith('_log_days_ago')])
HYBRID_RECENCY=usable(core_no_dates+known_flags+presence_flags+log_recency+bin_recency+days_recency)
ECOG_COMPACT=usable(['ECOG_ECOG_baseline','ECOG_ECOG_latest','ECOG_valid_worsening','ECOG_ECOG_extreme'])
PRIMARY_COLUMNS=usable(HYBRID_RECENCY+ECOG_COMPACT+['ECOG_worsen_rate_30d'])
TRANSPORT_COLUMNS=usable(HYBRID_RECENCY+ECOG_COMPACT+['ECOG_ever_worsen'])
PRIOR_BLOCK=[c for c in PRIMARY_COLUMNS if family6[c]=='prior_engineered']
ECOG_BLOCK=[c for c in PRIMARY_COLUMNS if family6[c] in {'ecog','ecog_markov'}]

views=pd.DataFrame([
    {'view':'M05 primary','features':len(PRIMARY_COLUMNS),'median_train_coverage_%':100*X_train[PRIMARY_COLUMNS].notna().mean().median()},
    {'view':'transport ever-worsen','features':len(TRANSPORT_COLUMNS),'median_train_coverage_%':100*X_train[TRANSPORT_COLUMNS].notna().mean().median()},
])
display(views.round(1))
print('Patient matrices:',X_train.shape,X_test.shape,'| primary:',len(PRIMARY_COLUMNS),'| transport:',len(TRANSPORT_COLUMNS))
assert len(PRIMARY_COLUMNS)>20 and set(PRIMARY_COLUMNS).issubset(X_test.columns)
if not SMOKE:
    assert len(PRIMARY_COLUMNS)==74 and len(TRANSPORT_COLUMNS)==74, 'Frozen M05 feature contract changed.'
''')

md('''
## 3 · Hidden-domain transport audit

Coverage gaps are more actionable than raw test frequencies. For each selected feature, compare registry training coverage with test coverage inside each study type, calculate train-referenced PSI, KS distance and out-of-range fraction. On the six placeholders, tables are execution diagnostics only.
''')

code('''
def population_stability_index(reference,target,bins=10):
    a=pd.to_numeric(reference,errors='coerce'); b=pd.to_numeric(target,errors='coerce')
    valid=a.dropna()
    if valid.nunique()<2: return np.nan
    edges=np.unique(valid.quantile(np.linspace(0,1,bins+1)).to_numpy(float))
    if len(edges)<3: return np.nan
    edges[0],edges[-1]=-np.inf,np.inf
    ac=pd.cut(a,edges,include_lowest=True).value_counts(normalize=True,sort=False)
    bc=pd.cut(b,edges,include_lowest=True).value_counts(normalize=True,sort=False).reindex(ac.index,fill_value=0)
    miss_a=a.isna().mean(); miss_b=b.isna().mean()
    pa=np.r_[ac.to_numpy(float)*(1-miss_a),miss_a]
    pb=np.r_[bc.to_numpy(float)*(1-miss_b),miss_b]
    pa=np.clip(pa,1e-6,None); pb=np.clip(pb,1e-6,None)
    return float(np.sum((pb-pa)*np.log(pb/pa)))

shift_rows=[]
for study in sorted(test_study.unique()):
    mask=test_study.eq(study)
    for col in PRIMARY_COLUMNS:
        tr=pd.to_numeric(X_train[col],errors='coerce'); te=pd.to_numeric(X_test.loc[mask,col],errors='coerce')
        tr_valid=tr.dropna(); te_valid=te.dropna()
        ks=ks_2samp(tr_valid,te_valid).statistic if len(tr_valid)>=20 and len(te_valid)>=20 else np.nan
        outside=((te_valid<tr_valid.min())|(te_valid>tr_valid.max())).mean() if len(te_valid) and len(tr_valid) else np.nan
        shift_rows.append({'studytype':int(study),'feature':col,'family':family6[col],
                           'train_coverage_%':100*tr.notna().mean(),'test_coverage_%':100*te.notna().mean(),
                           'coverage_gap_pp':100*(te.notna().mean()-tr.notna().mean()),
                           'psi':population_stability_index(tr,te),'ks':ks,'outside_train_range_%':100*outside})
shift=pd.DataFrame(shift_rows)
display(shift.groupby(['studytype','family']).agg(features=('feature','size'),
        median_coverage_gap_pp=('coverage_gap_pp','median'),median_psi=('psi','median'),
        median_ks=('ks','median')).round(3))

if PLACEHOLDER:
    print('PLACEHOLDER GUARD: shift magnitudes above are not population evidence.')
else:
    for study in sorted(test_study.unique()):
        print('Largest shifts — STUDYTYPE',study)
        display(shift.loc[shift.studytype.eq(study)].sort_values(['psi','coverage_gap_pp'],ascending=[False,True]).head(20).round(3))

fig,axes=plt.subplots(1,max(test_study.nunique(),1),figsize=(7*max(test_study.nunique(),1),5),squeeze=False)
for ax,study in zip(axes.ravel(),sorted(test_study.unique())):
    plot=shift.loc[shift.studytype.eq(study)].copy().sort_values('coverage_gap_pp').head(20)
    ax.barh(plot.feature,plot.coverage_gap_pp,color=np.where(plot.coverage_gap_pp>=0,COLORS[2],COLORS[4]))
    ax.axvline(0,color='black',lw=1); ax.set_title(f'Coverage shift: STUDYTYPE {study}'); ax.set_xlabel('Test − train coverage (pp)')
plt.tight_layout(); plt.show()
''')

md('''
## 4 · Untouched confirmation folds and fold-ensemble models

Seeds 811, 1601 and 4093 were not used by M04/M05. Hyperparameters and the 75/25 blend are frozen. Every training-fold transform is fitted only on that fold. Each fold predicts the hidden test set; test risks are percentile-ranked inside `STUDYTYPE` before averaging because the competition metric is study-stratified.
''')

code('''
def harrell_c(time_values,event_values,risk_values):
    t=np.asarray(time_values,float); e=np.asarray(event_values,bool); r=np.asarray(risk_values,float)
    keep=np.isfinite(t)&np.isfinite(r)
    if keep.sum()<3 or e[keep].sum()==0: return np.nan
    return float(concordance_index_censored(e[keep],t[keep],r[keep])[0])

def rank01(values):
    return pd.Series(np.asarray(values,float)).rank(method='average',pct=True).to_numpy()

def rank_within_study(values,study):
    frame=pd.DataFrame({'risk':np.asarray(values,float),'study':np.asarray(study)})
    return frame.groupby('study').risk.rank(method='average',pct=True).to_numpy()

time_bin=pd.qcut(duration.rank(method='first'),4,labels=False)
strata=event.astype(str)+'_'+time_bin.astype(str)
fold_plan={}; balance=[]
for seed in M06_SEEDS:
    splitter=StratifiedKFold(n_splits=M06_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
        fold_plan[seed,fold]=(tr,va)
        balance.append({'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                        'median_duration':float(duration.iloc[va].median())})
display(pd.DataFrame(balance).groupby('seed').agg(events_min=('events','min'),events_max=('events','max'),
        duration_min=('median_duration','min'),duration_max=('median_duration','max')).round(1))
''')

code('''
def fold_columns(columns,tr):
    return [c for c in columns if X_train.iloc[tr][c].notna().any() and X_train.iloc[tr][c].nunique(dropna=True)>1]

def apply_block_dropout(frame,seed,prior_probability=.25,ecog_probability=.15):
    result=frame.copy(); rng=np.random.default_rng(seed)
    prior_rows=rng.random(len(result))<prior_probability
    ecog_rows=rng.random(len(result))<ecog_probability
    pcols=[c for c in result if c in PRIOR_BLOCK]; ecols=[c for c in result if c in ECOG_BLOCK]
    if pcols: result.loc[prior_rows,pcols]=np.nan
    if ecols: result.loc[ecog_rows,ecols]=np.nan
    return result

def fit_cox_fold(columns,tr,va,seed,dropout=False):
    cols=fold_columns(columns,tr)
    a=X_train.iloc[tr][cols].copy(); b=X_train.iloc[va][cols].copy(); q=X_test[cols].copy()
    if dropout: a=apply_block_dropout(a,seed)
    imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=False)
    az=imputer.fit_transform(a); bz=imputer.transform(b); qz=imputer.transform(q)
    scaler=StandardScaler(); az=scaler.fit_transform(az); bz=scaler.transform(bz); qz=scaler.transform(qz)
    outcome=Surv.from_arrays(event.iloc[tr].astype(bool).to_numpy(),duration.iloc[tr].to_numpy(float))
    model=CoxnetSurvivalAnalysis(l1_ratio=.10,alphas=[.10],max_iter=100000,tol=1e-7)
    model.fit(az,outcome)

    stress={}
    for block,block_columns in {'prior_masked':PRIOR_BLOCK,'ecog_masked':ECOG_BLOCK}.items():
        masked=b.copy(); selected=[c for c in cols if c in block_columns]
        if selected: masked.loc[:,selected]=np.nan
        stress[block]=model.predict(scaler.transform(imputer.transform(masked)))
    return model.predict(bz),model.predict(qz),stress

def fit_aft_fold(columns,tr,va,seed):
    cols=fold_columns(columns,tr)
    dtrain=xgb.DMatrix(X_train.iloc[tr][cols],feature_names=cols)
    dvalid=xgb.DMatrix(X_train.iloc[va][cols],feature_names=cols)
    dtest=xgb.DMatrix(X_test[cols],feature_names=cols)
    lower=duration.iloc[tr].to_numpy(float); upper=np.where(event.iloc[tr].to_numpy(bool),lower,np.inf)
    dtrain.set_float_info('label_lower_bound',lower); dtrain.set_float_info('label_upper_bound',upper)
    params={'objective':'survival:aft','eval_metric':'aft-nloglik','aft_loss_distribution':'normal',
            'aft_loss_distribution_scale':1.0,'max_depth':2,'eta':.03,'min_child_weight':20,
            'subsample':.8,'colsample_bytree':.75,'alpha':.2,'lambda':5,
            'tree_method':'hist','nthread':2,'seed':int(seed)}
    model=xgb.train(params,dtrain,num_boost_round=AFT_ROUNDS,verbose_eval=False)
    return -model.predict(dvalid),-model.predict(dtest)
''')

md('''
## 5 · Execute the frozen ensemble

The block-dropout model masks 25% of prior-recency blocks and 15% of ECOG blocks during training. It is evaluated on normal and block-masked validation data but remains a separate experimental submission.
''')

code('''
oof={}; test_fold_ranks={'cox':[],'aft':[],'transport':[],'dropout':[]}
fold_rows=[]; stress_rows=[]; started=time.time()
for seed in M06_SEEDS:
    seed_predictions={name:np.full(len(train),np.nan) for name in ['cox','aft','transport','dropout']}
    for fold in range(1,M06_FOLDS+1):
        tr,va=fold_plan[seed,fold]; fold_seed=seed*100+fold
        cox_val,cox_test,cox_stress=fit_cox_fold(PRIMARY_COLUMNS,tr,va,fold_seed,dropout=False)
        aft_val,aft_test=fit_aft_fold(PRIMARY_COLUMNS,tr,va,fold_seed)
        transport_val,transport_test,_=fit_cox_fold(TRANSPORT_COLUMNS,tr,va,fold_seed,dropout=False)
        dropout_val,dropout_test,dropout_stress=fit_cox_fold(PRIMARY_COLUMNS,tr,va,fold_seed,dropout=True)
        values={'cox':cox_val,'aft':aft_val,'transport':transport_val,'dropout':dropout_val}
        tests={'cox':cox_test,'aft':aft_test,'transport':transport_test,'dropout':dropout_test}
        for name,risk in values.items():
            seed_predictions[name][va]=risk
            fold_rows.append({'seed':seed,'fold':fold,'candidate':name,
                              'fold_c':harrell_c(duration.iloc[va],event.iloc[va],risk)})
        fold_blend=.75*rank01(cox_val)+.25*rank01(aft_val)
        fold_rows.append({'seed':seed,'fold':fold,'candidate':'blend',
                          'fold_c':harrell_c(duration.iloc[va],event.iloc[va],fold_blend)})
        for name,risk in tests.items(): test_fold_ranks[name].append(rank_within_study(risk,test_study))
        for block in ['prior_masked','ecog_masked']:
            stress_rows.append({'seed':seed,'fold':fold,'model':'standard','block':block,
                'c_index':harrell_c(duration.iloc[va],event.iloc[va],cox_stress[block])})
            stress_rows.append({'seed':seed,'fold':fold,'model':'dropout','block':block,
                'c_index':harrell_c(duration.iloc[va],event.iloc[va],dropout_stress[block])})
    for name,risk in seed_predictions.items(): oof[name,seed]=risk
    oof['blend',seed]=.75*rank01(seed_predictions['cox'])+.25*rank01(seed_predictions['aft'])

fold_scores=pd.DataFrame(fold_rows); stress_scores=pd.DataFrame(stress_rows)
repeat_scores=pd.DataFrame([{'candidate':name,'seed':seed,
    'pooled_c':harrell_c(duration,event,risk)} for (name,seed),risk in oof.items()])
summary=repeat_scores.groupby('candidate').pooled_c.agg(['mean','std','min','max']).sort_values('mean',ascending=False)
summary['std']=summary['std'].fillna(0.0)
summary['worst_fold']=fold_scores.groupby('candidate').fold_c.min().reindex(summary.index)
display(summary.round(4))

pivot=repeat_scores.pivot(index='seed',columns='candidate',values='pooled_c')
paired=pd.DataFrame({
    'comparison':['blend − Cox','transport − Cox','dropout − Cox'],
    'mean_delta':[(pivot['blend']-pivot['cox']).mean(),(pivot['transport']-pivot['cox']).mean(),
                  (pivot['dropout']-pivot['cox']).mean()],
    'wins':[int((pivot['blend']>pivot['cox']).sum()),int((pivot['transport']>pivot['cox']).sum()),
            int((pivot['dropout']>pivot['cox']).sum())],
    'worst_delta':[(pivot['blend']-pivot['cox']).min(),(pivot['transport']-pivot['cox']).min(),
                   (pivot['dropout']-pivot['cox']).min()],
})
display(paired.round(4))
print('Training elapsed minutes:',round((time.time()-started)/60,2))
''')

md('''
## 6 · Confirmation uncertainty and block-dropout stress

Bootstrap patients using repeat-averaged OOF ranks. The primary blend remains frozen even if a new seed fluctuates. Block dropout is promoted only as an optional diagnostic if normal-C loss is at most 0.002 and mean masked-validation C improves by at least 0.005.
''')

code('''
oof_mean={name:np.mean([rank01(oof[name,seed]) for seed in M06_SEEDS],axis=0)
          for name in ['cox','aft','transport','dropout','blend']}
rng=np.random.default_rng(606); bootstrap=[]
for _ in range(50 if SMOKE else 1000):
    idx=rng.choice(len(train),len(train),replace=True)
    c0=harrell_c(duration.iloc[idx],event.iloc[idx],oof_mean['cox'][idx])
    bootstrap.append({'blend_minus_cox':harrell_c(duration.iloc[idx],event.iloc[idx],oof_mean['blend'][idx])-c0,
                      'transport_minus_cox':harrell_c(duration.iloc[idx],event.iloc[idx],oof_mean['transport'][idx])-c0,
                      'dropout_minus_cox':harrell_c(duration.iloc[idx],event.iloc[idx],oof_mean['dropout'][idx])-c0})
bootstrap=pd.DataFrame(bootstrap)
bootstrap_summary=[]
for col,label in [('blend_minus_cox','blend − Cox'),('transport_minus_cox','transport − Cox'),
                  ('dropout_minus_cox','dropout − Cox')]:
    bootstrap_summary.append({'comparison':label,'mean_delta':bootstrap[col].mean(),
        'low_95':bootstrap[col].quantile(.025),'high_95':bootstrap[col].quantile(.975),
        'probability_positive':(bootstrap[col]>0).mean()})
bootstrap_summary=pd.DataFrame(bootstrap_summary)
display(bootstrap_summary.round(4))

normal=fold_scores.loc[fold_scores.candidate.isin(['cox','dropout']),['seed','fold','candidate','fold_c']]
normal=normal.assign(model=normal.candidate.map({'cox':'standard','dropout':'dropout'})).drop(columns='candidate')
stress_eval=stress_scores.merge(normal,on=['seed','fold','model'],how='left')
stress_eval['delta_vs_normal']=stress_eval.c_index-stress_eval.fold_c
stress_summary=(stress_eval.groupby(['model','block'])
                .agg(masked_c=('c_index','mean'),delta_vs_normal=('delta_vs_normal','mean'),
                     worst_delta=('delta_vs_normal','min')).reset_index())
display(stress_summary.round(4))

normal_loss=summary.loc['dropout','mean']-summary.loc['cox','mean']
masked_means=stress_eval.groupby('model').c_index.mean()
masked_gain=masked_means.get('dropout',np.nan)-masked_means.get('standard',np.nan)
DROPOUT_GATE=bool(normal_loss>=-.002 and masked_gain>=.005)
print('Block-dropout gate:',DROPOUT_GATE,'| normal ΔC:',round(normal_loss,4),'| masked mean ΔC:',round(masked_gain,4))
''')

md('''
## 7 · OOF separation and residual failure slices

These are untouched-seed OOF predictions for the frozen blend. Risk-group survival curves are descriptive validation, not calibrated patient probabilities or causal treatment evidence.
''')

code('''
from lifelines import KaplanMeierFitter

final_oof=oof_mean['blend']
decile=pd.qcut(final_oof,10,labels=False,duplicates='drop')
band=pd.Series(pd.cut(decile,[-1,1,7,9],labels=['lowest 20%','middle 60%','highest 20%']),index=train.index)
separation=[]; fig,ax=plt.subplots(figsize=(9,5))
for color,name in zip([COLORS[2],COLORS[0],COLORS[4]],band.cat.categories):
    mask=band.eq(name); km=KaplanMeierFitter(label=f'{name} (n={mask.sum()})').fit(duration[mask],event[mask])
    km.plot(ax=ax,ci_show=False,color=color)
    separation.append({'band':str(name),'n':int(mask.sum()),'events':int(event[mask].sum()),
                       'event_free_365d_after_landmark':float(km.predict(365)),
                       'event_free_730d_after_landmark':float(km.predict(730))})
ax.set(title='M06 untouched-seed OOF separation — frozen 75/25 blend',xlabel='Days after Day 99',
       ylabel='Event-free estimate',ylim=(0,1.02)); plt.tight_layout(); plt.show()
display(pd.DataFrame(separation).set_index('band').round(3))

has_prior=X_train.get('has_prior_med',pd.Series(0,index=X_train.index)).eq(1).to_numpy()
has_ecog=X_train.get('ECOG_transition_available',pd.Series(0,index=X_train.index)).eq(1).to_numpy()
slices={'PriorMED available':has_prior,'PriorMED absent':~has_prior,
        'Valid ECOG transition':has_ecog,'No valid ECOG transition':~has_ecog,
        'AGEGROUP < 3':X_train.AGEGROUP.lt(3).to_numpy(),'AGEGROUP >= 3':X_train.AGEGROUP.ge(3).to_numpy(),
        'METALOC4 = 0':X_train.METALOC4.eq(0).to_numpy(),'METALOC4 = 1':X_train.METALOC4.eq(1).to_numpy()}
slice_rows=[]
for name,mask in slices.items():
    idx=np.where(mask)[0]
    slice_rows.append({'slice':name,'n':len(idx),'events':int(event.iloc[idx].sum()),
                       'c_index':harrell_c(duration.iloc[idx],event.iloc[idx],final_oof[idx])})
slices_df=pd.DataFrame(slice_rows).sort_values('c_index',ascending=False)
display(slices_df.round(4))
''')

md('''
## 8 · Fold-ensemble test risks

Average fold-specific percentile ranks, then rank once more inside each test `STUDYTYPE`. The blend combines already ranked Cox and AFT predictions, preserving the metric's direction: larger `prediction` means earlier progression.
''')

code('''
test_risk={name:rank_within_study(np.mean(np.vstack(values),axis=0),test_study)
           for name,values in test_fold_ranks.items()}
test_risk['blend']=rank_within_study(.75*test_risk['cox']+.25*test_risk['aft'],test_study)

prediction_audit=[]
for study in sorted(test_study.unique()):
    mask=test_study.eq(study).to_numpy()
    for name,risk in test_risk.items():
        prediction_audit.append({'studytype':int(study),'candidate':name,'n':int(mask.sum()),
                                 'min':float(risk[mask].min()),'median':float(np.median(risk[mask])),
                                 'max':float(risk[mask].max()),'unique':int(np.unique(risk[mask]).size)})
prediction_audit=pd.DataFrame(prediction_audit)
display(prediction_audit.round(4))

correlations=[]
for study in sorted(test_study.unique()):
    mask=test_study.eq(study).to_numpy()
    if mask.sum()>2:
        corr=pd.DataFrame({k:v[mask] for k,v in test_risk.items()}).corr(method='spearman')
        correlations.append(corr.assign(studytype=study).reset_index(names='candidate'))
        print('Spearman prediction agreement — STUDYTYPE',study); display(corr.round(3))
assert all(np.isfinite(values).all() for values in test_risk.values())
''')

md('''
## 9 · Write and validate submission files

`submission.csv` is the frozen M05 75/25 blend. Alternatives are intentionally separate so leaderboard evidence cannot be confused with the locked primary decision.
''')

code('''
sample_path=DATA_ROOT/'sample_submission.csv'
sample=pd.read_csv(sample_path,dtype={'USUBJID':'string'}) if sample_path.is_file() else pd.DataFrame({'USUBJID':test.index})
assert sample.USUBJID.notna().all() and sample.USUBJID.is_unique
assert set(sample.USUBJID)==set(test.index)

def write_submission(filename,risk):
    mapping=pd.Series(np.asarray(risk,float),index=test.index)
    output=pd.DataFrame({'USUBJID':sample.USUBJID,'prediction':sample.USUBJID.map(mapping)})
    assert list(output.columns)==['USUBJID','prediction'] and len(output)==len(test)
    assert output.USUBJID.is_unique and output.prediction.notna().all() and np.isfinite(output.prediction).all()
    path=OUTPUT_DIR/filename; output.to_csv(path,index=False)
    reread=pd.read_csv(path,dtype={'USUBJID':'string'})
    assert reread.shape==output.shape and set(reread.USUBJID)==set(test.index) and np.isfinite(reread.prediction).all()
    return path,output

submission_files={}
for filename,key in [('submission.csv','blend'),('submission_cox.csv','cox'),
                     ('submission_transport.csv','transport'),('submission_dropout_experimental.csv','dropout')]:
    path,frame=write_submission(filename,test_risk[key]); submission_files[key]=str(path)
    print(filename,'->',path,'| rows:',len(frame),'| finite:',frame.prediction.notna().all())

display(pd.read_csv(OUTPUT_DIR/'submission.csv',dtype={'USUBJID':'string'}).head())
''')

md('''
## 10 · Reproducibility manifest and handoff

Save configuration, untouched-CV evidence, shift summaries and file paths. The block-dropout file remains experimental even when its diagnostic gate passes; leaderboard comparison must be recorded explicitly.
''')

code('''
summary.reset_index().to_csv(OUTPUT_DIR/'m06_untouched_cv_summary.csv',index=False)
shift.to_csv(OUTPUT_DIR/'m06_transport_shift_audit.csv',index=False)
slices_df.to_csv(OUTPUT_DIR/'m06_failure_slices.csv',index=False)

manifest={
    'data':{'train_rows':len(train),'test_rows':len(test),'test_study_counts':test_study.value_counts().sort_index().to_dict(),
            'synthetic_placeholder':PLACEHOLDER},
    'configuration':{'seeds':list(M06_SEEDS),'folds':M06_FOLDS,'aft_rounds':AFT_ROUNDS,
                     'primary_features':len(PRIMARY_COLUMNS),'transport_features':len(TRANSPORT_COLUMNS),
                     'cox_alpha':.10,'cox_l1_ratio':.10,'blend_weights':{'cox':.75,'aft':.25}},
    'untouched_cv':{name:{k:float(v) for k,v in row.items() if pd.notna(v)}
                    for name,row in summary.to_dict(orient='index').items()},
    'dropout_diagnostic':{'gate_passed':DROPOUT_GATE,'normal_delta':float(normal_loss),'masked_mean_delta':float(masked_gain)},
    'submissions':submission_files,
    'primary_submission':'submission.csv',
    'notes':['Higher prediction means shorter expected progression-free survival.',
             'Downloaded six-patient test is synthetic and not population evidence.',
             'No hidden outcomes or placeholder prevalence were used for model selection.'],
}
(OUTPUT_DIR/'M06_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:int(x) if isinstance(x,np.integer) else float(x)))
display(pd.Series({'primary_submission':submission_files['blend'],'cox_alternative':submission_files['cox'],
                   'transport_alternative':submission_files['transport'],'dropout_experimental':submission_files['dropout'],
                   'manifest':str(OUTPUT_DIR/'M06_MANIFEST.json'),'dropout_gate':DROPOUT_GATE},name='M06 handoff').to_frame())
print('M06 complete. Submit submission.csv first; keep Cox and transport files as controlled alternatives.')
''')

metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.11'},
}
notebook={'cells':cells,'metadata':metadata,'nbformat':4,'nbformat_minor':5}
path=ROOT/'notebooks/NOVARTIS_M06_TRANSPORT_SUBMISSION_MASTER.ipynb'
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print(path,len(cells),'cells')
