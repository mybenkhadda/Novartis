"""Generate the M07 evidence-guided ranking and residual-analysis master notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).parent
cells = []


def md(source):
    cells.append({
        "cell_type": "markdown", "id": f"m07-{len(cells)+1:03d}", "metadata": {},
        "source": dedent(source).strip("\n").splitlines(keepends=True),
    })


def code(source):
    cells.append({
        "cell_type": "code", "id": f"m07-{len(cells)+1:03d}",
        "execution_count": None, "metadata": {}, "outputs": [],
        "source": dedent(source).strip("\n").splitlines(keepends=True),
    })


md(r'''
# Novartis M07 — Evidence-guided survival ranking master notebook

M07 is a standalone Kaggle/Colab experiment and submission notebook. It tests whether the M06 plateau is caused by incomplete clinical representation, objective mismatch, or registry-to-trial transport.

**Primary estimand**

For patient $i$, learn a risk score $r_i=f(X_i)$ from baseline and records through Day 99. Larger risk means earlier progression. The target is the censored pair $(T_i,\delta_i)$, not a binary label. All selection is evaluated with Harrell's concordance using exactly the competition direction.

**Architecture**

1. A leakage-safe feature store with baseline disease burden, prior-treatment tempo, Day-99 trajectories, and masked-code composition.
2. Three complementary objectives: elastic-net Cox, shallow CatBoost Cox, and CatBoost PairLogit using exact permissible survival pairs.
3. Separate full registry and common-support trial-safe views.
4. Repeated patient-level CV, block ablations, fold-only preprocessing and rank blending.
5. Survival-specific residual analysis based on each patient's discordant permissible pairs.
6. Controlled submissions that change one study-type component at a time.

Clinical names are used only where the competition codebook establishes meaning. Masked metastatic sites and prior-drug classes remain anonymous.
''')

md('''
## 0 · Runtime setup

Kaggle usually includes CatBoost. `scikit-survival` must be compatible with the installed scikit-learn version. If the imports fail on Python 3.13, run the commented installation line, restart the kernel, then run the notebook from the first cell. The final rerun should be saved with all dependencies available offline.
''')

code('''
# Uncomment only in an internet-enabled setup session, then RESTART the kernel.
# %pip install -q --upgrade "scikit-learn>=1.9,<1.10" "scikit-survival>=0.28,<0.29" "catboost>=1.2,<1.3" "lifelines>=0.30"
''')

code('''
from pathlib import Path
from dataclasses import dataclass
import itertools, json, math, os, platform, random, re, sys, time, warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from scipy.stats import ks_2samp, spearmanr

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.linear_model import CoxnetSurvivalAnalysis
from catboost import CatBoostRegressor, CatBoostRanker, Pool

warnings.filterwarnings('ignore', category=FutureWarning)
pd.set_option('display.max_columns', 100)
pd.set_option('display.max_rows', 100)
sns.set_theme(style='whitegrid', context='notebook')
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
SMOKE=os.getenv('NOVARTIS_M07_SMOKE')=='1'
FAST_MODE=SMOKE or os.getenv('NOVARTIS_M07_FAST')=='1'
SEEDS=(107,) if SMOKE else ((107,509) if FAST_MODE else (107,509,2027,4093,8191))
N_FOLDS=3 if SMOKE else 5
CAT_ITERATIONS=35 if SMOKE else (250 if FAST_MODE else 550)
PAIR_ITERATIONS=35 if SMOKE else (220 if FAST_MODE else 450)
PAIR_CAP=3000 if SMOKE else (100000 if FAST_MODE else 300000)
BOOTSTRAPS=30 if SMOKE else (300 if FAST_MODE else 1500)
OUTPUT_DIR=Path(os.getenv('NOVARTIS_OUTPUT_DIR') or ('/kaggle/working' if Path('/kaggle/working').is_dir() else './outputs'))
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

np.random.seed(107); random.seed(107)
print('Data root:',DATA_ROOT)
print('Mode:', 'SMOKE' if SMOKE else ('FAST' if FAST_MODE else 'FULL'))
print('Seeds:',SEEDS,'| folds:',N_FOLDS,'| CatBoost:',CAT_ITERATIONS,'| pair cap:',PAIR_CAP)
print('Python:',platform.python_version(),'| output:',OUTPUT_DIR)
''')

md('''
## 1 · Data contract and leakage firewall

Every feature date must be no later than Day 99. Blank prior-treatment dates are allowed because later endings are masked and some historical dates are unknown. The downloaded six-patient test set is a schema fixture only; no population conclusion is drawn from it.
''')

code('''
def read_indexed(path,targets=False):
    frame=pd.read_csv(path,dtype={'USUBJID':'string'}).set_index('USUBJID',verify_integrity=True)
    assert frame.index.notna().all() and frame.index.str.fullmatch(r'[0-9a-f]{16}').all(), path
    if targets:
        assert {'PROGRESS','PROGRESSDAY','STUDYTYPE'}.issubset(frame.columns)
    else:
        assert not {'PROGRESS','PROGRESSDAY'}.intersection(frame.columns)
    return frame

def parse_feature_day(series,field):
    raw=series.astype('string').str.strip().replace('',pd.NA)
    numeric=pd.to_numeric(raw,errors='coerce')
    bad=raw.notna() & numeric.isna()
    if bad.any(): raise ValueError(f'{field}: nonnumeric dates {raw[bad].head(3).tolist()}')
    if numeric.dropna().gt(99).any(): raise ValueError(f'{field}: feature date after Day 99')
    return numeric

train=read_indexed(DATA_ROOT/'train.csv',targets=True)
test=read_indexed(DATA_ROOT/'test.csv',targets=False)
event=pd.to_numeric(train.PROGRESS,errors='raise').astype(int)
observed_time=pd.to_numeric(train.PROGRESSDAY,errors='raise').astype(float)
post_landmark_time=observed_time-99.0
test_study=pd.to_numeric(test.STUDYTYPE,errors='raise').astype(int)
assert event.isin([0,1]).all() and np.isfinite(observed_time).all() and post_landmark_time.gt(0).all()
assert train.STUDYTYPE.eq(2).all() and test_study.isin([1,2]).all()
PLACEHOLDER=len(test)<=10

for split_name,frame in [('train.csv',train),('test.csv',test)]:
    for col in [c for c in frame if c.endswith('DAY') and c!='PROGRESSDAY']:
        parse_feature_day(frame[col],f'{split_name}:{col}')

def load_tables(split,index):
    tables={}; audit=[]
    for name,primary_day in TABLE_DAYS.items():
        path=DATA_ROOT/split/f'{name}.csv'
        frame=pd.read_csv(path,dtype={'USUBJID':'string'})
        assert {'USUBJID',primary_day}.issubset(frame.columns),path
        assert frame.USUBJID.notna().all() and frame.USUBJID.isin(index).all(),name
        primary=parse_feature_day(frame[primary_day],f'{split}/{name}.{primary_day}')
        for col in [c for c in frame if c.endswith('DAY') and c!=primary_day]:
            parse_feature_day(frame[col],f'{split}/{name}.{col}')
        tables[name]=frame
        visits=frame.groupby('USUBJID')[primary_day].nunique()
        audit.append({'split':split,'table':name,'rows':len(frame),'patients':frame.USUBJID.nunique(),
                      'coverage_%':100*frame.USUBJID.nunique()/max(len(index),1),
                      'patients_2plus_days':int((visits>=2).sum()),
                      'missing_primary_day':int(primary.isna().sum()),
                      'day_min':primary.min(),'day_max':primary.max()})
    return tables,audit

train_tables,audit_train=load_tables('train',train.index)
test_tables,audit_test=load_tables('test',test.index)
table_audit=pd.DataFrame(audit_train+audit_test)

print(f'Train: {len(train):,} | events: {event.sum():,} | censored: {(1-event).sum():,}')
print('Test:',len(test),'| study types:',test_study.value_counts().sort_index().to_dict(),'| placeholder:',PLACEHOLDER)
display(table_audit.pivot(index='table',columns='split',values=['rows','patients','coverage_%']).round(1))
''')

code('''
# Schema audit: columns constant in labeled training cannot have an estimated effect.
train_base=train.drop(columns=['PROGRESS','PROGRESSDAY'])
assert set(train_base.columns).issubset(test.columns)
unlearnable=[]
for col in train_base.columns.intersection(test.columns):
    if col=='STUDYTYPE': continue
    tr=pd.to_numeric(train_base[col],errors='coerce')
    te=pd.to_numeric(test[col],errors='coerce')
    if tr.nunique(dropna=False)<=1 and te.nunique(dropna=False)>1:
        unlearnable.append(col)
print('Train-constant but test-active aliases:',len(unlearnable))
if unlearnable: display(pd.DataFrame({'excluded_unlearnable_alias':unlearnable}).head(100))
''')

md('''
## 2 · Feature factory

The feature factory is applied independently to train and test. It never assigns anatomical or therapeutic meaning to masked indices. Same-day repeated measurements are collapsed before longitudinal summaries. Positive trajectory values are oriented toward worse condition wherever the scale direction is known.
''')

code('''
COUNT_FAMILIES={
    'SAESOC_':'SAECOUNT','SAEHLG_':'SAECOUNT',
    'CTCSOC_':'CTCCOUNT','CTCHLG_':'CTCCOUNT',
    'MHSOC_':'MHCOUNT','MHHLG_':'MHCOUNT','CMATC_':'CMCOUNT'
}

def _numeric(series):
    return pd.to_numeric(series,errors='coerce').replace([np.inf,-np.inf],np.nan)

def _entropy_rows(frame):
    values=frame.fillna(0).clip(lower=0).to_numpy(float)
    total=values.sum(axis=1,keepdims=True)
    p=np.divide(values,total,out=np.zeros_like(values),where=total>0)
    terms=np.zeros_like(p); positive=p>0
    terms[positive]=p[positive]*np.log(p[positive])
    return pd.Series(-terms.sum(axis=1),index=frame.index)

def baseline_features(patient):
    raw=patient.drop(columns=['PROGRESS','PROGRESSDAY','STUDYTYPE'],errors='ignore').copy()
    raw=raw.apply(pd.to_numeric,errors='coerce')
    raw=raw.drop(columns=[c for c in unlearnable if c in raw],errors='ignore')
    families={}
    for col in raw:
        if col.startswith(('SAE','CTC','MH','CMATC_')): families[col]='coded'
        elif col.startswith('THERAPY'): families[col]='therapy'
        else: families[col]='clinical'

    # Convert structural blank category counts to zero only when the documented family total is zero.
    for prefix,total_col in COUNT_FAMILIES.items():
        cols=[c for c in raw if c.startswith(prefix)]
        if not cols: continue
        total=_numeric(patient[total_col]) if total_col in patient else pd.Series(np.nan,index=patient.index)
        raw.loc[total.eq(0),cols]=raw.loc[total.eq(0),cols].fillna(0)
        block=raw[cols]
        coded_total=block.sum(axis=1,min_count=1)
        raw[f'{prefix}nonzero_count']=(block.fillna(0)>0).sum(axis=1)
        raw[f'{prefix}coded_total']=coded_total
        raw[f'{prefix}max_count']=block.max(axis=1,skipna=True)
        raw[f'{prefix}entropy']=_entropy_rows(block).where(coded_total.gt(0))
        raw[f'{prefix}dominant_share']=(block.max(axis=1,skipna=True)/coded_total).where(coded_total.gt(0))
        raw[f'{prefix}positive_uncoded']=((total>0)&block.isna().all(axis=1)).astype(float)
        for col in raw.columns[-6:]: families[col]='coded_summary'

    sites=[c for c in [f'METALOC{i}' for i in range(1,7)] if c in raw]
    if sites:
        raw['metastatic_site_count']=raw[sites].sum(axis=1,min_count=1)
        raw['metastatic_pattern_code']=sum(raw[c].fillna(0).clip(0,1)*(2**i) for i,c in enumerate(sites))
        families.update({'metastatic_site_count':'clinical','metastatic_pattern_code':'clinical'})
    receptors=[c for c in [f'RECSTATUS{i}' for i in range(1,4)] if c in raw]
    if receptors:
        raw['receptor_positive_count']=raw[receptors].sum(axis=1,min_count=1)
        raw['receptor_pattern_code']=sum(raw[c].fillna(0).clip(0,1)*(2**i) for i,c in enumerate(receptors))
        families.update({'receptor_positive_count':'clinical','receptor_pattern_code':'clinical'})
    if {'STAGEINIT','STAGEBSL'}.issubset(raw):
        raw['stage_delta']=raw.STAGEBSL-raw.STAGEINIT
        raw['de_novo_stage4_proxy']=raw.STAGEINIT.eq(8).astype(float)
        raw['baseline_stage4']=raw.STAGEBSL.eq(8).astype(float)
        families.update({k:'clinical' for k in ['stage_delta','de_novo_stage4_proxy','baseline_stage4']})
    if 'STAGEINITDAY' in raw:
        raw['diagnosis_to_baseline_days']=(-raw.STAGEINITDAY).clip(lower=0)
        raw['log_diagnosis_to_baseline']=np.log1p(raw['diagnosis_to_baseline_days'])
        families.update({'diagnosis_to_baseline_days':'tempo','log_diagnosis_to_baseline':'tempo'})
    if 'HISTGRAD' in raw:
        raw['histgrad_unknown']=raw.HISTGRAD.eq(99).astype(float)
        raw['HISTGRAD']=raw.HISTGRAD.replace(99,np.nan)
        families['histgrad_unknown']='clinical'
    return raw.replace([np.inf,-np.inf],np.nan),families
''')

code('''
def prior_features(tables,index):
    out={}; family={}
    def add(name,value,group='prior'):
        out[name]=value.reindex(index) if isinstance(value,pd.Series) else pd.Series(value,index=index)
        family[name]=group

    med=tables['PriorMED'].copy()
    if len(med):
        for col in [c for c in med if c!='USUBJID']:
            med[col]=_numeric(med[col])
        g=med.groupby('USUBJID')
        add('prior_med_courses',g.size())
        if 'PTMEDNAM' in med:
            add('prior_med_class_count',g.PTMEDNAM.nunique())
            for cls in range(1,7):
                flag=med.PTMEDNAM.eq(cls)
                add(f'prior_med_class_{cls}_count',flag.groupby(med.USUBJID).sum())
        start=med.get('PTMEDSTARTDAY',pd.Series(np.nan,index=med.index))
        end=med.get('PTMEDENDDAY',pd.Series(np.nan,index=med.index))
        add('prior_med_earliest_start',start.groupby(med.USUBJID).min())
        add('prior_med_latest_start',start.groupby(med.USUBJID).max())
        add('prior_med_started_postbaseline',start.gt(0).groupby(med.USUBJID).sum())
        for window in [365,730,1095]:
            add(f'prior_med_starts_last_{window}d',start.between(-window,0,inclusive='both').groupby(med.USUBJID).sum())
        known_duration=(end-start).where(end.ge(start))
        add('prior_med_total_known_duration',known_duration.groupby(med.USUBJID).sum(min_count=1))
        add('prior_med_longest_known_duration',known_duration.groupby(med.USUBJID).max())
        completed_end=end.where(end.le(0))
        last_completed=completed_end.groupby(med.USUBJID).max()
        add('treatment_free_interval',(-last_completed).clip(lower=0))
        add('prior_med_ongoing_or_masked',end.isna().groupby(med.USUBJID).sum())
        if 'PTMEDNAM' in med:
            for cls in range(1,7):
                mask=med.PTMEDNAM.eq(cls)
                add(f'prior_med_class_{cls}_known_duration',known_duration.where(mask).groupby(med.USUBJID).sum(min_count=1))
        if 'PTMEDBRESP' in med:
            add('prior_med_any_recorded_pd',med.PTMEDBRESP.eq(4).where(med.PTMEDBRESP.notna()).groupby(med.USUBJID).max())
            add('prior_med_best_response',med.PTMEDBRESP.groupby(med.USUBJID).min())
        if 'PTMEDREAS' in med:
            add('prior_med_any_progression_stop',med.PTMEDREAS.eq(1).where(med.PTMEDREAS.notna()).groupby(med.USUBJID).max())
        # Rapid exhaustion proxy; no biological names are assigned to masked classes.
        span=(-start.groupby(med.USUBJID).min()).clip(lower=90)/365.25
        add('prior_med_courses_per_year',g.size()/span)

    rad=tables['PriorRAD'].copy()
    if len(rad):
        for col in [c for c in rad if c!='USUBJID']: rad[col]=_numeric(rad[col])
        g=rad.groupby('USUBJID'); add('prior_rad_courses',g.size())
        if 'RADIOSTARTDAY' in rad: add('prior_rad_recency',(-g.RADIOSTARTDAY.max()).clip(lower=0))
        if 'RADIOENDDAY' in rad: add('prior_rad_last_end_recency',(-g.RADIOENDDAY.max()).clip(lower=0))
        if 'RADIOLOC' in rad:
            add('prior_rad_distinct_masked_sites',g.RADIOLOC.nunique())
            for cls in range(1,7): add(f'prior_rad_location_{cls}',rad.RADIOLOC.eq(cls).groupby(rad.USUBJID).max().astype(float))
        if 'RADIOSET' in rad:
            for cls in range(1,4): add(f'prior_rad_setting_{cls}',rad.RADIOSET.eq(cls).groupby(rad.USUBJID).max().astype(float))

    surgery=tables['PriorSUR'].copy()
    if len(surgery):
        for col in [c for c in surgery if c!='USUBJID']: surgery[col]=_numeric(surgery[col])
        g=surgery.groupby('USUBJID'); add('prior_surgery_count',g.size())
        if 'SURGERYDAY' in surgery: add('prior_surgery_recency',(-g.SURGERYDAY.max()).clip(lower=0))
        if 'SURGERYRESIDIS' in surgery:
            known=surgery.SURGERYRESIDIS.isin([0,1])
            add('prior_surgery_any_residual',surgery.SURGERYRESIDIS.eq(1).where(known).groupby(surgery.USUBJID).max())
            add('prior_surgery_unknown_residual',surgery.SURGERYRESIDIS.isin([98,99]).groupby(surgery.USUBJID).max().astype(float))
    return pd.DataFrame(out,index=index).apply(pd.to_numeric,errors='coerce'),family
''')

code('''
LONGITUDINAL_SPECS={
    'ECOG':{'ECOG':(1,1)},
    'VS':{'WEIGHT':(-1,None),'HEIGHT':(0,None),'HRTRATE':(1,None),'DIABP':(-1,None),'SYSBP':(-1,None)},
    'ECG':{'QTCFTIME':(1,None),'QTINTERV':(1,None),'QTINTERCAT':(1,0),
           'QRSINTERV':(1,None),'PRINTERV':(1,None),'RRINTERV':(0,None),'EGHEARTRAT':(1,None)},
    'QS1':{'SCORE1':(-1,10),'SCORE2':(-1,10),'SCORE3':(1,10)},
    'QS2':{'SCORE4':(1,10),'SCORE5':(-1,10)},
}
TABLE_FAMILY={'ECOG':'ecog','VS':'vitals','ECG':'ecg','QS1':'qol','QS2':'qol'}

def _slope_30d(day,value):
    keep=np.isfinite(day)&np.isfinite(value)
    x=np.asarray(day,float)[keep]; y=np.asarray(value,float)[keep]
    if np.unique(x).size<3: return np.nan
    return float(np.polyfit(x-x.mean(),y,1)[0]*30)

def _observed_auc(day,value):
    keep=np.isfinite(day)&np.isfinite(value)
    x=np.asarray(day,float)[keep]; y=np.asarray(value,float)[keep]
    order=np.argsort(x); x=x[order]; y=y[order]
    if np.unique(x).size<2 or x[-1]<=x[0]: return np.nan
    integral=np.trapezoid(y,x) if hasattr(np,'trapezoid') else np.trapz(y,x)
    return float(integral/(x[-1]-x[0]))

def longitudinal_features(tables,index):
    out={}; families={}
    def add(name,value,group):
        out[name]=value.reindex(index) if isinstance(value,pd.Series) else pd.Series(value,index=index)
        families[name]=group

    for table,spec in LONGITUDINAL_SPECS.items():
        frame=tables[table].copy(); day_col=TABLE_DAYS[table]; group_name=TABLE_FAMILY[table]
        if frame.empty: continue
        frame[day_col]=_numeric(frame[day_col]); frame=frame.dropna(subset=[day_col])
        add(f'{table}_record_count',frame.groupby('USUBJID').size(),'recording')
        add(f'{table}_distinct_days',frame.groupby('USUBJID')[day_col].nunique(),'recording')
        add(f'{table}_first_day',frame.groupby('USUBJID')[day_col].min(),'recording')
        add(f'{table}_last_day',frame.groupby('USUBJID')[day_col].max(),'recording')
        for col,(direction,threshold) in spec.items():
            if col not in frame: continue
            sub=frame[['USUBJID',day_col,col]].copy(); sub[col]=_numeric(sub[col])
            daily=(sub.dropna(subset=[col]).groupby(['USUBJID',day_col],as_index=False)[col]
                   .agg('max' if col in {'ECOG','QTINTERCAT'} else 'median')
                   .sort_values(['USUBJID',day_col]))
            if daily.empty: continue
            whole=daily.groupby('USUBJID')[col]
            base=daily.loc[daily[day_col]<=0].groupby('USUBJID')[col].last()
            post=daily.loc[daily[day_col]>0]
            first_post=post.groupby('USUBJID')[col].first(); last_post=post.groupby('USUBJID')[col].last()
            early=daily.loc[daily[day_col].between(1,35)].groupby('USUBJID')[col].mean()
            middle=daily.loc[daily[day_col].between(36,70)].groupby('USUBJID')[col].mean()
            late=daily.loc[daily[day_col].between(71,99)].groupby('USUBJID')[col].mean()
            prefix=f'{table}_{col}'
            for suffix,value in {
                'baseline':base,'first_post':first_post,'last':whole.last(),'last_post':last_post,
                'min':whole.min(),'max':whole.max(),'mean':whole.mean(),'std':whole.std(),
                'early_mean':early,'middle_mean':middle,'late_mean':late,
                'risk_delta_last':direction*(last_post-base) if direction else last_post-base,
                'risk_delta_late_early':direction*(late-early) if direction else late-early,
            }.items(): add(f'{prefix}_{suffix}',value,group_name)

            rows={}
            for uid,g in daily.groupby('USUBJID',sort=False):
                d=g[day_col].to_numpy(float); v=g[col].to_numpy(float); risk=v*direction if direction else v
                baseline=base.get(uid,np.nan); baseline_risk=baseline*direction if direction else baseline
                post_mask=d>0; post_risk=risk[post_mask]
                adverse=(post_risk-baseline_risk) if np.isfinite(baseline_risk) else np.array([])
                final_two=adverse[-2:] if len(adverse)>=2 else np.array([])
                cut=threshold if threshold is not None else (0 if col=='ECOG' else np.nan)
                rows[uid]={
                    'slope_30d':_slope_30d(d,risk),
                    'observed_auc':_observed_auc(d,risk),
                    'span':float(d.max()-d.min()) if len(d) else np.nan,
                    'max_gap':float(np.diff(np.unique(d)).max()) if np.unique(d).size>=2 else np.nan,
                    'fraction_adverse':float(np.mean(adverse>0)) if len(adverse) else np.nan,
                    'persistent_deterioration':float(np.all(final_two>=cut)) if len(final_two)==2 and np.isfinite(cut) else np.nan,
                    'adverse_transition_count':float((np.diff(risk)>0).sum()) if len(risk)>=2 else np.nan,
                    'recovery_count':float((np.diff(risk)<0).sum()) if len(risk)>=2 else np.nan,
                }
            row_frame=pd.DataFrame.from_dict(rows,orient='index')
            for suffix in row_frame: add(f'{prefix}_{suffix}',row_frame[suffix],group_name)

    frame=pd.DataFrame(out,index=index).apply(pd.to_numeric,errors='coerce')
    # Clinically interpretable weight and BMI summaries.
    if {'VS_WEIGHT_baseline','VS_WEIGHT_min'}.issubset(frame):
        frame['weight_loss_pct']=100*(frame.VS_WEIGHT_baseline-frame.VS_WEIGHT_min)/frame.VS_WEIGHT_baseline
        families['weight_loss_pct']='vitals'
    if {'VS_WEIGHT_baseline','VS_HEIGHT_baseline'}.issubset(frame):
        frame['bmi_baseline']=frame.VS_WEIGHT_baseline/(frame.VS_HEIGHT_baseline/100)**2
        families['bmi_baseline']='vitals'
    return frame.replace([np.inf,-np.inf],np.nan),families
''')

code('''
def engineer_matrix(patient,tables):
    a,fa=baseline_features(patient)
    b,fb=prior_features(tables,patient.index)
    c,fc=longitudinal_features(tables,patient.index)
    X=a.join(b,how='left').join(c,how='left')
    families={**fa,**fb,**fc}

    def interaction(name,left,right,group='interaction'):
        if left in X and right in X:
            X[name]=_numeric(X[left])*_numeric(X[right]); families[name]=group
    interaction('site_count_x_tfi','metastatic_site_count','treatment_free_interval')
    interaction('ecog_persist_x_prior_courses','ECOG_ECOG_persistent_deterioration','prior_med_courses')
    interaction('qol_x_weight_decline','QS1_SCORE1_risk_delta_last','weight_loss_pct')
    interaction('site_count_x_ecog','metastatic_site_count','ECOG_ECOG_baseline')
    interaction('qol_x_ecog_last','QS1_SCORE1_risk_delta_last','ECOG_ECOG_last')
    return X.apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan),families

X_train,feature_family=engineer_matrix(train,train_tables)
X_test,_=engineer_matrix(test,test_tables)
X_test=X_test.reindex(columns=X_train.columns)
assert X_train.index.equals(train.index) and X_test.index.equals(test.index)
assert not X_train.columns.duplicated().any()

eligible=[c for c in X_train if X_train[c].notna().sum()>=max(8,int(.02*len(train))) and X_train[c].nunique(dropna=True)>1]
FULL_COLUMNS=eligible
COMMON_FAMILIES={'clinical','tempo','prior','ecog','qol','vitals','interaction','therapy'}
COMMON_COLUMNS=[c for c in eligible if feature_family.get(c) in COMMON_FAMILIES
                and not c.startswith(('ECG_QRSINTERV','ECG_PRINTERV','ECG_RRINTERV'))
                and not c.endswith(('_record_count','_distinct_days','_first_day','_last_day'))]

BLOCKS={
    'baseline':[c for c in eligible if feature_family.get(c) in {'clinical','tempo','therapy'}],
    'prior':[c for c in eligible if feature_family.get(c)=='prior'],
    'trajectory':[c for c in eligible if feature_family.get(c) in {'ecog','qol','vitals','ecg','interaction'}],
    'coded':[c for c in eligible if feature_family.get(c) in {'coded','coded_summary'}],
    'recording':[c for c in eligible if feature_family.get(c)=='recording'],
}
feature_inventory=pd.DataFrame({'feature':eligible,'family':[feature_family.get(c,'unknown') for c in eligible],
                                'coverage_%':[100*X_train[c].notna().mean() for c in eligible],
                                'unique':[X_train[c].nunique(dropna=True) for c in eligible]})
print('Engineered matrix:',X_train.shape,'| eligible:',len(eligible),'| common support:',len(COMMON_COLUMNS))
display(feature_inventory.groupby('family').agg(features=('feature','size'),median_coverage=('coverage_%','median')).round(1))
''')

md('''
## 3 · Outcome-led feature audit

This section checks feature coverage, redundancy and fold-safe univariate ranking potential. Univariate results are hypothesis diagnostics; they are not causal effects and are never used to preprocess validation rows outside their training fold.
''')

code('''
def harrell_c(time_values,event_values,risk_values):
    t=np.asarray(time_values,float); e=np.asarray(event_values,bool); r=np.asarray(risk_values,float)
    keep=np.isfinite(t)&np.isfinite(r)
    if keep.sum()<3 or e[keep].sum()==0: return np.nan
    return float(concordance_index_censored(e[keep],t[keep],r[keep])[0])

def rank01(values):
    s=pd.Series(np.asarray(values,float))
    return s.rank(method='average',pct=True).fillna(.5).to_numpy()

def rank_within_study(values,study):
    frame=pd.DataFrame({'risk':np.asarray(values,float),'study':np.asarray(study)})
    return frame.groupby('study').risk.rank(method='average',pct=True).to_numpy()

screen=[]
for col in eligible:
    value=X_train[col]
    fill=value.fillna(value.median())
    c=harrell_c(post_landmark_time,event,fill)
    screen.append({'feature':col,'family':feature_family.get(col,'unknown'),'coverage_%':100*value.notna().mean(),
                   'univariate_c':c,'orientation_free_c':max(c,1-c) if np.isfinite(c) else np.nan,
                   'missingness_c':harrell_c(post_landmark_time,event,value.isna().astype(float))})
univariate_screen=pd.DataFrame(screen).sort_values('orientation_free_c',ascending=False)
display(univariate_screen.head(30).round(4))

top_corr=univariate_screen.head(min(100,len(univariate_screen))).feature
corr=X_train[top_corr].corr(method='spearman').abs()
upper=corr.where(np.triu(np.ones(corr.shape),1).astype(bool))
redundant=pd.DataFrame([(a,b,upper.loc[a,b]) for b in upper for a in upper.index if pd.notna(upper.loc[a,b]) and upper.loc[a,b]>.92],
                       columns=['feature_a','feature_b','abs_spearman']).sort_values('abs_spearman',ascending=False)
print('Highly redundant pairs among top screened features:',len(redundant))
display(redundant.head(25))
''')

md('''
## 4 · Repeated CV and fold-only feature selection

Every fold chooses usable features from its training patients only. If a view is wider than the model budget, it keeps the strongest training-only univariate survival signals while forcing a small clinical anchor set. Validation predictions are percentile-ranked inside their fold before pooled OOF scoring so different fitted risk scales cannot distort cross-fold pairs.
''')

code('''
time_quantile=pd.qcut(post_landmark_time.rank(method='first'),4,labels=False)
strata=event.astype(str)+'_'+time_quantile.astype(str)
fold_plan={}; fold_balance=[]
for seed in SEEDS:
    splitter=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
        fold_plan[seed,fold]=(tr,va)
        fold_balance.append({'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                             'median_time':post_landmark_time.iloc[va].median()})
display(pd.DataFrame(fold_balance).groupby('seed').agg(events_min=('events','min'),events_max=('events','max'),
        time_min=('median_time','min'),time_max=('median_time','max')).round(1))

ANCHORS=[c for c in ['AGEGROUP','STAGEINIT','STAGEBSL','META','LOC','metastatic_site_count',
                     'prior_med_courses','treatment_free_interval','ECOG_ECOG_baseline','ECOG_ECOG_last',
                     'ECOG_ECOG_persistent_deterioration','QS1_SCORE1_risk_delta_last','weight_loss_pct'] if c in X_train]

def select_fold_columns(candidate,tr,max_features):
    usable=[c for c in candidate if X_train.iloc[tr][c].notna().sum()>=5 and X_train.iloc[tr][c].nunique(dropna=True)>1]
    if len(usable)<=max_features: return usable
    rows=[]
    for col in usable:
        value=X_train.iloc[tr][col]; fill=value.fillna(value.median())
        c=harrell_c(post_landmark_time.iloc[tr],event.iloc[tr],fill)
        rows.append((col,abs(c-.5) if np.isfinite(c) else 0))
    selected=[c for c,_ in sorted(rows,key=lambda x:x[1],reverse=True)[:max_features]]
    return list(dict.fromkeys([c for c in ANCHORS if c in usable]+selected))[:max_features]

@dataclass
class FoldTransform:
    columns:list
    output_columns:list
    imputer:object
    scaler:object
    lower:pd.Series
    upper:pd.Series

def fit_transformer(frame,columns,scale=True):
    a=frame[columns].copy()
    lower=a.quantile(.005); upper=a.quantile(.995)
    a=a.clip(lower=lower,upper=upper,axis=1)
    imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=False)
    z=imputer.fit_transform(a)
    indicator=getattr(getattr(imputer,'indicator_',None),'features_',[])
    output_columns=list(columns)+[f'{columns[i]}__missing' for i in indicator]
    scaler=StandardScaler() if scale else None
    if scaler is not None: z=scaler.fit_transform(z)
    assert z.shape[1]==len(output_columns)
    return FoldTransform(columns,output_columns,imputer,scaler,lower,upper),z

def transform_with(state,frame):
    a=frame[state.columns].clip(lower=state.lower,upper=state.upper,axis=1)
    z=state.imputer.transform(a)
    return state.scaler.transform(z) if state.scaler is not None else z
''')

md('''
## 5 · Model implementations

The Cox model is the low-variance anchor. CatBoost Cox models nonlinear effects under the partial-likelihood objective. PairLogit receives only censoring-valid winner/loser pairs and therefore directly attacks the competition ranking target.
''')

code('''
def fit_cox(columns,tr,va,max_features=260):
    cols=select_fold_columns(columns,tr,max_features)
    state,ztr=fit_transformer(X_train.iloc[tr],cols,scale=True)
    zva=transform_with(state,X_train.iloc[va]); zte=transform_with(state,X_test)
    y=Surv.from_arrays(event.iloc[tr].astype(bool).to_numpy(),post_landmark_time.iloc[tr].to_numpy(float))
    model=CoxnetSurvivalAnalysis(l1_ratio=.10,alphas=[.10],max_iter=100000,tol=1e-7)
    model.fit(ztr,y)
    coef=np.asarray(model.coef_).reshape(-1)
    importance={c:abs(coef[i]) for i,c in enumerate(state.output_columns) if i<len(coef)}
    signed={c:coef[i] for i,c in enumerate(state.output_columns) if i<len(coef)}
    return model.predict(zva),model.predict(zte),importance,signed,cols

def _cat_data(columns,tr,va,max_features):
    cols=select_fold_columns(columns,tr,max_features)
    state,ztr=fit_transformer(X_train.iloc[tr],cols,scale=False)
    return cols,state,ztr,transform_with(state,X_train.iloc[va]),transform_with(state,X_test)

def fit_cat_cox(columns,tr,va,seed,max_features=240):
    cols,state,ztr,zva,zte=_cat_data(columns,tr,va,max_features)
    label=np.where(event.iloc[tr].to_numpy(bool),post_landmark_time.iloc[tr],-post_landmark_time.iloc[tr])
    model=CatBoostRegressor(loss_function='Cox',iterations=CAT_ITERATIONS,depth=4,learning_rate=.035,
        l2_leaf_reg=12,random_strength=.5,random_seed=int(seed),verbose=False,allow_writing_files=False,
        thread_count=2)
    model.fit(ztr,label,verbose=False)
    importance=dict(zip(state.output_columns,model.get_feature_importance()))
    return model.predict(zva),model.predict(zte),importance,{},cols

def permissible_pairs(time_values,event_values,cap,seed):
    t=np.asarray(time_values,float); e=np.asarray(event_values,bool); pairs=[]
    for i in range(len(t)):
        for j in range(i+1,len(t)):
            if e[i] and e[j] and t[i]!=t[j]: pairs.append((i,j) if t[i]<t[j] else (j,i))
            elif e[i] and not e[j] and t[i]<t[j]: pairs.append((i,j))
            elif e[j] and not e[i] and t[j]<t[i]: pairs.append((j,i))
    if not pairs: raise ValueError('No permissible pairs in training fold')
    pair_array=np.asarray(pairs,dtype=np.int64)
    rng=np.random.default_rng(seed)
    if len(pair_array)>cap: pair_array=pair_array[rng.choice(len(pair_array),cap,replace=False)]
    winner_counts=pd.Series(pair_array[:,0]).value_counts()
    weights=np.array([1/max(winner_counts[w],1) for w in pair_array[:,0]],float)
    weights*=len(weights)/weights.sum()
    return pair_array,weights

def fit_pairwise(columns,tr,va,seed,max_features=170):
    cols,state,ztr,zva,zte=_cat_data(columns,tr,va,max_features)
    pairs,weights=permissible_pairs(post_landmark_time.iloc[tr],event.iloc[tr],PAIR_CAP,seed)
    pool=Pool(ztr,group_id=np.zeros(len(tr),dtype=np.int64),pairs=pairs,pairs_weight=weights,
              feature_names=state.output_columns)
    model=CatBoostRanker(loss_function='PairLogit',iterations=PAIR_ITERATIONS,depth=3,learning_rate=.04,
        l2_leaf_reg=15,random_strength=.5,random_seed=int(seed),verbose=False,allow_writing_files=False,
        thread_count=2)
    model.fit(pool,verbose=False)
    importance=dict(zip(state.output_columns,model.get_feature_importance(pool)))
    return model.predict(zva),model.predict(zte),importance,{},cols

MODEL_SPECS={
    'cox_full':(fit_cox,FULL_COLUMNS), 'cat_full':(fit_cat_cox,FULL_COLUMNS),
    'pair_full':(fit_pairwise,FULL_COLUMNS), 'cox_common':(fit_cox,COMMON_COLUMNS),
    'cat_common':(fit_cat_cox,COMMON_COLUMNS), 'pair_common':(fit_pairwise,COMMON_COLUMNS),
}
''')

md('''
## 6 · Feature-block ablation

Ablations use the stable Cox learner to answer a representation question before the more expensive model tournament. They compare baseline, prior tempo, trajectories, masked-code families, and the full view on identical folds.
''')

code('''
ABLATION_VIEWS={
    'baseline':BLOCKS['baseline'],
    'baseline+prior':list(dict.fromkeys(BLOCKS['baseline']+BLOCKS['prior'])),
    'baseline+trajectory':list(dict.fromkeys(BLOCKS['baseline']+BLOCKS['trajectory'])),
    'baseline+prior+trajectory':list(dict.fromkeys(BLOCKS['baseline']+BLOCKS['prior']+BLOCKS['trajectory'])),
    'full':FULL_COLUMNS,
}
ablation_rows=[]; ablation_seeds=SEEDS[:1] if SMOKE else SEEDS[:2]
for seed in ablation_seeds:
    cache={name:np.full(len(train),np.nan) for name in ABLATION_VIEWS}
    for fold in range(1,N_FOLDS+1):
        tr,va=fold_plan[seed,fold]
        for name,columns in ABLATION_VIEWS.items():
            risk,_,_,_,used=fit_cox(columns,tr,va,max_features=220)
            cache[name][va]=rank01(risk)
            ablation_rows.append({'seed':seed,'fold':fold,'view':name,'features_used':len(used),
                                  'fold_c':harrell_c(post_landmark_time.iloc[va],event.iloc[va],risk)})
    for name,risk in cache.items():
        ablation_rows.append({'seed':seed,'fold':0,'view':name,'features_used':np.nan,
                              'fold_c':harrell_c(post_landmark_time,event,risk)})
ablation_results=pd.DataFrame(ablation_rows)
ablation_summary=(ablation_results.loc[ablation_results.fold.eq(0)].groupby('view').fold_c
                  .agg(['mean','std','min','max']).sort_values('mean',ascending=False))
display(ablation_summary.round(4))
''')

md('''
## 7 · Full repeated model tournament

All six models use the same patient folds. Test predictions are ranked within `STUDYTYPE` for every fitted fold before averaging. This matches the score's invariance to between-study shifts.
''')

code('''
oof={(model,seed):np.full(len(train),np.nan) for model in MODEL_SPECS for seed in SEEDS}
test_fold_ranks={model:[] for model in MODEL_SPECS}
fold_scores=[]; importance_rows=[]; selection_rows=[]
started=time.time()
for seed in SEEDS:
    for fold in range(1,N_FOLDS+1):
        tr,va=fold_plan[seed,fold]; fold_seed=seed*100+fold
        print(f'run seed={seed} fold={fold}/{N_FOLDS}',end=' | ')
        for model_name,(fit_fn,columns) in MODEL_SPECS.items():
            risk,test_risk,importance,signed,used=fit_fn(columns,tr,va,fold_seed)
            oof[model_name,seed][va]=rank01(risk)
            test_fold_ranks[model_name].append(rank_within_study(test_risk,test_study))
            c=harrell_c(post_landmark_time.iloc[va],event.iloc[va],risk)
            fold_scores.append({'seed':seed,'fold':fold,'model':model_name,'c_index':c,'features':len(used)})
            for feature,value in importance.items():
                importance_rows.append({'seed':seed,'fold':fold,'model':model_name,'feature':feature,
                                        'importance':float(value),'signed':signed.get(feature,np.nan)})
            selection_rows.extend({'seed':seed,'fold':fold,'model':model_name,'feature':x} for x in used)
            print(model_name,round(c,3),end='; ')
        print()
print('Elapsed minutes:',round((time.time()-started)/60,2))

fold_scores=pd.DataFrame(fold_scores); importance_df=pd.DataFrame(importance_rows); selection_df=pd.DataFrame(selection_rows)
repeat_scores=pd.DataFrame([{'model':model,'seed':seed,
    'c_index':harrell_c(post_landmark_time,event,oof[model,seed])} for model in MODEL_SPECS for seed in SEEDS])
model_summary=(repeat_scores.groupby('model').c_index.agg(['mean','std','min','max']).sort_values('mean',ascending=False))
model_summary['worst_fold']=fold_scores.groupby('model').c_index.min().reindex(model_summary.index)
display(model_summary.round(4))
''')

md('''
## 8 · Cross-fitted rank blending

Weights are selected leave-one-repeat-out on a coarse simplex. The held-out repeat measures whether the blend rule transfers. If the selected weights are unstable or do not beat equal rank averaging, the notebook falls back to equal weights.
''')

code('''
def simplex_grid(step=.1):
    units=int(round(1/step))
    return [(a/units,b/units,(units-a-b)/units) for a in range(units+1) for b in range(units-a+1)]

def choose_crossfit_weights(models):
    choices=[]; held=[]; grid=simplex_grid(.1)
    for hold_seed in SEEDS:
        train_seeds=[s for s in SEEDS if s!=hold_seed] or [hold_seed]
        scored=[]
        for w in grid:
            values=[]
            for seed in train_seeds:
                blend=sum(wi*oof[m,seed] for wi,m in zip(w,models))
                values.append(harrell_c(post_landmark_time,event,blend))
            scored.append((np.mean(values),w))
        weight=max(scored,key=lambda x:x[0])[1]
        risk=sum(wi*oof[m,hold_seed] for wi,m in zip(weight,models))
        equal=np.mean([oof[m,hold_seed] for m in models],axis=0)
        choices.append(weight)
        held.append({'seed':hold_seed,'selected_weights':weight,
                     'selected_c':harrell_c(post_landmark_time,event,risk),
                     'equal_c':harrell_c(post_landmark_time,event,equal)})
    weights=np.median(np.asarray(choices,float),axis=0); weights=weights/weights.sum()
    held_df=pd.DataFrame(held)
    if held_df.selected_c.mean()<held_df.equal_c.mean()+.001:
        weights=np.repeat(1/len(models),len(models))
    return weights,held_df

FULL_MODELS=['cox_full','cat_full','pair_full']
COMMON_MODELS=['cox_common','cat_common','pair_common']
full_weights,full_blend_cv=choose_crossfit_weights(FULL_MODELS)
common_weights,common_blend_cv=choose_crossfit_weights(COMMON_MODELS)
print('Registry full weights:',dict(zip(FULL_MODELS,np.round(full_weights,3))))
print('Trial-safe common weights:',dict(zip(COMMON_MODELS,np.round(common_weights,3))))
display(full_blend_cv); display(common_blend_cv)

for seed in SEEDS:
    oof['blend_full',seed]=sum(w*oof[m,seed] for w,m in zip(full_weights,FULL_MODELS))
    oof['blend_common',seed]=sum(w*oof[m,seed] for w,m in zip(common_weights,COMMON_MODELS))
blend_scores=pd.DataFrame([{'model':m,'seed':seed,'c_index':harrell_c(post_landmark_time,event,oof[m,seed])}
                           for m in ['blend_full','blend_common'] for seed in SEEDS])
display(blend_scores.groupby('model').c_index.agg(['mean','std','min','max']).round(4))
''')

md('''
## 9 · Bootstrap uncertainty and feature stability

Patient bootstrap intervals quantify how uncertain each OOF difference is. Importance is summarized by selection frequency and median fold importance; it is association, not treatment effect or biological causality.
''')

code('''
mean_oof={m:np.mean([oof[m,s] for s in SEEDS],axis=0) for m in list(MODEL_SPECS)+['blend_full','blend_common']}
rng=np.random.default_rng(707); bootstrap=[]
reference=mean_oof['cox_full']
for _ in range(BOOTSTRAPS):
    idx=rng.choice(len(train),len(train),replace=True)
    base=harrell_c(post_landmark_time.iloc[idx],event.iloc[idx],reference[idx])
    row={}
    for model in ['cat_full','pair_full','blend_full','blend_common']:
        row[f'{model}_minus_cox']=harrell_c(post_landmark_time.iloc[idx],event.iloc[idx],mean_oof[model][idx])-base
    bootstrap.append(row)
bootstrap=pd.DataFrame(bootstrap)
bootstrap_summary=pd.DataFrame([{'comparison':col,'mean_delta':bootstrap[col].mean(),
    'low_95':bootstrap[col].quantile(.025),'high_95':bootstrap[col].quantile(.975),
    'probability_positive':bootstrap[col].gt(0).mean()} for col in bootstrap])
display(bootstrap_summary.round(4))

selection_frequency=(selection_df.groupby(['model','feature']).size()/max(len(SEEDS)*N_FOLDS,1)).rename('selection_frequency')
importance_summary=(importance_df.groupby(['model','feature']).agg(median_importance=('importance','median'),
                    mean_importance=('importance','mean'),signed_median=('signed','median')).join(selection_frequency).reset_index())
for model in ['cox_full','cat_full','pair_full']:
    top=importance_summary.loc[importance_summary.model.eq(model)].sort_values('median_importance',ascending=False).head(25)
    display(top.round(4).style.set_caption(f'{model}: stable feature evidence'))
''')

md('''
## 10 · Survival-specific residual analysis

Ordinary residuals are not appropriate for right-censored ranking. M07 assigns each patient a **discordant-pair burden**: one minus the mean concordance contribution over all permissible pairs involving that patient. A tie contributes 0.5. Patients with no comparable pairs remain undefined.

This directly reveals who the model ranks incorrectly and whether errors concentrate in early events, long-followed censored patients, sparse modalities, or particular clinical profiles.
''')

code('''
final_oof=mean_oof['blend_full']

def pair_residuals(time_values,event_values,risk_values):
    t=np.asarray(time_values,float); e=np.asarray(event_values,bool); r=np.asarray(risk_values,float)
    total=np.zeros(len(t)); correct=np.zeros(len(t)); discordant=np.zeros(len(t))
    for i in range(len(t)):
        for j in range(i+1,len(t)):
            earlier=later=None
            if e[i] and e[j] and t[i]!=t[j]: earlier,later=(i,j) if t[i]<t[j] else (j,i)
            elif e[i] and not e[j] and t[i]<t[j]: earlier,later=i,j
            elif e[j] and not e[i] and t[j]<t[i]: earlier,later=j,i
            if earlier is None: continue
            contribution=1.0 if r[earlier]>r[later] else (0.5 if r[earlier]==r[later] else 0.0)
            for k in (earlier,later):
                total[k]+=1; correct[k]+=contribution; discordant[k]+=1-contribution
    return pd.DataFrame({'comparable_pairs':total,'concordance_contribution':np.divide(correct,total,out=np.full(len(t),np.nan),where=total>0),
                         'pair_error':np.divide(discordant,total,out=np.full(len(t),np.nan),where=total>0)})

residual=pair_residuals(post_landmark_time,event,final_oof)
residual.index=train.index
residual['event']=event; residual['time_after_landmark']=post_landmark_time
residual['risk']=final_oof; residual['risk_decile']=pd.qcut(final_oof,10,labels=False,duplicates='drop')
print('C reconstructed from pair contributions:',round(1-residual.pair_error.mul(residual.comparable_pairs).sum()/residual.comparable_pairs.sum(),5))

fig,axes=plt.subplots(1,2,figsize=(14,5))
sns.scatterplot(data=residual,x='time_after_landmark',y='risk',hue='event',size='pair_error',alpha=.65,ax=axes[0],palette=COLORS[:2])
axes[0].set_title('OOF risk versus observed time'); axes[0].set_ylabel('OOF rank risk')
sns.boxplot(data=residual,x='risk_decile',y='pair_error',color=COLORS[1],ax=axes[1])
axes[1].set_title('Discordant-pair burden by risk decile')
plt.tight_layout(); plt.show()

early_cut=post_landmark_time[event.eq(1)].quantile(.25)
late_cut=post_landmark_time.quantile(.75)
residual['failure_type']='other'
residual.loc[event.eq(1)&post_landmark_time.le(early_cut)&pd.Series(final_oof,index=train.index).le(np.quantile(final_oof,.30)),'failure_type']='low-risk early event'
residual.loc[event.eq(0)&post_landmark_time.ge(late_cut)&pd.Series(final_oof,index=train.index).ge(np.quantile(final_oof,.70)),'failure_type']='high-risk long censor'
display(residual.groupby('failure_type').agg(n=('risk','size'),mean_pair_error=('pair_error','mean'),median_time=('time_after_landmark','median')).round(3))
''')

code('''
# Which inputs characterize the hardest 20%? This is diagnostic only and must not feed back into M07 CV.
valid_error=residual.pair_error.dropna(); hard_cut=valid_error.quantile(.80)
hard=residual.pair_error.ge(hard_cut).reindex(X_train.index).fillna(False)
residual_feature_rows=[]
for col in eligible:
    x=X_train[col]; a=x[hard]; b=x[~hard]
    pooled=np.sqrt((a.var()+b.var())/2)
    smd=(a.mean()-b.mean())/pooled if np.isfinite(pooled) and pooled>0 else np.nan
    residual_feature_rows.append({'feature':col,'family':feature_family.get(col,'unknown'),
        'standardized_mean_difference':smd,'missingness_gap_pp':100*(a.isna().mean()-b.isna().mean())})
residual_feature_screen=pd.DataFrame(residual_feature_rows)
residual_feature_screen['diagnostic_strength']=residual_feature_screen[['standardized_mean_difference','missingness_gap_pp']].abs().max(axis=1)
display(residual_feature_screen.sort_values('diagnostic_strength',ascending=False).head(30).round(3))

# Model disagreement identifies patients for whom objective choice matters.
model_matrix=pd.DataFrame({m:mean_oof[m] for m in FULL_MODELS},index=train.index)
residual['model_disagreement']=model_matrix.std(axis=1)
disagreement_cut=residual.model_disagreement.quantile(.80)
print('C-index on highest-disagreement 20%:',round(harrell_c(post_landmark_time[residual.model_disagreement.ge(disagreement_cut)],
      event[residual.model_disagreement.ge(disagreement_cut)],final_oof[residual.model_disagreement.ge(disagreement_cut)]),4))
''')

md('''
## 11 · Risk separation, horizon discrimination and failure slices

Kaplan–Meier curves verify ordering, not calibrated probabilities. Time-dependent AUC is descriptive because the final score remains concordance. Failure slices are reported only when enough events and patients make the estimate interpretable.
''')

code('''
from lifelines import KaplanMeierFitter

risk_band=pd.qcut(final_oof,[0,.2,.8,1],labels=['lowest 20%','middle 60%','highest 20%'])
fig,ax=plt.subplots(figsize=(9,5)); separation=[]
for color,name in zip([COLORS[2],COLORS[0],COLORS[4]],risk_band.categories):
    mask=risk_band==name
    km=KaplanMeierFitter(label=f'{name} (n={mask.sum()})').fit(post_landmark_time[mask],event[mask])
    km.plot(ax=ax,ci_show=False,color=color)
    separation.append({'band':str(name),'n':int(mask.sum()),'events':int(event[mask].sum()),
                       'survival_365':float(km.predict(365)),'survival_730':float(km.predict(730))})
ax.set(title='Repeated-OOF risk separation',xlabel='Days after Day 99',ylabel='Progression-free estimate',ylim=(0,1.02))
plt.tight_layout(); plt.show(); display(pd.DataFrame(separation).set_index('band').round(3))

y_surv=Surv.from_arrays(event.astype(bool),post_landmark_time)
valid_horizons=[h for h in [180,365,540,730] if h<post_landmark_time.max() and h>post_landmark_time.min()]
try:
    auc_values,_=cumulative_dynamic_auc(y_surv,y_surv,final_oof,np.asarray(valid_horizons,float))
    display(pd.DataFrame({'horizon_days':valid_horizons,'descriptive_dynamic_auc':auc_values}).round(4))
except Exception as exc:
    print('Dynamic AUC unavailable for these censoring limits:',exc)

slices={
    'all':np.ones(len(train),bool),
    'has ECOG baseline':X_train.get('ECOG_ECOG_baseline',pd.Series(np.nan,index=train.index)).notna().to_numpy(),
    'no ECOG baseline':X_train.get('ECOG_ECOG_baseline',pd.Series(np.nan,index=train.index)).isna().to_numpy(),
    'has QoL baseline':X_train.get('QS1_SCORE1_baseline',pd.Series(np.nan,index=train.index)).notna().to_numpy(),
    'no QoL baseline':X_train.get('QS1_SCORE1_baseline',pd.Series(np.nan,index=train.index)).isna().to_numpy(),
    'has prior medication':X_train.get('prior_med_courses',pd.Series(np.nan,index=train.index)).notna().to_numpy(),
    'no prior medication':X_train.get('prior_med_courses',pd.Series(np.nan,index=train.index)).isna().to_numpy(),
}
slice_rows=[]
for name,mask in slices.items():
    idx=np.where(mask)[0]
    if len(idx)>=25 and event.iloc[idx].sum()>=5:
        slice_rows.append({'slice':name,'n':len(idx),'events':int(event.iloc[idx].sum()),
                           'c_index':harrell_c(post_landmark_time.iloc[idx],event.iloc[idx],final_oof[idx]),
                           'mean_pair_error':residual.pair_error.iloc[idx].mean()})
slice_results=pd.DataFrame(slice_rows).sort_values('c_index',ascending=False)
display(slice_results.round(4))
''')

md('''
## 12 · Registry-to-trial transport audit

Coverage, PSI, KS and range shift are computed for common-support features. When the downloaded test has at most ten rows, the placeholder guard suppresses population interpretation. A domain classifier is run only on a real hidden cohort and is diagnostic; no test outcome is used.
''')

code('''
def psi(reference,target,bins=10):
    a=_numeric(reference); b=_numeric(target); valid=a.dropna()
    if valid.nunique()<2: return np.nan
    edges=np.unique(valid.quantile(np.linspace(0,1,bins+1)).to_numpy(float))
    if len(edges)<3:return np.nan
    edges[0],edges[-1]=-np.inf,np.inf
    ac=pd.cut(a,edges).value_counts(normalize=True,sort=False)
    bc=pd.cut(b,edges).value_counts(normalize=True,sort=False).reindex(ac.index,fill_value=0)
    pa=np.r_[ac.to_numpy()*(1-a.isna().mean()),a.isna().mean()]
    pb=np.r_[bc.to_numpy()*(1-b.isna().mean()),b.isna().mean()]
    pa=np.clip(pa,1e-6,None); pb=np.clip(pb,1e-6,None)
    return float(np.sum((pb-pa)*np.log(pb/pa)))

shift_rows=[]
for study in sorted(test_study.unique()):
    mask=test_study.eq(study)
    for col in COMMON_COLUMNS:
        tr=X_train[col]; te=X_test.loc[mask,col]; av=tr.dropna(); bv=te.dropna()
        shift_rows.append({'studytype':int(study),'feature':col,'family':feature_family.get(col,'unknown'),
            'train_coverage_%':100*tr.notna().mean(),'test_coverage_%':100*te.notna().mean(),
            'coverage_gap_pp':100*(te.notna().mean()-tr.notna().mean()),'psi':psi(tr,te),
            'ks':ks_2samp(av,bv).statistic if len(av)>=20 and len(bv)>=20 else np.nan,
            'outside_range_%':100*((bv<av.min())|(bv>av.max())).mean() if len(av) and len(bv) else np.nan})
transport_shift=pd.DataFrame(shift_rows)
display(transport_shift.groupby(['studytype','family']).agg(features=('feature','size'),
    median_coverage_gap=('coverage_gap_pp','median'),median_psi=('psi','median'),median_ks=('ks','median')).round(3))

if PLACEHOLDER:
    print('PLACEHOLDER GUARD: no domain prevalence or transport conclusion is valid.')
else:
    # Cross-validated adversarial AUC for each hidden study type on the common feature view.
    domain_rows=[]
    for study in sorted(test_study.unique()):
        target=X_test.loc[test_study.eq(study),COMMON_COLUMNS]
        combined=pd.concat([X_train[COMMON_COLUMNS],target],axis=0,ignore_index=True)
        label=np.r_[np.zeros(len(X_train)),np.ones(len(target))]
        imp=SimpleImputer(strategy='median',add_indicator=True); z=imp.fit_transform(combined)
        splitter=StratifiedKFold(5,shuffle=True,random_state=707); pred=np.zeros(len(label))
        for tr,va in splitter.split(z,label):
            model=LogisticRegression(C=.2,max_iter=3000).fit(z[tr],label[tr]); pred[va]=model.predict_proba(z[va])[:,1]
        domain_rows.append({'studytype':int(study),'n_test':len(target),'adversarial_auc':roc_auc_score(label,pred)})
    display(pd.DataFrame(domain_rows))
''')

md('''
## 13 · Test ensembles and controlled submissions

- **A** holds the registry scorer fixed and uses common-support Cox for trial patients.
- **B** changes only the trial side to the common-support three-objective blend.
- **C** keeps B's trial scorer and upgrades only the registry side to the full three-objective blend.

This design makes leaderboard movement interpretable. `submission.csv` is identical to C.
''')

code('''
test_model_risk={model:rank_within_study(np.mean(np.vstack(values),axis=0),test_study)
                 for model,values in test_fold_ranks.items()}
test_full=rank_within_study(sum(w*test_model_risk[m] for w,m in zip(full_weights,FULL_MODELS)),test_study)
test_common=rank_within_study(sum(w*test_model_risk[m] for w,m in zip(common_weights,COMMON_MODELS)),test_study)
test_full_two=rank_within_study(.5*test_model_risk['cox_full']+.5*test_model_risk['cat_full'],test_study)

mask1=test_study.eq(1).to_numpy(); mask2=test_study.eq(2).to_numpy()
risk_a=np.where(mask1,test_model_risk['cox_common'],test_full_two)
risk_b=np.where(mask1,test_common,test_full_two)
risk_c=np.where(mask1,test_common,test_full)
risk_a=rank_within_study(risk_a,test_study); risk_b=rank_within_study(risk_b,test_study); risk_c=rank_within_study(risk_c,test_study)

prediction_audit=[]
for name,risk in {'A_safe':risk_a,'B_trial_ensemble':risk_b,'C_full':risk_c}.items():
    for study in sorted(test_study.unique()):
        values=risk[test_study.eq(study)]
        prediction_audit.append({'submission':name,'studytype':int(study),'n':len(values),'min':values.min(),
                                 'median':np.median(values),'max':values.max(),'unique':np.unique(values).size})
display(pd.DataFrame(prediction_audit).round(4))
''')

code('''
sample_path=DATA_ROOT/'sample_submission.csv'
sample=pd.read_csv(sample_path,dtype={'USUBJID':'string'}) if sample_path.is_file() else pd.DataFrame({'USUBJID':test.index})
assert sample.USUBJID.notna().all() and sample.USUBJID.is_unique and set(sample.USUBJID)==set(test.index)

def write_submission(filename,risk):
    mapping=pd.Series(np.asarray(risk,float),index=test.index)
    output=pd.DataFrame({'USUBJID':sample.USUBJID,'prediction':sample.USUBJID.map(mapping)})
    assert list(output)==['USUBJID','prediction'] and output.USUBJID.is_unique
    assert output.prediction.notna().all() and np.isfinite(output.prediction).all()
    path=OUTPUT_DIR/filename; output.to_csv(path,index=False)
    reread=pd.read_csv(path,dtype={'USUBJID':'string'})
    assert set(reread.USUBJID)==set(test.index) and np.isfinite(reread.prediction).all()
    return str(path)

submission_files={
    'A_safe':write_submission('submission_m07_A_safe.csv',risk_a),
    'B_trial_ensemble':write_submission('submission_m07_B_trial_ensemble.csv',risk_b),
    'C_full':write_submission('submission_m07_C_full.csv',risk_c),
    'primary':write_submission('submission.csv',risk_c),
}
print(json.dumps(submission_files,indent=2))
display(pd.read_csv(OUTPUT_DIR/'submission.csv',dtype={'USUBJID':'string'}).head())
''')

md('''
## 14 · Evidence ledger, outputs and next decision

M07 saves machine-readable evidence so the next notebook is driven by falsifiable results:

- Did prior-treatment tempo improve the baseline?
- Did CatBoost Cox or PairLogit beat Cox consistently?
- Did rank blending improve held-out repeats?
- Which features remained important across folds and objectives?
- Where did discordant-pair burden concentrate?
- Does trial-safe performance remain competitive on registry labels?

Do not promote a model because of a single fold or a single public score. Use controlled submissions A → B → C to isolate transport and registry changes.
''')

code('''
feature_inventory.to_csv(OUTPUT_DIR/'m07_feature_inventory.csv',index=False)
univariate_screen.to_csv(OUTPUT_DIR/'m07_univariate_screen.csv',index=False)
ablation_results.to_csv(OUTPUT_DIR/'m07_ablation_results.csv',index=False)
fold_scores.to_csv(OUTPUT_DIR/'m07_fold_scores.csv',index=False)
repeat_scores.to_csv(OUTPUT_DIR/'m07_repeat_scores.csv',index=False)
importance_summary.to_csv(OUTPUT_DIR/'m07_feature_stability.csv',index=False)
bootstrap_summary.to_csv(OUTPUT_DIR/'m07_bootstrap_deltas.csv',index=False)
residual.to_csv(OUTPUT_DIR/'m07_patient_residual_diagnostics.csv',index=True)
residual_feature_screen.to_csv(OUTPUT_DIR/'m07_residual_feature_screen.csv',index=False)
slice_results.to_csv(OUTPUT_DIR/'m07_failure_slices.csv',index=False)
transport_shift.to_csv(OUTPUT_DIR/'m07_transport_shift.csv',index=False)

def records(frame,index):
    clean=frame.reset_index().rename(columns={frame.index.name or 'index':index}).copy()
    return json.loads(clean.replace({np.nan:None,np.inf:None,-np.inf:None}).to_json(orient='records'))

manifest={
    'data':{'train_rows':len(train),'test_rows':len(test),'events':int(event.sum()),
            'test_study_counts':{str(k):int(v) for k,v in test_study.value_counts().sort_index().items()},
            'placeholder':PLACEHOLDER},
    'runtime':{'mode':'smoke' if SMOKE else ('fast' if FAST_MODE else 'full'),'seeds':list(SEEDS),
               'folds':N_FOLDS,'cat_iterations':CAT_ITERATIONS,'pair_iterations':PAIR_ITERATIONS,'pair_cap':PAIR_CAP},
    'features':{'engineered':int(X_train.shape[1]),'eligible_full':len(FULL_COLUMNS),'common_support':len(COMMON_COLUMNS)},
    'ablation_summary':records(ablation_summary,'view'),
    'model_summary':records(model_summary,'model'),
    'blend_weights':{'registry':dict(zip(FULL_MODELS,map(float,full_weights))),
                     'trial_safe':dict(zip(COMMON_MODELS,map(float,common_weights)))},
    'bootstrap_deltas':json.loads(bootstrap_summary.replace({np.nan:None}).to_json(orient='records')),
    'submissions':submission_files,
    'primary_submission':'submission.csv',
    'interpretation_guard':'Predictive associations only; no trial labels and no causal treatment claims.'
}
(OUTPUT_DIR/'M07_MANIFEST.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
print('Saved M07 evidence bundle to',OUTPUT_DIR)
print(json.dumps(manifest['blend_weights'],indent=2))
''')

md('''
## Interpretation checklist

1. Compare `baseline` against `baseline+prior` and `baseline+trajectory` before discussing algorithms.
2. Require positive repeated-CV and bootstrap evidence before adding PairLogit to the final blend.
3. Inspect feature-selection frequency; isolated importance in one fold is instability, not discovery.
4. Treat high-risk long-censored cases cautiously—the true progression time is unknown.
5. Use the residual screen to propose M08 hypotheses, never to retroactively improve M07 CV.
6. On a real hidden test rerun, inspect common-support shift and adversarial AUC before choosing between A, B and C.
7. Record every leaderboard submission, including which study-type component changed.
''')

notebook={
    'cells':cells,
    'metadata':{
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3'},
        'colab':{'name':'NOVARTIS_M07_EVIDENCE_GUIDED_RANKING_MASTER.ipynb','provenance':[]},
    },
    'nbformat':4,'nbformat_minor':5,
}
path=ROOT/'notebooks'/'NOVARTIS_M07_EVIDENCE_GUIDED_RANKING_MASTER.ipynb'
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False))
print('Wrote',path,'with',len(cells),'cells')
