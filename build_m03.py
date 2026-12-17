"""Generate the standalone advanced survival EDA master notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).parent
M02 = json.loads((ROOT / 'notebooks/NOVARTIS_M02_RISK_UPDATE_MASTER.ipynb').read_text())
cells = []


def md(source):
    cells.append({
        'cell_type': 'markdown', 'id': f'm03-{len(cells)+1:02d}', 'metadata': {},
        'source': dedent(source).strip('\n').splitlines(keepends=True),
    })


def code(source):
    cells.append({
        'cell_type': 'code', 'id': f'm03-{len(cells)+1:02d}', 'execution_count': None,
        'metadata': {}, 'outputs': [],
        'source': dedent(source).strip('\n').splitlines(keepends=True),
    })


md('''
# Novartis M03 — Advanced survival EDA and feature evidence atlas

**Objective:** explain and improve the ranking problem

\\[
  (T_i, \\delta_i) = f(X_i^{baseline}, X_i^{history}, X_i^{0:99}, M_i),
\\]

where `T = PROGRESSDAY - 99`, `δ = PROGRESS`, and `M` describes which measurements were recorded. This notebook asks which clinical states, early changes, and recording patterns contain reproducible information about progression **after the Day-99 landmark**.

The analysis is outcome-led and censoring-aware. It combines data-contract checks, Kaplan–Meier estimates, log-rank tests, transition tables, robust trajectory summaries, fold-safe univariate concordance, missingness diagnostics, redundancy analysis, prespecified interactions, and repeated held-out Coxnet feature-panel comparisons.

**Interpretation rules**

- All labeled patients are observational registry patients (`STUDYTYPE=2`). No local statistic estimates trial performance.
- Associations and model importance are predictive evidence, not treatment effects or biological causation.
- The six downloadable test patients are synthetic schema fixtures. Their frequencies are never used as population estimates.
- Feature selection is not based on the hidden test set. All model preprocessing is learned inside training folds.
- The notebook prints aggregate results and never prints patient identifiers.

Run with `requirements-m02.txt`. Set `NOVARTIS_M03_SMOKE=1` only for the repository execution check.
''')

# Reuse the audited, portable data locator and risk-set validation from M02.
setup = ''.join(M02['cells'][1]['source'])
setup = setup.replace("import matplotlib.pyplot as plt", "import matplotlib.pyplot as plt\nfrom matplotlib.colors import LinearSegmentedColormap")
setup += dedent('''

from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.linear_model import CoxnetSurvivalAnalysis

warnings.filterwarnings('ignore', category=FutureWarning)
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#183B56','#2F80ED','#27AE60','#F2C94C','#EB5757','#9B51E0','#56CCF2']
SMOKE = os.getenv('NOVARTIS_M03_SMOKE') == '1'
BOOTSTRAPS = 20 if SMOKE else 300
print('Mode:', 'SMOKE execution check' if SMOKE else 'FULL research analysis')
''')
code(setup)
code(''.join(M02['cells'][2]['source']))

md('''
## 1 · Outcome, censoring, and how the metric sees the cohort

Harrell's C-index compares only permissible patient pairs. Before inspecting predictors, quantify follow-up, censoring, event-free survival, and the effective number of comparable pairs. Reverse Kaplan–Meier treats censoring as the event and summarizes potential follow-up. These plots describe this selected Day-99 risk set; they are not treatment-effect curves.
''')
code('''
duration = days - 99.0

def harrell_c(time, observed, risk):
    time=np.asarray(time,float); observed=np.asarray(observed,bool); risk=np.asarray(risk,float)
    keep=np.isfinite(time)&np.isfinite(risk)
    if keep.sum()<3 or observed[keep].sum()==0: return np.nan
    return float(concordance_index_censored(observed[keep],time[keep],risk[keep])[0])

def permissible_pairs(time, observed):
    t=np.asarray(time,float); e=np.asarray(observed,bool)
    return int((e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))).sum())

km=KaplanMeierFitter(label='Progression-free observation')
km.fit(duration,event_observed=event)
reverse=KaplanMeierFitter(label='Potential follow-up')
reverse.fit(duration,event_observed=1-event)

horizons=[90,180,365,730]
outcome_summary=pd.DataFrame({
    'horizon_after_D99':horizons,
    'event_free_estimate':[float(km.predict(h)) for h in horizons],
    'patients_at_risk':[int((duration>=h).sum()) for h in horizons],
    'events_by_horizon':[int(((duration<=h)&event.eq(1)).sum()) for h in horizons],
    'censored_by_horizon':[int(((duration<=h)&event.eq(0)).sum()) for h in horizons],
})
display(outcome_summary.round(3))
print('Permissible ordered pairs:',f'{permissible_pairs(duration,event):,}',
      '| event fraction:',f'{event.mean():.1%}',
      '| reverse-KM median follow-up:',reverse.median_survival_time_)

fig,ax=plt.subplots(1,3,figsize=(17,4.4))
km.plot_survival_function(ax=ax[0],ci_show=True,color=COLORS[1])
ax[0].set(title='After-Day-99 event-free estimate',xlabel='Days after landmark',ylabel='Estimated fraction')
reverse.plot_survival_function(ax=ax[1],ci_show=True,color=COLORS[2])
ax[1].set(title='Reverse KM: potential follow-up',xlabel='Days after landmark',ylabel='Still potentially observed')
ax[2].hist(duration[event.eq(1)],bins=28,alpha=.72,label='Progression',color=COLORS[4])
ax[2].hist(duration[event.eq(0)],bins=28,alpha=.55,label='Censored',color=COLORS[0])
ax[2].set(title='Observed outcome times',xlabel='Days after landmark',ylabel='Patients'); ax[2].legend()
plt.tight_layout(); plt.show()
''')

md('''
## 2 · Observation process: coverage, timing, and missingness patterns

Longitudinal availability can carry information about health status and care practice. It can also shift sharply between registry and trial. The next views separate record coverage, repeat-assessment coverage, visit timing, and whole-domain missingness. A missing prior-treatment date is retained as unknown rather than converted to zero.
''')
code('''
audit_df=pd.DataFrame(audit).set_index('table')
coverage=audit_df[['record_coverage_%','dated_coverage_%']].copy()
coverage['repeat_day_coverage_%']=100*audit_df['with_2+_days']/len(train)
display(coverage.round(1))

domain_present=pd.DataFrame(index=train.index)
for name in TABLE_DAYS:
    domain_present[name]=train.index.isin(tables[name]['USUBJID'].unique()).astype(int)
pattern=(domain_present.astype(str).agg(''.join,axis=1).value_counts()
         .rename_axis('VS ECOG ECG QS1 QS2 MED RAD SUR pattern').to_frame('patients'))
pattern['fraction_%']=100*pattern['patients']/len(train)
display(pattern.head(15).round(1))

fig,ax=plt.subplots(1,2,figsize=(15,5))
coverage.plot.bar(ax=ax[0],color=COLORS[:3])
ax[0].set(title='Coverage by table',ylabel='Patients (%)',xlabel=''); ax[0].tick_params(axis='x',rotation=30)

timing=[]
for name,day_col in TABLE_DAYS.items():
    vals=pd.to_numeric(tables[name][day_col],errors='coerce').dropna()
    for value in vals.sample(min(len(vals),1500),random_state=SEED): timing.append((name,value))
timing=pd.DataFrame(timing,columns=['table','day'])
parts=[timing.loc[timing.table.eq(name),'day'] for name in TABLE_DAYS]
ax[1].boxplot(parts,tick_labels=list(TABLE_DAYS),showfliers=False,vert=False)
ax[1].axvline(0,color='black',lw=1); ax[1].axvline(99,color=COLORS[4],lw=1,ls='--')
ax[1].set(title='Recorded assessment-day distributions',xlabel='Day relative to treatment')
plt.tight_layout(); plt.show()

order=domain_present.sum(axis=1).sort_values().index
sample_order=order[::max(1,len(order)//350)]
fig,ax=plt.subplots(figsize=(11,5))
ax.imshow(domain_present.loc[sample_order].T,aspect='auto',interpolation='nearest',cmap='Blues',vmin=0,vmax=1)
ax.set_yticks(range(len(domain_present.columns)),domain_present.columns)
ax.set(title='Patient-level domain availability (ordered by coverage)',xlabel='Sampled patients',ylabel='Table')
plt.tight_layout(); plt.show()
''')

md('''
### Follow-up mechanism diagnostic

For every table, compare potential follow-up between patients with and without records by treating censoring as the reverse-KM event. Also compare the progression process. Benjamini–Hochberg correction is applied separately across the eight table-level hypotheses. A signal here identifies a recording or follow-up mechanism that deserves stress testing; it does not establish informative censoring by itself.
''')
code('''
def bh_adjust(pvalues):
    p=np.asarray(pvalues,float); order=np.argsort(p); ranked=p[order]
    adjusted=np.minimum.accumulate((ranked*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(adjusted); out[order]=np.clip(adjusted,0,1); return out

mechanism=[]
for name in domain_present:
    present=domain_present[name].astype(bool)
    if present.sum()<5 or (~present).sum()<5: continue
    follow=logrank_test(duration[present],duration[~present],
                        event_observed_A=(1-event[present]),event_observed_B=(1-event[~present]))
    prog=logrank_test(duration[present],duration[~present],
                      event_observed_A=event[present],event_observed_B=event[~present])
    mechanism.append({'table':name,'with_records':int(present.sum()),'without_records':int((~present).sum()),
                      'followup_logrank_p':follow.p_value,'progression_logrank_p':prog.p_value})
mechanism=pd.DataFrame(mechanism)
if len(mechanism):
    mechanism['followup_q']=bh_adjust(mechanism.followup_logrank_p)
    mechanism['progression_q']=bh_adjust(mechanism.progression_logrank_p)
    display(mechanism.sort_values('followup_q').round(4))
    fig,ax=plt.subplots(figsize=(10,4))
    x=np.arange(len(mechanism)); width=.36
    ax.bar(x-width/2,-np.log10(mechanism.followup_q.clip(lower=1e-12)),width,label='Potential follow-up',color=COLORS[0])
    ax.bar(x+width/2,-np.log10(mechanism.progression_q.clip(lower=1e-12)),width,label='Progression process',color=COLORS[4])
    ax.axhline(-np.log10(.05),color='black',ls='--',lw=1); ax.set_xticks(x,mechanism.table)
    ax.set(title='Whole-table availability associations',ylabel='−log10(BH-adjusted p)'); ax.legend()
    plt.tight_layout(); plt.show()
''')

md('''
## 3 · Build an auditable patient-level feature atlas

M02's fold-compatible feature factory is reused, including the corrected rule that a longitudinal delta exists only when both a baseline and a postbaseline value were recorded. M03 adds first-postbaseline values, within-patient variability, slopes, and clinically oriented change variables. Positive `risk_delta` always means movement in a clinically adverse direction when a direction is defined.
''')
code(''.join(M02['cells'][4]['source']))
code('''
source_family=family.copy()
def measurement_domain(feature):
    if feature.endswith(('_observed','_distinct_days','_last_day')): return 'recording'
    if feature.startswith('ECOG_'): return 'ecog'
    if feature.startswith(('QS1_','QS2_')): return 'qol'
    if feature.startswith('VS_'): return 'vitals'
    if feature.startswith('ECG_'): return 'ecg'
    return source_family[feature]
family={c:measurement_domain(c) for c in X}
trial_structural=[c for c in X if c.startswith(('ECG_QRSINTERV','ECG_PRINTERV'))]
X=X.drop(columns=trial_structural)
family={c:g for c,g in family.items() if c in X}

def advanced_longitudinal_features(source_tables,index):
    out={}; groups={}; meta=[]
    specs={
        'ECOG':{'ECOG':1},
        'VS':{'WEIGHT':-1,'HRTRATE':1,'DIABP':1,'SYSBP':1},
        'ECG':{'QTCFTIME':1,'QTINTERCAT':1},
        'QS1':{'SCORE1':-1,'SCORE2':-1,'SCORE3':1},
        'QS2':{'SCORE4':1,'SCORE5':-1},
    }
    family_map={'ECOG':'ecog','VS':'vitals','ECG':'ecg','QS1':'qol','QS2':'qol'}
    for table,columns in specs.items():
        frame=source_tables[table].copy(); day_col=TABLE_DAYS[table]
        frame[day_col]=pd.to_numeric(frame[day_col],errors='coerce')
        frame=frame.dropna(subset=[day_col])
        if frame.empty: continue
        for col,direction in columns.items():
            if col not in frame: continue
            sub=frame[['USUBJID',day_col,col]].copy()
            sub[col]=pd.to_numeric(sub[col],errors='coerce')
            sub=sub.dropna(subset=[col]).groupby(['USUBJID',day_col],as_index=False)[col].median()
            sub=sub.sort_values(['USUBJID',day_col])
            base=sub.loc[sub[day_col]<=0].groupby('USUBJID')[col].last()
            post=sub.loc[sub[day_col]>0]
            first=post.groupby('USUBJID')[col].first(); last=post.groupby('USUBJID')[col].last()
            allg=sub.groupby('USUBJID')[col]
            values={
                f'{table}_{col}_first_post':first,
                f'{table}_{col}_variability':allg.std(),
                f'{table}_{col}_range':allg.max()-allg.min(),
                f'{table}_{col}_risk_delta_first':direction*(first-base),
                f'{table}_{col}_risk_delta_last':direction*(last-base),
            }
            slopes={}
            for uid,g in sub.groupby('USUBJID',sort=False):
                if g[day_col].nunique()>=2:
                    x=g[day_col].to_numpy(float); y=g[col].to_numpy(float)
                    slopes[uid]=np.polyfit(x-x.mean(),y,1)[0]*30*direction
            values[f'{table}_{col}_risk_slope_30d']=pd.Series(slopes,dtype=float)
            for key,value in values.items():
                out[key]=value.reindex(index); groups[key]=family_map[table]
                meta.append({'feature':key,'domain':family_map[table],'source':f'{table}.{col}',
                             'statistic':key.split(f'{table}_{col}_',1)[-1],
                             'adverse_positive':key.endswith(('risk_delta_first','risk_delta_last','risk_slope_30d'))})
    return pd.DataFrame(out,index=index),groups,pd.DataFrame(meta)

advanced,advanced_family,advanced_meta=advanced_longitudinal_features(tables,train.index)
Xa=X.join(advanced[[c for c in advanced if c not in X]],how='left')
feature_family={**family,**{c:g for c,g in advanced_family.items() if c in Xa}}

catalog=pd.DataFrame({
    'feature':Xa.columns,
    'domain':[feature_family[c] for c in Xa],
    'coverage_%':[100*Xa[c].notna().mean() for c in Xa],
    'unique':[Xa[c].nunique(dropna=True) for c in Xa],
    'median':[Xa[c].median() for c in Xa],
    'iqr':[Xa[c].quantile(.75)-Xa[c].quantile(.25) for c in Xa],
})
catalog['usable']=catalog['unique'].gt(1)&catalog['coverage_%'].gt(5)
display(catalog.groupby('domain').agg(features=('feature','size'),usable=('usable','sum'),
                                      median_coverage_pct=('coverage_%','median')).round(1))
print('Patient-level atlas:',Xa.shape,'| usable columns:',int(catalog.usable.sum()))
''')

md('''
## 4 · Measurement quality and robust outlier audit

Extreme measurements can dominate slopes and tree splits. Flag values using a robust median absolute deviation (MAD) rule, report rather than silently delete them, and visualize representative distributions. Later models can compare raw, clipped, and missing-indicator representations inside cross-validation.
''')
code('''
def robust_outlier_summary(frame,domain):
    rows=[]
    for col in frame.columns:
        x=pd.to_numeric(frame[col],errors='coerce').dropna()
        if len(x)<20 or x.nunique()<5: continue
        med=x.median(); mad=np.median(np.abs(x-med))
        z=np.abs(x-med)/(1.4826*mad) if mad>0 else pd.Series(0,index=x.index)
        rows.append({'domain':domain,'field':col,'n':len(x),'median':med,'MAD':mad,
                     'robust_outliers_|z|>6':int((z>6).sum()),'min':x.min(),'max':x.max()})
    return rows

outlier_rows=[]
for name in ['VS','ECG','ECOG','QS1','QS2']:
    numeric=tables[name].drop(columns=['USUBJID',TABLE_DAYS[name]],errors='ignore')
    outlier_rows.extend(robust_outlier_summary(numeric,name))
outliers=pd.DataFrame(outlier_rows).sort_values('robust_outliers_|z|>6',ascending=False)
display(outliers.head(25).round(2))

plot_fields=[('VS','WEIGHT'),('VS','HRTRATE'),('ECG','QTCFTIME'),('ECOG','ECOG'),
             ('QS1','SCORE1'),('QS1','SCORE3')]
fig,axes=plt.subplots(2,3,figsize=(15,7))
for ax,(table,col) in zip(axes.flat,plot_fields):
    x=pd.to_numeric(tables[table][col],errors='coerce').dropna()
    ax.hist(x,bins=30,color=COLORS[1],alpha=.75)
    ax.set(title=f'{table}.{col}  n={len(x):,}',xlabel='Recorded value',ylabel='Rows')
plt.tight_layout(); plt.show()
''')

md('''
## 5 · ECOG decomposition: state, transition, and survival

M02 found the most consistent incremental signal in ECOG. Decompose that result into baseline status, first postbaseline status, later status, worst recorded status, and change. Missing follow-up is kept as its own group. Global log-rank tests are descriptive because groups are data-defined and unadjusted.
''')
code('''
ecog=pd.DataFrame(index=train.index)
for key in ['ECOG_ECOG_baseline','ECOG_ECOG_first_post','ECOG_ECOG_postbaseline',
            'ECOG_ECOG_extreme','ECOG_ECOG_risk_delta_first','ECOG_ECOG_risk_delta_last']:
    if key in Xa: ecog[key]=Xa[key]

delta=ecog.get('ECOG_ECOG_risk_delta_last')
ecog_group=pd.Series('No valid change',index=train.index,dtype='object')
ecog_group.loc[delta.lt(0)]='Improved'; ecog_group.loc[delta.eq(0)]='Stable'; ecog_group.loc[delta.gt(0)]='Worsened'
ordered_groups=['Improved','Stable','Worsened','No valid change']

transition=pd.crosstab(ecog['ECOG_ECOG_baseline'],ecog['ECOG_ECOG_postbaseline'],dropna=False)
display(transition)
test=multivariate_logrank_test(duration,ecog_group,event)
summary=[]
for group in ordered_groups:
    mask=ecog_group.eq(group)
    fit=KaplanMeierFitter().fit(duration[mask],event[mask])
    summary.append({'group':group,'patients':int(mask.sum()),'events':int(event[mask].sum()),
                    'event_free_365d':float(fit.predict(365)) if mask.sum() else np.nan})
display(pd.DataFrame(summary).set_index('group').round(3))
print('ECOG-change global log-rank p:',f'{test.p_value:.3g}')

fig,ax=plt.subplots(1,2,figsize=(14,5))
im=ax[0].imshow(transition.to_numpy(),cmap='Blues')
ax[0].set_xticks(range(transition.shape[1]),transition.columns)
ax[0].set_yticks(range(transition.shape[0]),transition.index)
ax[0].set(xlabel='Latest postbaseline ECOG',ylabel='Baseline ECOG',title='ECOG transition counts')
for i in range(transition.shape[0]):
    for j in range(transition.shape[1]): ax[0].text(j,i,int(transition.iloc[i,j]),ha='center',va='center')
for color,group in zip(COLORS,ordered_groups):
    mask=ecog_group.eq(group)
    if mask.sum()>=10: KaplanMeierFitter(label=f'{group} (n={mask.sum()})').fit(duration[mask],event[mask]).plot(ax=ax[1],ci_show=False,color=color)
ax[1].set(title='Outcome by ECOG transition',xlabel='Days after Day 99',ylabel='Event-free estimate',ylim=(0,1.02))
plt.tight_layout(); plt.show()
''')

md('''
## 6 · Early trajectory atlas

Summarize clinically oriented within-patient change over Day 1–99. Positive values represent deterioration: higher ECOG/symptom/QTc, lower function/global health, or weight loss. Medians and interquartile ranges reduce sensitivity to raw outliers. These are population summaries; a flat median can still hide useful patient heterogeneity.
''')
code('''
def trajectory_change(table,col,direction=1,relative=False):
    frame=tables[table][['USUBJID',TABLE_DAYS[table],col]].copy()
    day_col=TABLE_DAYS[table]
    frame[day_col]=pd.to_numeric(frame[day_col],errors='coerce')
    frame[col]=pd.to_numeric(frame[col],errors='coerce')
    frame=frame.dropna().groupby(['USUBJID',day_col],as_index=False)[col].median().sort_values(['USUBJID',day_col])
    base=frame.loc[frame[day_col]<=0].groupby('USUBJID')[col].last().rename('base')
    post=frame.loc[frame[day_col]>0].join(base,on='USUBJID').dropna(subset=['base'])
    post['change']=direction*(post[col]-post['base'])
    if relative: post['change']=100*post['change']/post['base'].replace(0,np.nan)
    post['window']=pd.cut(post[day_col],[0,21,45,70,99],labels=['D1–21','D22–45','D46–70','D71–99'],include_lowest=True)
    return post

trajectory_specs=[
    ('ECOG','ECOG',1,False,'ECOG worsening'),
    ('QS1','SCORE1',-1,False,'Global health decline'),
    ('QS1','SCORE3',1,False,'Symptom increase'),
    ('QS2','SCORE5',-1,False,'BR23 function decline'),
    ('VS','WEIGHT',-1,True,'Weight loss (%)'),
    ('ECG','QTCFTIME',1,False,'QTcF increase (ms)'),
]
fig,axes=plt.subplots(2,3,figsize=(16,8),sharex=True)
trajectory_table=[]
for ax,(table,col,direction,relative,title) in zip(axes.flat,trajectory_specs):
    change=trajectory_change(table,col,direction,relative)
    grouped=change.groupby('window',observed=False)['change'].agg(['median','count',lambda x:x.quantile(.25),lambda x:x.quantile(.75)])
    grouped.columns=['median','n','q25','q75']; x=np.arange(len(grouped))
    ax.plot(x,grouped['median'],marker='o',color=COLORS[1]); ax.fill_between(x,grouped.q25,grouped.q75,alpha=.2,color=COLORS[1])
    ax.axhline(0,color='black',lw=.8); ax.set_xticks(x,grouped.index); ax.set(title=title,ylabel='Adverse-oriented change')
    for xi,nval in zip(x,grouped.n): ax.text(xi,grouped.q75.iloc[xi],f'n={int(nval)}',ha='center',va='bottom',fontsize=8)
    for window,row in grouped.iterrows(): trajectory_table.append({'measure':title,'window':str(window),**row.to_dict()})
plt.tight_layout(); plt.show()
display(pd.DataFrame(trajectory_table).round(2))
''')

md('''
## 7 · Fold-safe univariate survival screen

Each usable feature is evaluated as a monotonic ranking signal. Within every fold, the training patients determine the median imputation value and whether high or low values imply higher risk. The validation fold never chooses the direction. This answers “can this variable alone rank patients?” rather than “is it independently causal?”. Error bars describe variation across folds.
''')
code('''
def fold_safe_screen(matrix,feature_names,seed=42,n_splits=5):
    rows=[]; oof={}
    splitter=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    for feature in feature_names:
        values=pd.to_numeric(matrix[feature],errors='coerce')
        pred=np.full(len(values),np.nan)
        for fold,(tr,va) in enumerate(splitter.split(matrix,event),1):
            med=values.iloc[tr].median()
            if not np.isfinite(med): continue
            xtr=values.iloc[tr].fillna(med).to_numpy(float); xva=values.iloc[va].fillna(med).to_numpy(float)
            if np.unique(xtr).size<2: continue
            sign=1 if harrell_c(duration.iloc[tr],event.iloc[tr],xtr)>=.5 else -1
            pred[va]=sign*xva
            rows.append({'feature':feature,'fold':fold,'c_index':harrell_c(duration.iloc[va],event.iloc[va],sign*xva),'direction':sign})
        oof[feature]=pred
    return pd.DataFrame(rows),oof

usable=catalog.loc[catalog.usable,'feature'].tolist()
n_screen_folds=3 if SMOKE else 5
screen_folds,screen_oof=fold_safe_screen(Xa,usable,n_splits=n_screen_folds)
screen=(screen_folds.groupby('feature').agg(mean_c=('c_index','mean'),sd_c=('c_index','std'),
                                             min_c=('c_index','min'),folds=('c_index','size'),
                                             direction_stability=('direction',lambda x:abs(x.mean())))
        .join(catalog.set_index('feature')[['domain','coverage_%','unique']]))
screen['gain_over_random']=screen.mean_c-.5
screen=screen.sort_values(['mean_c','direction_stability'],ascending=False)
display(screen.head(30).round(4))

top=screen.head(25).sort_values('mean_c')
fig,ax=plt.subplots(figsize=(10,9))
ax.errorbar(top.mean_c,np.arange(len(top)),xerr=top.sd_c,fmt='o',color=COLORS[1],ecolor='#9bbce0',capsize=2)
ax.axvline(.5,color='black',lw=1); ax.set_yticks(np.arange(len(top)),top.index)
ax.set(title='Top fold-safe monotonic signals',xlabel='Validation Harrell C-index (mean ± fold SD)',ylabel='')
plt.tight_layout(); plt.show()
''')

md('''
### Multiple-screening null envelope

With hundreds of candidate summaries, the best univariate score will exceed 0.5 by chance. Permute the complete `(time, event)` outcome pair across patients, retain all out-of-fold feature scores, and record the strongest absolute concordance across the entire atlas. The 95th percentile is a family-wise null reference for prioritization. It is deliberately stricter than reading the best raw feature score.
''')
code('''
rng_null=np.random.default_rng(SEED+17)
null_permutations=5 if SMOKE else 200
screen_oof_c={}
for feature,pred in screen_oof.items():
    valid=np.isfinite(pred)
    if valid.sum()>10: screen_oof_c[feature]=harrell_c(duration[valid],event[valid],pred[valid])

null_max=[]
pred_matrix={f:np.asarray(p) for f,p in screen_oof.items()}
for _ in range(null_permutations):
    perm=rng_null.permutation(len(train)); t_perm=duration.to_numpy()[perm]; e_perm=event.to_numpy()[perm]
    scores=[]
    for feature,pred in pred_matrix.items():
        valid=np.isfinite(pred)
        if valid.sum()>10:
            c=harrell_c(t_perm[valid],e_perm[valid],pred[valid])
            if np.isfinite(c): scores.append(.5+abs(c-.5))
    null_max.append(max(scores) if scores else np.nan)
null_threshold=float(np.nanquantile(null_max,.95))
observed_best=max(screen_oof_c.values())
empirical_p=(1+sum(v>=observed_best for v in null_max))/(1+len(null_max))
print('Observed best OOF univariate C:',round(observed_best,4),
      '| 95% family-wise null maximum:',round(null_threshold,4),
      '| empirical max-stat p:',round(empirical_p,4))
fig,ax=plt.subplots(figsize=(9,4))
ax.hist(null_max,bins=20,color='#b8c8d8',edgecolor='white'); ax.axvline(null_threshold,color=COLORS[4],ls='--',label='95% null maximum')
ax.axvline(observed_best,color=COLORS[2],lw=2,label='Observed best OOF feature')
ax.set(title='Multiplicity-aware null envelope',xlabel='Maximum absolute-oriented C across all screened features',ylabel='Permutations'); ax.legend()
plt.tight_layout(); plt.show()
''')

md('''
## 8 · Bootstrap stability of out-of-fold signals

Bootstrap the patient-level out-of-fold predictions from the previous screen. The interval measures sampling instability of that fixed cross-validated prediction vector. It is a prioritization tool, not a post-selection confidence interval: the features were chosen from these same data.
''')
code('''
rng=np.random.default_rng(SEED)
stability=[]
top_features=screen.head(15).index.tolist()
for feature in top_features:
    pred=screen_oof[feature]; valid=np.isfinite(pred)
    idx=np.where(valid)[0]; scores=[]
    for _ in range(BOOTSTRAPS):
        sample=rng.choice(idx,size=len(idx),replace=True)
        try: scores.append(harrell_c(duration.iloc[sample],event.iloc[sample],pred[sample]))
        except Exception: pass
    stability.append({'feature':feature,'domain':feature_family[feature],
                      'oof_c':harrell_c(duration[valid],event[valid],pred[valid]),
                      'bootstrap_low':np.nanquantile(scores,.025),'bootstrap_high':np.nanquantile(scores,.975),
                      'direction_stability':screen.loc[feature,'direction_stability']})
stability=pd.DataFrame(stability).sort_values('oof_c')
display(stability.sort_values('oof_c',ascending=False).round(4))
fig,ax=plt.subplots(figsize=(10,6))
y=np.arange(len(stability)); ax.errorbar(stability.oof_c,y,
    xerr=[stability.oof_c-stability.bootstrap_low,stability.bootstrap_high-stability.oof_c],fmt='o',capsize=3,color=COLORS[2])
ax.axvline(.5,color='black',lw=1); ax.set_yticks(y,stability.feature)
ax.set(title='Bootstrap stability of selected OOF signals',xlabel='Harrell C-index with 95% bootstrap interval')
plt.tight_layout(); plt.show()
''')

md('''
## 9 · Is missingness itself predictive?

Screen missing-value indicators and whole-table availability with the same fold-safe orientation rule. Strong missingness signal can reflect health status, visit scheduling, or care practice. Such variables may improve registry CV while transporting poorly to a trial, so they remain a separate feature family and receive explicit masking tests later.
''')
code('''
missing_data={}
for feature in usable:
    rate=Xa[feature].isna().mean()
    if .05<=rate<=.95: missing_data[f'{feature}__missing']=Xa[feature].isna().astype(float)
for domain in domain_present:
    missing_data[f'{domain}__available']=domain_present[domain].astype(float)
missing_matrix=pd.DataFrame(missing_data,index=train.index)

missing_folds,missing_oof=fold_safe_screen(missing_matrix,list(missing_matrix),n_splits=n_screen_folds)
missing_screen=missing_folds.groupby('feature').c_index.agg(['mean','std','min']).sort_values('mean',ascending=False)
display(missing_screen.head(25).round(4))
top=missing_screen.head(20).sort_values('mean')
fig,ax=plt.subplots(figsize=(10,7))
ax.errorbar(top['mean'],np.arange(len(top)),xerr=top['std'],fmt='o',color=COLORS[4],capsize=2)
ax.axvline(.5,color='black',lw=1); ax.set_yticks(np.arange(len(top)),top.index)
ax.set(title='Missingness and availability ranking signal',xlabel='Validation C-index (mean ± fold SD)')
plt.tight_layout(); plt.show()
''')

md('''
## 10 · Redundancy map and feature compression

Highly correlated summaries of the same trajectory increase numerical instability and let flexible models overcount one biological signal. Cluster the leading adequately observed features by absolute Spearman correlation. One representative per tight cluster is a better candidate for the compact model than every baseline/latest/extreme/delta variant.
''')
code('''
candidates=[f for f in screen.index if screen.loc[f,'coverage_%']>=40][:35]
corr=Xa[candidates].corr(method='spearman').fillna(0).clip(-1,1)
if len(candidates)>2:
    distance=1-np.abs(corr.to_numpy()); np.fill_diagonal(distance,0)
    linkage=hierarchy.linkage(squareform(distance,checks=False),method='average')
    order=hierarchy.leaves_list(linkage); corr=corr.iloc[order,order]
fig,ax=plt.subplots(figsize=(12,10))
im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1)
ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=7)
ax.set_yticks(range(len(corr)),corr.index,fontsize=7)
ax.set_title('Spearman redundancy among leading features'); fig.colorbar(im,ax=ax,label='Spearman correlation')
plt.tight_layout(); plt.show()

pairs=[]
for i in range(len(corr)):
    for j in range(i):
        if abs(corr.iloc[i,j])>=.85: pairs.append((corr.index[i],corr.index[j],corr.iloc[i,j]))
display(pd.DataFrame(pairs,columns=['feature_a','feature_b','rho']).sort_values('rho',key=abs,ascending=False).head(30))
''')

md('''
## 11 · Nonlinear effect shapes

For leading continuous or ordinal features, bin values into quantiles and estimate event-free probability at one year after Day 99. A monotonic shape supports an ordinal or linear representation; thresholds, U-shapes, or flat middle bins motivate splines, coarse categories, or tree interactions. These full-data plots are hypothesis generators.
''')
code('''
shape_features=[f for f in screen.index if Xa[f].nunique(dropna=True)>=4 and Xa[f].notna().mean()>=.4][:6]
shape_rows=[]
fig,axes=plt.subplots(2,3,figsize=(16,8))
for ax,feature in zip(axes.flat,shape_features):
    values=Xa[feature]
    try: bins=pd.qcut(values,q=4,duplicates='drop')
    except ValueError: bins=pd.cut(values,bins=4)
    levels=[x for x in bins.cat.categories if bins.eq(x).sum()>=8]
    estimates=[]
    for level in levels:
        mask=bins.eq(level); fit=KaplanMeierFitter().fit(duration[mask],event[mask])
        est=float(fit.predict(365)); estimates.append(est)
        shape_rows.append({'feature':feature,'bin':str(level),'n':int(mask.sum()),'event_free_365d':est})
    ax.plot(range(len(estimates)),estimates,marker='o',color=COLORS[1]); ax.set_ylim(0,1)
    ax.set_xticks(range(len(estimates)),[f'Q{i+1}' for i in range(len(estimates))]); ax.set(title=feature,ylabel='Event-free at 365d')
    valid=bins.notna()
    p=multivariate_logrank_test(duration[valid],bins[valid].astype(str),event[valid]).p_value if valid.sum() else np.nan
    ax.text(.02,.05,f'global log-rank p={p:.3g}',transform=ax.transAxes,fontsize=8)
plt.tight_layout(); plt.show()
display(pd.DataFrame(shape_rows).round(3))
''')

md('''
## 12 · Prespecified interactions with ECOG deterioration

Check whether ECOG worsening separates risk similarly across metastatic burden, baseline stage, age, and endocrine backbone. These are prespecified descriptive interactions. Small cells are reported and should be pooled or excluded before modeling.
''')
code('''
ecog_worse=delta.gt(0).where(delta.notna())
interaction_defs={
    'High metastatic burden':Xa.get('metastatic_site_count',pd.Series(np.nan,index=Xa.index)).ge(2),
    'Baseline stage IV':Xa.get('STAGEBSL',pd.Series(np.nan,index=Xa.index)).eq(8),
    'Age group >= 3':Xa.get('AGEGROUP',pd.Series(np.nan,index=Xa.index)).ge(3),
    'THERAPY1':Xa.get('THERAPY1',pd.Series(np.nan,index=Xa.index)).eq(1),
    'THERAPY2':Xa.get('THERAPY2',pd.Series(np.nan,index=Xa.index)).eq(1),
}
interaction_rows=[]
for name,factor in interaction_defs.items():
    valid=ecog_worse.notna()&factor.notna()
    groups=ecog_worse[valid].astype(int).astype(str)+' / '+factor[valid].astype(int).astype(str)
    p=multivariate_logrank_test(duration[valid],groups,event[valid]).p_value if groups.nunique()>1 else np.nan
    for e_state in [0,1]:
        for f_state in [0,1]:
            mask=valid&ecog_worse.eq(bool(e_state))&factor.eq(bool(f_state))
            if mask.sum():
                fit=KaplanMeierFitter().fit(duration[mask],event[mask])
                interaction_rows.append({'modifier':name,'ECOG_worse':e_state,'modifier_high':f_state,
                                         'n':int(mask.sum()),'event_free_365d':float(fit.predict(365)),'global_p':p})
interactions=pd.DataFrame(interaction_rows)
display(interactions.round(3))

fig,axes=plt.subplots(1,len(interaction_defs),figsize=(18,3.6),sharey=True)
for ax,(name,part) in zip(axes,interactions.groupby('modifier',sort=False)):
    grid=part.pivot(index='ECOG_worse',columns='modifier_high',values='event_free_365d').reindex(index=[0,1],columns=[0,1])
    counts=part.pivot(index='ECOG_worse',columns='modifier_high',values='n').reindex(index=[0,1],columns=[0,1])
    ax.imshow(grid,vmin=0,vmax=1,cmap='RdYlGn')
    for i in range(2):
        for j in range(2):
            if pd.notna(grid.iloc[i,j]): ax.text(j,i,f'{grid.iloc[i,j]:.2f}\\nn={counts.iloc[i,j]:.0f}',ha='center',va='center')
    ax.set_xticks([0,1],['low/no','high/yes'],rotation=25); ax.set_yticks([0,1],['ECOG not worse','ECOG worse'])
    ax.set_title(name,fontsize=9)
plt.tight_layout(); plt.show()
''')

md('''
## 13 · Repeated held-out utility of prespecified feature panels

Descriptive associations are useful only if they improve ranking outside the fitted patients. Compare prespecified panels on identical repeated folds using coordinate-descent elastic-net Cox (`CoxnetSurvivalAnalysis`). Imputation and scaling are fitted inside each training fold. The penalty is fixed for this EDA; final tuning belongs in a nested model-selection notebook.
''')
code('''
core=[c for c in Xa if feature_family[c] in {'clinical','prior'}]
ecog_baseline=[c for c in Xa if c=='ECOG_ECOG_baseline']
ecog_dynamic=[c for c in Xa if feature_family[c]=='ecog']
compact_dynamic=[c for c in Xa if c.endswith(('risk_delta_first','risk_delta_last','risk_slope_30d'))]
nonrecording=[c for c in Xa if feature_family[c] != 'recording']
PANELS={
    'core':core,
    'core+ECOG baseline':sorted(set(core+ecog_baseline)),
    'core+ECOG dynamic':sorted(set(core+ecog_dynamic)),
    'core+compact dynamics':sorted(set(core+ecog_dynamic+compact_dynamic)),
    'rich nonrecording':nonrecording,
}

def panel_risk(columns,tr,va):
    a=Xa.iloc[tr][columns].copy(); b=Xa.iloc[va][columns].copy()
    keep=[c for c in columns if a[c].notna().any() and a[c].nunique(dropna=True)>1]
    a=a[keep]; b=b[keep]
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=False)
    az=imp.fit_transform(a); bz=imp.transform(b)
    scaler=StandardScaler(); az=scaler.fit_transform(az); bz=scaler.transform(bz)
    y=Surv.from_arrays(event.iloc[tr].astype(bool).to_numpy(),duration.iloc[tr].to_numpy(float))
    model=CoxnetSurvivalAnalysis(l1_ratio=.1,alphas=[.1],max_iter=100000,tol=1e-7)
    model.fit(az,y)
    return model.predict(bz)

seeds=(42,) if SMOKE else (42,123,2027)
n_panel_folds=3 if SMOKE else 5
panel_rows=[]; oof_seed42={name:np.full(len(train),np.nan) for name in PANELS}
for seed in seeds:
    splitter=StratifiedKFold(n_splits=n_panel_folds,shuffle=True,random_state=seed)
    for fold,(tr,va) in enumerate(splitter.split(Xa,event),1):
        for name,columns in PANELS.items():
            risk=panel_risk(columns,tr,va)
            score=harrell_c(duration.iloc[va],event.iloc[va],risk)
            panel_rows.append({'seed':seed,'fold':fold,'panel':name,'c_index':score,'features':len(columns)})
            if seed==42: oof_seed42[name][va]=risk
panel_results=pd.DataFrame(panel_rows)
panel_summary=panel_results.groupby('panel').agg(mean_c=('c_index','mean'),sd_c=('c_index','std'),
                                                  min_c=('c_index','min'),max_c=('c_index','max'),features=('features','first'))
paired=panel_results.pivot(index=['seed','fold'],columns='panel',values='c_index')
panel_summary['mean_delta_vs_core']=(paired.sub(paired['core'],axis=0)).mean()
display(panel_summary.sort_values('mean_c',ascending=False).round(4))

order=panel_summary.sort_values('mean_c',ascending=False).index.tolist()
fig,ax=plt.subplots(1,2,figsize=(15,5))
ax[0].boxplot([panel_results.loc[panel_results.panel.eq(p),'c_index'] for p in order],tick_labels=order,vert=False)
ax[0].axvline(.5,color='black',lw=1); ax[0].set(title='Repeated held-out panel performance',xlabel='Harrell C-index')
corr_pred=pd.DataFrame(oof_seed42).corr(method='spearman')
im=ax[1].imshow(corr_pred,vmin=0,vmax=1,cmap='Blues')
ax[1].set_xticks(range(len(corr_pred)),corr_pred.columns,rotation=65,ha='right',fontsize=8)
ax[1].set_yticks(range(len(corr_pred)),corr_pred.index,fontsize=8); ax[1].set_title('OOF risk-score complementarity')
fig.colorbar(im,ax=ax[1],label='Spearman correlation')
plt.tight_layout(); plt.show()
''')

md('''
## 14 · Transport audit: what can be learned for the trial stratum?

Training contains no `STUDYTYPE=1` outcomes. If test files are present, inspect only schema compatibility and documented missing blocks. Do not interpret the six placeholder patients as a trial sample. A feature can be excellent in registry CV and still fail when its coding or observation mechanism changes.
''')
code('''
transport_rows=[]
test_path=DATA_ROOT/'test.csv'
if test_path.exists():
    test=pd.read_csv(test_path,dtype={'USUBJID':'string'}).set_index('USUBJID',verify_integrity=True)
    shared=[c for c in train.columns if c in test.columns and c not in {'PROGRESS','PROGRESSDAY'}]
    for col in shared:
        transport_rows.append({'feature':col,'train_unique':train[col].nunique(dropna=True),
                               'placeholder_unique':test[col].nunique(dropna=True),
                               'constant_in_train':train[col].nunique(dropna=False)<=1,
                               'active_in_placeholder':test[col].nunique(dropna=True)>1})
    transport=pd.DataFrame(transport_rows)
    display(transport.loc[transport.constant_in_train|transport.active_in_placeholder].head(80))
    print('Schema-only audit. Placeholder rows:',len(test),
          '| train-constant fields active in placeholder:',int((transport.constant_in_train&transport.active_in_placeholder).sum()))
else:
    print('No test.csv attached; skipped schema-only transport audit.')

transport_checklist=pd.DataFrame([
    ('STUDYTYPE','No labeled trial patients','Never estimate trial CV locally; keep domain-specific calibration possible'),
    ('THERAPY5 and study aliases','Constant in registry, active in trial','Do not learn registry coefficients; use explicit neutral handling'),
    ('ECG QRS/PR','Structurally missing in trial','Exclude from transportable core or mask-stress test'),
    ('Recording intensity','Different protocol intensity is plausible','Keep availability features separate and test domain masking'),
    ('Masked categories','Semantics shared, prevalence may shift','Pool rare levels and regularize'),
],columns=['risk','evidence','modeling_action'])
display(transport_checklist)
''')

md('''
## 15 · Evidence ledger and decisions for the next model

Use three gates before promoting a feature:

1. **Data gate:** adequate coverage, valid timing, plausible values, and a representation available in the hidden study.
2. **Association gate:** stable fold-safe direction, nontrivial out-of-fold concordance, interpretable effect shape, and no dependence on a handful of outliers.
3. **Incremental gate:** positive paired held-out gain when added to the clinical/prior core, with acceptable missing-domain stress.

The tables below are the machine-generated evidence ledger. The recommended next notebook should freeze only the compact hypotheses that pass all three gates, tune survival models inside nested CV, generate out-of-fold predictions, and test blends only when their errors are complementary.
''')
code('''
ledger=(screen.reset_index().rename(columns={'index':'feature'})
        .merge(catalog[['feature','domain','coverage_%','unique']],on=['feature','domain','coverage_%','unique'],how='left'))
ledger['stable_direction']=ledger.direction_stability.ge(.6)
ledger['promising_monotonic_signal']=ledger.mean_c.ge(.53)&ledger.stable_direction
ledger['transport_note']=np.where(ledger.domain.eq('recording'),'protocol-sensitive',
                          np.where(ledger.feature.str.startswith(('ECG_QRS','ECG_PR')),'trial-structural-missing','review schema'))
display(ledger.sort_values(['promising_monotonic_signal','mean_c'],ascending=False).head(50).round(4))

best_panel=panel_summary.mean_c.idxmax()
print('Best prespecified held-out panel:',best_panel,
      '| mean C:',round(panel_summary.loc[best_panel,'mean_c'],4),
      '| delta vs core:',round(panel_summary.loc[best_panel,'mean_delta_vs_core'],4))
print('Next decision: inspect stable compact features and ECOG decomposition, then freeze M04 model candidates.')
''')

notebook={
    'cells':cells,
    'metadata':M02['metadata'],
    'nbformat':4,
    'nbformat_minor':5,
}
path=ROOT/'notebooks/NOVARTIS_M03_ADVANCED_SURVIVAL_EDA_MASTER.ipynb'
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print(path,len(cells),'cells')
