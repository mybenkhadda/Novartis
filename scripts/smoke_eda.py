"""Local schema and execution smoke check; synthetic records are not research results."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

rng = np.random.default_rng(42)
root = Path(tempfile.mkdtemp(prefix='novartis_m01_'))
(root/'train').mkdir()
n = 80
ids = [f'{i:016x}' for i in range(n)]
patients = pd.DataFrame({
    'USUBJID':ids, 'STUDYTYPE':2, 'PROGRESS':rng.integers(0,2,n),
    'PROGRESSDAY':rng.integers(101,900,n), 'AGEGROUP':rng.integers(1,6,n),
    'MENOSTAT':rng.integers(1,3,n), 'STAGEINIT':rng.integers(3,9,n),
    'STAGEBSL':rng.integers(4,9,n), 'STAGEINITDAY':-rng.integers(100,3000,n),
    'META':rng.integers(0,2,n), 'LOC':rng.integers(0,2,n),
    'HISTGRAD':rng.choice([1,2,3,99],n), 'SAECOUNT':rng.integers(0,3,n),
    'CTCCOUNT':rng.integers(0,3,n), 'MHCOUNT':rng.integers(0,3,n),
    'CMCOUNT':rng.integers(0,3,n), 'AEACNRIB':rng.choice([1,2,np.nan],n),
    'SAESOC_1':rng.choice([0,1,np.nan],n), 'CTCSOC_1':rng.choice([0,1,np.nan],n),
    'MHSOC_1':rng.choice([0,1,np.nan],n), 'CMATC_1':rng.choice([0,1,np.nan],n),
})
for col in ('METALOC', 'RECSTATUS', 'THERAPY'):
    for j in range(1, {'METALOC':7,'RECSTATUS':4,'THERAPY':5}[col]):
        patients[f'{col}{j}'] = rng.integers(0,2,n)
patients.to_csv(root/'train.csv',index=False)

rows=[]
for uid in ids:
    for day in [-3,20,70]:
        rows.append((uid,day))
visits=pd.DataFrame(rows,columns=['USUBJID','day'])
data={
 'ECOG':visits.assign(ECOGDAY=visits.day,ECOG=rng.integers(0,4,len(visits))).drop(columns='day'),
 'VS':visits.assign(VSTESTDAY=visits.day,WEIGHT=rng.normal(70,12,len(visits)),
                    HEIGHT=rng.normal(164,8,len(visits)),HRTRATE=rng.normal(78,12,len(visits)),
                    DIABP=rng.normal(78,8,len(visits)),SYSBP=rng.normal(125,13,len(visits))).drop(columns='day'),
 'ECG':visits.assign(ECGDAY=visits.day,QTCFTIME=rng.normal(440,30,len(visits)),
                     QTINTERCAT=rng.integers(1,4,len(visits)),QRSINTERV=90,PRINTERV=170).drop(columns='day'),
 'QS1':visits.assign(QSDAY=visits.day,SCORE1=rng.uniform(0,100,len(visits)),
                     SCORE2=rng.uniform(0,100,len(visits)),SCORE3=rng.uniform(0,100,len(visits))).drop(columns='day'),
 'QS2':visits.assign(QSDAY=visits.day,SCORE4=rng.uniform(0,100,len(visits)),
                     SCORE5=rng.uniform(0,100,len(visits))).drop(columns='day'),
 'PriorMED':pd.DataFrame({'USUBJID':ids,'PTMEDSTARTDAY':-200,'PTMEDENDDAY':-30,
                         'PTMEDNAM':rng.integers(1,7,n),'PTMEDBRESP':rng.integers(1,5,n),
                         'PTMEDREAS':rng.choice([1,2,np.nan],n)}),
 'PriorRAD':pd.DataFrame({'USUBJID':ids,'RADIOSTARTDAY':-300,'RADIOLOC':rng.integers(1,7,n)}),
 'PriorSUR':pd.DataFrame({'USUBJID':ids,'SURGERYDAY':-250,'SURGERYRESIDIS':rng.choice([0,1,99],n)}),
}
data['PriorMED'].loc[0,'PTMEDSTARTDAY'] = np.nan  # confirmed regimen with unknown start date
for name,frame in data.items():
    # Some patients have no rows in any longitudinal or prior-treatment table.
    frame.loc[~frame['USUBJID'].isin(ids[-8:])].to_csv(root/'train'/f'{name}.csv',index=False)
os.environ['NOVARTIS_DATA_DIR']=str(root)

from IPython.display import display
path=Path(__file__).resolve().parents[1]/'notebooks'/'NOVARTIS_M01_DAY99_EDA_MASTER.ipynb'
nb=json.loads(path.read_text())
context={'__name__':'__main__'}
for number, cell in enumerate(nb['cells'],1):
    if cell['cell_type'] == 'code':
        src=''.join(cell['source'])
        compile(src,f'{path.name}:cell{number}','exec')
        exec(src,context)
assert len(context['X']) == n
assert context['event'].sum() > 0
assert context['X'].index.is_unique
assert context['X'].loc[ids[-1], 'ECOG_observed'] != 1
assert context['X'].loc[ids[-1], 'prior_med_courses'] != 1
assert context['X'].loc[ids[0], 'prior_med_courses'] == 1
assert pd.isna(context['X'].loc[ids[0], 'prior_med_latest_start'])
print('PASS: all notebook code cells compiled and executed with synthetic schema; feature shape:',context['X'].shape)
