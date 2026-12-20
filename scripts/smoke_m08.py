"""Execute M08 end to end against the synthetic train/test schema."""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

repo=Path(__file__).resolve().parents[1]
fixture=(repo/'scripts/smoke_eda.py').read_text().split('from IPython.display import display\n')[0]
scope={'__name__':'__main__'}; exec(compile(fixture,'fixture','exec'),scope)
root=scope['root']; (root/'test').mkdir(); train=pd.read_csv(root/'train.csv',dtype={'USUBJID':'string'}); train['ETHNIC']=np.random.default_rng(8).choice([1,2,3,97,98],len(train)); train['THERAPY5']=0; train.to_csv(root/'train.csv',index=False)
source=train.USUBJID.head(6).tolist(); target=[f'{80000+i:016x}' for i in range(6)]; mapping=dict(zip(source,target)); test=train.head(6).drop(columns=['PROGRESS','PROGRESSDAY']).copy(); test.USUBJID=test.USUBJID.map(mapping); test.STUDYTYPE=[1,1,1,2,2,2]; test.THERAPY5=[1,1,1,0,0,0]; test.to_csv(root/'test.csv',index=False)
for name in scope['data']:
    frame=pd.read_csv(root/'train'/f'{name}.csv',dtype={'USUBJID':'string'}); frame=frame.loc[frame.USUBJID.isin(source)].copy(); frame.USUBJID=frame.USUBJID.map(mapping)
    if name=='ECG':
        for col in ['QRSINTERV','PRINTERV']:
            if col in frame: frame.loc[frame.USUBJID.isin(target[:3]),col]=np.nan
    frame.to_csv(root/'test'/f'{name}.csv',index=False)
pd.DataFrame({'USUBJID':list(reversed(target)),'prediction':0.}).to_csv(root/'sample_submission.csv',index=False)
os.environ['NOVARTIS_DATA_DIR']=str(root); os.environ['NOVARTIS_OUTPUT_DIR']=str(root/'m08_outputs'); os.environ['NOVARTIS_M08_SMOKE']='1'; os.environ['NOVARTIS_M08_RESUME']='0'; os.environ['NOVARTIS_M08_PAIRWISE']='0'
path=repo/'notebooks'/'NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb'; nb=json.loads(path.read_text()); runtime={'__name__':'__main__'}
for number,cell in enumerate(nb['cells'],1):
    if cell['cell_type']=='code': exec(compile(''.join(cell['source']),f'M08 cell {number}','exec'),runtime)
assert len(runtime['train'])==80 and len(runtime['test'])==6 and runtime['PLACEHOLDER']
assert len(runtime['M06_COLUMNS'])>20 and len(runtime['FINAL_COLUMNS'])>10
assert runtime['confirm_repeats'].pooled_c.between(0,1).all()
assert runtime['residual'].pair_error.dropna().between(0,1).all()
assert np.isfinite(runtime['primary']).all()
out=root/'m08_outputs'
for name in ['submission.csv','submission_m08_A_M06.csv','submission_m08_B_registry.csv','submission_m08_C_two_head.csv','M08_MANIFEST.json','m08_confirmation_folds.csv','m08_patient_pair_residuals.csv']:
    assert (out/name).is_file(),name
manifest=json.loads((out/'M08_MANIFEST.json').read_text()); assert manifest['data']['placeholder'] and manifest['primary_submission']=='submission.csv'
print('PASS M08 compact multi-view end-to-end smoke check')
