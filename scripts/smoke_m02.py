"""Run M02 on synthetic patients, including missing prior-treatment dates."""
import json
import os
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
fixture_script = (root/'scripts/smoke_eda.py').read_text()
fixture_only = fixture_script.split('from IPython.display import display\n')[0]
assert 'os.environ[\'NOVARTIS_DATA_DIR\']' in fixture_only
exec(compile(fixture_only,'synthetic_fixture','exec'),{'__name__':'__main__'})
os.environ['NOVARTIS_M02_SMOKE']='1'
notebook = json.loads((root/'notebooks/NOVARTIS_M02_RISK_UPDATE_MASTER.ipynb').read_text())
scope={'__name__':'__main__'}
for i,cell in enumerate(notebook['cells']):
    if cell['cell_type']=='code':
        src=''.join(cell['source'])
        exec(compile(src,f'M02 cell {i+1}','exec'),scope)
assert scope['X']['ECOG_ECOG_delta'].notna().sum() > 0
assert pd.isna(scope['X'].loc[scope['train'].index[-1],'ECOG_ECOG_delta'])
assert set(scope['results']['model'])=={'cox','forest'}
assert scope['results']['c_index'].between(0,1).all()
print('PASS M02 synthetic execution; model rows:',len(scope['results']))
