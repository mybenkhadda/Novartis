"""Execute M03 on synthetic schema data; outputs are not research results."""
import json
import os
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
fixture_script = (root / 'scripts/smoke_eda.py').read_text()
fixture_only = fixture_script.split('from IPython.display import display\n')[0]
assert "os.environ['NOVARTIS_DATA_DIR']" in fixture_only
exec(compile(fixture_only, 'synthetic_fixture', 'exec'), {'__name__': '__main__'})

os.environ['NOVARTIS_M03_SMOKE'] = '1'
path = root / 'notebooks' / 'NOVARTIS_M03_ADVANCED_SURVIVAL_EDA_MASTER.ipynb'
notebook = json.loads(path.read_text())
scope = {'__name__': '__main__'}
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        exec(compile(source, f'M03 cell {i+1}', 'exec'), scope)

assert len(scope['Xa']) == 80
assert scope['catalog']['usable'].any()
assert not scope['screen'].empty
assert scope['screen']['mean_c'].between(0, 1).all()
assert set(scope['panel_results']['panel']) == set(scope['PANELS'])
assert scope['panel_results']['c_index'].between(0, 1).all()
assert pd.isna(scope['Xa'].loc[scope['train'].index[-1], 'ECOG_ECOG_risk_delta_last'])
print('PASS M03 synthetic execution:', scope['Xa'].shape, 'panel rows:', len(scope['panel_results']))
