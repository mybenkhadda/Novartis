"""Execute M05 on synthetic schema data; outputs are not research results."""
import json
import os
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
fixture_script = (root / 'scripts/smoke_eda.py').read_text()
fixture_only = fixture_script.split('from IPython.display import display\n')[0]
assert "os.environ['NOVARTIS_DATA_DIR']" in fixture_only
exec(compile(fixture_only, 'synthetic_fixture', 'exec'), {'__name__': '__main__'})

os.environ['NOVARTIS_M05_SMOKE'] = '1'
path = root / 'notebooks' / 'NOVARTIS_M05_LOCKED_CONFIRMATORY_ENSEMBLE_MASTER.ipynb'
notebook = json.loads(path.read_text())
scope = {'__name__': '__main__'}
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        exec(compile(source, f'M05 cell {i+1}', 'exec'), scope)

assert len(scope['X4']) == 80
assert set(scope['rec_repeat']['candidate']) == set(scope['RECENCY_VIEWS'])
assert set(scope['state_repeat']['candidate']) == set(scope['CONFIRM_STATE_VIEWS'])
assert set(scope['model_repeat']['candidate']) == set(scope['MODEL_CONFIGS'])
assert set(scope['blend_repeat']['candidate']) == set(scope['BLENDS'])
assert scope['rec_repeat']['pooled_c'].between(0, 1).all()
assert scope['state_repeat']['pooled_c'].between(0, 1).all()
assert scope['model_repeat']['pooled_c'].between(0, 1).all()
assert np.isfinite(scope['final_risk']).all()
assert not scope['bootstrap_summary'].empty
assert not scope['slices_df'].empty
assert not scope['stress_summary'].empty
assert scope['decision']['feature_count'] == len(scope['SELECTED_COLUMNS'])
print('PASS M05 synthetic execution:', scope['decision'])
