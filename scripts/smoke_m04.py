"""Execute M04 on synthetic schema data; outputs are not research results."""
import json
import os
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
fixture_script = (root / 'scripts/smoke_eda.py').read_text()
fixture_only = fixture_script.split('from IPython.display import display\n')[0]
assert "os.environ['NOVARTIS_DATA_DIR']" in fixture_only
exec(compile(fixture_only, 'synthetic_fixture', 'exec'), {'__name__': '__main__'})

os.environ['NOVARTIS_M04_SMOKE'] = '1'
path = root / 'notebooks' / 'NOVARTIS_M04_COMPACT_SURVIVAL_ARCHITECTURE_MASTER.ipynb'
notebook = json.loads(path.read_text())
scope = {'__name__': '__main__'}
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        exec(compile(source, f'M04 cell {i+1}', 'exec'), scope)

assert len(scope['X4']) == 80
assert set(scope['panel_repeat']['view']) == set(scope['VIEWS'])
assert set(scope['model_repeat']['model']) == set(scope['MODELS'])
assert scope['panel_repeat']['pooled_c'].between(0, 1).all()
assert scope['model_repeat']['pooled_c'].between(0, 1).all()
assert np.isfinite(scope['best_risk']).all()
assert not scope['blend_results'].empty
assert not scope['stress'].empty
print('PASS M04 synthetic execution:',scope['SELECTED_VIEW'],scope['BEST_MODEL'])
