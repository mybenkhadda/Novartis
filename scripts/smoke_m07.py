"""Execute M07 against synthetic train and six-patient test data."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

repo = Path(__file__).resolve().parents[1]
fixture_script = (repo / 'scripts/smoke_eda.py').read_text()
fixture_only = fixture_script.split('from IPython.display import display\n')[0]
scope = {'__name__': '__main__'}
exec(compile(fixture_only, 'synthetic_fixture', 'exec'), scope)

root = scope['root']
(root / 'test').mkdir()
train = pd.read_csv(root / 'train.csv', dtype={'USUBJID': 'string'})
train['THERAPY5'] = 0
train.to_csv(root / 'train.csv', index=False)

source_ids = train.USUBJID.head(6).tolist()
test_ids = [f'{70000 + i:016x}' for i in range(6)]
mapping = dict(zip(source_ids, test_ids))
test = train.head(6).drop(columns=['PROGRESS', 'PROGRESSDAY']).copy()
test['USUBJID'] = test.USUBJID.map(mapping)
test['STUDYTYPE'] = [1, 1, 1, 2, 2, 2]
test['THERAPY5'] = [1, 1, 1, 0, 0, 0]
test.to_csv(root / 'test.csv', index=False)

for name in scope['data']:
    frame = pd.read_csv(root / 'train' / f'{name}.csv', dtype={'USUBJID': 'string'})
    frame = frame.loc[frame.USUBJID.isin(source_ids)].copy()
    frame['USUBJID'] = frame.USUBJID.map(mapping)
    if name == 'ECG':
        for col in ['QRSINTERV', 'PRINTERV']:
            if col in frame:
                frame.loc[frame.USUBJID.isin(test_ids[:3]), col] = np.nan
    frame.to_csv(root / 'test' / f'{name}.csv', index=False)

pd.DataFrame({'USUBJID': list(reversed(test_ids)), 'prediction': 0.0}).to_csv(
    root / 'sample_submission.csv', index=False
)

os.environ['NOVARTIS_DATA_DIR'] = str(root)
os.environ['NOVARTIS_OUTPUT_DIR'] = str(root / 'm07_outputs')
os.environ['NOVARTIS_M07_SMOKE'] = '1'

path = repo / 'notebooks' / 'NOVARTIS_M07_EVIDENCE_GUIDED_RANKING_MASTER.ipynb'
notebook = json.loads(path.read_text())
runtime = {'__name__': '__main__'}
for number, cell in enumerate(notebook['cells'], 1):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        exec(compile(source, f'M07 cell {number}', 'exec'), runtime)

assert len(runtime['train']) == 80 and len(runtime['test']) == 6
assert runtime['PLACEHOLDER'] is True
assert len(runtime['FULL_COLUMNS']) > 20 and len(runtime['COMMON_COLUMNS']) > 10
assert set(runtime['MODEL_SPECS']) == {
    'cox_full', 'cat_full', 'pair_full', 'cox_common', 'cat_common', 'pair_common'
}
assert runtime['repeat_scores'].c_index.between(0, 1).all()
assert runtime['residual'].pair_error.dropna().between(0, 1).all()
assert np.isfinite(runtime['risk_a']).all()
assert np.isfinite(runtime['risk_b']).all()
assert np.isfinite(runtime['risk_c']).all()

out = root / 'm07_outputs'
expected = [
    'submission.csv', 'submission_m07_A_safe.csv',
    'submission_m07_B_trial_ensemble.csv', 'submission_m07_C_full.csv',
    'M07_MANIFEST.json', 'm07_fold_scores.csv',
    'm07_patient_residual_diagnostics.csv', 'm07_transport_shift.csv'
]
for filename in expected:
    assert (out / filename).is_file(), filename
for filename in [x for x in expected if x.startswith('submission')]:
    frame = pd.read_csv(out / filename, dtype={'USUBJID': 'string'})
    assert list(frame) == ['USUBJID', 'prediction']
    assert set(frame.USUBJID) == set(test_ids)
    assert frame.USUBJID.is_unique and np.isfinite(frame.prediction).all()

manifest = json.loads((out / 'M07_MANIFEST.json').read_text())
assert manifest['data']['placeholder'] is True
assert manifest['primary_submission'] == 'submission.csv'
print('PASS M07 synthetic end-to-end execution')
