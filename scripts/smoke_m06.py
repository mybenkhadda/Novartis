"""Execute M06 against train plus a synthetic six-patient hidden-test schema."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

repo = Path(__file__).resolve().parents[1]
fixture_script = (repo / 'scripts/smoke_eda.py').read_text()
fixture_only = fixture_script.split('from IPython.display import display\n')[0]
fixture_scope = {'__name__': '__main__'}
exec(compile(fixture_only, 'synthetic_fixture', 'exec'), fixture_scope)

root = fixture_scope['root']
(root / 'test').mkdir()
train = pd.read_csv(root / 'train.csv', dtype={'USUBJID': 'string'})
train['THERAPY5'] = 0  # all-zero train alias that becomes active in trial test rows
train.to_csv(root / 'train.csv', index=False)

source_ids = train.USUBJID.head(6).tolist()
test_ids = [f'{10000 + i:016x}' for i in range(6)]
mapping = dict(zip(source_ids, test_ids))
test = train.head(6).drop(columns=['PROGRESS', 'PROGRESSDAY']).copy()
test['USUBJID'] = test.USUBJID.map(mapping)
test['STUDYTYPE'] = [1, 1, 1, 2, 2, 2]
test['THERAPY5'] = [1, 1, 1, 0, 0, 0]
test.to_csv(root / 'test.csv', index=False)

for name in fixture_scope['data']:
    frame = pd.read_csv(root / 'train' / f'{name}.csv', dtype={'USUBJID': 'string'})
    frame = frame.loc[frame.USUBJID.isin(source_ids)].copy()
    frame['USUBJID'] = frame.USUBJID.map(mapping)
    if name == 'ECG':
        trial_ids = set(test_ids[:3])
        for col in ['QRSINTERV', 'PRINTERV']:
            if col in frame:
                frame.loc[frame.USUBJID.isin(trial_ids), col] = np.nan
    frame.to_csv(root / 'test' / f'{name}.csv', index=False)

pd.DataFrame({'USUBJID': list(reversed(test_ids)), 'prediction': 0.0}).to_csv(
    root / 'sample_submission.csv', index=False
)

os.environ['NOVARTIS_DATA_DIR'] = str(root)
os.environ['NOVARTIS_OUTPUT_DIR'] = str(root / 'm06_outputs')
os.environ['NOVARTIS_M06_SMOKE'] = '1'

path = repo / 'notebooks' / 'NOVARTIS_M06_TRANSPORT_SUBMISSION_MASTER.ipynb'
notebook = json.loads(path.read_text())
scope = {'__name__': '__main__'}
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        exec(compile(source, f'M06 cell {i+1}', 'exec'), scope)

assert len(scope['train']) == 80 and len(scope['test']) == 6
assert scope['PLACEHOLDER'] is True
assert len(scope['PRIMARY_COLUMNS']) > 20
assert set(scope['test_study']) == {1, 2}
assert set(scope['repeat_scores'].candidate) == {'cox', 'aft', 'transport', 'dropout', 'blend'}
assert scope['repeat_scores'].pooled_c.between(0, 1).all()
assert all(np.isfinite(v).all() for v in scope['test_risk'].values())
assert len(scope['shift']) == len(scope['PRIMARY_COLUMNS']) * 2

out = root / 'm06_outputs'
for filename in ['submission.csv', 'submission_cox.csv', 'submission_transport.csv',
                 'submission_dropout_experimental.csv', 'M06_MANIFEST.json']:
    assert (out / filename).is_file(), filename
for filename in ['submission.csv', 'submission_cox.csv', 'submission_transport.csv',
                 'submission_dropout_experimental.csv']:
    submission = pd.read_csv(out / filename, dtype={'USUBJID': 'string'})
    assert list(submission.columns) == ['USUBJID', 'prediction']
    assert set(submission.USUBJID) == set(test_ids)
    assert submission.USUBJID.is_unique and np.isfinite(submission.prediction).all()

manifest = json.loads((out / 'M06_MANIFEST.json').read_text())
assert manifest['data']['synthetic_placeholder'] is True
assert manifest['primary_submission'] == 'submission.csv'
print('PASS M06 synthetic train/test execution:', manifest['untouched_cv'])
