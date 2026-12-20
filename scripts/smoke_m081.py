"""Execute M08.1 end to end against the repository's synthetic competition schema."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd


repo = Path(__file__).resolve().parents[1]
fixture = (repo / "scripts" / "smoke_eda.py").read_text().split("from IPython.display import display\n")[0]
scope = {"__name__": "__main__"}
exec(compile(fixture, "fixture", "exec"), scope)
root = scope["root"]
(root / "test").mkdir()

train = pd.read_csv(root / "train.csv", dtype={"USUBJID": "string"})
rng = np.random.default_rng(81)
train["ETHNIC"] = rng.choice([1, 2, 3, 97, 98], len(train))
train["THERAPY5"] = 0
train.to_csv(root / "train.csv", index=False)

source = train.USUBJID.head(6).tolist()
target = [f"{81000+i:016x}" for i in range(6)]
mapping = dict(zip(source, target))
test = train.head(6).drop(columns=["PROGRESS", "PROGRESSDAY"]).copy()
test.USUBJID = test.USUBJID.map(mapping)
test.STUDYTYPE = [1, 1, 1, 2, 2, 2]
test.THERAPY5 = [1, 1, 1, 0, 0, 0]
test.to_csv(root / "test.csv", index=False)

for name in scope["data"]:
    frame = pd.read_csv(root / "train" / f"{name}.csv", dtype={"USUBJID": "string"})
    frame = frame.loc[frame.USUBJID.isin(source)].copy()
    frame.USUBJID = frame.USUBJID.map(mapping)
    if name == "ECG":
        for col in ["QRSINTERV", "PRINTERV"]:
            if col in frame:
                frame.loc[frame.USUBJID.isin(target[:3]), col] = np.nan
    frame.to_csv(root / "test" / f"{name}.csv", index=False)

pd.DataFrame({"USUBJID": list(reversed(target)), "prediction": 0.0}).to_csv(root / "sample_submission.csv", index=False)
os.environ["NOVARTIS_DATA_DIR"] = str(root)
os.environ["NOVARTIS_OUTPUT_DIR"] = str(root / "m081_outputs")
os.environ["NOVARTIS_M081_SMOKE"] = "1"
os.environ["NOVARTIS_M081_RESUME"] = "0"
os.environ["NOVARTIS_M081_FORCE_FEATURES"] = "1"
os.environ["NOVARTIS_M081_FORCE_MODELS"] = "1"

path = repo / "notebooks" / "NOVARTIS_M081_DOMAIN_AWARE_RESIDUAL_SURVIVAL_MASTER.ipynb"
nb = json.loads(path.read_text())
runtime = {"__name__": "__main__"}
for number, cell in enumerate(nb["cells"], 1):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"M08.1 cell {number}", "exec"), runtime)

assert len(runtime["train"]) == 80 and len(runtime["test"]) == 6
assert runtime["PLACEHOLDER"]
assert len(runtime["M06_COLUMNS"]) > 20
assert len(runtime["COMPLETE_COLS"]) > 10
assert set(runtime["availability_train"].route.unique()) <= {"complete", "missing_ecog", "no_prior", "sparse"}
assert runtime["locked"]["repeats"].pooled_c.between(0, 1).all()
assert runtime["pair_summary"].net_gain.notna().all()
assert runtime["PROMOTE_TRIAL"] is False
assert np.isfinite(runtime["primary_risk"]).all()

out = root / "m081_outputs"
for name in [
    "submission.csv",
    "submission_m081_A_M06.csv",
    "submission_m081_B_registry.csv",
    "submission_m081_C_trial_experimental.csv",
    "submission_m081_D_registry_runner_up.csv",
    "M081_MANIFEST.json",
    "m081_locked_folds.csv",
    "m081_pair_summary.csv",
    "m081_transport_shift.csv",
]:
    assert (out / name).is_file(), name

manifest = json.loads((out / "M081_MANIFEST.json").read_text())
assert manifest["data"]["placeholder"]
assert manifest["promotion"]["trial"] is False
assert manifest["promotion"]["primary_submission"] in {"A_M06", "B_registry"}
assert len(manifest["fingerprints"]["run"]) == 64
print("PASS M08.1 domain-aware residual survival end-to-end smoke check")
