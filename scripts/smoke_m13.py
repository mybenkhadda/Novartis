"""Execute M13 end to end against a synthetic multi-route schema."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd


repo=Path(__file__).resolve().parents[1]
fixture=(repo/"scripts"/"smoke_eda.py").read_text().split("from IPython.display import display\n")[0]
scope={"__name__":"__main__"}; exec(compile(fixture,"fixture","exec"),scope)
root=scope["root"]; (root/"test").mkdir()

train=pd.read_csv(root/"train.csv",dtype={"USUBJID":"string"}); rng=np.random.default_rng(13013)
train["ETHNIC"]=rng.choice([1,2,3,97,98],len(train)); train["THERAPY5"]=0; train.to_csv(root/"train.csv",index=False)
no_prior=set(train.USUBJID.iloc[16:36]); missing_ecog=set(train.USUBJID.iloc[36:43])
prior=pd.read_csv(root/"train"/"PriorMED.csv",dtype={"USUBJID":"string"}); prior=prior.loc[~prior.USUBJID.isin(no_prior)]; prior.to_csv(root/"train"/"PriorMED.csv",index=False)
ecog=pd.read_csv(root/"train"/"ECOG.csv",dtype={"USUBJID":"string"}); ecog=ecog.loc[~ecog.USUBJID.isin(missing_ecog)]; ecog.to_csv(root/"train"/"ECOG.csv",index=False)

source=train.USUBJID.head(6).tolist(); target=[f"{131000+i:016x}" for i in range(6)]; mapping=dict(zip(source,target))
test=train.head(6).drop(columns=["PROGRESS","PROGRESSDAY"]).copy(); test.USUBJID=test.USUBJID.map(mapping)
test.STUDYTYPE=[1,1,1,2,2,2]; test.THERAPY5=[1,1,1,0,0,0]; test.to_csv(root/"test.csv",index=False)
for name in scope["data"]:
    frame=pd.read_csv(root/"train"/f"{name}.csv",dtype={"USUBJID":"string"}); frame=frame.loc[frame.USUBJID.isin(source)].copy(); frame.USUBJID=frame.USUBJID.map(mapping)
    if name=="ECG":
        for col in ["QRSINTERV","PRINTERV"]:
            if col in frame: frame.loc[frame.USUBJID.isin(target[:3]),col]=np.nan
    frame.to_csv(root/"test"/f"{name}.csv",index=False)
pd.DataFrame({"USUBJID":list(reversed(target)),"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)

os.environ["NOVARTIS_DATA_DIR"]=str(root); os.environ["NOVARTIS_OUTPUT_DIR"]=str(root/"m13_outputs")
os.environ["NOVARTIS_M13_SMOKE"]="1"; os.environ["NOVARTIS_M13_RESUME"]="0"
os.environ["NOVARTIS_M13_FORCE_FEATURES"]="1"; os.environ["NOVARTIS_M13_FORCE_MODELS"]="1"
nb=json.loads((repo/"notebooks"/"NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb").read_text())
runtime={"__name__":"__main__"}
for number,cell in enumerate(nb["cells"],1):
    if cell["cell_type"]=="code": exec(compile("".join(cell["source"]),f"M13 cell {number}","exec"),runtime)

assert len(runtime["train"])==80 and len(runtime["test"])==6 and runtime["PLACEHOLDER"]
assert {"complete","no_prior","missing_ecog"}.issubset(set(runtime["availability_train"].route))
assert set(runtime["MODEL_NAMES"]).issubset(runtime["library"]["oof"])
assert len(runtime["diversity"])==len(runtime["MODEL_NAMES"])
assert 1<=len(runtime["FINAL_WEIGHTS"])<=3 and abs(sum(runtime["FINAL_WEIGHTS"].values())-1)<1e-8
assert not runtime["REGISTRY_PASS"] and not runtime["TRIAL_PASS"]
assert runtime["hidden_report"]["status"]=="skipped_placeholder"
assert np.isfinite(runtime["final_test"]).all() and runtime["primary_name"]=="A_M081_plus_M06"
if len(runtime["transport_results"]):
    assert runtime["transport_results"].weight_min.min()>=.2-1e-7
    assert runtime["transport_results"].weight_max.max()<=5+1e-7

out=root/"m13_outputs"
for name in ["submission.csv","submission_m13_A_control.csv","submission_m13_B_registry.csv",
             "submission_m13_C_full.csv","submission_m13_D_conservative.csv","M13_MANIFEST.json",
             "m13_library_folds.csv","m13_library_repeats.csv","m13_diversity.csv",
             "m13_nested_results.csv","m13_fold_deltas.csv","m13_transport_results.csv"]:
    assert (out/name).is_file(),name
saved=json.loads((out/"M13_MANIFEST.json").read_text())
assert saved["placeholder_test"] and len(saved["run_signature"])==64
print("PASS M13 nested OOF survival ensemble smoke check")
