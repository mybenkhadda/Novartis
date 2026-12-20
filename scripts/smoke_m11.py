"""Execute M11 end to end against a synthetic multi-route schema."""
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

train=pd.read_csv(root/"train.csv",dtype={"USUBJID":"string"}); rng=np.random.default_rng(11011)
train["ETHNIC"]=rng.choice([1,2,3,97,98],len(train)); train["THERAPY5"]=0; train.to_csv(root/"train.csv",index=False)
no_prior=set(train.USUBJID.iloc[16:36]); missing_ecog=set(train.USUBJID.iloc[36:43])
prior=pd.read_csv(root/"train"/"PriorMED.csv",dtype={"USUBJID":"string"}); prior=prior.loc[~prior.USUBJID.isin(no_prior)]; prior.to_csv(root/"train"/"PriorMED.csv",index=False)
ecog=pd.read_csv(root/"train"/"ECOG.csv",dtype={"USUBJID":"string"}); ecog=ecog.loc[~ecog.USUBJID.isin(missing_ecog)]; ecog.to_csv(root/"train"/"ECOG.csv",index=False)

source=train.USUBJID.head(6).tolist(); target=[f"{111000+i:016x}" for i in range(6)]; mapping=dict(zip(source,target))
test=train.head(6).drop(columns=["PROGRESS","PROGRESSDAY"]).copy(); test.USUBJID=test.USUBJID.map(mapping); test.STUDYTYPE=[1,1,1,2,2,2]; test.THERAPY5=[1,1,1,0,0,0]; test.to_csv(root/"test.csv",index=False)
for name in scope["data"]:
    frame=pd.read_csv(root/"train"/f"{name}.csv",dtype={"USUBJID":"string"}); frame=frame.loc[frame.USUBJID.isin(source)].copy(); frame.USUBJID=frame.USUBJID.map(mapping)
    if name=="ECG":
        for col in ["QRSINTERV","PRINTERV"]:
            if col in frame:frame.loc[frame.USUBJID.isin(target[:3]),col]=np.nan
    frame.to_csv(root/"test"/f"{name}.csv",index=False)
pd.DataFrame({"USUBJID":list(reversed(target)),"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)

os.environ["NOVARTIS_DATA_DIR"]=str(root); os.environ["NOVARTIS_OUTPUT_DIR"]=str(root/"m11_outputs")
os.environ["NOVARTIS_M11_SMOKE"]="1"; os.environ["NOVARTIS_M11_RESUME"]="0"; os.environ["NOVARTIS_M11_FORCE_FEATURES"]="1"; os.environ["NOVARTIS_M11_FORCE_MODELS"]="1"
nb=json.loads((repo/"notebooks"/"NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb").read_text()); runtime={"__name__":"__main__"}
for number,cell in enumerate(nb["cells"],1):
    if cell["cell_type"]=="code":exec(compile("".join(cell["source"]),f"M11 cell {number}","exec"),runtime)

assert len(runtime["train"])==80 and len(runtime["test"])==6 and runtime["PLACEHOLDER"]
assert {"complete","no_prior","missing_ecog"}.issubset(set(runtime["availability_train"].route))
assert {"M081_anchor","PAIRWISE","FROZEN_M10","FROZEN_M101"}.issubset(runtime["BASE_MODELS"])
assert runtime["locked"]["repeats"].pooled_c.between(0,1).all()
assert runtime["manifest"]["promote_trial"] is False and runtime["domain_report"]["status"]=="skipped_placeholder"
assert np.isfinite(runtime["final_test"]).all()
out=root/"m11_outputs"
for name in ["submission.csv","submission_m11_A_m06.csv","submission_m11_B_m081.csv","submission_m11_C_registry.csv",
             "submission_m11_D_trial15.csv","submission_m11_E_trial30.csv","M11_MANIFEST.json","m11_development_diversity.csv",
             "m11_selection_ensembles.csv","m11_locked_ensembles.csv","m11_stress_slices.csv","m11_pair_gain_matrix.csv"]:
    assert (out/name).is_file(),name
saved=json.loads((out/"M11_MANIFEST.json").read_text()); assert saved["placeholder_test"] and len(saved["run_signature"])==64
print("PASS M11 domain-robust survival rank ensemble smoke check")
