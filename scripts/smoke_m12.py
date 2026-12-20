"""Execute M12 end to end against a synthetic multi-route schema."""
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

train=pd.read_csv(root/"train.csv",dtype={"USUBJID":"string"}); rng=np.random.default_rng(12013)
train["ETHNIC"]=rng.choice([1,2,3,97,98],len(train)); train["THERAPY5"]=0; train.to_csv(root/"train.csv",index=False)
no_prior=set(train.USUBJID.iloc[16:36]); missing_ecog=set(train.USUBJID.iloc[36:43])
prior=pd.read_csv(root/"train"/"PriorMED.csv",dtype={"USUBJID":"string"}); prior=prior.loc[~prior.USUBJID.isin(no_prior)]; prior.to_csv(root/"train"/"PriorMED.csv",index=False)
ecog=pd.read_csv(root/"train"/"ECOG.csv",dtype={"USUBJID":"string"}); ecog=ecog.loc[~ecog.USUBJID.isin(missing_ecog)]; ecog.to_csv(root/"train"/"ECOG.csv",index=False)

source=train.USUBJID.head(6).tolist(); target=[f"{121000+i:016x}" for i in range(6)]; mapping=dict(zip(source,target))
test=train.head(6).drop(columns=["PROGRESS","PROGRESSDAY"]).copy(); test.USUBJID=test.USUBJID.map(mapping); test.STUDYTYPE=[1,1,1,2,2,2]; test.THERAPY5=[1,1,1,0,0,0]; test.to_csv(root/"test.csv",index=False)
for name in scope["data"]:
    frame=pd.read_csv(root/"train"/f"{name}.csv",dtype={"USUBJID":"string"}); frame=frame.loc[frame.USUBJID.isin(source)].copy(); frame.USUBJID=frame.USUBJID.map(mapping)
    if name=="ECG":
        for col in ["QRSINTERV","PRINTERV"]:
            if col in frame:frame.loc[frame.USUBJID.isin(target[:3]),col]=np.nan
    frame.to_csv(root/"test"/f"{name}.csv",index=False)
pd.DataFrame({"USUBJID":list(reversed(target)),"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)

os.environ["NOVARTIS_DATA_DIR"]=str(root); os.environ["NOVARTIS_OUTPUT_DIR"]=str(root/"m12_outputs")
os.environ["NOVARTIS_M12_SMOKE"]="1"; os.environ["NOVARTIS_M12_RESUME"]="0"; os.environ["NOVARTIS_M12_FORCE_FEATURES"]="1"; os.environ["NOVARTIS_M12_FORCE_MODELS"]="1"
nb=json.loads((repo/"notebooks"/"NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb").read_text()); runtime={"__name__":"__main__"}
for number,cell in enumerate(nb["cells"],1):
    if cell["cell_type"]=="code":exec(compile("".join(cell["source"]),f"M12 cell {number}","exec"),runtime)

assert len(runtime["train"])==80 and len(runtime["test"])==6 and runtime["PLACEHOLDER"]
assert {"complete","no_prior","missing_ecog"}.issubset(set(runtime["availability_train"].route))
assert runtime["hidden_report"]["status"]=="skipped_placeholder" and not runtime["TRANSPORT_PASS"]
assert not set(runtime["unlearnable"]).intersection(runtime["TRIAL_INVARIANT_COLS"])
assert len(runtime["pseudo_results"])>0 and {"cox","cat","blend"}.issuperset({runtime["SELECTED_RECIPE"]})
assert np.isfinite(runtime["final_test"]).all() and runtime["manifest"]["promote_registry"] is False
out=root/"m12_outputs"
for name in ["submission.csv","submission_m12_A_control.csv","submission_m12_B_registry.csv","submission_m12_C_trial15.csv",
             "submission_m12_D_combined.csv","submission_m12_E_trial30.csv","M12_MANIFEST.json","m12_pseudo_domains.csv",
             "m12_pseudo_results.csv","m12_recipe_summary.csv","m12_pseudo_balance.csv","m12_balance_summary.csv"]:
    assert (out/name).is_file(),name
saved=json.loads((out/"M12_MANIFEST.json").read_text()); assert saved["placeholder_test"] and len(saved["run_signature"])==64
print("PASS M12 trial transport and submission decision smoke check")
