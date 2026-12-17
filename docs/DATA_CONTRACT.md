# Data and evaluation contract

## Target

The labeled registry consists of 1,146 patients with `PROGRESS` (documented progression event indicator) and `PROGRESSDAY` (event or right-censor day). Every subject belongs to the Day-99 landmark risk set (`PROGRESSDAY > 99`). Features must be known no later than Day 99. The submission is a finite numeric **risk score** (larger means shorter subsequent progression-free observation), not a probability. Score = half trial C-index plus half registry C-index, using `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` within each study.

The downloaded `test.csv` has six **synthetic schema placeholders**. Kaggle substitutes a larger hidden cohort in the scoring rerun. Never hardcode test length, IDs, or trial feature prevalence. All training labels are registry (`STUDYTYPE=2`), so no local trial concordance is measurable.

## Inputs

`train.csv`, `test.csv` and `sample_submission.csv`; matching `train/` and `test/` subdirectories hold `VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR` CSV files. Join on `USUBJID`; never use that deterministic identifier as a predictor. All feature day values are at most 99. One patient may have zero or multiple table rows.

## Ambiguities and safeguards

- `PROGRESSDAY` must never enter the feature matrix. Do not treat a censored duration as an event time or derive future outcomes from it.
- A prior-therapy row may have an unknown `PTMEDSTARTDAY`; retain the regimen and report dated coverage separately from record coverage. Missing `PTMEDENDDAY`, `PTMEDBRESP`, or `PTMEDREAS` can reflect masking when regimen end exceeds Day 99. Missing is not a negative response.
- A blank coded SAE vector with a positive `SAECOUNT` can result from pruned rare MedDRA terms. Preserve total counts and distinguish uncoded positives from zeros.
- Study-specific alias columns can be all zero in the registry and active in the trial; their trial effect cannot be learned from the labeled set. `QRSINTERV`/`PRINTERV` are absent in trial ECG.
- For `HISTGRAD`, 99 means unknown; for `SURGERYRESIDIS`, 98/99 do not mean absence of residual disease.
- The score uses within-study ranks. Study type by itself cannot teach a model how to order previously unlabeled trial subjects.
- Sparse-code meaning is masked. Do not infer an anatomical site, organ system, or drug identity from an index that has no supplied map.
- Visit count and missingness can predict outcomes while reflecting source-specific care pathways. Report availability-only CV and ablate recording features.

## Notebook expectations

The EDA notebook should execute without network access once the data and dependencies are attached, avoid exporting patient-level identifiers, report descriptive results with denominators and censoring, and label associations as noncausal. Subsequent model notebooks should use the same patient-level splits for paired comparisons and generate a valid `/kaggle/working/submission.csv` from the dynamic test input.
