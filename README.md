# Novartis — Breast Cancer Progression Prediction

Research workspace for the [Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer). We rank documented progression risk after Day 99 using only baseline and first-99-day records. The competition evaluates Harrell's C-index separately for observational and interventional patients, with equal weight. Labeled training data cover the observational registry only.

## First milestone

Open [`notebooks/NOVARTIS_M01_DAY99_EDA_MASTER.ipynb`](notebooks/NOVARTIS_M01_DAY99_EDA_MASTER.ipynb). It validates the Day-99 data contract, examines progression and censoring, audits recording patterns and masked codes, builds patient-level clinical/longitudinal features, draws descriptive survival curves, and compares feature families by held-out registry concordance. It is an EDA notebook; it does not create a competition submission or claim a trial score.

## Run on Kaggle

1. Accept the competition rules and attach the competition dataset to a notebook.
2. Import or upload the master `.ipynb` as a Kaggle notebook and **Run All**. The notebook finds `/kaggle/input/competitions/novartis-breastcancer` or `/kaggle/input/novartis-breastcancer`. Set `NOVARTIS_DATA_DIR` before its configuration cell if Kaggle uses another location.
3. Read the concluding questions alongside the generated tables and plots. Notebook outputs are deliberately uncommitted. The downloaded six-patient test set is synthetic; do not report its feature frequencies as trial prevalence.

## Run on Colab

Open the notebook from GitHub using Colab's GitHub import. Mount Drive if the competition files are stored there:

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ['NOVARTIS_DATA_DIR'] = '/content/drive/MyDrive/Novartis/data'
```

Run that cell **before** the notebook's configuration cell. The directory must contain `train.csv` and `train/ECOG.csv` (and the other train tables). Do not publish the competition CSVs or patient-level outputs in this repository.

## Repository layout

```text
notebooks/NOVARTIS_M01_DAY99_EDA_MASTER.ipynb  # standalone Kaggle / Colab notebook
notebooks/NOVARTIS_M06_TRANSPORT_SUBMISSION_MASTER.ipynb  # frozen fold ensemble and submissions
notebooks/NOVARTIS_M07_EVIDENCE_GUIDED_RANKING_MASTER.ipynb  # evidence-guided Cox/CatBoost/pairwise master
notebooks/NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb  # compact gated restart with M06 reference
notebooks/NOVARTIS_M09_NEURAL_RESIDUAL_SURVIVAL_MASTER.ipynb  # locked neural residual falsification study
notebooks/NOVARTIS_M10_SIGNAL_DYNAMICS_SURVIVAL_MASTER.ipynb  # irregular signal dynamics and route calibration
notebooks/NOVARTIS_M101_SIGNAL_ATTRIBUTION_ROUTE_MASTER.ipynb  # signal attribution, eligibility and no-prior extension
notebooks/NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb  # robust rank ensemble and hidden-trial adaptation
notebooks/NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb  # pseudo-trial transport validation and paired submissions
notebooks/NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb # nested diverse survival library and sparse rank ensemble
notebooks/NOVARTIS_M131_LOCALIZED_DUAL_STRATUM_MASTER.ipynb       # sparse registry rescue and independent trial policy
docs/DATA_CONTRACT.md                           # target, tables, leakage and shift rules
requirements.txt                                # local notebook dependencies
.gitignore                                      # exclude competition data and notebook outputs
scripts/smoke_eda.py                            # synthetic-schema notebook execution check
scripts/smoke_m06.py                            # synthetic train/hidden-test submission check
scripts/smoke_m07.py                            # synthetic M07 model/residual/submission check
scripts/smoke_m08.py                            # staged M08 reference/panel/model/submission check
scripts/smoke_m10.py                           # signal dynamics/landmark/locked-submission check
scripts/smoke_m101.py                          # attribution/gating/no-prior/trial-stress check
scripts/smoke_m11.py                           # rank ensemble/reliability/domain-shift check
scripts/smoke_m12.py                           # pseudo-domain weighting/overlap/submission check
scripts/smoke_m13.py                           # nested ensemble/transport/submission check
scripts/smoke_m131.py                          # localized registry/trial decision check
.github/workflows/eda-smoke.yml                 # run check on GitHub Actions
.github/workflows/m06-smoke.yml                 # Python 3.11/3.13 M06 execution check
.github/workflows/m07-smoke.yml                 # Python 3.11/3.13 M07 execution check
.github/workflows/m08-smoke.yml                 # Python 3.11/3.13 M08 execution check
.github/workflows/m10-smoke.yml                # Python 3.11/3.13 M10 execution check
.github/workflows/m101-smoke.yml               # Python 3.11/3.13 M10.1 execution check
.github/workflows/m11-smoke.yml                # Python 3.11/3.13 M11 execution check
.github/workflows/m12-smoke.yml                # Python 3.11/3.13 M12 execution check
.github/workflows/m13-smoke.yml                # Python 3.11/3.13 M13 execution check
.github/workflows/m131-smoke.yml               # Python 3.11/3.13 M13.1 execution check
```

## Research sequence

| Milestone | Output |
| --- | --- |
| M01: outcome-led EDA | Data audit, survival plots, feature-family CV, recording-bias diagnostic. |
| M02: validated feature factory | Fold-safe feature selection, availability stress tests, reproducible patient-level feature matrix. |
| M03: advanced survival EDA | Censoring audit, longitudinal transitions, fold-safe signal screens, missingness, interactions, redundancy and repeated Coxnet feature panels. |
| M04: compact survival architecture | Hypothesis-led feature panels, Coxnet, boosted Cox/AFT, survival forest, rank blends, transport stress and failure slices. |
| M05: locked confirmation | New-seed recency/ECOG confirmation, fixed Cox/AFT blends, missingness-aware fallback heads, bootstrap uncertainty and transport stress. |
| M06: transport and submission | Untouched confirmation, fold ensembles, hidden-domain shift audit, block-dropout stress and four validated submission files. |
| M07: evidence-guided ranking | Full clinical feature store, Cox/CatBoost/PairLogit tournament, survival residuals, feature stability, transport-safe views and controlled submissions. |
| M08: compact multi-view restart | Exact M06 reference, gated compact panels, native categorical CatBoost Cox, untouched confirmation, resumable checkpoints and safe fallback submissions. |
| M09: neural residual falsification | Small DeepSurv, rank, temporal and denoising challengers with a locked rejection gate and conservative fallback. |
| M10: clinical signal dynamics | Day 0/30/60/99 information accumulation, irregular signal descriptors, route-centred corrections, constrained classical ensemble and new locked seeds. |
| M10.1: signal attribution and route extension | Compact physiology versus monitoring controls, eligibility gates, no-prior corrections, trial stress and new locked promotion seeds. |
| M11: domain-robust rank ensemble | Diverse survival objectives, development-only rank blending, continuous reliability, stress slices and conservative hidden-trial covariate adaptation. |
| M12: trial transport decision | Corrected density ratios, labeled pseudo-trial validation, balance/overlap gates and paired registry/trial submissions. |
| M13: nested survival ensemble | Diverse OOF model library, pair-error rescue, leave-one-seed-out sparse blending and corrected direct trial validation. |
| M13.1: localized dual stratum | Three-stage sparse-route rescue, paired trial policy validation and independent stratum promotion. |

Models and feature explanations here are predictive associations. No trial outcome labels are available for local validation, and no treatment-effect claims follow from these analyses.

The GitHub Actions check runs the notebook against synthetic records, including patients with no auxiliary-table rows. Synthetic outputs are only execution checks and must never be presented as competition results.

## M02 risk-update experiment

Open [`notebooks/NOVARTIS_M02_RISK_UPDATE_MASTER.ipynb`](notebooks/NOVARTIS_M02_RISK_UPDATE_MASTER.ipynb) with the same competition input. It fixes baseline-only trajectories, compares elastic-net Cox with a survival forest on identical patient folds, ablates ECOG, QoL, vitals, ECG and coded counts, and checks whole-domain missingness. It does not need the M01 notebook at runtime. For local installs use `requirements-m02.txt`. Set `NOVARTIS_M02_SMOKE=1` only for a quick synthetic execution check, not research results. The full notebook does not use this setting.

For interactive Kaggle/Colab Python 3.13, install compatible `scikit-learn 1.9.x` and `scikit-survival 0.28.x` before running M02. If `ImportError: cannot import name 'check_rich_support'` occurs, reinstall scikit-learn in a setup cell with `%pip install --no-cache-dir --force-reinstall --no-deps 'scikit-learn>=1.9,<1.10'`, then install the survival dependencies with `%pip install --no-cache-dir --upgrade 'scikit-survival>=0.28,<0.29' 'lifelines>=0.30'`. **Restart the Kaggle/Colab session/kernel** after installation, and run M02 from its first cell. This requires internet or attached wheels. The final scoring notebook must run offline.

## M03 advanced survival EDA

Open [`notebooks/NOVARTIS_M03_ADVANCED_SURVIVAL_EDA_MASTER.ipynb`](notebooks/NOVARTIS_M03_ADVANCED_SURVIVAL_EDA_MASTER.ipynb). It turns M02's findings into an evidence atlas: outcome and censoring diagnostics, coverage and visit timing, robust outlier checks, ECOG transition analysis, adverse-oriented longitudinal trajectories, fold-safe univariate and missingness screens, bootstrap stability, correlation clusters, nonlinear effect shapes, prespecified ECOG interactions, repeated held-out Coxnet feature panels, and a trial-transport checklist. It uses `requirements-m02.txt` and does not create a submission.

## M04 compact survival architecture

Open [`notebooks/NOVARTIS_M04_COMPACT_SURVIVAL_ARCHITECTURE_MASTER.ipynb`](notebooks/NOVARTIS_M04_COMPACT_SURVIVAL_ARCHITECTURE_MASTER.ipynb). M04 converts the M03 findings into a controlled model laboratory. It compares raw and nonlinear prior-recency blocks, compact ECOG state and time-aware transition features, SYSBP, QoL, ECG and fixed interactions. It then compares Coxnet, shallow XGBoost Cox/AFT and a conservative survival forest on the selected panel, evaluates leave-one-repeat-out rank blending, plots OOF risk separation, summarizes feature stability, masks whole feature blocks, reports failure slices and prints an automatic evidence ledger. It uses only registry labels and does not claim a trial score.

## M05 locked confirmatory ensemble

Open [`notebooks/NOVARTIS_M05_LOCKED_CONFIRMATORY_ENSEMBLE_MASTER.ipynb`](notebooks/NOVARTIS_M05_LOCKED_CONFIRMATORY_ENSEMBLE_MASTER.ipynb). M05 retests the strongest M04 hypotheses on five new repeated-CV seeds. It compares alternative prior-treatment recency encodings, compresses ECOG state and tests transition summaries one at a time, applies a one-standard-error parsimony rule, compares fixed Coxnet/AFT rank blends, and evaluates missingness-aware fallback heads. Promotion gates require a positive mean paired gain, wins in at least 60% of repeats, no negative repeat, and at least 75% paired-bootstrap probability of beating Cox before the final architecture changes. The notebook finishes with risk separation, failure slices, block-masking stress, coefficient stability, and a machine-readable decision record for M06. It does not inspect hidden outcomes or estimate clinical-trial performance.

## M06 transport-aware submission

Open [`notebooks/NOVARTIS_M06_TRANSPORT_SUBMISSION_MASTER.ipynb`](notebooks/NOVARTIS_M06_TRANSPORT_SUBMISSION_MASTER.ipynb). M06 freezes M05's 74-feature 75% Coxnet / 25% XGBoost-AFT rank blend and confirms it on three previously unused repeated-CV seeds. It builds patient features independently for train and test, excludes unlearnable trial aliases and trial-structural ECG fields, audits coverage/PSI/KS/range shift by `STUDYTYPE`, and averages fold-specific test percentile ranks within each study stratum. It also evaluates a simpler `ECOG_ever_worsen` transport model and a prespecified training-time prior/ECOG block-dropout diagnostic. The notebook writes and rereads `submission.csv`, Cox-only, transport, and experimental-dropout alternatives plus a JSON manifest and CSV diagnostics. The six downloaded test patients trigger a placeholder guard and are never treated as population evidence.

## M07 evidence-guided ranking master

Open [`notebooks/NOVARTIS_M07_EVIDENCE_GUIDED_RANKING_MASTER.ipynb`](notebooks/NOVARTIS_M07_EVIDENCE_GUIDED_RANKING_MASTER.ipynb). M07 expands the feature representation without inventing meanings for masked codes: disease burden, prior-treatment tempo, persistent ECOG/QoL decline, weight and vital trajectories, masked-family composition and structural missingness. It compares elastic-net Cox, shallow CatBoost Cox and exact permissible-pair CatBoost on repeated folds, selects rank-blend weights leave-one-repeat-out, and separates the full registry view from a common-support trial-safe view. Its residual analysis reports per-patient discordant-pair burden, model disagreement, failure slices and feature-stability evidence. It writes controlled A/B/C submissions plus a full evidence manifest. Use `requirements-m07.txt`; set `NOVARTIS_M07_FAST=1` for a development run or leave it unset for the full experiment.

## M08 compact multi-view survival master

Open [`notebooks/NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb`](notebooks/NOVARTIS_M08_COMPACT_MULTIVIEW_SURVIVAL_MASTER.ipynb). M08 is the gated restart prompted by M07's finding that prior-treatment tempo helped while broad trajectories hurt. It reconstructs the exact 74-feature M06 reference, screens baseline/tempo/ECOG and QoL/vital/coded additions only on development seeds, locks a compact panel, tunes Cox and native-categorical CatBoost Cox, optionally retests equal versus balanced PairLogit, and then opens untouched confirmation seeds. A bootstrap and paired-fold gate automatically retains M06 when the new ensemble is weaker. Every expensive stage is checkpointed, and the notebook finishes with feature stability, discordant-pair residuals, dynamic discrimination, transport diagnostics and controlled A/B/C submissions. Use `requirements-m08.txt`; set `NOVARTIS_M08_FAST=1` for a quick development pass.

## M09 neural residual survival master

Open [`notebooks/NOVARTIS_M09_NEURAL_RESIDUAL_SURVIVAL_MASTER.ipynb`](notebooks/NOVARTIS_M09_NEURAL_RESIDUAL_SURVIVAL_MASTER.ipynb). M09 treats deep learning as a falsifiable residual experiment rather than a presumed upgrade. It compares static DeepSurv, a permissible-pair loss, a visit-token GRU and a denoising Cox bottleneck, applies neural corrections only to information-complete registry patients, and keeps the M06 trial head. New development, selection and locked seeds rejected the neural correction; the notebook therefore selected M08.1 automatically.

## M10 clinical signal dynamics master

Open [`notebooks/NOVARTIS_M10_SIGNAL_DYNAMICS_SURVIVAL_MASTER.ipynb`](notebooks/NOVARTIS_M10_SIGNAL_DYNAMICS_SURVIVAL_MASTER.ipynb). M10 integrates clinically constrained processing of irregular ECOG, QoL, vital-sign and ECG records with the M08.1 architecture. It extracts real-observation levels, recency, Theil–Sen trends, AUC, volatility, exponentially weighted states, transitions and conditional change points without daily interpolation. Day 0/30/60/99 landmark models quantify information accumulation. Classical Cox/AFT/CatBoost challengers become route-centred, robustly clipped residual corrections; a constrained ensemble, cross-route permissible-pair audit, new locked seeds and bootstrap gate decide whether M10 replaces M08.1. Use `requirements-m10.txt`; set `NOVARTIS_M10_FAST=1` for development or `NOVARTIS_M10_SMOKE=1` only for an execution check.

## M10.1 signal attribution and route extension

Open [`notebooks/NOVARTIS_M101_SIGNAL_ATTRIBUTION_ROUTE_MASTER.ipynb`](notebooks/NOVARTIS_M101_SIGNAL_ATTRIBUTION_ROUTE_MASTER.ipynb). M10.1 freezes M10's 0.025 residual correction and uses entirely new seed banks to determine whether its small gain came from early physiology, change points or monitoring intensity. Compact Cox views replace the broad signal tournament; prespecified `any5`, `multi3` and concordant-deterioration gates control eligibility. Complete-only, no-prior-only and combined-route corrections are centred on eligible outer-training patients. Locked promotion additionally requires positive route slices and permissible-pair gain. A compact invariant trial head receives normal and masked-signal stress tests but is never auto-promoted without trial labels. Use `requirements-m101.txt`; set `NOVARTIS_M101_FAST=1` for a development run or `NOVARTIS_M101_SMOKE=1` only for the synthetic execution check.

## M11 domain-robust survival rank ensemble

Open [`notebooks/NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb`](notebooks/NOVARTIS_M11_DOMAIN_ROBUST_RANK_ENSEMBLE_MASTER.ipynb). M11 freezes M06/M08.1/M10/M10.1 and fits clinical-core Cox, rich Cox/AFT/CatBoost and permissible-pair rank sources on new seed banks. A coarse development-only simplex search advances a small number of global and continuous-reliability blends into independent selection and locked confirmation. Promotion requires material seed/fold gain, stress-slice safety, positive pair gain and bootstrap support. On hidden rerun only, an invariant-feature domain classifier estimates clipped registry-to-trial density ratios for experimental 15%/30% trial blends; trial adaptation never auto-promotes. Use `requirements-m11.txt`; set `NOVARTIS_M11_FAST=1` for development or `NOVARTIS_M11_SMOKE=1` only for the synthetic execution check.

## M12 trial transport and submission decision

Open [`notebooks/NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb`](notebooks/NOVARTIS_M12_TRIAL_TRANSPORT_SUBMISSION_MASTER.ipynb). M12 freezes M08.1 and M11's 90/10 AFT registry challenger, then validates target-aware survival weighting on outcome-free pseudo-trial definitions whose outcomes are opened only for evaluation. Balanced domain odds are normalized, clipped and renormalized once; effective sample size and before/after standardized mean differences guard overlap. Penalized Cox, shallow CatBoost Cox and their equal blend compete only as adaptation recipes. Hidden trial covariates can activate a conservative 15% adapted head only after pseudo-domain and overlap gates pass. Five paired submissions isolate registry-only and trial-only changes. Use `requirements-m12.txt`; set `NOVARTIS_M12_FAST=1` for development or `NOVARTIS_M12_SMOKE=1` only for the synthetic execution check.

## M13 nested OOF survival ensemble

Open [`notebooks/NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb`](notebooks/NOVARTIS_M13_NESTED_OOF_SURVIVAL_ENSEMBLE_MASTER.ipynb). M13 rebuilds M06 and M08.1 on a locked seed bank and adds controlled Coxnet, AFT, CatBoost Cox, gradient-boosted survival, extra survival trees, XGBoost Cox and permissible-pair candidates. OOF rank correlation and comparable-pair rescue remove redundant models before a maximum-three-model recipe is chosen without each held-out seed. Promotion requires seed, fold, route and patient-bootstrap evidence. The secondary transport branch uses truly bounded mean-one weights, identical CatBoost seeds and direct M06-plus-transport candidate deltas; KMeans partitions no longer vote. Four paired submissions isolate registry, trial and conservative-blend decisions. Use `requirements-m13.txt`; set `NOVARTIS_M13_FAST=1` for development or `NOVARTIS_M13_SMOKE=1` only for the synthetic execution check.

## M13.1 localized dual-stratum decision engine

Open [`notebooks/NOVARTIS_M131_LOCALIZED_DUAL_STRATUM_MASTER.ipynb`](notebooks/NOVARTIS_M131_LOCALIZED_DUAL_STRATUM_MASTER.ipynb). M13.1 freezes M08.1 and tests raw/outer-training-centered 10%, 20% and 30% Extra Survival Trees corrections only on sparse registry patients across separate development, selection and locked seed banks. The trial branch compares control, unweighted, weighted and shift-aware 10% CatBoost policies with identical seeds, bounded density ratios, outcome-free domains and automatic stress demotion. Registry and trial gates compose independently, fixing M13's inability to promote a trial-only improvement. Five submissions isolate every decision. Use `requirements-m131.txt`; only FULL mode may promote; `NOVARTIS_M131_FAST=1` and `NOVARTIS_M131_SMOKE=1` are diagnostic.
