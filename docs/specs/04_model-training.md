# Model Training Specs

## Execution Environment

- [x] **TRAIN-BE-001**: Model training shall run exclusively as a SageMaker Training Job using a custom Docker container built from `Dockerfile.train`, containing the full pipeline stack; the container entry point shall be `genomic_ancestry_pipeline.sagemaker_train` (see `DEPLOY-BE-004`, `DEPLOY-BE-024`, `DEPLOY-BE-025`).
- [x] **TRAIN-BE-002**: The SageMaker Training Job shall use `ml.m5.2xlarge` as its default instance type, overridable via the launcher's `--instance-type` CLI flag (see `DEPLOY-BE-016`).

## Training Protocol

- [x] **TRAIN-PROC-001**: The system shall train an XGBoost classifier on the training-split samples of the `FeatureMatrix` (identified by `split == "train"` as defined in PREP-DATA-001).
- [x] **TRAIN-PROC-002**: The system shall evaluate the model using stratified k-fold cross-validation with k=5 (configurable), applied to the training split only.
- [x] **TRAIN-PROC-003**: Each cross-validation fold shall use early stopping with a patience of 20 rounds evaluated on the fold's validation subset.
- [x] **TRAIN-PROC-004**: After cross-validation, the system shall retrain the final model on all training-split samples using the mean `n_estimators` across folds derived from early stopping.

## Evaluation

- [x] **TRAIN-PROC-005**: The system shall compute per-class F1-score and a confusion matrix for each cross-validation fold.
- [x] **TRAIN-PROC-009**: For each cross-validation fold, the system shall predict class probabilities for every sample of the fold's validation set with the fold's model, and shall take each sample's predicted class, for the fold's F1-scores and confusion matrix, as its most probable class.
- [x] **TRAIN-PROC-010**: When cross-validation runs, the system shall record, for every training-split sample, the class probabilities predicted for it by the one cross-validation fold whose validation set contained it, together with that fold's index (its `FoldResult.fold_index`), as its out-of-fold prediction.
- [x] **TRAIN-PROC-018**: If cross-validation cannot run because some class present in the training split has fewer than 2 samples there, then the system shall record no out-of-fold predictions, shall not write `oof_predictions.json`, and shall emit a `WARNING` log line stating that cross-validation did not run and naming the smallest class size.
- [x] **TRAIN-PROC-006**: The system shall compute mean and standard deviation of macro F1-score across all folds and include them in the evaluation report.

## Final Test-Set Evaluation

- [x] **TRAIN-PROC-007**: After cross-validation is complete and the final model has been retrained on all training-split samples (TRAIN-PROC-004), the system shall evaluate it exactly once on the held-out test split (as defined in PREP-PROC-001), producing per-class F1-score, macro F1-score, and a confusion matrix. No test-split row shall be passed to any model, for fitting, early stopping, or prediction, during cross-validation or the final retrain.
- [x] **TRAIN-PROC-011**: The held-out test evaluation shall predict class probabilities for all test-split samples with the final model in a single call, and shall take each sample's predicted class, for the test-set F1-scores and confusion matrix, as its most probable class.
- [x] **TRAIN-PROC-017**: If any row of out-of-fold or test-set class probabilities does not have exactly one value per `label_encoder.json` class, has a value that is not finite or lies outside [0, 1], or has values summing to a number differing from 1 by more than 1e-6, then training shall raise `TrainingError` naming the split and the sample, without renormalizing, and shall persist no artifact file.
- [x] **TRAIN-PROC-019**: If the feature matrix has no test-split samples, then training shall raise `TrainingError` stating that the test split is empty, and shall persist no artifact file.
- [x] **TRAIN-PROC-008**: The test-set evaluation results shall be included in the `EvaluationReport` under a `test_set` section, separate from the cross-validation fold results.

## Calibration

"Confidence" means a test sample's largest class probability from `TRAIN-PROC-011`; a sample is "correct" when that class is its true population.

- [x] **TRAIN-PROC-012**: The system shall record calibration in the `EvaluationReport` under `test_set.calibration`, as an object with `ece` and `bins`, computed from the held-out test-set probabilities of `TRAIN-PROC-011`.
- [x] **TRAIN-PROC-013**: The calibration shall have 10 bins in ascending order, bin *i* (0–9) with `lower` = *i*/10 and `upper` = (*i*+1)/10, and shall assign each test sample to bin `min(floor(confidence × 10), 9)`, computed on the confidence as a stored floating-point value.
- [x] **TRAIN-PROC-014**: Each calibration bin shall record `count`, the number of test samples it contains; `mean_confidence`, the mean confidence of those samples; and `accuracy`, the fraction of them that are correct; with `mean_confidence` and `accuracy` null when `count` is 0.
- [x] **TRAIN-PROC-015**: The calibration's `ece` shall equal the sum, over bins with `count` above 0, of (`count` / *n*) × |`accuracy` − `mean_confidence`|, where *n* is the number of test-split samples.

## Model Version

- [x] **TRAIN-PROC-016**: The training entry point shall record the string `models/{run_id}/`, where `run_id` is the run's `MODEL_RUN_ID`, as `model_artifact_version` in `evaluation_report.json`, `test_predictions.json`, and `oof_predictions.json`.

## Model Artifact

- [x] **TRAIN-DATA-001**: The system shall persist the model artifact bundle to `s3://{PHENO_S3_BUCKET}/models/{run_id}/` containing: `model.json` (XGBoost booster), `feature_registry.json`, `imputation_medians.json`, `evaluation_report.json`, and `label_encoder.json`.
- [x] **TRAIN-DATA-002**: The `label_encoder.json` shall map integer class indices used internally by XGBoost to human-readable population label strings.
- [x] **TRAIN-DATA-003**: The model artifact bundle shall be self-contained — no other pipeline stage shall be required to run inference against it.
- [x] **TRAIN-DATA-004**: Besides the inference files of `TRAIN-DATA-001`, the system shall persist `test_predictions.json` and, when cross-validation ran (`TRAIN-PROC-018`), `oof_predictions.json` to the same `models/{run_id}/` prefix; these two files are training outputs for offline analysis and are not part of the bundle `TRAIN-DATA-001` defines.
- [x] **TRAIN-DATA-005**: `test_predictions.json` shall contain `model_artifact_version` and `predictions`, a list with one object per test-split sample, in feature-matrix sample order, each with `sample_id`, `population` (the sample's true population code), and `probabilities` (the class probabilities of `TRAIN-PROC-011`, as a list whose index *i* corresponds to `label_encoder.json` key *i*).
- [x] **TRAIN-DATA-006**: `oof_predictions.json` shall contain `model_artifact_version` and `predictions`, a list with one object per training-split sample, in feature-matrix sample order, each with `sample_id`, `population`, `fold` (the index of the fold that predicted it), and `probabilities` (its out-of-fold prediction of `TRAIN-PROC-010`, indexed as in `TRAIN-DATA-005`).
- [x] **TRAIN-DATA-008**: When persisting a model's files, the system shall upload `test_predictions.json` and `oof_predictions.json` (when written) before any of the inference files of `TRAIN-DATA-001`.
- [x] **TRAIN-DATA-007**: The `EvaluationReport` model shall accept `model_artifact_version` and `test_set.calibration` as optional fields, so that an `evaluation_report.json` written without them still validates.
