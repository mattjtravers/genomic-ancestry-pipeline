# Model Training

## Context and Design Philosophy

This component trains an XGBoost classifier on the feature matrix produced by feature engineering, evaluates it via k-fold cross-validation, and persists the trained model artifact. The artifact includes the model weights, the feature registry, and the imputation medians — everything needed for inference without re-running the training pipeline.

Training runs exclusively as a **SageMaker Training Job**. The training entry point (`src/genomic_ancestry_pipeline/sagemaker_train.py`) is packaged in a Docker container and executed on a managed SageMaker instance — by default `ml.m5.2xlarge`, overridable per-run via the launcher's `--instance-type` flag (see `docs/llds/06_deployment.md § Training Launch`). Training is a batch operation; it does not need to be fast at inference time — it needs to be reproducible and evaluable.

## Training Protocol

### Algorithm
XGBoost (`xgboost.XGBClassifier`) with the following default hyperparameters (all configurable):

| Parameter | Default | Rationale |
|---|---|---|
| `n_estimators` | 200 | Sufficient for SNP data without overfitting at this scale |
| `max_depth` | 6 | Standard depth for tabular data |
| `learning_rate` | 0.1 | Conservative; pairs with early stopping |
| `subsample` | 0.8 | Reduces overfitting on high-dimensional SNP features |
| `colsample_bytree` | 0.8 | Randomly samples features per tree — important for sparse SNP matrices |
| `eval_metric` | `mlogloss` | Multi-class log loss; drives early stopping |
| `early_stopping_rounds` | 20 | Prevents overfitting; requires a validation set during training |

### Cross-Validation

K-fold cross-validation with **k=5** (configurable), over the training split only. Each fold:
1. Splits the training-split samples into fold-train and validation sets (stratified by population label)
2. Trains XGBoost on the fold-train set, early-stopping on the validation set
3. Predicts class probabilities for the validation set; the predicted class is the most probable one
4. Computes per-class F1-score and a confusion matrix from those predictions, and records them
5. Records each validation sample's probabilities as its out-of-fold prediction

Because the folds partition the training split, every training-split sample receives exactly one out-of-fold prediction, from the one fold model that did not train on it. When cross-validation cannot run (some class present in the training split has fewer than 2 samples there), there are no out-of-fold predictions: training logs a warning and writes no `oof_predictions.json`, rather than an empty file that would look like a result. No test-split row is passed to any model, for fitting, early stopping or prediction, at any point during cross-validation.

Final reported metrics are the mean and standard deviation across all folds.

**Out-of-fold predictions** are kept for post-hoc work that must not touch the test split: fitting a calibration correction such as temperature scaling, or a conformal threshold (`docs/llds/08_evaluation-reporting.md § Deferred`). They are mildly optimistic: each fold's early stopping chooses its number of rounds by watching the same validation samples it then predicts, so the out-of-fold loss is somewhat lower than truly unseen data would give. That is acceptable for fitting a single temperature parameter, but any calibration fitted on them is checked on the held-out test split rather than assumed.

The final production model is then retrained on **all training-split samples** using the mean `n_estimators` from early stopping across folds.

## Evaluation

Per-fold and aggregate metrics are written to a JSON evaluation report:

```
EvaluationReport
  folds: list[FoldResult]
  aggregate: AggregateMetrics

FoldResult
  fold_index: int
  f1_per_class: dict[str, float]   # class label → F1
  f1_macro: float
  confusion_matrix: list[list[int]]

AggregateMetrics
  f1_macro_mean: float
  f1_macro_std: float
  confusion_matrix_mean: list[list[float]]
```

The confusion matrix and F1-scores are the primary evaluation artefacts for the Business Analyst and Data Scientist personas.

## Final Test-Set Evaluation

After the final model is retrained on all training-split samples, it is evaluated once on the held-out test split (about 20% of each population, defined in `docs/llds/02_preprocessing.md § Train/Test Split`). This is the definitive evaluation reported to the Business Analyst and Data Scientist personas.

The test split must not be empty: training stops with an error rather than publish a model with no held-out evaluation. The final model predicts class probabilities for every test sample in a single call. The predicted class is the most probable one. From these come the test-set metrics, and the probabilities themselves are saved (`test_predictions.json`, § Model Artifact).

```
EvaluationReport
  model_artifact_version: str | None   # "models/{run_id}/"; None in reports from before it was recorded
  folds: list[FoldResult]
  aggregate: AggregateMetrics
  test_set: TestSetMetrics

TestSetMetrics
  f1_per_class: dict[str, float]
  f1_macro: float
  confusion_matrix: list[list[int]]
  calibration: Calibration | None      # None in reports from before calibration was recorded
```

**Calibration.** Calibration measures whether the confidence score means what it says: among predictions made with about 70% confidence, about 70% should be right. It is computed from the test-set probabilities, with the shape `docs/llds/08_evaluation-reporting.md § Calibration Input` defines:

- Each test sample's *confidence* is its largest class probability, and it is *correct* when that class is its true population.
- Samples are grouped into 10 equal-width bins by confidence: bin *i* covers `[i/10, (i+1)/10)`, except the last, which covers `[0.9, 1.0]` so a confidence of exactly 1 is counted. The bin index is computed as `min(floor(confidence × 10), 9)` on the stored floating-point value, so a confidence a rounding error below an edge (0.6999… rather than 0.7) lands in the lower bin. The rule is deterministic and puts every sample in exactly one bin, so bin counts always sum to the test-set size.
- Each bin records its `lower` and `upper` edges, `count`, `mean_confidence` (mean confidence of its samples) and `accuracy` (fraction of its samples that are correct). The last two are null for an empty bin.
- `ece` (expected calibration error) is the count-weighted mean gap between accuracy and confidence: `Σ (count / n) · |accuracy − mean_confidence|` over non-empty bins, where `n` is the number of test samples.

Every probability row, out-of-fold or test, must have one value per class, every value finite and within [0, 1], and sum to 1 within 1e-6; otherwise training stops with an error naming the split and sample. Rows are never renormalized: a row that does not sum to 1 means the model's objective is not what training assumes, and rescaling would hide that.

Ten bins is the usual choice for reliability diagrams. With about 500 test samples, the bins holding most predictions have enough samples to read, while the 08 reporting rule ignores bins with fewer than 10 samples. Because the saved test probabilities keep every sample, a different binning can be computed later without retraining.

**Model version.** The training job knows its run ID, so it writes `model_artifact_version` (`models/{run_id}/`, the form `PredictionResult` uses, `docs/llds/05_prediction.md`) into `evaluation_report.json` and both prediction files. A file copied out of the bundle then still says which model it describes.

The test split is used exactly once — after all training and CV decisions are finalised — to prevent optimistic bias from repeated test-set evaluation.

## Model Artifact

The model artifact bundle persisted to S3 contains:

- `model.json` — XGBoost booster in JSON format
- `feature_registry.json` — `FeatureRegistry` from feature engineering
- `imputation_medians.json` — per-variant medians from preprocessing
- `evaluation_report.json` — `EvaluationReport`: cross-validation and held-out test results, calibration, and the model version
- `label_encoder.json` — maps integer class indices to population label strings
- `test_predictions.json` — the final model's class probabilities for every held-out test sample
- `oof_predictions.json` — the out-of-fold class probabilities for every training-split sample

The first five files are the sole input to the prediction component; no other pipeline stage is needed at inference time. The two prediction files are training outputs for offline analysis (calibration, temperature scaling, conformal prediction, test-split membership). Inference never reads them.

Both prediction files have the same shape, with rows in feature-matrix sample order and probabilities in label-encoder order:

```
TestPredictions
  model_artifact_version: str          # "models/{run_id}/"
  predictions: list[SamplePrediction]

OofPredictions
  model_artifact_version: str
  predictions: list[OofSamplePrediction]

SamplePrediction
  sample_id: str                       # 1000 Genomes individual ID
  population: str                      # true population code
  probabilities: list[float]           # one per class, index i ↔ label_encoder.json["i"]

OofSamplePrediction (SamplePrediction plus)
  fold: int                            # index of the CV fold whose model predicted it
```

The prediction files are uploaded before the five inference files. Uploads happen one file at a time, so a failure part-way leaves a partial bundle; with this order, any bundle complete enough to pass the Lambda's completeness check (`docs/llds/06_deployment.md`) also has its prediction files.

Recording `sample_id` names the individuals in each split. They are public 1000 Genomes identifiers, and naming them lets later tools check test-split membership directly rather than by reproducing the confusion matrix.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|---|---|---|---|
| Algorithm | Open-source XGBoost (in custom SageMaker container) | SageMaker built-in XGBoost | Custom container allows the full preprocessing stack and Pydantic validation to run inside the training job; open-source XGBoost gives full control over artifact format and feature importance extraction |
| Cross-validation | Stratified k-fold (k=5) | Hold-out split, leave-one-out | k=5 balances variance reduction with compute cost; stratification preserves class distribution in small cohorts |
| Final model training | Retrain on all data | Use best fold's model | All-data retraining maximises information use; early stopping round mean prevents overfitting |
| Artifact format | JSON bundle | Pickle, ONNX | JSON is human-readable and portable; pickle has security and version concerns; ONNX is unnecessary for a single-framework pipeline |
| Saving per-sample probabilities | Separate `test_predictions.json` and `oof_predictions.json` in the bundle | Inside `evaluation_report.json`; summary metrics only | The report stays small and readable for the reporting script and for people; per-sample probabilities let calibration be re-binned, a calibration correction or conformal threshold be fitted, and split membership be checked, all without a retrain. |
| Data for post-hoc calibration | Out-of-fold CV probabilities | The held-out test split; a separate calibration split | Fitting on the test split would spend it; a further split would shrink training. Out-of-fold probabilities cover every training sample at no extra cost; their mild early-stopping optimism is the trade-off, and any correction is checked on the test split. |
| Calibration binning | 10 equal-width bins over max probability, ECE count-weighted | Equal-count (adaptive) bins; 15 or 20 bins | Equal-width bins give a reliability diagram that reads directly against the diagonal and match the reporting format; with about 500 test samples more bins would leave most of them nearly empty. |
| Proving held-out test usage | No test-split row reaches any model during CV, checked by row | Counting probability calls | Counting calls stops working once folds predict probabilities too; checking rows tests the property itself. |

## Open Questions & Future Decisions

### Resolved
1. ✅ SageMaker Training Job is the sole training execution environment — no local training path
2. ✅ Open-source XGBoost in custom container chosen over SageMaker built-in for full control over preprocessing and artifact format
3. ✅ k=5 chosen as default fold count

### Deferred
1. Hyperparameter optimisation — manual defaults are sufficient for the SDD demo; HPO via SageMaker Experiments can be added later
2. Reporting when cross-validation cannot run. If some class has fewer than 2 training samples, no folds run, and the report's aggregate CV macro F1 is 0.0 ± 0.0, which Evaluation Reporting would publish as if measured. It cannot occur with the 1000 Genomes cohorts under the per-population split (the smallest class keeps dozens of training samples). Making the aggregate fields absent in that case, and having reporting say so, is left until a dataset needs it.
3. Calibration correction (temperature scaling fitted on `oof_predictions.json`) — proposed only if measured calibration is poor; see `docs/llds/08_evaluation-reporting.md § Open Questions`

## References

- `docs/llds/03_feature-engineering.md` — upstream producer of `FeatureMatrix`
- `docs/llds/05_prediction.md` — downstream consumer of model artifact
- `docs/llds/06_deployment.md` — S3 paths for artifact storage
