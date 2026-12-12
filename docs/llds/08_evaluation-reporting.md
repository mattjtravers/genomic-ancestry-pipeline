# Evaluation Reporting

## Context and Design Philosophy

Training records the raw evaluation of each model in `evaluation_report.json` (`docs/llds/04_model-training.md § Evaluation`): per-fold and held-out test-set confusion matrices and F1 scores, keyed by class index. This component turns that raw record into the evaluation a reader sees: a metrics table and figures in the README, and a JSON summary from which the site build renders a "Model performance" section (`docs/llds/07_ui.md § Model Performance`).

It runs offline, on a developer machine, after a model is trained. It never runs in the training job or the Lambda (HLD tenet: *the inference path computes only what a single prediction needs*). It reads a model's saved artifacts and needs no retrain, so presentation can change without touching the model.

Its audience is the Business Analyst and Data Scientist personas, and through the site, non-specialist demo visitors. Its guiding rule is the HLD tenet *when a figure could mislead a non-specialist, put its caveat next to it*. Every published figure carries the model version it describes. Every per-population figure carries its support. Every caveat that changes how a figure should be read sits next to that figure.

## Inputs

The script takes a model run ID, which is required whatever the input source, and reads two files from that model's artifact bundle (`docs/llds/06_deployment.md` S3 layout, `s3://{PHENO_S3_BUCKET}/models/{run_id}/`):

- `evaluation_report.json`: `EvaluationReport` (`folds`, `aggregate`, `test_set`)
- `label_encoder.json`: class index (as a string) → population code

`--from-dir PATH` reads the same two files from a local directory instead of S3, for tests and for operators without bucket access. Reading needs `s3:GetObject` on `models/{run_id}/*` only.

Bundles from runs trained before the model version was recorded have no field naming the run, and the script does not yet check the `model_artifact_version` that newer bundles carry in `evaluation_report.json` (`docs/llds/04_model-training.md § Final Test-Set Evaluation`; see Open Questions). Matching `--from-dir` files to `--run-id` is therefore the operator's responsibility. When reading from S3 the pairing holds by construction, since the files are fetched from `models/{run_id}/`.

The model version recorded on every output is `models/{run_id}/`, the same form as `PredictionResult.model_artifact_version` (`PRED-PROC-002`), so a published figure and a prediction can be compared by string equality.

**Validation.** Before deriving anything, the script checks the inputs and stops with an error naming the problem if any check fails. Nothing is written on failure.

- `test_set` is present. A report without held-out test metrics has nothing to publish.
- The label encoder has exactly as many entries as the test confusion matrix has rows, and the matrix is square.
- Every label is one of the 26 1000 Genomes population codes. The super-population grouping below has to place every label.
- Per-population F1 recomputed from the test confusion matrix matches the report's `test_set.f1_per_class` to within 1e-9. The confusion matrix is read with rows as true populations and columns as predicted populations (scikit-learn's convention, which training uses). This check confirms both that orientation and the label mapping. If either were wrong, the recomputed F1 values would disagree with the ones training stored.

## Derived Metrics

All test-set metrics derive from the held-out test confusion matrix `C`, where `C[i][j]` counts samples of true population *i* predicted as *j*. With `n` the total count:

| Metric | Definition |
|---|---|
| Support (per population) | row sum `Σ_j C[i][j]` |
| Precision (per population) | `C[i][i] / Σ_k C[k][i]`; 0 when the population is never predicted |
| Recall (per population) | `C[i][i] / support`; 0 when support is 0 |
| F1 (per population) | harmonic mean of precision and recall; 0 when both are 0 |
| Accuracy | `Σ_i C[i][i] / n` |
| Super-population accuracy | share of test samples whose predicted population is in the same super-population as their true population: `C` collapsed to a 5 × 5 matrix by summing cells over the grouping below, trace / `n` |
| Chance baseline | `1 / K`, where `K` is the number of populations in the label encoder (1/26 ≈ 3.8%): the accuracy of guessing a population uniformly at random |
| Super-population chance baseline | `1 / S`, where `S` is the number of distinct super-populations among those populations (1/5 = 20%): the accuracy of guessing a super-population uniformly at random |
| Macro precision, recall, F1 | unweighted mean over all populations |

The zero conventions match scikit-learn's `zero_division=0`, which training uses for its stored F1, so the recomputed F1 matches the stored values exactly.

The cross-validation macro-F1 is reported as the report's `aggregate.f1_macro_mean ± aggregate.f1_macro_std`. These are copied, not recomputed.

**Population order.** Every per-population output (table rows, heatmap axes) is ordered by super-population (AFR, AMR, EAS, EUR, SAS), then alphabetically by code within each one. The grouping is fixed 1000 Genomes reference data, held as a constant in the reporting module:

| Super-population | Populations |
|---|---|
| AFR | ACB, ASW, ESN, GWD, LWK, MSL, YRI |
| AMR | CLM, MXL, PEL, PUR |
| EAS | CDX, CHB, CHS, JPT, KHV |
| EUR | CEU, FIN, GBR, IBS, TSI |
| SAS | BEB, GIH, ITU, PJL, STU |

Grouping makes confusion between closely related populations show up as blocks on the heatmap's diagonal, distinct from confusion across super-populations.

Super-population accuracy puts the 26-population accuracy in context: most errors stay inside a super-population, between populations that chromosome 15 alone barely separates, and the two figures together show that. Each accuracy is shown beside its own chance baseline, so a reader can see how far the model is above guessing at both levels.

**Most-often-confused pairs.** Confusion is counted for unordered pairs of populations: the pair total for populations *a* and *b* is `C[a][b] + C[b][a]`. The top 5 pairs by total are listed. Each entry shows the two populations, the total, and the split by direction, written `A ↔ B: total (A→B / B→A)`, where `A→B` counts true *A* predicted as *B*. *A* is the population of the larger direction; when both directions are equal, *A* is the alphabetically earlier code. Ties in total are broken by the pair's codes in alphabetical order (earlier code first, then later code), so the list is deterministic. Pairs with a total of 0 are never listed, so the list can be shorter than 5. Each entry also carries both populations' test support.

## Calibration Input

Calibration is optional in the input. A report produced before training records calibration has no `test_set.calibration` key. The script publishes everything else and states that calibration has not been measured for this model.

When present, `test_set.calibration` has this shape. `docs/llds/04_model-training.md` owns its production.

```
Calibration
  ece: float                       # expected calibration error, in [0, 1]
  bins: list[CalibrationBin]       # equal-width bins over max probability [0, 1]

CalibrationBin
  lower: float                     # inclusive lower edge (upper edge inclusive for the last bin)
  upper: float
  count: int                       # test samples whose max probability falls in the bin
  mean_confidence: float | null    # mean max probability in the bin; null when count is 0
  accuracy: float | null           # fraction of the bin's samples predicted correctly; null when count is 0
```

A `calibration` block that is present but malformed stops the script with an error, the same as any other input-validation failure; it is never treated as absent. Malformed means any of: missing or mistyped fields; `ece` outside [0, 1]; bins that are not contiguous, equal-width, and covering exactly [0, 1]; a negative count; `mean_confidence` or `accuracy` null when count is above 0, non-null when count is 0, or outside [0, 1]; or bin counts that do not sum to the test-set total `n`.

From it the script renders a reliability diagram (per bin: accuracy against mean confidence, with the diagonal for perfect calibration and each bin's count shown) and writes one interpretive sentence. The sentence is generated by a fixed rule over bins with at least 10 samples:

- It says the model is **over-confident** when, weighted by count, accuracy falls below mean confidence. It says **under-confident** in the reverse case, and **close to calibrated** when the weighted gap is under 0.02.
- It names the confidence range of the bin with the largest absolute gap, for example "most over-confident between 60% and 70% confidence (accuracy 41% vs 65% predicted)".
- If no bin has 10 samples, the sentence says there are too few test samples per bin to interpret.

## Outputs

All outputs go to `reports/evaluation/` in the repository and are committed. Each run replaces the whole directory, removing stale files, so its contents always describe one model.

**Write order.** The script builds every output in a temporary directory first. Only when all of them have been written does it move the existing `reports/evaluation/` aside as a backup and move the temporary directory into its place. It then updates the README section. If the README write succeeds, the backup is deleted; if it fails, the new directory is removed and the backup is moved back. A failure at any point therefore leaves both `reports/evaluation/` and the README exactly as they were.

| File | Contents |
|---|---|
| `evaluation.json` | The site's data source: `model_artifact_version`, `n_populations` (K), test-set `n`, `accuracy`, `chance_baseline`, `super_population_accuracy`, `super_population_chance_baseline`, macro precision/recall/F1, `cv_f1_macro_mean`, `cv_f1_macro_std`, per-population rows (`population`, `super_population`, `precision`, `recall`, `f1`, `support`) in super-population order, `confused_pairs`, `support_min`, `support_max`, `support_median`, and `calibration` (`ece`, `bins`, `interpretation`) or `null` |
| `metrics.md` | The README table: one row per population in super-population order (population, super-population, precision, recall, F1, n), then a macro-average row, with values to 2 decimals |
| `confusion_matrix.png` | Heatmap of the test confusion matrix in super-population order. Cells are coloured by row fraction (share of that population's test samples), annotated with raw counts, with lines separating the super-population blocks and each axis label showing its super-population. The title carries the model version. |
| `reliability.png` | Reliability diagram, written only when calibration is present. The title carries the model version. |

The heatmap is coloured by row fraction, not raw count, because test support differs across populations. Raw-count colouring would make the largest populations' cells the brightest regardless of how well they are classified. The annotated counts keep the absolute numbers visible.

Outputs carry no generation timestamp; `model_artifact_version` identifies what they describe. PNG files are written with matplotlib's headless `Agg` backend, at a fixed figure size (heatmap 12 × 10 inches, reliability diagram 6 × 6 inches) and a fixed 100 dpi, and saved with `metadata={"Software": None}` so the matplotlib version string is not embedded. Rerunning on the same report with the same matplotlib version therefore produces identical files and no spurious diff.

`support_median` is the median of the per-population supports; with an even number of populations it is the mean of the two middle values.

## README Section

The README has an `## Evaluation` section whose body sits between `<!-- evaluation:start -->` and `<!-- evaluation:end -->` markers. The script replaces everything between the markers and touches nothing else in the README. If the markers are missing, or appear more than once, the script stops with an error and writes nothing.

The generated body contains, in order:

1. The model version the figures describe.
2. A summary line: test-set accuracy over the K populations beside its chance baseline (1/K), accuracy over the super-populations beside its chance baseline (1/S), macro F1, and CV macro-F1 mean ± std.
3. The confidence score definition: "Confidence is the model's probability for the predicted population, out of K populations.", with K the number of populations in the label encoder (26 for the current model).
4. Caveats, each stated plainly:
   - Test-set support per population, from the data: its range and median, naming any population with fewer than 5 test samples. Per-population figures are therefore noisy.
   - The model uses chromosome 15 only, which limits how well it can separate closely related populations.
5. The metrics table (contents of `metrics.md`), inside a `<details>` element closed by default with the summary "Per-population metrics (K populations)". Twenty-six rows would push the heatmap, the confused pairs and the calibration result out of view; collapsed, the section reads at a glance, and the table is one click away.
6. The confusion-matrix heatmap (`reports/evaluation/confusion_matrix.png`).
7. The most-often-confused pairs, as a numbered list ("TSI ↔ GBR: 12 (10 / 2)").
8. Calibration: the reliability diagram and its interpretive sentence, or "Calibration has not been measured for this model."

## Script and Module

- `bin/07_report_evaluation.py` is a thin command-line entry point: `--run-id` (required in every mode, including `--from-dir`, so every output is stamped with a model version), `--bucket` (default `$PHENO_S3_BUCKET`), `--from-dir`, `--out` (default `reports/evaluation`), `--readme` (default `README.md`).
- `src/genomic_ancestry_pipeline/evaluation_reporting.py` holds the logic, and is also used by Held-out Sample extraction (`docs/llds/07_ui.md § Held-out Samples`) to compute a run's confused pairs: input validation, derived metrics, the population grouping, confused pairs, the calibration sentence, and the file writers. The Lambda never imports it. matplotlib is imported inside the plotting functions only, so importing the module for metrics alone needs no plotting library.
- matplotlib is added to the `dev` dependency group only. It is not added to the inference image (`Dockerfile.predict`) or to the project's main dependencies. Metrics are computed with numpy from the confusion matrix; scikit-learn is not needed.
- The script logs to stdout per the HLD observability standard: the run ID and source at start, each file written, and on any failure an error line naming the operation, run ID, and cause.

## Operator Steps

**Stage 1: publish the current model's evaluation (no retrain).**

1. `uv sync` (installs matplotlib in the dev group).
2. `uv run python bin/07_report_evaluation.py --run-id 20260520-3c1123`. Needs `s3:GetObject` on `models/20260520-3c1123/*`, or pass `--from-dir` with local copies of the two files.
3. Review `reports/evaluation/` and the README diff, then commit them.
4. Deploy the inference stack so live predictions carry variant coverage (`docs/llds/05_prediction.md`): `sam build`, then `sam deploy --no-execute-changeset`, review the changeset, and execute it. The deploy needs the permissions in `docs/llds/06_deployment.md`.
5. `PHENO_API_ENDPOINT=… bash bin/06_precompute_samples.sh`, then commit the regenerated `samples/*.result.json`.
6. Push to `main`. CI's deploy job rebuilds the site, including the Model performance section from `reports/evaluation/evaluation.json`.

**Stage 2: one retrain with calibration recorded.**

1. Land the training changes that save test-set calibration (`docs/llds/04_model-training.md`), then retrain with `bin/03_train.sh`, which produces a new run ID.
2. `uv run python bin/07_report_evaluation.py --run-id <new run ID>`. Review the calibration sentence and ECE, then commit.
3. Deploy with `ModelRunId=<new run ID>`, rerun `bin/06_precompute_samples.sh`, commit, and push. The site's figures and the sample results then describe the same model.
4. If calibration is poor (see Open Questions), a proposal for temperature scaling goes to the project owner before any implementation.

## Deferred: Split-Conformal Prediction Sets

**What.** Instead of a single label, each prediction carries the set of populations that contains the true population with probability at least 1 − α. With α = 0.10, that is "90% of the time, the true population is in this set". A confident sample gets a set of one; an ambiguous one gets several, typically within one super-population.

**How.**

1. Start from each training sample's out-of-fold CV probabilities, which training saves in `oof_predictions.json` (`docs/llds/04_model-training.md § Model Artifact`). Every training sample is scored by the fold model that did not see it.
2. Compute the nonconformity score `s = 1 − p(true population)`.
3. Take the threshold `q̂` as the ⌈(m+1)(1−α)⌉/m empirical quantile of the `m` scores. Save it in the artifact bundle.
4. At inference, the prediction set is every population with `p ≥ 1 − q̂`. That is one comparison per class, so it fits the inference-path tenet.
5. Validate on the held-out test set: report empirical coverage (target ≥ 90%) and the mean set size, overall and per super-population.

Out-of-fold scores come from the fold models, not the final all-data model. The guarantee therefore holds approximately for the final model, which is why test-set coverage is checked rather than assumed.

**Effort.** No retrain: the threshold is computed offline from a bundle's `oof_predictions.json` and saved beside it (`conformal.json`). Then an additive `PredictionResult` field (`prediction_set`), a site display, and an Evaluation Reporting addition (coverage and mean set size, checked against `test_predictions.json`). It touches segments 05, 07 and 08, and the bundle layout in 06.

**Payoff.** It replaces "72% confident" with a statement a non-specialist can check against reality ("the true population is in this set 90% of the time"). It makes the model's real ambiguity visible: at the current accuracy (about 35%), many sets would span several populations of one super-population, which is an honest picture of what chromosome 15 alone can resolve. Coverage is guaranteed regardless of calibration, so it complements temperature scaling rather than requiring it.

No EARS specs are written for this until it is scheduled.

## Measured Calibration

Calibration was first recorded for `models/20261212-71985f/` (502 test samples). The model is over-confident almost everywhere: test ECE is 0.115, and the bins from 50% to 80% confidence have gaps of +0.17, +0.25 and +0.21 (for example, predictions made at about 65% confidence are right about 40% of the time). It is published as measured, with the reliability diagram and the interpretive sentence beside the figures (HLD tenet: put the caveat next to the figure), rather than corrected first.

An offline analysis of the saved predictions estimated what temperature scaling would achieve. One temperature fitted by minimising log loss on the 2,002 out-of-fold rows is T = 1.07. Applied to the test predictions, it lowers ECE from 0.115 to 0.092 and mean confidence from 0.473 to 0.446, with accuracy unchanged (scaling never changes the most probable population).

The improvement is small because out-of-fold predictions are less over-confident than the deployed model: out-of-fold ECE is 0.086, against 0.115 on the test split. The deployed model is retrained on all training data with the folds' mean tree count, so it is sharper than the fold models that produced the out-of-fold predictions, and a temperature fitted on those predictions under-corrects it. Open Questions 3 and 6 follow from this.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|---|---|---|---|
| Where figures are computed | Offline script over the saved `evaluation_report.json` | In the training job; in the browser | See `docs/high-level-design.md § Key Design Decisions` (Evaluation reporting). Training stores the raw matrices once; presentation changes need no retrain and no SageMaker run. |
| Metric computation | numpy, from the test confusion matrix | scikit-learn `classification_report` on stored predictions | The current report stores the confusion matrix, not per-sample predictions, and every requested metric is a function of the matrix. numpy avoids a scikit-learn dependency for a report script. |
| Guarding the matrix reading | Recompute per-population F1 and require it to equal the stored values | Trust the orientation and label order | A transposed matrix or shifted label mapping would silently swap precision and recall or mislabel populations. The stored F1 is an independent check already in the input. |
| Output location | Committed `reports/evaluation/` | Upload to S3; generate in CI | The README needs the PNGs in the repository, and committing them makes every change to published figures reviewable in a diff. Generating in CI would make site deploys depend on S3 access. |
| README update | Script replaces a marked block | Hand-copy the table; link to `metrics.md` | Hand-copying drifts from the data; GitHub cannot inline one markdown file into another. Markers confine the script to its own section. |
| Confused pairs | Unordered pairs ranked by total, with the split by direction | Directed cells ranked by count | Confusion between two related populations usually runs both ways (CHB and CHS in the current model). Directed cells would spend two of five slots on one pair; the split by direction keeps the asymmetry visible. |
| Accuracy context | Super-population accuracy and the 1/26 chance baseline beside the 26-population accuracy | 26-population accuracy alone | A 35% accuracy reads as failure without context. Most errors fall within a super-population, and chance is under 4%; showing both lets a reader place the figure. |
| Heatmap colour scale | Row fraction, annotated with counts | Raw counts | Test support varies by population, so raw counts emphasise size, not error. |
| Population order | Super-population, then code | Label-encoder (alphabetical) order | Alphabetical order scatters related populations, so within-super-population confusion is invisible. |
| Missing calibration | Publish everything else and say calibration is not measured | Fail; omit silently | The current model predates calibration recording and must be publishable without a retrain. Saying so, rather than omitting it, follows the caveat tenet. |
| Calibration sentence | Fixed rule over bins with ≥ 10 samples | Hand-written per model | A rule keeps the sentence consistent with the diagram and reproducible. The 10-sample floor keeps near-empty bins from driving the claim. |
| Data for fitting a calibration correction | Out-of-fold probabilities (`oof_predictions.json`) | Part of the held-out test split | Fitting on test samples spends them: the samples used to fit a correction can no longer give an unbiased measure of it, and the per-population test support (12 to 23 samples) is already the minimum that makes per-population figures readable. Out-of-fold probabilities cost nothing extra; their mismatch with the deployed model is addressed by Open Question 6, not by borrowing test data. |

## Open Questions & Future Decisions

### Deferred
1. Split-conformal prediction sets — see § Deferred: Split-Conformal Prediction Sets.
2. Threshold for "poor" calibration. The working figure is ECE above 0.05, or any bin with at least 10 samples whose gap exceeds 0.10. The first measured model, `models/20261212-71985f/`, exceeds both (§ Measured Calibration), so the threshold has not yet had to separate a borderline case.
3. Temperature scaling fitted on out-of-fold probabilities (`oof_predictions.json`). Divide every log-probability by one fitted temperature T before the softmax, at inference (a single scalar in the bundle; one multiplication per class, within the inference-path tenet). Expected effect on `models/20261212-71985f/`: test ECE 0.115 → 0.092, mean confidence 0.473 → 0.446, accuracy unchanged. Cost: no retrain (T is fitted offline from the saved predictions), but a change across segments 04 (or an offline fitting script), 05 (applying T and recording it in `PredictionResult`), 07 and 08 (reporting calibrated and raw figures). It under-corrects for the reason in § Measured Calibration, so on its own it does not reach the 0.05 threshold.
4. Checking `--from-dir` inputs against `--run-id`: when `evaluation_report.json` carries `model_artifact_version`, the script could require it to equal `models/{run_id}/` and fail otherwise. Not yet specified.
5. Parsing `test_set.calibration` through training's `models.Calibration` model first, then applying the checks only reporting needs (contiguous equal-width bins covering [0, 1], counts summing to the test-set total), so the calibration shape is defined in one place (`docs/llds/04_model-training.md § Final Test-Set Evaluation`) rather than restated in this script's validation.
6. Deploying the average of the fold models, so out-of-fold predictions represent the deployed model. Training would ship the k fold models and inference would average their probabilities, instead of retraining one final model on all training data. Out-of-fold predictions would then come from the same models that serve predictions, so a temperature (or conformal threshold) fitted on them would transfer to the deployed model. This is the principled fix for the mismatch. Cost: about 5× the model evaluation per request (one per fold, with k = 5), plus SHAP attribution across the ensemble, a larger bundle, and one retrain. It would need checking against the Lambda's cold-start and 29-second limits (`docs/llds/06_deployment.md`).

## References

- `docs/high-level-design.md § Tenets`, `§ Key Design Decisions` — offline reporting, confidence-score meaning
- `docs/llds/04_model-training.md` — produces `evaluation_report.json` and, from Stage 2, `test_set.calibration`
- `docs/llds/05_prediction.md` — `model_artifact_version` format
- `docs/llds/07_ui.md § Model Performance` — consumes `evaluation.json`
- `docs/llds/06_deployment.md` — S3 artifact layout, deploy permissions
