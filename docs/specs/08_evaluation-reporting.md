# Evaluation Reporting Specs

All specs in this file apply to `bin/07_report_evaluation.py` and the module it runs, `src/genomic_ancestry_pipeline/evaluation_reporting.py` ("the script"), unless a spec names another artifact. "The test confusion matrix" means `test_set.confusion_matrix` in the input `evaluation_report.json`, read with rows as true populations and columns as predicted populations. "The output directory" means the `--out` directory, default `reports/evaluation/`. "The README" means the `--readme` file, default `README.md`.

## Inputs

- [x] **EVAL-PROC-001**: When run with `--run-id R` and without `--from-dir`, the script shall read `evaluation_report.json` and `label_encoder.json` from `s3://{B}/models/R/`, where `B` is the `--bucket` value or, when `--bucket` is not given, the `PHENO_S3_BUCKET` environment variable.
- [x] **EVAL-PROC-002**: When run with `--from-dir D`, the script shall read `evaluation_report.json` and `label_encoder.json` from directory `D` and shall make no S3 request.
- [x] **EVAL-PROC-003**: When run with `--run-id R`, whether its inputs come from S3 or from `--from-dir`, the script shall record the string `models/R/` as the model version in `evaluation.json` (`model_artifact_version`), in the README section, and in the title of every PNG figure it writes.
- [x] **EVAL-PROC-036**: If the script is run without `--run-id`, then it shall exit non-zero with an error message stating that `--run-id` is required, shall make no S3 request, and shall not modify the output directory or the README.

## Input Validation

Each validation failure leaves the output directory and the README unmodified (`EVAL-PROC-040`).

- [x] **EVAL-PROC-004**: If the input `evaluation_report.json` has no `test_set`, then the script shall exit non-zero with an error message stating that held-out test metrics are missing.
- [x] **EVAL-PROC-005**: If the test confusion matrix is not square, or `label_encoder.json` does not have exactly as many entries as the test confusion matrix has rows, then the script shall exit non-zero with an error message stating the two sizes.
- [x] **EVAL-PROC-006**: If any `label_encoder.json` value is not one of the 26 1000 Genomes population codes listed in `EVAL-PROC-016`, then the script shall exit non-zero with an error message naming that value.
- [x] **EVAL-PROC-007**: If any population's F1 recomputed from the test confusion matrix (per `EVAL-PROC-009`) differs from that population's `test_set.f1_per_class` value by more than 1e-9, then the script shall exit non-zero with an error message naming the population and both values.
- [x] **EVAL-PROC-008**: If `test_set.calibration` is present and any of the following holds, then the script shall exit non-zero with an error message naming the failed condition: a field is missing or has the wrong type; `ece` is outside [0, 1]; the bins are not contiguous equal-width intervals whose union is exactly [0, 1]; a bin's `count` is negative; a bin with `count` above 0 has a null `mean_confidence` or `accuracy`, or one outside [0, 1]; a bin with `count` 0 has a non-null `mean_confidence` or `accuracy`; or the bin counts do not sum to the total of the test confusion matrix.

## Derived Metrics

- [x] **EVAL-PROC-009**: The script shall compute, for each population *i* from the test confusion matrix `C`: support as row sum `Σ_j C[i][j]`; precision as `C[i][i] / Σ_k C[k][i]`, or 0 when that column sum is 0; recall as `C[i][i]` divided by support, or 0 when support is 0; and F1 as the harmonic mean of precision and recall, or 0 when both are 0.
- [x] **EVAL-PROC-010**: The script shall compute test-set accuracy as the sum of the test confusion matrix's diagonal divided by the sum of all its cells.
- [x] **EVAL-PROC-011**: The script shall compute macro precision, macro recall, and macro F1 as the unweighted means of the per-population values over every population in `label_encoder.json`.
- [x] **EVAL-PROC-012**: The script shall compute super-population accuracy as the number of test samples whose predicted population belongs to the same super-population (per `EVAL-PROC-016`) as their true population, divided by the total number of test samples.
- [x] **EVAL-PROC-013**: The script shall report the chance baseline as `1 / K`, where `K` is the number of entries in `label_encoder.json`.
- [x] **EVAL-PROC-037**: The script shall report the super-population chance baseline as `1 / S`, where `S` is the number of distinct super-populations (per `EVAL-PROC-016`) among the populations in `label_encoder.json`.
- [x] **EVAL-PROC-014**: The script shall report the cross-validation macro F1 as the input's `aggregate.f1_macro_mean` and `aggregate.f1_macro_std`, copied without recomputation.
- [x] **EVAL-PROC-015**: The script shall order populations in the metrics table, in the per-population rows of `evaluation.json`, and on both axes of the confusion-matrix heatmap by super-population in the order AFR, AMR, EAS, EUR, SAS, and within each super-population alphabetically by population code.
- [x] **EVAL-PROC-016**: The script shall assign populations to super-populations as follows: AFR — ACB, ASW, ESN, GWD, LWK, MSL, YRI; AMR — CLM, MXL, PEL, PUR; EAS — CDX, CHB, CHS, JPT, KHV; EUR — CEU, FIN, GBR, IBS, TSI; SAS — BEB, GIH, ITU, PJL, STU.
- [x] **EVAL-PROC-017**: The script shall list as most-often-confused pairs the first 5 unordered population pairs {a, b}, a ≠ b, with a non-zero total `C[a][b] + C[b][a]` in the test confusion matrix, after ordering them by total descending and then per `EVAL-PROC-019`, so that the list has fewer than 5 entries when fewer than 5 pairs have a non-zero total.
- [x] **EVAL-PROC-018**: The script shall present each confused pair as `A ↔ B: total (A→B / B→A)`, where `A→B` is the number of test samples of true population A predicted as B, A is the population whose direction count is larger, and A is the alphabetically earlier code when the two direction counts are equal.
- [x] **EVAL-PROC-019**: When two confused pairs have equal totals, the script shall order them by the alphabetically earlier code of each pair, then by the later code.
- [x] **EVAL-PROC-020**: The script shall compute the minimum, maximum, and median of per-population test support, where the median of an even number of values is the mean of the two middle values.

## Calibration

- [x] **EVAL-PROC-021**: If the input has no `test_set.calibration`, then the script shall write `calibration: null` in `evaluation.json`, shall not write `reliability.png`, and shall state "Calibration has not been measured for this model." in the README section.
- [x] **EVAL-PROC-022**: When the input has a valid `test_set.calibration`, the script shall write `reliability.png`, plotting for each bin with `count` above 0 its `accuracy` against its `mean_confidence`, together with the line of perfect calibration (accuracy equals confidence) and each plotted bin's count.
- [x] **EVAL-PROC-023**: When the input has a valid `test_set.calibration` with at least one bin of 10 or more samples, the script shall state that the model is "over-confident" if the count-weighted mean of (`mean_confidence` − `accuracy`) over bins with 10 or more samples is 0.02 or more, "under-confident" if it is −0.02 or less, and "close to calibrated" otherwise.
- [x] **EVAL-PROC-024**: When the input has a valid `test_set.calibration` with at least one bin of 10 or more samples, the interpretive sentence shall name, among bins with 10 or more samples, the bin with the largest absolute difference between `mean_confidence` and `accuracy`, giving its confidence range, its accuracy, and its mean confidence as whole-number percentages.
- [x] **EVAL-PROC-025**: If the input has a `test_set.calibration` in which no bin has 10 or more samples, then the interpretive sentence shall state that there are too few test samples per bin to interpret calibration.

## Writing Outputs

- [x] **EVAL-PROC-026**: The script shall write every output file to a temporary directory and, only after every output file has been written, move the existing output directory aside as a backup and move the temporary directory into its place, then update the README.
- [x] **EVAL-PROC-038**: If the README update fails after the output directory has been replaced, then the script shall remove the new output directory and restore the backup, leaving the output directory and the README as they were before the run.
- [x] **EVAL-PROC-039**: When the README update succeeds, the script shall delete the backup of the previous output directory.
- [x] **EVAL-PROC-040**: If the script fails before the output directory is replaced, then it shall leave the output directory and the README as they were before the run.
- [x] **EVAL-PROC-027**: After a successful run, the output directory shall contain only the files written by that run.
- [x] **EVAL-PROC-028**: When the script updates the README, it shall replace only the text between the `<!-- evaluation:start -->` and `<!-- evaluation:end -->` markers and shall leave every other byte of the README unchanged.
- [x] **EVAL-PROC-029**: If the README does not contain exactly one `<!-- evaluation:start -->` marker followed by exactly one `<!-- evaluation:end -->` marker, then the script shall exit non-zero with an error message naming the README, without modifying the output directory or the README.
- [x] **EVAL-PROC-030**: When run twice on the same input files with the same installed matplotlib version, the script shall produce byte-identical files in the output directory and a byte-identical README.
- [x] **EVAL-PROC-031**: The script shall render figures with matplotlib's `Agg` backend at 100 dpi, with a figure size of 12 × 10 inches for `confusion_matrix.png` and 6 × 6 inches for `reliability.png`, and shall save each PNG with `metadata={"Software": None}`.

## Output Contents

- [x] **EVAL-DATA-001**: `evaluation.json` shall contain `model_artifact_version`; `n_populations`, the number of entries in `label_encoder.json`; the test-set total `n`; `accuracy`; `chance_baseline`; `super_population_accuracy`; `super_population_chance_baseline`; `macro_precision`, `macro_recall`, and `macro_f1`; `cv_f1_macro_mean` and `cv_f1_macro_std`; `support_min`, `support_max`, and `support_median`; `populations`, a list of objects with `population`, `super_population`, `precision`, `recall`, `f1`, and `support` in the order of `EVAL-PROC-015`; `confused_pairs`, a list of objects with `a`, `b`, `total`, `a_to_b`, `b_to_a`, `a_support`, and `b_support` in the order of `EVAL-PROC-017` and `EVAL-PROC-019`; and `calibration`, either null or an object with `ece`, `bins`, and `interpretation`.
- [x] **EVAL-DATA-002**: `metrics.md` shall contain a markdown table with one row per population, in the order of `EVAL-PROC-015`, with columns population, super-population, precision, recall, F1, and n, followed by a macro-average row, with every metric value formatted to 2 decimal places.
- [x] **EVAL-DATA-003**: `confusion_matrix.png` shall show the test confusion matrix with cells coloured by row fraction (cell count divided by the row's support), each cell annotated with its raw count, lines separating the super-population blocks, and each axis labelled with population codes grouped under their super-population.
- [x] **EVAL-DATA-004**: The README section written by the script shall contain, in this order: the model version; a summary line; the confidence-score definition; the caveats; the metrics table from `metrics.md`, inside a `<details>` element without the `open` attribute whose `<summary>` reads "Per-population metrics (K populations)", with K the number of entries in `label_encoder.json`; the confusion-matrix heatmap image `reports/evaluation/confusion_matrix.png`; the most-often-confused pairs as a numbered list; and the calibration result (the reliability diagram image and interpretive sentence, or the statement of `EVAL-PROC-021`).
- [x] **EVAL-DATA-005**: The README section's summary line shall state test-set accuracy as a whole-number percentage with the chance baseline beside it, super-population accuracy as a whole-number percentage with the super-population chance baseline beside it, macro F1 to 2 decimal places, and the cross-validation macro F1 as mean ± std to 2 decimal places.
- [x] **EVAL-DATA-006**: The README section shall state the confidence-score definition as "Confidence is the model's probability for the predicted population, out of K populations.", where K is the number of entries in `label_encoder.json`.
- [x] **EVAL-DATA-007**: The README section shall state the per-population test support's minimum, maximum, and median, shall name every population with fewer than 5 test samples, and shall state that per-population figures are noisy at these sample sizes.
- [x] **EVAL-DATA-008**: The README section shall state that the model uses chromosome 15 only, which limits how well it separates closely related populations.

## Dependencies and Logging

- [x] **EVAL-PROC-032**: `src/genomic_ancestry_pipeline/evaluation_reporting.py` shall import matplotlib only inside the functions that draw figures, so that importing the module succeeds when matplotlib cannot be imported.
- [x] **EVAL-PROC-033**: matplotlib shall be declared only in the `dev` dependency group of `pyproject.toml`, not in the project's main dependencies.
- [x] **EVAL-PROC-034**: The script shall emit an `INFO` log line at start containing the run ID and the input source (the S3 prefix or the `--from-dir` path), and one `INFO` log line per output file written.
- [x] **EVAL-PROC-035**: If the script fails, then it shall emit an `ERROR` log line containing the operation that failed, the run ID, the exception type, and the error message.
