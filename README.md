# Genomic Ancestry Pipeline — Spec-Driven Machine Learning

## Overview

The Genomic Ancestry Pipeline predicts a person's ancestral population from single-sample SNP genotype data, trained on the 1000 Genomes Project's 26 populations. It runs end to end on AWS: ingestion and training on SageMaker, serverless inference on Lambda behind an HTTP API, and a static demo site on GitHub Pages.

The machine-learning model is the workload; the engineering focus is on running it reliably: release checks that stop mismatched outputs from being published, validation and named errors at stage boundaries, reproducible reports, measured latency, and an evaluation that states the model's uncertainty. Every change is written as an EARS requirement first, and tests cite the requirements they check.

---

## Live Demo

<a href="https://mattjtravers.github.io/genomic-ancestry-pipeline/"><img src="assets/open-demo-button.svg" alt="Open Demo"/></a>

Pick one of the bundled samples to see its result instantly, or upload your own single-sample chromosome-15 VCF (GRCh37) and click **Run Prediction**. Each result shows the predicted ancestral population, a confidence score, and the genomic markers that contributed most to the prediction.

> **About response times:** the demo is a static page on GitHub Pages, so it loads immediately, and sample results are precomputed. Uploaded files go to the live inference API on AWS Lambda; the page warms it up as it loads, but the first prediction after a quiet period can still take a few extra seconds.

---

## Reliability and operations

* **Release gates.** The site build refuses to publish when the bundled sample results, the held-out samples' provenance, and the evaluation outputs name different model versions, or when a sample result is missing or unreadable ([bin/assemble_site.py](bin/assemble_site.py); `UI-UI-055`, `UI-UI-087`, `UI-UI-103`, `UI-UI-106` in [docs/specs/07_ui.md](docs/specs/07_ui.md)). CI runs the full test suite before the deploy job ([.github/workflows/ci.yaml](.github/workflows/ci.yaml)).
* **Verification over assumption.** The demo's samples are real 1000 Genomes individuals from the deployed model's held-out test split. Their membership is proven by rebuilding the split and reproducing the stored test confusion matrix cell for cell before anything is written ([heldout_samples.py](src/genomic_ancestry_pipeline/heldout_samples.py); `UI-UI-092`).
* **Validated boundaries, named errors.** Each stage hands the next a Pydantic-validated model ([models.py](src/genomic_ancestry_pipeline/models.py)), and bad input stops the run with a named error instead of continuing: malformed VCF structure (`IngestError`), unlabelled samples (`PreprocessingError`, `PREP-PROC-014`), invalid probability rows or an empty test split (`TrainingError`, `TRAIN-PROC-017`, `TRAIN-PROC-019`), and inconsistent variant coverage in a prediction (`PRED-PROC-023`).
* **Reproducible, atomic reports.** The evaluation report is byte-identical when rerun on the same inputs, is built in a temporary directory and swapped into place, and restores the previous output if the README update fails ([evaluation_reporting.py](src/genomic_ancestry_pipeline/evaluation_reporting.py); `EVAL-PROC-026`, `EVAL-PROC-030`, `EVAL-PROC-038`–`040` in [docs/specs/08_evaluation-reporting.md](docs/specs/08_evaluation-reporting.md)).
* **Operability.** The deploy script checks `GET /health` after every deploy and fails on anything but HTTP 200 ([bin/04_deploy.sh](bin/04_deploy.sh); `DEPLOY-BE-044`, `045`). The Lambda writes JSON logs to CloudWatch with 14-day retention, every error response logs its error code, detail and API Gateway request ID (`DEPLOY-BE-022`), and every prediction logs how many of the model's variants the input supplied (`PRED-PROC-021`). See [docs/specs/06_deployment.md](docs/specs/06_deployment.md).
* **Cost and latency trade-offs.** A static site, precomputed sample results and a warm-up request on page load (`UI-UI-027`) replace always-on compute. The API is throttled to 2 requests per second (burst 10) ([template.yaml](template.yaml)). Measured cold starts: 9.1–13.9 s for the first request after a deploy, 2.2–3.5 s for later ones ([docs/llds/06_deployment.md § Cold start](docs/llds/06_deployment.md#cold-start)).
* **Lean inference image.** The Lambda image installs only what inference imports (XGBoost, NumPy, Pydantic, boto3); scikit-learn and pandas stay out of it, and a test checks that inference imports without them ([Dockerfile.predict](Dockerfile.predict), [tests/test_dockerfile_predict.py](tests/test_dockerfile_predict.py)).
* **Spec-driven changes.** The repo follows Linked-Intent Development (LID): every change, bug fixes included, flows one way from the high-level design ([docs/high-level-design.md](docs/high-level-design.md)) to a component design ([docs/llds/](docs/llds/)), then to EARS requirements with stable IDs ([docs/specs/](docs/specs/)), then to failing tests, then to code. Tests and code cite the requirement IDs they implement in `@spec` comments, so each behaviour can be traced back to its design.

### Uncertainty quantification

A model's output isn't trusted until its uncertainty is measured. The pipeline reports per-population performance with each population's test support, accuracy against chance, the top three population probabilities for every prediction, how many of the model's variants each input supplied, and calibration. The current model was measured as over-confident (expected calibration error about 0.11) and is published with that caveat rather than tuned away ([Measured Calibration](docs/llds/08_evaluation-reporting.md#measured-calibration)).

---

## Architectural Blueprint

```text
[1000 Genomes public S3: chr15 VCF + sample info]
            │  bin/02_ingest.sh (anonymous read)
            ▼
┌──────────────────────────────┐
│ Data Ingestion               │ ──► Keeps bi-allelic SNPs; copies the VCF and sample info
└──────────────┬───────────────┘
               │ (Raw data → Amazon S3 data/raw/)
               ▼
┌──────────────────────────────┐
│ SageMaker Training Job       │     One container, bin/03_train.sh:
│                              │ ──► Load: VCF header and record structure validated
│                              │ ──► Preprocessing: per-population 80/20 split, missingness
│                              │     filter, training-split median imputation
│                              │ ──► Features: MAF, zero-variance, chi-squared top-N
│                              │ ──► Training: XGBoost, 5-fold CV, one held-out test
│                              │     evaluation with calibration
└──────────────┬───────────────┘
               │ (Model artifacts, evaluation report, test and out-of-fold
               │  predictions → Amazon S3 models/{run_id}/)
       ┌───────┴──────────────────────────┐
       ▼                                  ▼
┌──────────────────────┐   ┌──────────────────────────────┐
│ AWS SAM Deployment   │   │ Evaluation Reporting         │ ──► Metrics table, confusion-matrix
│ (bin/04_deploy.sh)   │   │ (bin/07)                     │     heatmap, reliability diagram
└──────────┬───────────┘   └──────────────┬───────────────┘
           │ Lambda + HTTP API            │ (Committed reports/evaluation/ and README)
           │ (POST /predict, GET /health) │
           │                              │   Held-out samples (bin/08) and precomputed
           │                              │   results (bin/06) → committed samples/
           ▼                              ▼
 [Static site on GitHub Pages] ◄── built by bin/assemble_site.py, which checks that the
                                   samples and evaluation name the same model version
```

Only raw data and model outputs are stored in S3; preprocessing and feature engineering run inside the training job and their intermediate results are not persisted. The live site calls the API for uploads and reads everything else from files committed to the repository.

---

## Features

* **Release checks and deploy verification:** the site build refuses mismatched model versions, and every deploy ends with a health check that must return HTTP 200.
* **Infrastructure as code for the serving path:** the AWS SAM template defines the HTTP API (with CORS and throttling), the Lambda function, its IAM role and its log group. The S3 bucket, the SageMaker role and the ECR repositories are created by the scripts in [bin/](bin/).
* **CloudWatch logging:** the Lambda emits structured JSON logs at INFO, with error responses logged against the API Gateway request ID. No CloudWatch alarms or alerting are configured.
* **Validated stage boundaries:** Pydantic models define each handoff between stages, and malformed input raises a named error rather than being passed on.
* **Cloud training:** a SageMaker training job runs ingestion parsing, preprocessing, feature engineering, training and evaluation in one container; Amazon S3 stores the raw data and the versioned model artifacts.
* **Static demo with precomputed results:** GitHub Pages serves the site, bundled samples render without calling the API, and uploads go to the live inference endpoint.

---

## Evaluation

<!-- evaluation:start -->
Figures below describe model `models/20261212-71985f/` (generated by `bin/07_report_evaluation.py`).

**Held-out test set, 502 samples:** accuracy 36% over 26 populations (chance 4%); accuracy 90% over 5 super-populations (chance 20%); macro F1 0.34; cross-validation macro F1 0.35 ± 0.02.

Confidence is the model's probability for the predicted population, out of 26 populations.

**Caveats**

- Test support per population ranges from 12 to 23 samples (median 20); no population has fewer than 5. Per-population figures are noisy at these sample sizes.
- The model uses chromosome 15 only, which limits how well it separates closely related populations.

| Population | Super-population | Precision | Recall | F1 | n |
|---|---|---:|---:|---:|---:|
| ACB | AFR | 0.20 | 0.21 | 0.21 | 19 |
| ASW | AFR | 0.00 | 0.00 | 0.00 | 12 |
| ESN | AFR | 0.38 | 0.45 | 0.41 | 20 |
| GWD | AFR | 0.48 | 0.48 | 0.48 | 23 |
| LWK | AFR | 0.55 | 0.60 | 0.57 | 20 |
| MSL | AFR | 0.30 | 0.18 | 0.22 | 17 |
| YRI | AFR | 0.37 | 0.50 | 0.42 | 22 |
| CLM | AMR | 0.10 | 0.05 | 0.07 | 19 |
| MXL | AMR | 0.29 | 0.15 | 0.20 | 13 |
| PEL | AMR | 0.52 | 0.71 | 0.60 | 17 |
| PUR | AMR | 0.45 | 0.43 | 0.44 | 21 |
| CDX | EAS | 0.69 | 0.47 | 0.56 | 19 |
| CHB | EAS | 0.34 | 0.48 | 0.40 | 21 |
| CHS | EAS | 0.21 | 0.24 | 0.22 | 21 |
| JPT | EAS | 0.70 | 0.76 | 0.73 | 21 |
| KHV | EAS | 0.62 | 0.40 | 0.48 | 20 |
| CEU | EUR | 0.14 | 0.10 | 0.12 | 20 |
| FIN | EUR | 0.44 | 0.55 | 0.49 | 20 |
| GBR | EUR | 0.16 | 0.22 | 0.19 | 18 |
| IBS | EUR | 0.12 | 0.10 | 0.11 | 21 |
| TSI | EUR | 0.32 | 0.48 | 0.38 | 21 |
| BEB | SAS | 0.25 | 0.18 | 0.21 | 17 |
| GIH | SAS | 0.50 | 0.62 | 0.55 | 21 |
| ITU | SAS | 0.24 | 0.25 | 0.24 | 20 |
| PJL | SAS | 0.27 | 0.32 | 0.29 | 19 |
| STU | SAS | 0.24 | 0.20 | 0.22 | 20 |
| Macro average | | 0.34 | 0.35 | 0.34 | 502 |

![Held-out test confusion matrix, coloured by share of each true population](reports/evaluation/confusion_matrix.png)

**Most often confused pairs** (A ↔ B: total (A→B / B→A), where A→B counts true A predicted as B):

1. CHS ↔ CHB: 20 (11 / 9)
2. ACB ↔ YRI: 11 (8 / 3)
3. STU ↔ BEB: 11 (6 / 5)
4. FIN ↔ GBR: 10 (5 / 5)
5. ITU ↔ PJL: 10 (5 / 5)

**Calibration**

![Reliability diagram](reports/evaluation/reliability.png)

The model is over-confident, most between 60% and 70% confidence (accuracy 40% vs 65% predicted). Expected calibration error (ECE): 0.11.
<!-- evaluation:end -->

---

## Build & Health Status

The pipeline's integrity and test suites are automatically verified on every commit:

![CI Status](https://github.com/mattjtravers/genomic-ancestry-pipeline/actions/workflows/ci.yaml/badge.svg?branch=main)
