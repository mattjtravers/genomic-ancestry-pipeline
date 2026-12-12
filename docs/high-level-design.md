# High-Level Design: Genomic Ancestry Pipeline

## Problem

 Building machine learning pipelines can be a siloed process — business analysts, data scientists, and software engineers each maintain separate artifacts with no enforced traceability between intent and implementation. This project predicts ancestral population from raw SNP (single nucleotide polymorphism) data using the 1000 Genomes Project cohorts as training labels, and addresses both the ML prediction task and the process problem by using [Linked-Intent Development (LID)](https://github.com/jszmajda/lid) to unify intent from requirements through production code in a single "Spec-to-Production" lifecycle.

## Approach

- **Input**: Raw SNP data from the public [1000 Genomes Project](https://www.internationalgenome.org/) dataset; the model uses chromosome 15 (GRCh37) only
- **Labels**: the 26 1000 Genomes populations, which group into five super-populations (AFR, AMR, EAS, EUR, SAS)
- **Model**: XGBoost (gradient boosted decision trees)
- **Preprocessing**: Median imputation for missing genotype values
- **Validation**: K-fold cross-validation, plus one evaluation on a held-out 20% test split stratified by population (a few dozen samples per population at most)
- **Output**: Ancestral population prediction + confidence score, traceable to specific genomic markers, plus how many of the model's variants the input actually supplied
- **Confidence score**: the model's probability for the predicted population, out of 26 populations. It is the model's raw probability; whether that probability is well calibrated is measured and reported, not assumed
- **Evaluation**: Accuracy over the 26 populations and over the 5 super-populations, set against the 1-in-26 chance baseline, per-population precision, recall, F1 and support, macro averages, the confusion matrix, and (from test-set probabilities) calibration — published in the README and on the site, labelled with the model version they describe

## Target Users

Three personas collaborate on this pipeline:

| Persona | Domain | Role |
|---|---|---|
| **Business Analyst** | Intent | Defines the population labels the model predicts, interprets confidence scores, requires marker traceability |
| **Data Scientist** | Rigor | Owns model selection, validation methodology, and evaluation metrics |
| **Software Engineer** | Integrity | Owns infrastructure (AWS S3/Lambda/SageMaker), data contracts (Pydantic), and test coverage (EARS-driven TDD) |

## Goals

- Predict ancestral population from SNP data with per-prediction confidence scores
- Trace every prediction to the contributing genomic markers
- Show the model's uncertainty plainly to a non-specialist: how well it does per population and where it confuses populations, what the confidence score means, and how much of the input the model actually saw
- Enforce data schemas and validation at every pipeline stage via Pydantic
- Demonstrate a single "Spec-to-Production" LID lifecycle that replaces compartmentalized ML development

## Non-Goals

- Guaranteed low-latency inference: there is no provisioned capacity, so the first live prediction after an idle period may wait on a cold start
- Support for omics data types beyond SNPs (e.g., RNA-seq, methylation) — deferred
- Clinical diagnostic use (research and demonstration scope only)
- Precise per-population performance figures: each population has at most a few dozen test samples, so per-population metrics are published with their support and that caveat, not treated as reliable estimates
- Production-hardened UI (the static site is a demo interface, not a production web app)

## Tenets

- When a figure could mislead a non-specialist, put its caveat next to it, even at the cost of a cleaner page.
- The inference path computes only what a single prediction needs. Aggregate evaluation, reporting and diagnostics run offline, in training or `bin/` scripts.

## System Design

```
1. Data Ingestion      — fetch SNP data from S3 (1000 Genomes)
2. Preprocessing       — median imputation, Pydantic schema validation
3. Feature Engineering — SNP encoding, marker selection
4. Model Training      — XGBoost with k-fold cross-validation; records CV and held-out test metrics
                         (and test-set probabilities for calibration) in evaluation_report.json
5. Evaluation Reporting — offline script turns a model's saved evaluation_report.json into the published
                         evaluation: README table and figures, plus a JSON summary the site build reads
6. Prediction          — ancestral population label + confidence score + marker contribution trace
                         + variant coverage
7. Deployment          — S3 storage, SageMaker training job, Lambda execution, IAM
8. UI                  — static HTML/JS site on GitHub Pages; Business Analyst submits SNP data and views
                         predictions and the model's published performance
```

Evaluation Reporting runs on a developer machine after training, never inside the training job or the Lambda. Its outputs are committed to the repository, each stamped with the `model_artifact_version` it describes, so the README and the site always show which model the figures belong to.

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| ML algorithm | Open-source XGBoost | Handles sparse SNP features well; produces per-sample SHAP values for marker traceability; custom SageMaker container gives full control over training logic and artifact format. |
| Missing data | Median imputation | Simple, robust baseline for genotype missingness |
| Validation strategy | K-fold cross-validation | Prevents overfitting on the relatively small 1000 Genomes cohort |
| Schema enforcement | Pydantic | Catches malformed data at every pipeline boundary |
| Workload split | Local data pull/prep → S3 → SageMaker training → S3 → Lambda inference | Deliberate use of each AWS service where it is the industry-standard fit; data acquisition stays local, training and inference are cloud-only |
| Inference IaC | AWS SAM (`template.yaml` + `samconfig.toml`) | Showcases SAM; clean fit for packaging Lambda + API Gateway as a single deployable stack |
| Training launch | SageMaker Python SDK (`sagemaker.estimator.Estimator`) from a local launcher script | Industry-standard programmatic interface for SageMaker training; treats training as the imperative one-shot job it is, rather than forcing it into declarative CloudFormation |
| UI framework | Static HTML/JS, calling the inference API directly from the browser | The UI is thin (pick a VCF, POST it, render a result), so it needs no server-side runtime; a static page loads instantly and costs nothing to host. Streamlit was rejected because it needs a running Python server, which means either an always-on host or a sleeping one with a wake-up wait. |
| UI delivery | GitHub Pages, deployed by GitHub Actions | Permanent public URL served from a CDN with no server to wake, so demo visitors see the page immediately; free; lives in the same repo as the code, so sample files ship with the site. Streamlit Community Cloud was rejected because it puts idle apps to sleep and a visitor must wait for the app to wake up, which is too slow for a demo visitor. EC2 and GitHub Codespaces were rejected as cost and setup burdens for a non-technical audience. |
| Inference cold-start mitigation | Precomputed results for the bundled samples, plus a warm-up request to the API on page load | Lambda cold start (container pull plus model load) is the only remaining wait. Sample selections, the one-click path for visitors without their own VCF, return instantly from precomputed results. Uploaded files go to the live API and may wait on a cold start after an idle period; the page-load warm-up starts that cold start while the visitor chooses a file. A scheduled keep-warm ping and provisioned concurrency were rejected: both pay to keep Lambda warm around the clock for a demo that is idle most of the time. |
| Evaluation reporting | An offline script derives every published figure from the model's saved `evaluation_report.json`; its outputs (markdown table, PNG figures, JSON summary) are committed, and the site build reads the JSON | Training already records the raw evaluation (confusion matrices, F1, and test-set probabilities), so presentation can change without a retrain. Computing figures inside the training job would tie every wording or layout change to a SageMaker run; computing them in the browser would duplicate the metric logic in JavaScript and leave the README without figures. Plotting libraries stay in the script's environment, out of the inference image. |
| Confidence score meaning | Uncalibrated maximum class probability, defined to users in one line ("the model's probability for the predicted population, out of 26 populations"); calibration is measured and published, and a correction (temperature scaling) is applied only if measurement shows it is needed | A probability is the most interpretable single number for a non-specialist, but XGBoost probabilities are not guaranteed calibrated. Measuring first avoids adding a correction step to training and inference that may not be needed. |
| Variant coverage | Every prediction reports how many of the model's variants the input supplied with a readable genotype; the site warns when coverage is low rather than refusing the input | Missing variants are filled with training medians, which pull a prediction toward the training average, so low coverage is the main reason a confident-looking prediction can be weak. A refusal threshold would need calibration against real inputs the project does not have; a visible caution informs the user without rejecting files that may still predict well. |
| Development process | LID (EARS → Tests → Code) | Collapses BA/DS/Eng silos into one traceable artifact chain |
| Identifier names that say "phenotype" | Keep `predicted_phenotype` in `PredictionResult`, the `PHENO_*` environment and repository variables (`PHENO_API_ENDPOINT`, `PHENO_S3_BUCKET`, …), and the `phenotype-*` AWS resource names (the `phenotype-inference` stack, ECR repository, and `phenotype-inference-*` Lambda and log group; the `phenotype-inference-alerts` SNS topic and `phenotype-inference-api-5xx` CloudWatch alarm, which share the stack's prefix so its resources stay together in the AWS console; the `phenotype-pipeline-demo` bucket; the `phenotype-pipeline-training` ECR repository; the `phenotype-sagemaker-role` IAM role) unchanged, although the prediction target is ancestral population. Prose, comments, and docs describe the target as ancestral population. | Renaming them is cosmetic and would break things that are live: the API response field the site and any other client reads, the published precomputed sample results, the CI repository variable the site deploy reads, and the deployed stack (CloudFormation replaces a renamed function and its log group; an S3 bucket cannot be renamed, so its artifacts would have to be copied to a new one). |

## Cross-Cutting Code Standards

Three engineering standards apply uniformly across every code-generating segment. They exist to make the codebase reviewable by humans and operable in production. The HLD is their canonical declaration; conformance is enforced at code-review time rather than via a dedicated arrow segment.

| Code Standard | Rule | Rationale |
|---|---|---|
| Function and class documentation | **Google-style docstrings** on every public function and class, declaring `Args`, `Returns`, `Raises` (and `Yields` for generators). Private helpers may use a one-line summary. | The codebase is reviewed by humans (interview, code-review, audit contexts); structured docstrings are the lowest-friction way to make intent legible without reading the implementation. Tooling (Sphinx, mkdocs, IDE hovers) all consume this format. |
| Inline comments | Reserved for **non-obvious "why"**: hidden constraints, workarounds, ordering invariants, subtle correctness conditions. No "what" comments — identifier names already carry that. | Comments rot; identifiers don't (the linter catches stale names). Only commit a comment if removing it would leave a future reader confused. |
| Production observability | All server-side code (data pull, training, the inference Lambda) emits **structured logs to stdout/stderr** suitable for ingestion by Splunk / CloudWatch Logs Insights / equivalent aggregators. Every error path emits a `logger.error` line carrying enough context (operation, identifiers, exception type, request/run id) for a developer to triage from log output alone, without re-running the failing code. | Production code is debugged from logs, not from interactive sessions. If an operator can't determine *which operation failed, on what input, with what cause* from a single log line, the log line is insufficient. This is a non-negotiable, demo or otherwise. The browser client is out of this standard's scope: it has no stdout reaching an aggregator, and every request it makes is logged server-side by the Lambda. Its console logging is defined in `docs/llds/07_ui.md`. |

The two standards together mean: *any function a human reads should explain what it does to a human, and any failure a human investigates should explain itself in the log stream.*

## Success Metrics

- Precision, recall, F1 and support on the held-out test set reported per population, with macro averages and the CV macro-F1 mean ± std, in the README and on the site
- Calibration of the confidence score (expected calibration error and a reliability diagram) reported from held-out test-set probabilities
- 100% of predictions include a confidence score and variant coverage
- 100% of predictions traceable to contributing SNP markers
- All EARS specs have corresponding passing tests

## References

- [1000 Genomes Project](https://www.internationalgenome.org/)
- [Linked-Intent Development](https://github.com/jszmajda/lid)
- [README.md](../README.md) — persona constraints and vision statement
