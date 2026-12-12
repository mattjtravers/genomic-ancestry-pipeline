# Deployment

## Context and Design Philosophy

This component owns all AWS infrastructure concerns: S3 bucket structure, SageMaker training job configuration, Lambda inference wrapper, alerting on inference failures, and IAM policies.

The two AWS execution environments have distinct roles:
- **SageMaker Training Job** — canonical environment for training; runs `genomic_ancestry_pipeline.sagemaker_train` in a custom container built from `Dockerfile.train`
- **Lambda** — inference only; loads the trained model artifact from S3 and serves predictions; packaged as a container image built from `Dockerfile.predict`

The deployment layer is a thin wrapper. It does not contain ML logic. It adapts the pipeline's interfaces to these two AWS execution environments.

**Region.** All AWS resources (S3 bucket, ECR repository, SageMaker training jobs, Lambda + API Gateway stack) live in **`us-east-1`**. The SAM stack region, the SageMaker SDK's session region, and the S3 bucket region must all match — the launcher and `samconfig.toml` both pin `us-east-1` explicitly; cross-region deployment is not supported.

**Failure philosophy.** This component fails loudly. There is no silent retry, no degraded mode, no fallback artifact. When training fails, deployment halts. When inference cannot load a model, it returns a 5xx error with a clear log line, not a stale prediction. The cost of a noisy failure (one bad request) is much smaller than the cost of a silently wrong prediction.

## S3 Bucket Structure

All pipeline data lives under a single S3 bucket (name configurable via environment variable `PHENO_S3_BUCKET`):

```
s3://{bucket}/
  data/
    raw/          ← downloaded 1000 Genomes VCF files and sample metadata
  models/
    {run_id}/
      model.json
      feature_registry.json
      imputation_medians.json
      evaluation_report.json
      label_encoder.json
      test_predictions.json    ← training output for offline analysis; not read by inference
      oof_predictions.json     ← training output for offline analysis; not read by inference
  logs/
    training/
    inference/
```

`run_id` is a timestamp + short UUID (e.g., `20240115-a3f2c1`). This enables multiple model versions to coexist without overwriting.

## Container Images

The pipeline uses two distinct container images — one for SageMaker training, one for Lambda inference. They share Python 3.12 and the same `src/genomic_ancestry_pipeline/` package source but have incompatible base images and entry-point contracts.

| Image | Dockerfile | Base image | Entry point | Published to ECR by |
|---|---|---|---|---|
| Training | `Dockerfile.train` | `python:3.12-slim` | `python -m genomic_ancestry_pipeline.sagemaker_train` | `bin/03_train.sh` (before each training run) |
| Inference | `Dockerfile.predict` | `public.ecr.aws/lambda/python:3.12` | `genomic_ancestry_pipeline.deployment.lambda_handler` | `sam build && sam deploy` (step 4) |

**Training image** (`Dockerfile.train`): installs runtime ML dependencies (XGBoost, scikit-learn, pandas, NumPy, Pydantic, boto3), copies `src/genomic_ancestry_pipeline/` to `/opt/ml/code/genomic_ancestry_pipeline/`, and sets `PYTHONPATH=/opt/ml/code`. Built and pushed to the ECR repository `phenotype-pipeline-training` by `bin/03_train.sh`; the resulting URI is exported as `PHENO_TRAINING_IMAGE_URI` for the training launcher.

**Inference image** (`Dockerfile.predict`): built from the AWS Lambda Python 3.12 base, which bundles the Lambda Runtime Interface Client as `ENTRYPOINT`. Its `pip install` names only what inference imports — `xgboost-cpu`, NumPy, Pydantic, and boto3 (their own dependencies, such as SciPy, come with them) — and copies `src/genomic_ancestry_pipeline/` to `${LAMBDA_TASK_ROOT}`. Training-only libraries (`sagemaker`, scikit-learn, pandas) and requests are left out, because every installed library that `xgboost` or the handler imports adds to the cold start (§ Cold start). `xgboost-cpu` is the CPU-only build of the same XGBoost release: Lambda has no GPU, and the default `xgboost` wheel carries a GPU-enabled native library plus the NVIDIA NCCL package, several hundred megabytes that a cold container would otherwise pull from ECR. The training image keeps the default `xgboost` wheel. Published automatically by `sam build && sam deploy`.

The two images are kept separate because Lambda requires the Lambda RIC as `ENTRYPOINT` and SageMaker requires a training script as `CMD`; combining them into one image would require entry-point switching logic and obscure both contracts.

## SageMaker Training Job

Training runs as a SageMaker Training Job using the custom training container built from `Dockerfile.train`. The container entry point is `genomic_ancestry_pipeline.sagemaker_train` (invoked as `python -m genomic_ancestry_pipeline.sagemaker_train`), which reads pipeline parameters from the environment variables injected by the launcher and orchestrates the full training pipeline in sequence: `load_raw_dataset` → `preprocess` → `build_feature_matrix` → `train` → `save_artifact`.

Key configuration:
- **Instance type**: `ml.m5.2xlarge` (8 vCPU, 32 GB RAM) — sufficient for 1000 Genomes scale
- **Input channels**: S3 URIs for raw data (the container reads directly from S3 via boto3; the SageMaker channel is declared but not used for local file access)
- **Output path**: S3 model artifact path
- **Environment variables**: `PHENO_S3_BUCKET`, `MODEL_RUN_ID`, `K_FOLDS`, `MAF_THRESHOLD`, `TOP_N`, `RANDOM_STATE`

SageMaker is used for training only. Inference runs in Lambda (see below).

### Training Launch

Training jobs are launched programmatically via the **SageMaker Python SDK** (`sagemaker` package), not raw `boto3` and not CloudFormation. A dedicated launcher script `src/genomic_ancestry_pipeline/launch_training.py` is the single entry point for kicking off a training run.

Before invoking the launcher, `bin/03_train.sh` builds `Dockerfile.train`, pushes the resulting image to the ECR repository `phenotype-pipeline-training` in `us-east-1`, and exports the image URI as `PHENO_TRAINING_IMAGE_URI`. The launcher reads this variable as the container image URI passed to `Estimator`.

The launcher:

1. Parses CLI flags for hyperparameters (k-fold k, MAF threshold, N markers, random seed) and for SageMaker instance type (default `ml.m5.2xlarge`).
2. Generates `run_id` locally before submitting the job (timestamp + short UUID, per `DEPLOY-BE-002`) and passes it to the container as an environment variable. The launcher owns `run_id` so that the S3 output path is known *before* the job starts — needed for downstream automation and for the launcher's stdout contract.
3. **Checks for `run_id` collision**: issues `HeadObject` (or `ListObjectsV2` with prefix) against `s3://{PHENO_S3_BUCKET}/models/{run_id}/`. If anything exists at that prefix, the launcher exits non-zero with a clear error rather than risk overwriting a prior run.
4. Instantiates `sagemaker.estimator.Estimator` configured with:
   - the training container image URI from `PHENO_TRAINING_IMAGE_URI` (ECR)
   - `instance_type=<--instance-type flag>` (default `ml.m5.2xlarge`), `instance_count=1`
   - `output_path='s3://{PHENO_S3_BUCKET}/models/'` (SageMaker appends a job-name prefix; the container itself writes the final artifact bundle under `models/{run_id}/`)
   - `environment={...}` carrying both hyperparameters and `MODEL_RUN_ID`
   - region pinned to `us-east-1`
5. Calls `estimator.fit(inputs={'raw': '<s3 uri>'}, wait=True)` and **blocks until the job reaches terminal status** (`Completed`, `Failed`, or `Stopped`). Synchronous launch trades a long-blocking process (~30 min typical) for a simple operator UX: `sam deploy --parameter-overrides MODEL_RUN_ID=$(launch_training.py ...)` is safe because the launcher only returns its `run_id` on completion.
6. On `Completed`, emits the `run_id` to stdout (and the SageMaker job name to stderr) — this is what CI/CD or the deploy step consumes to bind a Lambda to the trained model. On `Failed` or `Stopped`, exits non-zero without emitting a `run_id`.
7. Fails fast (non-zero exit) if AWS credentials are missing or the bucket is unreachable, before attempting to call `Estimator.fit`.

**Training job failure semantics.** If a submitted training job fails (SageMaker `TrainingJobStatus = Failed` or `Stopped`), the pipeline halts: no automatic retry, no partial-artifact cleanup, no downstream `sam deploy` (the launcher's non-zero exit prevents shell-piping into `sam deploy`). Operator inspects CloudWatch logs, decides whether to relaunch with a fresh `run_id`. The partial S3 prefix at `models/{run_id}/` is left in place as a forensic record; the next launcher run uses a new `run_id` and will not collide.

The launcher runs from a developer machine or CI; it is **not packaged inside the SAM stack** (SAM deploys the inference Lambda; training launch is a separate operational step).

## Lambda Execution

The prediction component runs as a Lambda function:
- **Runtime**: Python 3.12 (container image Lambda to include XGBoost)
- **Trigger**: API Gateway **HTTP API** endpoint (REST API is rejected — see § API routes)
- **Memory**: 3008 MB (XGBoost model loading requires headroom)
- **Timeout**: 29 seconds — one second under API Gateway HTTP API's fixed 30-second integration timeout, so a slow request handler ends in the Lambda and returns through the API rather than being cut off by the gateway. This holds only while the init phase completes in time; see § Cold start.
- **Environment variables**: `PHENO_S3_BUCKET`, `MODEL_RUN_ID`
- **Logging**: Lambda's built-in logging controls — JSON log format, application log level `INFO`, system log level `INFO` (§ Logging)

The pipeline trains exactly one model. The Lambda handler loads the model artifact from the S3 path identified by the `MODEL_RUN_ID` environment variable, set once at deploy time. The artifact is cached in `/tmp` on cold start and reused for warm invocations. No model selection logic is needed.

### Logging

The function's logging is configured declaratively on the function resource (`LoggingConfig`): `LogFormat: JSON`, `ApplicationLogLevel: INFO`, `SystemLogLevel: INFO`. With these set, the Lambda runtime sets the Python root logger to `INFO` and writes every record as one JSON object carrying `timestamp`, `level`, `logger`, `message`, and `requestId` as separate fields. This is what the HLD's server-side observability standard requires: an operator can filter by request id or level in CloudWatch Logs Insights without parsing message text.

Two request ids appear in an error record, and they are different values. The JSON `requestId` field is the Lambda invocation id, added by the runtime. The handler's error message text carries the API Gateway request id (`requestContext.requestId`), which API Gateway also returns to the caller in the `apigw-requestid` response header — so a user-reported failure is traced to its log line by the gateway id.

The handler module installs no log handlers of its own and does not call `configure_logging()` (the stdout/stderr setup the launcher and training container use). The runtime already attaches a handler to the root logger, and Lambda captures stdout and stderr as well, so installing stream handlers would emit every record twice and lose the runtime's `requestId` field.

`SystemLogLevel: INFO` keeps Lambda's own platform records, which are JSON under this format too: `platform.initReport` carries the init-phase duration and status, and `platform.report` carries each invocation's duration and, on a cold start, `initDurationMs`. These are the source for cold-start measurements (§ Cold start).

### Cold start

A cold request pays for three things in sequence: the execution environment starting from the container image, the **init phase** (importing `genomic_ancestry_pipeline.deployment` and everything it imports), and the model-bundle load inside the first request (`_ensure_bundle`).

Lambda caps the init phase at 10 seconds. If init runs longer, Lambda abandons it and runs it again inside the first invocation, and that first init's 10 seconds are not counted against the 29-second function timeout. The visitor's request then takes up to 10 + 29 seconds of wall-clock time, and API Gateway answers first with its own `503 {"message": "Service Unavailable"}` at 30 seconds — outside the error contract, though the Lambda may go on to finish and warm its container.

The design therefore keeps the init phase well under 10 seconds by keeping the handler's import graph small: the inference image installs only the libraries inference imports (§ Container Images), and the prediction code uses the plain `xgb.Booster` rather than the scikit-learn wrapper (`docs/llds/05_prediction.md § Model Handle`). With scikit-learn and pandas installed, `xgboost` imports both, and they dominate the handler's import time. The model-bundle load stays in the first request rather than the init phase, so a slow S3 read cannot push init past its cap.

Measured on the deployed inference image (model run `20260520-3c1123`, 2026-11-26):

| Cold start | Init phase | First request (incl. model load) | Client-side `GET /health` |
|---|---|---|---|
| First after a deploy | 7.7 s, or the full 10 s cap (timed out) | 1.1 s; 3.6 s when it includes the re-run init | 9.1–13.9 s |
| Later cold starts | 1.0–1.8 s | 0.8–1.2 s | 2.2–3.5 s |

The handler's Python imports take under a second; the rest of the first post-deploy init is Lambda pulling a newly deployed image from ECR into a cold execution environment, and how long that takes varies from deploy to deploy. When it exceeds the cap, the re-run init inside the first request is fast because the image is by then cached, so the worst observed first request is about 14 seconds end to end — inside the gateway's 30-second cutoff. Later cold starts largely skip the pull. The first post-deploy cold start therefore sits at or near the init cap, and anything added to the inference image or the handler's import graph lengthens both the pull and the re-run; re-measure after any such change.

### API routes

The Lambda is fronted by an **API Gateway HTTP API** (not REST API) — HTTP API is materially cheaper and lower-latency; we use none of REST API's extra features.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Runs inference on a single-sample VCF; returns a `PredictionResult` JSON body |
| `GET` | `/health` | Loads the model bundle if not already cached; reports whether the model is ready |

The `/predict` endpoint accepts a JSON body of shape `{"vcf": "<vcf_string>"}` where `vcf` is the raw VCF content as a UTF-8 string. It passes the pre-cached artifact bundle directly to `predict()` — no S3 read occurs per-request — together with `model_artifact_version="models/{MODEL_RUN_ID}/"`, the bundle prefix the artifact was loaded from, so every response names its model in the form `docs/llds/05_prediction.md § Artifact Version Identity` defines. No other request field is part of the contract; the model has a single target, ancestral population, which it determines from the VCF data alone.

The `/health` endpoint takes no request body. It runs the same model-bundle load as the first `/predict` call — the cold-start load into `/tmp`, including the completeness check below — so a container that has answered `/health` serves its next `/predict` warm. On success it returns `200` with body `{"status": "ok"}`. If the bundle cannot be loaded it returns the same `503 MODEL_UNAVAILABLE` as `/predict` would. The browser client calls it once per page load as a warm-up and ignores the response (`docs/llds/07_ui.md § Warm-up`); it is also a convenient post-deploy smoke check.

### CORS

The UI is a static site on GitHub Pages whose JavaScript calls the API directly, so the HTTP API declares a CORS configuration:

| Setting | Value |
|---|---|
| Allowed origins | `https://mattjtravers.github.io` and `http://localhost:8000` — exactly these two |
| Allowed methods | `POST`, `GET` |
| Allowed headers | `Content-Type` |
| Credentials | Not allowed |
| Preflight cache (`MaxAge`) | 600 seconds |

The browser sends an `OPTIONS` preflight before each `POST /predict` because of its `Content-Type: application/json` header. API Gateway answers the preflight itself from this configuration; preflights never reach the Lambda. API Gateway also adds the CORS response headers to the Lambda's responses, so the handler does not set them.

An origin is scheme, host, and port only, so `https://mattjtravers.github.io` covers the project site at `https://mattjtravers.github.io/genomic-ancestry-pipeline/`. `http://localhost:8000` is the local preview served by `bin/05_ui.sh` (`python -m http.server 8000`); any other local port is rejected. CORS is enforced by browsers, not by the API: it stops other web pages from calling the API from a visitor's browser, but a script or `curl` can still call it. Cost protection comes from throttling, not CORS.

### Throttling

The API is public and unauthenticated, and every `/predict` call runs a 3008 MB Lambda. To cap cost exposure, the HTTP API's default stage sets route-level throttling for all routes:

| Setting | Value |
|---|---|
| Steady-state rate limit | 2 requests per second |
| Burst limit | 10 requests |

Requests above the limit are rejected by API Gateway with `429 Too Many Requests` before they reach the Lambda, so a rejected request costs nothing in Lambda time. The `429` body is API Gateway's own, not the error contract's `{"error", "detail"}` shape; the UI maps the status code (`docs/llds/07_ui.md § Error Handling`). These limits are far above real demo traffic and bound the worst-case Lambda spend from a runaway client or a deliberate flood. Each page load's `GET /health` warm-up counts against the same limits; the burst of 10 leaves room for several visitors arriving together, and a warm-up that is throttled is harmless because the client ignores its result. A real prediction can still be throttled when many visitors arrive in the same second; that risk is accepted for a demo.

### Error contract

The handler fails immediately and loudly on any error. There is no retry, no degraded mode, no fallback artifact. Every failure path returns a JSON body `{"error": "<short_code>", "detail": "<human_readable>"}` and emits a `logger.error` line carrying the same code and detail plus the request id.

| Condition | HTTP status | `error` code |
|---|---|---|
| Model artifact at `s3://{bucket}/models/{MODEL_RUN_ID}/` is missing, incomplete (any of the bundled files absent), or unreadable on cold-start load (any route) | `503` | `MODEL_UNAVAILABLE` |
| `/predict` request body is not valid JSON, missing required fields, or fails Pydantic validation | `400` | `INVALID_INPUT` |
| `/predict` VCF parsing fails (malformed VCF, no usable variants for the model's feature set) | `400` | `INVALID_VCF` |
| `/predict` VCF has no sample columns (per `PRED-PROC-018`) | `400` | `INVALID_VCF` |
| `/predict` VCF contains more than one sample (per `PRED-PROC-012`) | `400` | `INVALID_VCF` |
| `PredictionResult` Pydantic validation fails (per `PRED-PROC-010`) | `500` | `INFERENCE_FAILED` |
| Model inference or SHAP computation raises | `500` | `INFERENCE_FAILED` |
| Any other unhandled exception | `500` | `INTERNAL_ERROR` |

The handler maps exceptions from `predict()` by class, never by message:

| Exception from `predict()` | Response |
|---|---|
| `PredictionError` (input the model cannot use: no sample columns, more than one sample, no variants in common with the model's feature set) | `400 INVALID_VCF` |
| Pydantic `ValidationError` (`PredictionResult` failed validation) | `500 INFERENCE_FAILED` |
| `ModelOutputError`, or any other exception — including a plain `ValueError` | `500 INFERENCE_FAILED` |

`PredictionError` is the only signal of bad client input. Any other exception from `predict()` means a fault on the server side, so it is reported as a 500 even when its type (such as a stray `ValueError` from NumPy) might look like an input problem.

Model-bundle completeness is checked on the first load (cold start, on the first `/predict` or `/health` call): all of `model.json`, `feature_registry.json`, `imputation_medians.json`, `evaluation_report.json`, `label_encoder.json` must be present. If any are missing, the handler raises and every subsequent request in that container lifecycle short-circuits to `503 MODEL_UNAVAILABLE` without re-attempting the load. A load cut short by the 29-second invocation timeout is not a failed load: it is not recorded as failed, and the next request re-attempts it.

### Alerting

Logs explain a failure once someone looks; alerting makes sure someone looks. The stack declares one CloudWatch alarm on the HTTP API's server-error count, which emails the operator through an SNS topic.

**Signal.** The alarm watches the HTTP API's built-in `5xx` metric (namespace `AWS/ApiGateway`, dimensions `ApiId` and `Stage = $default`), not the Lambda's `Errors` metric. The handler catches its own failures and returns them as responses (`503 MODEL_UNAVAILABLE`, `500 INFERENCE_FAILED`, `500 INTERNAL_ERROR`), so those invocations end normally and Lambda does not count them as errors. The API's `5xx` count includes every one of them, plus the gateway's own `503` when a request outlasts its 30-second integration timeout (§ Cold start), which never reaches the handler's error contract. The metric is published per API and stage by default at no charge. The API keeps its id across deploys, while the function is renamed with every `ModelRunId`, so the alarm never needs to follow a new function. Client errors (`400`) and throttled requests (`429`) are 4xx and do not count.

| Setting | Value |
|---|---|
| Statistic, period | `Sum` over 300 seconds |
| Fires when | sum ≥ 1 in one period (`GreaterThanOrEqualToThreshold`, `Threshold: 1`, `EvaluationPeriods: 1`) |
| Missing data | `notBreaching` — a period with no traffic publishes no datapoint and counts as healthy |
| Actions | the SNS topic, on entering `ALARM` (`AlarmActions`) and on returning to `OK` (`OKActions`) |

Any server error is worth a look: in this API every 5xx is either an outage (`MODEL_UNAVAILABLE`, gateway timeout) or a bug (`INFERENCE_FAILED`, `INTERNAL_ERROR`), and real traffic is low enough that a single one is not noise. CloudWatch notifies only on state changes, so a sustained outage sends one email when it starts and one when it clears, not one per period. Because the period is five minutes, an email arrives up to about ten minutes after the first failing request. When the alarm is first created it moves from `INSUFFICIENT_DATA` to `OK`, which sends one `OK` email if the subscription is already confirmed.

**Description.** The alarm is named `phenotype-inference-api-5xx`, and its `AlarmDescription` (which CloudWatch includes in every notification email) names the inference HTTP API and tells the reader to search the `/aws/lambda/phenotype-inference-*` log group for the failing request's `apigw-requestid` (§ Logging), so the email says where to start.

**Delivery.** An `AWS::SNS::Topic` named `phenotype-inference-alerts` with one `AWS::SNS::Subscription` (protocol `email`) whose endpoint is the stack parameter `AlertEmail`. The address is a deploy-time parameter, never committed: the repository is public, and the address is the operator's personal contact. `bin/04_deploy.sh` reads it from the `PHENO_ALERT_EMAIL` environment variable and passes it as `AlertEmail`. The subscription is its own resource rather than inline on the topic, so changing the address replaces just the subscription. `AlertEmail` has no default, so a deploy that omits it fails instead of creating an alarm nobody hears; it carries an `AllowedPattern` of `^[^@\s]+@[^@\s]+\.[^@\s]+$`, so a malformed address fails when the changeset is created rather than silently at delivery.

AWS sends a confirmation email when a subscription is created or its address changes; until the recipient follows its link, the subscription is pending and the alarm's notifications are not delivered. The alarm itself still changes state and is visible in the CloudWatch console. Immediately after every successful `sam deploy`, before the stack's `ApiEndpoint` output is read, the deploy script prints a reminder that alerts are delivered only once the subscription is confirmed. It prints the reminder unconditionally rather than checking the subscription's status, which would need an extra SNS read permission for the operator.

**Cost.** One standard-resolution alarm and email notifications both sit inside the AWS free tier (10 alarms; 1,000 email notifications per month).

### Infrastructure-as-Code (AWS SAM)

The inference Lambda, API Gateway routes, and execution role are declared in an **AWS SAM** template at the repo root. SAM is used for the inference side only — SageMaker training launches are imperative (see § Training Launch above) and intentionally not part of the SAM stack.

Files:

| Path | Purpose |
|---|---|
| `template.yaml` | SAM template: Lambda function (container image), API Gateway routes, execution role |
| `samconfig.toml` | CLI defaults: stack name, region, deployment parameters |

Template structure (summary):

- `AWS::Serverless::Function` — `PackageType: Image`, `MemorySize: 3008`, `Timeout: 29`, env vars `PHENO_S3_BUCKET` and `MODEL_RUN_ID` sourced from CloudFormation parameters, `LoggingConfig` with `LogFormat: JSON`, `ApplicationLogLevel: INFO`, `SystemLogLevel: INFO` (§ Logging)
- `AWS::Serverless::HttpApi` (NOT `AWS::Serverless::Api`) — HTTP API is materially cheaper and lower-latency, and we use none of REST API's extra features. Declares `CorsConfiguration` (§ CORS) and `DefaultRouteSettings` with `ThrottlingRateLimit: 2` and `ThrottlingBurstLimit: 10` (§ Throttling)
- Two `Event`s of type `HttpApi`: `POST /predict` and `GET /health`, both routed to the same function
- An `AWS::IAM::Role` granting `s3:GetObject` on `s3://{PHENO_S3_BUCKET}/models/*` and CloudWatch Logs write access (matching the existing `DEPLOY-BE-012` policy shape)
- An `AWS::Logs::LogGroup` for the Lambda with `RetentionInDays: 14` — default ("never expire") is a silent cost trap; 14 days is plenty for a demo's forensic window
- An `AWS::SNS::Topic`, an `AWS::SNS::Subscription` (`email`, endpoint from the `AlertEmail` parameter), and an `AWS::CloudWatch::Alarm` on the HTTP API's `5xx` metric (§ Alerting)

Workflow:

| Command | Purpose |
|---|---|
| `sam validate` | Lints the template (CI-runnable, no AWS calls) |
| `sam build` | Builds the Lambda container image |
| `sam deploy` | Pushes image to ECR + deploys/updates the CloudFormation stack |
| `sam local invoke` / `sam local start-api` | Runs the Lambda locally inside Docker — useful for smoke-testing the handler against a real model artifact in S3 (requires AWS credentials and a valid `MODEL_RUN_ID`) |

**Required environment.** `bin/04_deploy.sh` requires `RUN_ID`, `PHENO_S3_BUCKET`, and `PHENO_ALERT_EMAIL`, and exits non-zero before any AWS call if one is unset or empty. It passes them to `sam deploy` as the stack parameters `ModelRunId`, `PhenoS3Bucket`, and `AlertEmail`.

**Post-deploy warm-up.** `bin/04_deploy.sh` wraps `sam build` and `sam deploy`. Once `sam deploy` succeeds and the stack's `ApiEndpoint` output is read, the script sends one `GET {ApiEndpoint}/health` (client timeout 35 seconds) and prints the HTTP status and elapsed time. The first cold start after a deploy is the slowest one a visitor could hit (§ Cold start); this call makes the operator pay it instead, and doubles as a smoke check: if the response is not `200`, the script exits non-zero so a broken deploy is noticed at deploy time. If `sam deploy` fails, the script stops before the warm-up.

**Binding a model to the deployment.** `MODEL_RUN_ID` is a CloudFormation *parameter* of the SAM stack, not an output of the training job. After a SageMaker training run completes successfully, the operator (or a CI step) runs `sam deploy --parameter-overrides MODEL_RUN_ID=<run_id>` to bind the inference Lambda to the new artifact. This keeps SAM as the single source of truth for *what's deployed* without coupling the deploy lifecycle to the training lifecycle.

**Concurrent or rapid re-deploys.** When two `sam deploy` calls land in close succession with different `MODEL_RUN_ID` values, the second wins at the CloudFormation level, but warm Lambda containers from the prior version may continue to serve requests against their cached `/tmp` model until they are recycled (typically minutes). This is accepted behavior — the brief overlap is bounded, and forcing a hard cutover would require explicit container kill or alias shifting that is out of scope.

## IAM Policies

Two roles:

**SageMaker Training Role**
- `s3:GetObject` on `s3://1000genomes/*` (public bucket)
- `s3:PutObject`, `s3:GetObject` on `s3://{bucket}/*`
- `logs:CreateLogGroup`, `logs:PutLogEvents`
- ECR pull on `phenotype-pipeline-training` (`ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`, `ecr:BatchCheckLayerAvailability`) — provided by the `AmazonSageMakerFullAccess` managed policy attached in `bin/01_setup_aws.sh`

**Lambda Execution Role**
- `s3:GetObject` on `s3://{bucket}/models/*`
- `logs:CreateLogGroup`, `logs:PutLogEvents`

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|---|---|---|---|
| Training execution | SageMaker Training Job | SageMaker Pipelines, EC2, local only | Training Jobs are the simplest managed compute option; Pipelines adds orchestration complexity unnecessary for a demo |
| Inference execution | Lambda (container image) | SageMaker endpoint, ECS | Lambda is serverless and cost-effective for low-frequency demo predictions; SageMaker endpoint is always-on and expensive |
| Run ID format | Timestamp + UUID | Incrementing integer, git SHA | Timestamps sort naturally; UUIDs prevent collisions; git SHA would require a git context in SageMaker |
| Inference IaC | AWS SAM | AWS CDK, Terraform, plain boto3 scripts | SAM is the industry-standard declarative tool for the Lambda + API Gateway shape; ships with `sam local invoke` for in-Docker local execution; CDK is heavier for a single function; Terraform would not gain us anything for a one-stack project |
| Training launch interface | SageMaker Python SDK (`Estimator`) | Raw boto3 `create_training_job`, SAM/CFN `AWS::SageMaker::TrainingJob`, Step Functions | SDK is the canonical AWS-blessed way to launch training; CFN resource is rarely used in practice because training is imperative/one-shot; Step Functions adds orchestration we don't need yet |
| Lambda logging setup | `LoggingConfig` on the function: JSON format, application and system level `INFO` | Call `configure_logging()` at module load; set the package logger to `INFO` in code; leave the runtime default | `configure_logging()` adds stdout/stderr handlers beside the runtime's own, so every record would appear twice and lose the `requestId` field. Setting the level in code works but keeps plain-text logs and puts deploy-time configuration in the handler. The runtime default level drops every `INFO` record, including the variant-coverage line inference relies on for threshold data. |
| Inference image contents | Only the libraries inference imports (`xgboost-cpu`, NumPy, Pydantic, boto3) | Mirror the training image's dependency list; move the model load into the init phase; provisioned concurrency | Each extra library `xgboost` or the handler imports lengthens init, and init over Lambda's 10-second cap pushes the first request past the gateway's 30-second cutoff. Loading the model at init would put an S3 read inside that same 10-second cap. Provisioned concurrency removes cold starts but bills around the clock (`docs/high-level-design.md § Key Design Decisions`). The default `xgboost` wheel was rejected for inference because its GPU library and NCCL dependency serve no purpose on Lambda and dominate the image size. |
| Container image strategy | Two separate images (`Dockerfile.train` for SageMaker, `Dockerfile.predict` for Lambda) | Single multi-purpose image with entry-point switching | Lambda requires the Lambda RIC as `ENTRYPOINT`; SageMaker requires a training `CMD`. A shared image would need runtime switching logic and would obscure both contracts; separate images keep each boundary explicit and independently deployable |
| `run_id` ownership | Generated by the launcher before `Estimator.fit` | Generated inside the training container | Launcher needs to know the output S3 path before the job starts (for stdout contract + downstream `sam deploy` binding); container would not be able to publish `run_id` synchronously |
| Browser access | HTTP API `CorsConfiguration` allowing only `https://mattjtravers.github.io` and `http://localhost:8000` | Allow `*`; allow any localhost port; set CORS headers in the Lambda handler; proxy through a backend | A wildcard would let any web page spend the API's budget from visitors' browsers. One fixed local port is enough for the local preview; allowing any localhost port widens the list for no need. Handler-set headers would require the Lambda to answer `OPTIONS` preflights, paying a Lambda invocation per preflight. A proxy reintroduces a server to host. |
| Warm-up route | `GET /health` that loads the model bundle | Warm up with a dummy `POST /predict`; a `/health` that returns without loading the model | A dummy predict runs a full inference for nothing and needs a valid VCF in the client. A `/health` that skips the load would leave the expensive part of the cold start for the visitor's first real prediction. |
| Lambda timeout | 29 seconds | 60 seconds; 30 seconds | API Gateway HTTP API cuts off integrations at 30 seconds whatever the Lambda timeout. A longer Lambda timeout only means the gateway answers first with its own 503, outside the error contract, while the Lambda keeps running and billing. At 29 seconds the Lambda times out first. |
| Cost cap | API Gateway stage throttling (2 rps, burst 10) | Lambda reserved concurrency; AWS WAF rate rules; API keys | Throttling rejects excess requests before any Lambda runs and needs no extra service. WAF adds a monthly charge larger than the demo's spend. API keys cannot be kept secret in a static site. |
| Alarm signal | HTTP API `5xx` count (`ApiId`, `Stage`), ≥ 1 in 5 minutes | Lambda `Errors`; a CloudWatch Logs metric filter on `level = ERROR`; a higher threshold or several evaluation periods | Lambda `Errors` misses every failure the handler returns as a response, which is every server failure in the error contract, and misses gateway timeouts. A log metric filter would see handler errors but not gateway timeouts, and adds a resource to keep in step with the log format. A higher threshold would hide single `INFERENCE_FAILED` bugs, and real traffic is too low for one failure to be noise. |
| Alert delivery | SNS email to an address passed at deploy time (`AlertEmail` ← `PHENO_ALERT_EMAIL`), notifying on `ALARM` and on `OK` | Address committed in `template.yaml` or `samconfig.toml`; Slack or chat webhook; no notification (console only) | The repository is public and the address is personal, so it stays out of version control. Email needs no extra service or secret. A console-only alarm relies on someone checking. The `OK` notification tells the operator an incident has cleared without opening the console. |
| Model→Lambda binding | `sam deploy --parameter-overrides MODEL_RUN_ID=<run_id>` after a successful training run | SSM Parameter Store lookup at Lambda cold start, "latest" S3 pointer, dynamic discovery | Explicit binding keeps the CFN stack as the source of truth for what's deployed; avoids hidden runtime coupling between training and inference |

## Open Questions & Future Decisions

### Resolved
1. ✅ SageMaker Training Job for training, Lambda for inference — one process per component, no dual-mode switching
2. ✅ Lambda chosen over SageMaker endpoint for inference (serverless, cost-effective for low-frequency demo use)
3. ✅ Single training run; model version is fixed at deploy time via `MODEL_RUN_ID` — no model selection UI or versioning logic needed
4. ✅ SAM owns inference IaC; SageMaker Python SDK owns training launch; the two halves are intentionally separate tools
5. ✅ A cold `GET /health` completes well inside the gateway's 30-second cutoff: later cold starts take 2–3.5 s, and the first after a deploy at most about 14 s even when its init reaches Lambda's 10-second cap (§ Cold start)

### Deferred
1. API Gateway authentication (API key vs Cognito) — out of scope for SDD demo; the browser client could not keep an API key secret in any case
2. End-to-end CI/CD pipeline (build container → push to ECR → launch training → run `sam deploy --parameter-overrides`) — the pieces exist as standalone commands; wiring them into a CI workflow is a future step
3. Local-file data access for development, in place of S3 — owned by `docs/llds/01_data-ingestion.md § Open Questions & Future Decisions` (Deferred)

## References

- `docs/llds/01_data-ingestion.md` — S3 read patterns
- `docs/llds/04_model-training.md` — artifact bundle written to S3
- `docs/llds/05_prediction.md` — artifact bundle read from S3, results written to S3
- `docs/llds/07_ui.md` — browser client that calls `/predict` and `/health` under the CORS and throttling settings above
