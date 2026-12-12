"""Tests for the SAM template + samconfig — DEPLOY-BE-010/013/014/015/019/020.

These tests parse ``template.yaml`` and ``samconfig.toml`` as data and assert
structural properties. They do NOT call AWS. ``test_template_validates_via_sam``
shells out to ``sam validate`` if the SAM CLI is installed (skipped otherwise).
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = REPO_ROOT / "template.yaml"
SAMCONFIG_PATH = REPO_ROOT / "samconfig.toml"


def _sam_yaml_loader():
    """SAM templates use !Ref / !GetAtt / !Sub short-form tags that PyYAML refuses by default."""

    class _SamLoader(yaml.SafeLoader):
        pass

    def _passthrough(loader, tag_suffix, node):
        if isinstance(node, yaml.ScalarNode):
            return loader.construct_scalar(node)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node)
        return loader.construct_mapping(node)

    _SamLoader.add_multi_constructor("!", _passthrough)
    return _SamLoader


@pytest.fixture(scope="module")
def template() -> dict:
    if not TEMPLATE_PATH.exists():
        pytest.fail(f"SAM template not found at {TEMPLATE_PATH}")
    return yaml.load(TEMPLATE_PATH.read_text(), Loader=_sam_yaml_loader())


@pytest.fixture(scope="module")
def resources(template) -> dict:
    return template.get("Resources", {})


def _resources_of_type(resources: dict, type_name: str) -> dict:
    return {k: v for k, v in resources.items() if v.get("Type") == type_name}


# @spec DEPLOY-BE-014
def test_template_parses_as_sam_transform(template):
    assert template.get("Transform") in (
        "AWS::Serverless-2016-10-31",
        ["AWS::Serverless-2016-10-31"],
    ), "template.yaml must declare the AWS::Serverless transform"


# @spec DEPLOY-BE-014, DEPLOY-BE-008, DEPLOY-BE-007
def test_template_declares_inference_lambda_function(resources):
    fns = _resources_of_type(resources, "AWS::Serverless::Function")
    assert fns, "template.yaml must declare at least one AWS::Serverless::Function"
    fn = next(iter(fns.values()))
    props = fn.get("Properties", {})
    assert props.get("PackageType") == "Image", "Inference Lambda must be a container image"
    assert props.get("MemorySize") == 3008
    assert props.get("Timeout") == 29, (
        "Lambda timeout must be 29 s, under API Gateway HTTP API's 30 s integration cutoff"
    )
    assert fn.get("Metadata", {}).get("Dockerfile") == "Dockerfile.predict", (
        "Inference image must be built from Dockerfile.predict"
    )


# @spec DEPLOY-BE-010, DEPLOY-BE-014
def test_template_uses_http_api_not_rest_api(resources):
    rest = _resources_of_type(resources, "AWS::Serverless::Api")
    http = _resources_of_type(resources, "AWS::Serverless::HttpApi")
    fns = _resources_of_type(resources, "AWS::Serverless::Function")

    has_explicit_http = bool(http)
    has_inline_http_events = False
    for fn in fns.values():
        events = fn.get("Properties", {}).get("Events", {}) or {}
        for ev in events.values():
            if ev.get("Type") == "HttpApi":
                has_inline_http_events = True

    assert has_explicit_http or has_inline_http_events, (
        "template.yaml must front the inference Lambda with an HTTP API"
        " (AWS::Serverless::HttpApi or inline HttpApi events)"
    )
    assert not rest, (
        "template.yaml must NOT use AWS::Serverless::Api (REST API);"
        " DEPLOY-BE-010 mandates HTTP API"
    )


# @spec DEPLOY-BE-010
def test_template_routes_post_predict(resources):
    fns = _resources_of_type(resources, "AWS::Serverless::Function")
    routes: set[tuple[str, str]] = set()
    for fn in fns.values():
        events = fn.get("Properties", {}).get("Events", {}) or {}
        for ev in events.values():
            if ev.get("Type") != "HttpApi":
                continue
            props = ev.get("Properties", {})
            method = (props.get("Method") or "").upper()
            path = props.get("Path") or ""
            routes.add((method, path))
    assert ("POST", "/predict") in routes, f"Expected POST /predict route; got {routes}"
    assert ("GET", "/labels") not in routes, f"GET /labels route should be removed; got {routes}"


# @spec DEPLOY-BE-015
def test_template_exposes_model_run_id_and_bucket_as_parameters(template):
    params = template.get("Parameters") or {}
    assert "ModelRunId" in params or "MODEL_RUN_ID" in params or "MODELRUNID" in params, (
        "template.yaml must expose MODEL_RUN_ID as a CloudFormation parameter"
    )
    assert "PhenoS3Bucket" in params or "PHENO_S3_BUCKET" in params, (
        "template.yaml must expose PHENO_S3_BUCKET as a CloudFormation parameter"
    )


# @spec DEPLOY-BE-015
def test_lambda_function_receives_model_run_id_and_bucket_env_vars(resources):
    fns = _resources_of_type(resources, "AWS::Serverless::Function")
    fn = next(iter(fns.values()))
    env = fn.get("Properties", {}).get("Environment", {}).get("Variables", {}) or {}
    assert "MODEL_RUN_ID" in env, "Lambda must receive MODEL_RUN_ID env var"
    assert "PHENO_S3_BUCKET" in env, "Lambda must receive PHENO_S3_BUCKET env var"


# @spec DEPLOY-BE-020
def test_template_declares_log_group_with_14_day_retention(resources):
    log_groups = _resources_of_type(resources, "AWS::Logs::LogGroup")
    assert log_groups, "template.yaml must declare an AWS::Logs::LogGroup for the inference Lambda"
    assert any(
        lg.get("Properties", {}).get("RetentionInDays") == 14 for lg in log_groups.values()
    ), "Log group must set RetentionInDays: 14"


# @spec DEPLOY-BE-019
def test_samconfig_pins_us_east_1():
    assert SAMCONFIG_PATH.exists(), f"samconfig.toml must exist at {SAMCONFIG_PATH}"
    cfg = tomllib.loads(SAMCONFIG_PATH.read_text())
    # samconfig.toml layout: [<env>.<command>.parameters] region = "us-east-1"
    # Top-level keys may be scalars (e.g. `version = 0.1`) — skip those.
    found = False
    for env_cfg in cfg.values():
        if not isinstance(env_cfg, dict):
            continue
        for cmd_cfg in env_cfg.values():
            if not isinstance(cmd_cfg, dict):
                continue
            params = cmd_cfg.get("parameters", {})
            if isinstance(params, dict) and params.get("region") == "us-east-1":
                found = True
    assert found, "samconfig.toml must pin region=us-east-1 (no other region acceptable)"


# @spec DEPLOY-BE-014
@pytest.mark.skipif(not shutil.which("sam"), reason="aws-sam-cli not installed")
def test_template_validates_via_sam():
    result = subprocess.run(
        ["sam", "validate", "--lint", "--template-file", str(TEMPLATE_PATH)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"sam validate failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


# ── HTTP API: /health route, CORS, throttling ─────────────────────────────────


def _http_routes(resources: dict) -> dict[tuple[str, str], dict]:
    """Map (METHOD, path) → HttpApi event properties across all functions."""
    routes: dict[tuple[str, str], dict] = {}
    for fn_name, fn in _resources_of_type(resources, "AWS::Serverless::Function").items():
        for ev in (fn.get("Properties", {}).get("Events", {}) or {}).values():
            if ev.get("Type") != "HttpApi":
                continue
            props = ev.get("Properties", {})
            key = ((props.get("Method") or "").upper(), props.get("Path") or "")
            routes[key] = {**props, "_function": fn_name}
    return routes


@pytest.fixture(scope="module")
def http_api(resources) -> tuple[str, dict]:
    apis = _resources_of_type(resources, "AWS::Serverless::HttpApi")
    assert len(apis) == 1, (
        "template.yaml must declare exactly one explicit AWS::Serverless::HttpApi"
        " (needed to carry CorsConfiguration and DefaultRouteSettings)"
    )
    name, api = next(iter(apis.items()))
    return name, api.get("Properties", {}) or {}


# @spec DEPLOY-BE-028
def test_template_routes_get_health_to_same_function_as_predict(resources):
    routes = _http_routes(resources)
    assert ("GET", "/health") in routes, f"Expected GET /health route; got {sorted(routes)}"
    assert routes[("GET", "/health")]["_function"] == routes[("POST", "/predict")]["_function"], (
        "GET /health must integrate with the same Lambda function as POST /predict"
    )


def test_all_routes_attach_to_the_explicit_http_api(resources, http_api):
    """Routes must hang off the declared HttpApi, or its CORS/throttling would not apply."""
    api_name, _ = http_api
    for key, props in _http_routes(resources).items():
        assert props.get("ApiId") == api_name, (
            f"Route {key} must set ApiId: !Ref {api_name}; got {props.get('ApiId')!r}"
        )


def _cors(http_api) -> dict:
    _, props = http_api
    cors = props.get("CorsConfiguration")
    assert isinstance(cors, dict), "HttpApi must declare a CorsConfiguration mapping"
    return cors


# @spec DEPLOY-BE-030
def test_cors_allows_exactly_pages_and_localhost_8000_origins(http_api):
    assert sorted(_cors(http_api).get("AllowOrigins") or []) == [
        "http://localhost:8000",
        "https://mattjtravers.github.io",
    ]


# @spec DEPLOY-BE-031
def test_cors_allows_exactly_post_and_get(http_api):
    methods = [m.upper() for m in (_cors(http_api).get("AllowMethods") or [])]
    assert sorted(methods) == ["GET", "POST"]


# @spec DEPLOY-BE-032
def test_cors_allows_exactly_content_type_header(http_api):
    headers = [h.lower() for h in (_cors(http_api).get("AllowHeaders") or [])]
    assert headers == ["content-type"]


# @spec DEPLOY-BE-033
def test_cors_does_not_allow_credentials(http_api):
    assert _cors(http_api).get("AllowCredentials") is False


# @spec DEPLOY-BE-034
def test_cors_preflight_max_age_is_600(http_api):
    assert _cors(http_api).get("MaxAge") == 600


# @spec DEPLOY-BE-036
def test_http_api_default_route_throttling_is_2_rps_burst_10(http_api):
    _, props = http_api
    settings = props.get("DefaultRouteSettings") or {}
    assert settings.get("ThrottlingRateLimit") == 2
    assert settings.get("ThrottlingBurstLimit") == 10
    assert not props.get("RouteSettings"), (
        "Per-route RouteSettings would override the default throttle for some routes"
    )


def test_api_endpoint_output_references_the_explicit_http_api(template, http_api):
    api_name, _ = http_api
    value = (template.get("Outputs", {}).get("ApiEndpoint", {}) or {}).get("Value", "")
    assert f"${{{api_name}}}" in value, (
        f"ApiEndpoint output must reference {api_name}, not the implicit ServerlessHttpApi"
    )


# ── Lambda logging configuration — DEPLOY-BE-042 ──────────────────────────────


def _inference_function(resources) -> dict:
    return next(iter(_resources_of_type(resources, "AWS::Serverless::Function").values()))


# @spec DEPLOY-BE-042
def test_lambda_logging_config_is_json_at_info(resources):
    cfg = _inference_function(resources).get("Properties", {}).get("LoggingConfig") or {}
    assert cfg.get("LogFormat") == "JSON"
    assert cfg.get("ApplicationLogLevel") == "INFO"
    assert cfg.get("SystemLogLevel") == "INFO"
    assert "LogGroup" not in cfg, (
        "LoggingConfig must not override LogGroup; records go to the declared log group"
    )


# @spec DEPLOY-BE-042, DEPLOY-BE-020
def test_declared_log_group_is_the_functions_default_group(resources):
    """With no LogGroup override, Lambda writes to /aws/lambda/<FunctionName>."""
    fn_name = _inference_function(resources).get("Properties", {}).get("FunctionName")
    log_groups = _resources_of_type(resources, "AWS::Logs::LogGroup")
    names = [lg.get("Properties", {}).get("LogGroupName") for lg in log_groups.values()]
    assert f"/aws/lambda/{fn_name}" in names, (
        f"declared log group(s) {names} must match the function's default /aws/lambda/{fn_name}"
    )


# ── Alerting: SNS topic, email subscription, 5xx alarm ────────────────────────

ALERT_TOPIC_NAME = "phenotype-inference-alerts"
ALARM_NAME = "phenotype-inference-api-5xx"
EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


def _single_resource(resources: dict, type_name: str, **props) -> tuple[str, dict]:
    """Return the one resource of ``type_name`` whose properties match ``props``."""
    matches = {
        k: v.get("Properties", {}) or {}
        for k, v in _resources_of_type(resources, type_name).items()
        if all((v.get("Properties", {}) or {}).get(p) == val for p, val in props.items())
    }
    assert len(matches) == 1, (
        f"expected exactly one {type_name} with {props}; found {list(matches)}"
    )
    return next(iter(matches.items()))


@pytest.fixture(scope="module")
def alert_topic(resources) -> tuple[str, dict]:
    return _single_resource(resources, "AWS::SNS::Topic", TopicName=ALERT_TOPIC_NAME)


@pytest.fixture(scope="module")
def alarm(resources) -> dict:
    return _single_resource(resources, "AWS::CloudWatch::Alarm", AlarmName=ALARM_NAME)[1]


# @spec DEPLOY-BE-048
def test_alert_email_parameter_is_required_and_pattern_checked(template):
    import re

    param = template.get("Parameters", {}).get("AlertEmail")
    assert param is not None, "template.yaml must declare an AlertEmail parameter"
    assert param.get("Type") == "String"
    assert "Default" not in param, "AlertEmail must have no Default, so a deploy without it fails"
    assert param.get("AllowedPattern") == EMAIL_PATTERN
    pattern = re.compile(param["AllowedPattern"])
    assert pattern.fullmatch("operator@example.com")
    for bad in ("", "operator", "operator@example", "a b@example.com", "@example.com"):
        assert not pattern.fullmatch(bad), f"{bad!r} must be rejected"


# @spec DEPLOY-BE-049
def test_alert_topic_has_no_inline_subscription(alert_topic):
    _, props = alert_topic
    assert "Subscription" not in props, "subscribe via a standalone AWS::SNS::Subscription"


# @spec DEPLOY-BE-050
def test_email_subscription_targets_alert_topic_with_alert_email(resources, alert_topic):
    topic_id, _ = alert_topic
    subs = _resources_of_type(resources, "AWS::SNS::Subscription")
    assert len(subs) == 1, f"expected exactly one AWS::SNS::Subscription; found {list(subs)}"
    props = next(iter(subs.values())).get("Properties", {})
    assert props.get("TopicArn") == topic_id, "subscription must !Ref the alert topic"
    assert props.get("Protocol") == "email"
    assert props.get("Endpoint") == "AlertEmail", "Endpoint must !Ref the AlertEmail parameter"


# @spec DEPLOY-BE-051
def test_alarm_watches_http_api_5xx_on_default_stage(alarm, http_api):
    api_id, _ = http_api
    assert alarm.get("Namespace") == "AWS/ApiGateway"
    assert alarm.get("MetricName") == "5xx"
    dims = {d["Name"]: d["Value"] for d in alarm.get("Dimensions", [])}
    assert dims == {"ApiId": api_id, "Stage": "$default"}, dims


# @spec DEPLOY-BE-052
def test_alarm_fires_on_any_5xx_in_five_minutes(alarm):
    assert alarm.get("Statistic") == "Sum"
    assert int(alarm.get("Period")) == 300
    assert int(alarm.get("EvaluationPeriods")) == 1
    assert float(alarm.get("Threshold")) == 1
    assert alarm.get("ComparisonOperator") == "GreaterThanOrEqualToThreshold"


# @spec DEPLOY-BE-053
def test_alarm_treats_missing_data_as_not_breaching(alarm):
    assert alarm.get("TreatMissingData") == "notBreaching"


# @spec DEPLOY-BE-054
def test_alarm_notifies_topic_on_alarm_and_ok(alarm, alert_topic):
    topic_id, _ = alert_topic
    assert alarm.get("AlarmActions") == [topic_id]
    assert alarm.get("OKActions") == [topic_id]


# @spec DEPLOY-BE-055
def test_alarm_description_points_to_logs_and_request_id(alarm):
    desc = alarm.get("AlarmDescription") or ""
    assert "/aws/lambda/phenotype-inference-" in desc, desc
    assert "apigw-requestid" in desc, desc


# @spec DEPLOY-BE-014
def test_template_declares_alerting_resources(resources):
    for type_name in ("AWS::SNS::Topic", "AWS::SNS::Subscription", "AWS::CloudWatch::Alarm"):
        assert _resources_of_type(resources, type_name), f"template.yaml must declare {type_name}"
