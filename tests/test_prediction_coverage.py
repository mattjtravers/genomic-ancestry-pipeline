"""Tests for variant coverage in PredictionResult — PRED-DATA-003..005, PRED-PROC-023..024."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from genomic_ancestry_pipeline.models import PredictionResult
from genomic_ancestry_pipeline.prediction import predict
from tests.test_prediction import _mock_artifact, _mock_booster_proba, _vcf

# Registry (conftest VARIANTS_DEF) has 5 variants. This VCF gives readable genotypes for 2,
# a missing genotype for a third, an unreadable one for a fourth, and one non-registry row.
ROWS = (
    "15\t28513871\t.\tA\tG\t.\tPASS\t.\tGT\t0|1",
    "chr15\t28230318\t.\tC\tT\t.\tPASS\t.\tGT\t1/1",
    "15\t28514000\t.\tG\tA\t.\tPASS\t.\tGT\t./.",
    "15\t28514100\t.\tT\tC\t.\tPASS\t.\tGT\t0|2",
    "15\t99999999\t.\tA\tG\t.\tPASS\t.\tGT\t0|1",
)


def _predict(feature_registry, *rows: str) -> PredictionResult:
    artifact = _mock_artifact(feature_registry)
    artifact["booster"] = _mock_booster_proba([0.8, 0.1, 0.1])
    return predict(_vcf(*rows), artifact=artifact, model_artifact_version="models/run1/")


# @spec PRED-DATA-003
def test_variants_observed_counts_readable_registry_genotypes_only(feature_registry):
    assert _predict(feature_registry, *ROWS).variants_observed == 2


# @spec PRED-DATA-004
def test_variants_total_is_registry_size(feature_registry):
    assert _predict(feature_registry, *ROWS).variants_total == len(feature_registry.features) == 5


# @spec PRED-DATA-005
def test_variant_coverage_is_unrounded_ratio(feature_registry):
    result = _predict(feature_registry, *ROWS[:1])
    assert result.variant_coverage == 1 / 5
    assert _predict(feature_registry, *ROWS).variant_coverage == 2 / 5


# @spec PRED-DATA-003, PRED-DATA-004, PRED-DATA-005
def test_coverage_fields_survive_json_round_trip(feature_registry):
    body = _predict(feature_registry, *ROWS).model_dump()
    assert (body["variants_observed"], body["variants_total"], body["variant_coverage"]) == (
        2, 5, 0.4)


def _result(**coverage) -> dict:
    base = {
        "sample_id": "s1",
        "predicted_phenotype": "CEU",
        "confidence_score": 0.8,
        "class_probabilities": {"CEU": 0.8, "CHB": 0.1, "YRI": 0.1},
        "top_markers": [],
        "model_artifact_version": "models/run1/",
        "variants_observed": 2,
        "variants_total": 5,
        "variant_coverage": 0.4,
    }
    return {**base, **coverage}


# @spec PRED-DATA-003, PRED-DATA-004, PRED-DATA-005
@pytest.mark.parametrize("field", ["variants_observed", "variants_total", "variant_coverage"])
def test_coverage_fields_are_required(field):
    body = _result()
    del body[field]
    with pytest.raises(ValidationError):
        PredictionResult.model_validate(body)


# @spec PRED-PROC-023
@pytest.mark.parametrize(
    "coverage",
    [
        {"variants_observed": 0, "variant_coverage": 0.0},
        {"variants_observed": 6, "variant_coverage": 1.2},
        {"variant_coverage": 0.5},
        {"variant_coverage": 0.4 + 1e-6},
    ],
    ids=["observed-zero", "observed-above-total", "ratio-mismatch", "ratio-slightly-off"],
)
def test_inconsistent_coverage_fails_validation(coverage):
    with pytest.raises(ValidationError):
        PredictionResult.model_validate(_result(**coverage))


# @spec PRED-PROC-023
def test_coverage_within_float_tolerance_is_accepted():
    third = PredictionResult.model_validate(
        _result(variants_observed=1, variants_total=3, variant_coverage=(1 / 3) * (1 + 1e-12)))
    assert third.variants_observed == 1
    PredictionResult.model_validate(_result(variant_coverage=0.4 * (1 + 1e-12)))


# @spec PRED-PROC-024
def test_low_coverage_still_predicts(feature_registry):
    result = _predict(feature_registry, ROWS[0])
    assert isinstance(result, PredictionResult)
    assert result.variant_coverage == pytest.approx(0.2)
