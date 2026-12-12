"""Inference: load model artifact, predict ancestral population with confidence and SHAP markers.

Implements the prediction segment of the arrow of intent. :func:`predict` loads the
artifact bundle from S3, parses a single-sample VCF, builds a feature vector using
the stored :class:`FeatureRegistry` and ``imputation_medians`` (no refitting), and
returns a :class:`PredictionResult` with the predicted population label, confidence score,
full class probability distribution, and the top-N markers by per-sample SHAP
contribution.

The model is held as a plain :class:`xgboost.Booster`, never the scikit-learn
wrapper, so this module runs without scikit-learn, pandas, or requests installed
(the Lambda inference image omits them to shorten cold starts).

See ``docs/llds/05_prediction.md`` for the canonical design and
``docs/specs/05_prediction.md`` for the EARS specs realized here.

Log records follow the cross-cutting observability standard declared in
``docs/high-level-design.md § Cross-Cutting Code Standards``.
"""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import xgboost as xgb

from genomic_ancestry_pipeline.models import (
    FeatureRegistry,
    MarkerContribution,
    PredictionResult,
)

logger = logging.getLogger(__name__)


class PredictionError(Exception):
    """Raised when the input VCF cannot be used for a prediction — the client's fault.

    Covers a VCF with no sample columns, with more than one sample, or with no
    readable genotype for any registry variant. Callers map it to a client error
    (the Lambda returns ``400 INVALID_VCF``); every other exception from
    :func:`predict` is a server-side fault.
    """


class ModelOutputError(Exception):
    """Raised when the Booster's output is not one row of per-class probabilities.

    Deliberately not a ``ValueError`` or :class:`PredictionError`: it signals a
    model fault (e.g. an artifact trained with a non-probability objective such
    as ``multi:softmax``), not bad input, so callers must never map it to a 4xx.
    """


# Alternate-allele dosage. Phase is irrelevant to the model, so phased (|) and
# unphased (/) calls map identically; anything else (./., 0|2, haploid) is
# treated as missing and imputed.
_DOSAGE = {
    "0|0": 0, "0|1": 1, "1|0": 1, "1|1": 2,
    "0/0": 0, "0/1": 1, "1/0": 1, "1/1": 2,
}


def _normalize_chrom(chrom: str) -> str:
    """Strip a leading ``chr`` (any case): the FeatureRegistry uses bare names like ``15``."""
    return chrom[3:] if chrom[:3].lower() == "chr" else chrom


# @spec PRED-PROC-012, PRED-PROC-018, PRED-PROC-020, PRED-PROC-022
def _parse_single_sample_vcf(vcf_bytes: bytes) -> tuple[str, dict[str, int]]:
    """Parse a single-sample VCF; raise PredictionError if multi-sample.

    Args:
        vcf_bytes: Raw VCF content.

    Returns:
        Tuple ``(sample_id, genotypes)`` where ``genotypes`` maps the canonical
        ``{chrom}_{pos}_{ref}_{alt}`` variant ID to a 0/1/2 dosage. Unknown or
        missing genotype encodings are omitted, leaving the variant to be imputed
        from stored medians during feature-vector assembly.

    Raises:
        PredictionError: If the VCF declares zero or multiple sample columns.
    """
    text = vcf_bytes.decode("utf-8") if isinstance(vcf_bytes, bytes) else str(vcf_bytes)
    samples: list[str] = []
    genotypes: dict[str, int] = {}
    seen_columns = False

    for line in text.splitlines():
        if not line or line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            cols = line.lstrip("#").split("\t")
            samples = cols[9:] if len(cols) >= 10 else []
            if len(samples) > 1:
                logger.error(
                    "predict input rejected [n_samples=%d]: multi-sample VCFs are not supported",
                    len(samples),
                )
                raise PredictionError(
                    f"VCF contains {len(samples)} samples; predict() requires exactly one"
                )
            if len(samples) == 0:
                logger.error("predict input rejected: VCF has no sample columns")
                raise PredictionError("VCF contains no sample columns")
            seen_columns = True
            continue
        if not seen_columns:
            continue
        cols = line.split("\t")
        if len(cols) < 10:
            continue
        chrom, pos, _id, ref, alt = cols[:5]
        variant_id = f"{_normalize_chrom(chrom)}_{pos}_{ref}_{alt}"
        gt_field = cols[9].split(":")[0]
        if gt_field in _DOSAGE:
            genotypes[variant_id] = _DOSAGE[gt_field]

    return samples[0], genotypes


def _build_feature_vector(
    sample_genotypes: dict[str, int],
    registry: FeatureRegistry,
    medians: dict[str, float],
) -> np.ndarray:
    """Assemble a single-sample feature vector ordered by ``registry``.

    Variants in the registry but absent from ``sample_genotypes`` are imputed to
    the stored training median (rounded to an int dosage). Variants in
    ``sample_genotypes`` but absent from the registry are silently dropped — the
    model has no weight for them.

    Args:
        sample_genotypes: Variant ID → 0/1/2 dosage for variants present in the VCF.
        registry: FeatureRegistry from the loaded artifact bundle.
        medians: Per-variant training medians from the loaded artifact bundle.

    Returns:
        Float ndarray of shape ``(1, len(registry.features))`` in column order.
    """
    sorted_entries = sorted(registry.features, key=lambda e: e.column_index)
    values: list[float] = []
    for entry in sorted_entries:
        if entry.variant_id in sample_genotypes:
            values.append(float(sample_genotypes[entry.variant_id]))
        else:
            median = medians.get(entry.variant_id, 0.0)
            values.append(float(round(median)))
    return np.array([values], dtype=float)


# @spec PRED-PROC-001, PRED-PROC-002, PRED-PROC-003, PRED-PROC-004, PRED-PROC-005,
#       PRED-PROC-006, PRED-PROC-007, PRED-PROC-008, PRED-PROC-009, PRED-PROC-010,
#       PRED-PROC-012, PRED-PROC-013, PRED-PROC-015, PRED-PROC-016, PRED-PROC-017,
#       PRED-PROC-018, PRED-PROC-019, PRED-PROC-021, PRED-DATA-001, PRED-DATA-002,
#       PRED-DATA-003, PRED-DATA-004, PRED-DATA-005, PRED-PROC-024
def predict(
    vcf_bytes: bytes,
    artifact: dict,
    model_artifact_version: str = "",
    top_n_markers: int = 20,
) -> PredictionResult:
    """Run single-sample inference and return a Pydantic-validated PredictionResult.

    The caller is responsible for supplying a pre-loaded artifact bundle — this
    function does not load from S3. The Lambda passes its warm ``_artifact_cache``
    directly; tests pass in-memory fixture dicts.

    Args:
        vcf_bytes: Raw VCF content with exactly one sample column.
        artifact: Pre-loaded model artifact bundle dict containing keys ``booster``,
            ``feature_registry``, ``imputation_medians``, and ``label_encoder``.
        model_artifact_version: S3 bundle prefix recorded verbatim in the returned
            PredictionResult for traceability (e.g. ``"models/20240115-a3f2c1/"``).
        top_n_markers: Maximum number of marker contributions to return, sorted by
            absolute SHAP value descending. Defaults to 20.

    Returns:
        Pydantic-validated PredictionResult containing the predicted ancestral
        population label, confidence score (max class probability), full class
        probability distribution, top-N marker contributions, and
        ``model_artifact_version``.

    Raises:
        PredictionError: If the VCF contains zero or multiple samples, or no
            registry variant has a readable genotype in it.
        TypeError: If ``artifact["booster"]`` is not an :class:`xgboost.Booster`.
        ModelOutputError: If the Booster's probability output is not a single
            row with one value per label-encoder class.
    """
    logger.info(
        "predict start [artifact_version=%s top_n_markers=%d]",
        model_artifact_version, top_n_markers,
    )

    booster = artifact["booster"]
    if not isinstance(booster, xgb.Booster):
        raise TypeError(
            f"artifact['booster'] must be an xgboost.Booster, got {type(booster).__name__}"
        )
    registry: FeatureRegistry = artifact["feature_registry"]
    medians: dict[str, float] = artifact["imputation_medians"]
    label_encoder: dict[int, str] = artifact["label_encoder"]

    sample_id, sample_genotypes = _parse_single_sample_vcf(vcf_bytes)

    n_registry = len(registry.features)
    n_present = sum(1 for e in registry.features if e.variant_id in sample_genotypes)
    logger.info(
        "predict variant coverage [present=%d total=%d sample_id=%s]",
        n_present, n_registry, sample_id,
    )
    if n_present == 0:
        # A vector built entirely from training medians says nothing about this
        # sample; refuse rather than return a confident-looking prediction.
        logger.error(
            "predict input rejected [sample_id=%s]: no registry variant has a readable genotype",
            sample_id,
        )
        raise PredictionError(
            f"None of the model's {n_registry} variants has a readable genotype in this VCF "
            "(check chromosome naming, reference build GRCh37, and genotype format)."
        )

    X = _build_feature_vector(sample_genotypes, registry, medians)

    dmatrix = xgb.DMatrix(X)
    # Under multi:softprob (XGBClassifier's multi-class default, used in training)
    # Booster.predict returns one probability per class. Any other shape means
    # the artifact's objective is not what inference assumes; fail loudly rather
    # than read class indices or margins as probabilities.
    proba = np.asarray(booster.predict(dmatrix))
    n_classes = len(label_encoder)
    if proba.shape != (1, n_classes):
        logger.error(
            "predict model-output-shape mismatch [artifact_version=%s shape=%s n_classes=%d]",
            model_artifact_version, proba.shape, n_classes,
        )
        raise ModelOutputError(
            f"Booster output shape {proba.shape} is not (1, {n_classes}); the artifact's "
            f"objective must produce per-class probabilities (multi:softprob)."
        )
    proba_row = proba[0]

    predicted_idx = int(np.argmax(proba_row))
    confidence = float(proba_row[predicted_idx])
    predicted_label = label_encoder.get(predicted_idx, str(predicted_idx))
    class_probabilities = {
        label_encoder.get(i, str(i)): float(proba_row[i]) for i in range(n_classes)
    }

    # Multi-class SHAP output shape is (n_samples, n_classes, n_features + 1); binary is
    # (n_samples, n_features + 1). We use the predicted-class slice for multi-class
    # so markers reflect what drove this specific prediction.
    contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True))
    n_features = len(registry.features)
    logger.info(
        "SHAP contribs shape=%s n_features=%d n_classes=%d predicted_idx=%d",
        contribs.shape, n_features, n_classes, predicted_idx,
    )
    if contribs.ndim == 3:
        # (n_samples, n_classes, n_features + 1)
        feature_contribs = contribs[0, predicted_idx, :n_features]
    elif contribs.ndim == 2 and contribs.shape[1] == n_classes * (n_features + 1):
        # Flat multi-class: contributions for all classes concatenated horizontally
        start = predicted_idx * (n_features + 1)
        feature_contribs = contribs[0, start : start + n_features]
    else:
        # Binary or unknown shape: take first n_features of first sample
        feature_contribs = contribs[0, :n_features]
    # Guarantee 1-D so downstream float() conversions never receive an array
    feature_contribs = np.asarray(feature_contribs).ravel()

    sorted_entries = sorted(registry.features, key=lambda e: e.column_index)
    abs_sorted_indices = np.argsort(np.abs(feature_contribs))[::-1][:top_n_markers]
    top_markers: list[MarkerContribution] = []
    for rank, idx in enumerate(abs_sorted_indices, start=1):
        idx_int = int(idx)
        entry = sorted_entries[idx_int]
        top_markers.append(MarkerContribution(
            variant_id=entry.variant_id,
            chrom=entry.chrom,
            pos=entry.pos,
            ref=entry.ref,
            alt=entry.alt,
            shap_contribution=float(feature_contribs[idx_int]),
            rank=rank,
        ))

    result = PredictionResult(
        sample_id=sample_id,
        predicted_phenotype=predicted_label,
        confidence_score=confidence,
        class_probabilities=class_probabilities,
        top_markers=top_markers,
        model_artifact_version=model_artifact_version,
        variants_observed=n_present,
        variants_total=n_registry,
        variant_coverage=n_present / n_registry,
    )

    logger.info(
        "predict complete [sample_id=%s phenotype=%s confidence=%.3f n_markers=%d]",
        sample_id, predicted_label, confidence, len(top_markers),
    )
    return result


# @spec PRED-PROC-001, PRED-PROC-014, PRED-PROC-015
def load_artifact(bucket: str, run_id: str) -> dict:
    """Load the artifact bundle from ``s3://{bucket}/models/{run_id}/``.

    Accepts either a clean ``run_id`` (e.g. ``"20240115-a3f2c1"``) or a full bundle
    prefix (e.g. ``"models/20240115-a3f2c1/"``); both forms resolve to the same
    canonical S3 prefix.

    Args:
        bucket: S3 bucket containing the artifact files.
        run_id: Clean run identifier or full ``models/{run_id}/`` prefix.

    Returns:
        Dict with keys ``booster``, ``feature_registry``, ``imputation_medians``,
        ``label_encoder``, and ``evaluation_report``. The ``booster`` value is a
        plain :class:`xgboost.Booster` deserialized from ``model.json``; training
        saves an ``XGBClassifier``, whose JSON model format the Booster reads
        directly, so no scikit-learn import is needed at inference time.
    """
    prefix = (
        run_id if run_id.startswith("models/") and run_id.endswith("/") else f"models/{run_id}/"
    )
    logger.info("load_artifact start [bucket=%s prefix=%s]", bucket, prefix)

    s3 = boto3.client("s3")

    def _get_json(key: str) -> Any:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read())

    model_obj = s3.get_object(Bucket=bucket, Key=f"{prefix}model.json")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp_path.write_bytes(model_obj["Body"].read())
    try:
        booster = xgb.Booster()
        booster.load_model(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    feature_registry = FeatureRegistry(**_get_json(f"{prefix}feature_registry.json"))
    imputation_medians = _get_json(f"{prefix}imputation_medians.json")
    label_encoder_raw = _get_json(f"{prefix}label_encoder.json")
    # JSON serializes int keys as strings; restore int keys for ergonomic lookup.
    label_encoder = {int(k): v for k, v in label_encoder_raw.items()}
    evaluation_report = _get_json(f"{prefix}evaluation_report.json")

    logger.info(
        "load_artifact complete [bucket=%s prefix=%s n_features=%d]",
        bucket, prefix, len(feature_registry.features),
    )
    return {
        "booster": booster,
        "feature_registry": feature_registry,
        "imputation_medians": imputation_medians,
        "label_encoder": label_encoder,
        "evaluation_report": evaluation_report,
    }
