from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, model_validator


class SampleMetadata(BaseModel):
    """Per-sample population codes and prediction labels parsed from the sample TSV."""

    population: dict[str, str]  # sample_id → population code
    phenotype_labels: dict[str, str]  # sample_id → prediction label (the population code)


class RawVariant(BaseModel):
    """A single bi-allelic SNP from the VCF with per-sample genotype strings."""

    chrom: str
    pos: int
    ref: str
    alt: str
    genotypes: dict[str, str | None]  # sample_id → "0|0" | "0|1" | "1|1" | None (missing)


class RawSnpDataset(BaseModel):
    """Complete raw dataset: ordered sample list, variant records, and metadata."""

    samples: list[str]
    variants: list[RawVariant]
    metadata: SampleMetadata


class CleanVariant(BaseModel):
    """A preprocessed SNP variant with per-sample dosage-encoded genotypes."""

    variant_id: str  # "{chrom}_{pos}_{ref}_{alt}"
    genotypes: dict[str, int]  # sample_id → 0 | 1 | 2 (dosage encoding)


class CleanSnpDataset(BaseModel):
    """Preprocessed dataset: dosage-encoded variants, imputation medians, and train/test splits."""

    samples: list[str]
    variants: list[CleanVariant]
    metadata: SampleMetadata
    imputation_medians: dict[str, float]  # variant_id → training-split median
    sample_splits: dict[str, Literal["train", "test"]]  # sample_id → split assignment


class FeatureEntry(BaseModel):
    """Metadata for one selected feature column in the model-ready matrix."""

    column_index: int
    variant_id: str  # "{chrom}_{pos}_{ref}_{alt}"
    chrom: str
    pos: int
    ref: str
    alt: str
    maf: float


class FeatureRegistry(BaseModel):
    """Ordered catalog of selected features, parallel to the columns of FeatureMatrix.X."""

    features: list[FeatureEntry]


@dataclass
class FeatureMatrix:
    """Model-ready feature matrix with labels, sample identifiers, and split assignments."""

    X: np.ndarray  # shape (n_samples, n_features), dtype float
    y: np.ndarray  # shape (n_samples,), population class indices
    sample_ids: list[str]
    splits: list[Literal["train", "test"]]  # parallel to sample_ids
    registry: FeatureRegistry


class MarkerContribution(BaseModel):
    """SHAP contribution of a single SNP marker to a population prediction."""

    variant_id: str
    chrom: str
    pos: int
    ref: str
    alt: str
    shap_contribution: float  # signed; magnitude = importance
    rank: int  # 1 = largest absolute contribution


class PredictionResult(BaseModel):
    """Inference result: population label, confidence score, and top marker attributions."""

    sample_id: str
    predicted_phenotype: str  # predicted population code, e.g. "CHB"
    confidence_score: float  # max class probability, in [0.0, 1.0]
    class_probabilities: dict[str, float]  # all classes, human-readable labels
    top_markers: list[MarkerContribution]
    model_artifact_version: str  # S3 key of the artifact bundle used
    variants_observed: int  # registry variants with a readable genotype in the input VCF
    variants_total: int  # variants in the model's FeatureRegistry
    variant_coverage: float  # variants_observed / variants_total, unrounded

    # @spec PRED-DATA-003, PRED-DATA-004, PRED-DATA-005, PRED-PROC-023
    @model_validator(mode="after")
    def _coverage_is_consistent(self) -> PredictionResult:
        if not 1 <= self.variants_observed <= self.variants_total:
            raise ValueError(
                f"variants_observed {self.variants_observed} must be between 1 and "
                f"variants_total {self.variants_total}")
        expected = self.variants_observed / self.variants_total
        if not math.isclose(self.variant_coverage, expected):
            raise ValueError(
                f"variant_coverage {self.variant_coverage} does not equal "
                f"variants_observed / variants_total = {expected}")
        return self


class FoldResult(BaseModel):
    """Per-fold evaluation metrics from k-fold cross-validation."""

    fold_index: int
    f1_per_class: dict[str, float]  # class label → F1
    f1_macro: float
    confusion_matrix: list[list[int]]


class AggregateMetrics(BaseModel):
    """Cross-validation aggregate: mean and std of per-fold macro F1 scores."""

    f1_macro_mean: float
    f1_macro_std: float
    confusion_matrix_mean: list[list[float]]


class CalibrationBin(BaseModel):
    """One equal-width confidence bin of the held-out test-set calibration."""

    lower: float  # inclusive lower edge
    upper: float  # exclusive upper edge (inclusive for the last bin)
    count: int
    mean_confidence: float | None  # None when count is 0
    accuracy: float | None  # None when count is 0


class Calibration(BaseModel):
    """Held-out test-set calibration: 10 confidence bins and expected calibration error."""

    ece: float
    bins: list[CalibrationBin]


# @spec TRAIN-DATA-007
class TestSetMetrics(BaseModel):
    """Held-out test set metrics computed once on the final retrained model."""

    __test__ = False  # not a pytest test class, despite the name

    f1_per_class: dict[str, float]
    f1_macro: float
    confusion_matrix: list[list[int]]
    calibration: Calibration | None = None  # absent in reports from before it was recorded


class EvaluationReport(BaseModel):
    """Full evaluation report: per-fold CV results, aggregate metrics, and test set metrics."""

    model_artifact_version: str | None = None  # "models/{run_id}/"; absent in older reports
    folds: list[FoldResult]
    aggregate: AggregateMetrics
    test_set: TestSetMetrics | None = None


class SamplePrediction(BaseModel):
    """One sample's class probabilities, indexed by label-encoder class."""

    sample_id: str
    population: str  # true population code
    probabilities: list[float]


class OofSamplePrediction(SamplePrediction):
    """An out-of-fold prediction: a training sample scored by the fold that validated it."""

    fold: int  # FoldResult.fold_index of that fold


# @spec TRAIN-DATA-005
class TestPredictions(BaseModel):
    """Contents of ``test_predictions.json``: the final model on every held-out test sample."""

    __test__ = False  # not a pytest test class, despite the name

    model_artifact_version: str | None = None  # set by the training entry point
    predictions: list[SamplePrediction]


# @spec TRAIN-DATA-006
class OofPredictions(BaseModel):
    """Contents of ``oof_predictions.json``: out-of-fold predictions for the training split."""

    model_artifact_version: str | None = None
    predictions: list[OofSamplePrediction]


@dataclass
class TrainingPredictions:
    """Per-sample probabilities from one training run; ``oof`` is None when CV did not run."""

    test: TestPredictions
    oof: OofPredictions | None
