"""Model training: XGBoost classifier with stratified k-fold CV and held-out test evaluation.

Implements the training segment of the arrow of intent. :func:`train` fits an XGBoost
classifier on the training-split samples of a :class:`FeatureMatrix`, runs k-fold
cross-validation with early stopping, retrains a final model on all training-split
samples using the mean ``best_iteration`` across folds, and evaluates it exactly once
on the held-out test split. :func:`save_artifact` persists the complete inference
bundle to S3 under ``models/{run_id}/``.

See ``docs/llds/04_model-training.md`` for the canonical design and
``docs/specs/04_model-training.md`` for the EARS specs realized here.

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
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from genomic_ancestry_pipeline.deployment import get_s3_paths
from genomic_ancestry_pipeline.models import (
    AggregateMetrics,
    Calibration,
    CalibrationBin,
    EvaluationReport,
    FeatureMatrix,
    FeatureRegistry,
    FoldResult,
    OofPredictions,
    OofSamplePrediction,
    SamplePrediction,
    TestPredictions,
    TestSetMetrics,
    TrainingPredictions,
)

logger = logging.getLogger(__name__)

CALIBRATION_BINS = 10
PROBABILITY_SUM_TOLERANCE = 1e-6


class TrainingError(Exception):
    """Raised when training cannot produce a trustworthy model or evaluation."""

_DEFAULT_HYPERPARAMETERS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "mlogloss",
}


def _evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, class_indices: list[int]
) -> tuple[dict[str, float], list[list[int]], float]:
    """Return (per-class F1 dict, confusion matrix, macro F1) for integer predictions.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels, same length as ``y_true``.
        class_indices: All possible class indices, used as the F1/CM label space so
            absent classes still appear as zero columns.

    Returns:
        Tuple of ``(f1_per_class, confusion_matrix, f1_macro)``.
    """
    f1_arr = f1_score(
        y_true, y_pred, labels=class_indices, average=None, zero_division=0
    )
    f1_macro = float(
        f1_score(y_true, y_pred, labels=class_indices, average="macro", zero_division=0)
    )
    cm = confusion_matrix(y_true, y_pred, labels=class_indices).tolist()
    f1_per_class = {str(class_indices[i]): float(f1_arr[i]) for i in range(len(class_indices))}
    return f1_per_class, cm, f1_macro


# @spec TRAIN-PROC-017
def _check_probabilities(proba, sample_ids: list[str], n_classes: int, split: str) -> np.ndarray:
    """Return ``proba`` as a 2-D array, or raise if any row is not a probability distribution.

    Every row must have one value per class, each finite and in [0, 1], summing to 1
    within ``PROBABILITY_SUM_TOLERANCE``. Rows are never renormalized.
    """
    rows = list(proba)
    if len(rows) != len(sample_ids):
        raise TrainingError(
            f"{split} probabilities have {len(rows)} rows for {len(sample_ids)} samples")
    for sample_id, row in zip(sample_ids, rows, strict=True):
        values = np.asarray(row, dtype=float).ravel()
        problem = None
        if values.size != n_classes:
            problem = f"has {values.size} values, expected one per class ({n_classes})"
        elif not np.all(np.isfinite(values)):
            problem = "has a value that is not finite"
        elif np.any((values < 0) | (values > 1)):
            problem = "has a value outside [0, 1]"
        elif abs(float(values.sum()) - 1.0) > PROBABILITY_SUM_TOLERANCE:
            problem = f"sums to {float(values.sum())!r}, not 1"
        if problem:
            logger.error("train invalid probabilities [split=%s sample=%s]", split, sample_id)
            raise TrainingError(f"{split} probability row for sample {sample_id} {problem}")
    return np.asarray([np.asarray(r, dtype=float).ravel() for r in rows])


# @spec TRAIN-PROC-012, TRAIN-PROC-013, TRAIN-PROC-014, TRAIN-PROC-015
def _calibration(proba: np.ndarray, y_true: np.ndarray) -> Calibration:
    """Equal-width reliability bins and expected calibration error over test probabilities."""
    confidence = proba.max(axis=1)
    correct = np.argmax(proba, axis=1) == y_true
    index = np.minimum(np.floor(confidence * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    n = len(confidence)
    bins, ece = [], 0.0
    for i in range(CALIBRATION_BINS):
        members = index == i
        count = int(members.sum())
        if count:
            mean_conf = float(confidence[members].mean())
            accuracy = float(correct[members].mean())
            ece += count / n * abs(accuracy - mean_conf)
        else:
            mean_conf = accuracy = None
        bins.append(CalibrationBin(lower=i / CALIBRATION_BINS, upper=(i + 1) / CALIBRATION_BINS,
                                   count=count, mean_confidence=mean_conf, accuracy=accuracy))
    return Calibration(ece=ece, bins=bins)


# @spec TRAIN-PROC-001, TRAIN-PROC-002, TRAIN-PROC-003, TRAIN-PROC-004,
#       TRAIN-PROC-005, TRAIN-PROC-006, TRAIN-PROC-007, TRAIN-PROC-008,
#       TRAIN-PROC-009, TRAIN-PROC-010, TRAIN-PROC-011, TRAIN-PROC-018, TRAIN-PROC-019
def train(
    feature_matrix: FeatureMatrix,
    *,
    label_encoder: dict[int, str],
    k_folds: int = 5,
    random_state: int = 42,
    early_stopping_rounds: int = 20,
) -> tuple[Any, EvaluationReport, TrainingPredictions]:
    """Train XGBoost with stratified k-fold CV, retrain on all training data, evaluate test split.

    Cross-validation runs only on the training-split samples, and records each
    training sample's out-of-fold class probabilities. No test-split row reaches
    any model until a single probability call on the final model, whose output
    gives the test metrics, the calibration, and the saved test predictions.

    Args:
        feature_matrix: Model-ready feature matrix with train/test split assignments.
        label_encoder: Class index → population code; defines the class set.
        k_folds: Number of stratified CV folds. Defaults to 5.
        random_state: RNG seed for fold splits and XGBoost reproducibility. Defaults to 42.
        early_stopping_rounds: Patience for XGBoost early stopping per fold. Defaults to 20.

    Returns:
        ``(model, evaluation_report, predictions)``: the classifier retrained on all
        training-split samples; per-fold, aggregate and test-set metrics with
        calibration; and the test and out-of-fold per-sample probabilities
        (``predictions.oof`` is None when cross-validation could not run).

    Raises:
        TrainingError: If the test split is empty or any probability row is invalid.
    """
    logger.info(
        "train start [n_samples=%d n_features=%d k_folds=%d]",
        feature_matrix.X.shape[0], feature_matrix.X.shape[1], k_folds,
    )

    train_mask = np.array([s == "train" for s in feature_matrix.splits])
    test_mask = ~train_mask
    if not test_mask.any():
        logger.error("train empty test split [n_samples=%d]", len(feature_matrix.splits))
        raise TrainingError("the test split is empty; there is nothing to evaluate on")
    X_train = feature_matrix.X[train_mask]
    y_train = np.asarray(feature_matrix.y)[train_mask].astype(int)
    X_test = feature_matrix.X[test_mask]
    y_test = np.asarray(feature_matrix.y)[test_mask].astype(int)
    ids = np.asarray(feature_matrix.sample_ids)
    train_ids = ids[train_mask].tolist()
    test_ids = ids[test_mask].tolist()

    class_indices = sorted(int(k) for k in label_encoder)
    n_classes = len(class_indices)

    # StratifiedKFold rejects n_splits > the smallest class present; clamp so small
    # training cohorts still run CV, and skip CV when some class has a single sample.
    train_class_counts = np.bincount(y_train, minlength=n_classes)
    positive_counts = train_class_counts[train_class_counts > 0]
    min_class_size = int(positive_counts.min()) if positive_counts.size else 0
    effective_k_folds = min(k_folds, min_class_size) if min_class_size >= 2 else 0

    # ── Cross-validation on the training split ────────────────────────────────
    fold_results: list[FoldResult] = []
    fold_trees: list[int] = []
    oof: dict[int, OofSamplePrediction] = {}

    if effective_k_folds >= 2:
        kfold = StratifiedKFold(n_splits=effective_k_folds, shuffle=True,
                                random_state=random_state)
        fold_splits = kfold.split(X_train, y_train)
    else:
        logger.warning(
            "train cross-validation did not run: the smallest training class has %d "
            "sample(s); at least 2 are needed. No out-of-fold predictions are recorded.",
            min_class_size,
        )
        fold_splits = iter([])

    for fold_idx, (tr_idx, val_idx) in enumerate(fold_splits):
        clf = xgb.XGBClassifier(
            **_DEFAULT_HYPERPARAMETERS,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )
        clf.fit(X_train[tr_idx], y_train[tr_idx],
                eval_set=[(X_train[val_idx], y_train[val_idx])], verbose=False)

        best_iter = getattr(clf, "best_iteration", None)
        if isinstance(best_iter, int):
            fold_trees.append(best_iter + 1)  # best_iteration is a 0-based round index

        val_ids = [train_ids[i] for i in val_idx]
        proba = _check_probabilities(clf.predict_proba(X_train[val_idx]), val_ids,
                                     n_classes, "out-of-fold")
        y_fold_pred = np.argmax(proba, axis=1)
        f1_dict, cm, f1_mac = _evaluate_predictions(y_train[val_idx], y_fold_pred,
                                                    class_indices)
        fold_results.append(FoldResult(fold_index=fold_idx, f1_per_class=f1_dict,
                                       f1_macro=f1_mac, confusion_matrix=cm))
        for row, i in enumerate(val_idx):
            oof[int(i)] = OofSamplePrediction(
                sample_id=train_ids[i], population=label_encoder[int(y_train[i])],
                probabilities=[float(v) for v in proba[row]], fold=fold_idx)

    # ── Aggregate CV metrics ──────────────────────────────────────────────────
    if fold_results:
        f1_macros = np.array([fr.f1_macro for fr in fold_results])
        f1_mean = float(f1_macros.mean())
        f1_std = float(f1_macros.std(ddof=0))
        cms = np.array([fr.confusion_matrix for fr in fold_results], dtype=float)
        cm_mean = cms.mean(axis=0).tolist() if cms.size else []
    else:
        f1_mean, f1_std, cm_mean = 0.0, 0.0, []
    aggregate = AggregateMetrics(f1_macro_mean=f1_mean, f1_macro_std=f1_std,
                                 confusion_matrix_mean=cm_mean)

    # ── Final retrain on all training-split samples ───────────────────────────
    # The mean tree count the folds' early stopping chose; no early stopping here,
    # since there is no held-out data to watch, so exactly that many trees are built.
    final_n_estimators = (
        int(round(float(np.mean(fold_trees))))
        if fold_trees
        else int(_DEFAULT_HYPERPARAMETERS["n_estimators"])
    )
    final_clf = xgb.XGBClassifier(
        **{**_DEFAULT_HYPERPARAMETERS, "n_estimators": final_n_estimators},
        random_state=random_state,
    )
    final_clf.fit(X_train, y_train, verbose=False)

    # ── Held-out test evaluation: one probability call ────────────────────────
    test_proba = _check_probabilities(final_clf.predict_proba(X_test), test_ids,
                                      n_classes, "test")
    y_test_pred = np.argmax(test_proba, axis=1)
    test_f1_dict, test_cm, test_f1_mac = _evaluate_predictions(y_test, y_test_pred,
                                                               class_indices)
    test_set = TestSetMetrics(
        f1_per_class=test_f1_dict,
        f1_macro=test_f1_mac,
        confusion_matrix=test_cm,
        calibration=_calibration(test_proba, y_test),
    )
    report = EvaluationReport(folds=fold_results, aggregate=aggregate, test_set=test_set)

    predictions = TrainingPredictions(
        test=TestPredictions(predictions=[
            SamplePrediction(sample_id=sid, population=label_encoder[int(y)],
                             probabilities=[float(v) for v in row])
            for sid, y, row in zip(test_ids, y_test, test_proba, strict=True)
        ]),
        oof=OofPredictions(predictions=[oof[i] for i in sorted(oof)]) if fold_results else None,
    )

    logger.info(
        "train complete [folds=%d final_n_estimators=%d test_f1_macro=%.3f ece=%.3f]",
        len(fold_results), final_n_estimators, test_f1_mac, test_set.calibration.ece,
    )
    return final_clf, report, predictions


# @spec TRAIN-DATA-001, TRAIN-DATA-002, TRAIN-DATA-003, TRAIN-DATA-004, TRAIN-DATA-008
def save_artifact(
    booster: Any,
    registry: FeatureRegistry,
    imputation_medians: dict[str, float],
    label_encoder: dict[int, str],
    evaluation_report: EvaluationReport,
    bucket: str,
    run_id: str,
    test_predictions: TestPredictions,
    oof_predictions: OofPredictions | None = None,
) -> None:
    """Persist the model artifact bundle to ``s3://{bucket}/models/{run_id}/``.

    Writes five files that together form a self-contained inference bundle:
    ``model.json`` (XGBoost booster), ``feature_registry.json``,
    ``imputation_medians.json``, ``evaluation_report.json``, and
    ``label_encoder.json`` (integer class index → population label string).

    Args:
        booster: Trained XGBoost classifier or Booster supporting ``save_model``.
        registry: FeatureRegistry from feature engineering.
        imputation_medians: Per-variant training-split medians from preprocessing.
        label_encoder: Mapping of integer class indices to population label strings.
        evaluation_report: Cross-validation and test-set evaluation results.
        bucket: S3 bucket name.
        run_id: Training run identifier; artifacts land under ``models/{run_id}/``.
        test_predictions: Final-model probabilities for the held-out test samples.
        oof_predictions: Out-of-fold probabilities, or None when CV did not run.

    The two prediction files are uploaded first: uploads go one file at a time,
    so any bundle complete enough to pass the Lambda's completeness check also
    has its prediction files.
    """
    logger.info("save_artifact start [bucket=%s run_id=%s]", bucket, run_id)

    s3 = boto3.client("s3")
    paths = get_s3_paths(bucket, run_id)
    prefix = paths["model"].rsplit("/", 1)[0] + "/"

    s3.put_object(Bucket=bucket, Key=f"{prefix}test_predictions.json",
                  Body=test_predictions.model_dump_json().encode("utf-8"))
    if oof_predictions is not None:
        s3.put_object(Bucket=bucket, Key=f"{prefix}oof_predictions.json",
                      Body=oof_predictions.model_dump_json().encode("utf-8"))

    # XGBoost's save_model dispatches on file extension; a .json suffix triggers
    # the JSON serializer. We read the file back as bytes for S3 upload.
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        booster.save_model(str(tmp_path))
        model_bytes = tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)

    s3.put_object(Bucket=bucket, Key=paths["model"], Body=model_bytes)
    s3.put_object(
        Bucket=bucket,
        Key=paths["feature_registry"],
        Body=registry.model_dump_json().encode("utf-8"),
    )
    s3.put_object(
        Bucket=bucket,
        Key=paths["imputation_medians"],
        Body=json.dumps(imputation_medians).encode("utf-8"),
    )
    s3.put_object(
        Bucket=bucket,
        Key=paths["evaluation_report"],
        Body=evaluation_report.model_dump_json().encode("utf-8"),
    )
    # JSON requires string keys; cast int class indices to strings during serialization.
    label_encoder_serialized = {str(k): v for k, v in label_encoder.items()}
    s3.put_object(
        Bucket=bucket,
        Key=paths["label_encoder"],
        Body=json.dumps(label_encoder_serialized).encode("utf-8"),
    )

    logger.info("save_artifact complete [bucket=%s run_id=%s]", bucket, run_id)
