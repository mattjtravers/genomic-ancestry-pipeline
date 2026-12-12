"""Tests for training's Stage 2 outputs — TRAIN-PROC-007, 009..019, TRAIN-DATA-004..008.

``XGBClassifier`` is replaced by a recording stand-in whose probabilities are
scripted per sample and per model instance. Column 0 of the feature matrix
carries each sample's row number, so every call can be traced to the samples
it received. That makes the leakage rule, out-of-fold bookkeeping and
calibration bins checkable exactly, without depending on what a real model
learns.
"""
from __future__ import annotations

import json
import logging
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from genomic_ancestry_pipeline import models, training
from genomic_ancestry_pipeline.models import (
    AggregateMetrics,
    EvaluationReport,
    FeatureEntry,
    FeatureMatrix,
    FeatureRegistry,
)

LABELS = {0: "CEU", 1: "CHB", 2: "YRI"}
VERSION = "models/20990101-abc123/"

# Held-out test rows: (true class, probabilities). Confidence and calibration bin noted.
TEST_ROWS = [
    (0, [1.0, 0.0, 0.0]),                    # 1.00 → bin 9, correct
    (0, [0.95, 0.03, 0.02]),                 # 0.95 → bin 9, correct
    (1, [0.7, 0.2, 0.1]),                    # 0.70 exactly → bin 7, wrong
    (0, [0.7 - 1e-12, 0.2 + 1e-12, 0.1]),    # just under 0.70 → bin 6, correct
    (0, [0.55, 0.45, 0.0]),                  # 0.55 → bin 5, correct
    (2, [0.5, 0.3, 0.2]),                    # 0.50 → bin 5, wrong
    (1, [0.2, 0.45, 0.35]),                  # 0.45 → bin 4, correct
    (2, [0.3, 0.4, 0.3]),                    # 0.40 → bin 4, wrong
    (2, [0.1, 0.1, 0.8]),                    # 0.80 → bin 8, correct
    (1, [0.05, 0.85, 0.1]),                  # 0.85 → bin 8, correct
    (2, [0.6, 0.1, 0.3]),                    # 0.60 → bin 6, wrong
    (1, [0.34, 0.33, 0.33]),                 # 0.34 → bin 3, wrong
]
N_TRAIN_PER_CLASS = 10
BEST_ITERATIONS = [8, 9, 11]  # per fold (k = 3); trees = best_iteration + 1 → 9, 10, 12


def _matrix(train_per_class=(N_TRAIN_PER_CLASS,) * 3, test_rows=TEST_ROWS) -> FeatureMatrix:
    """Training rows per class plus the scripted test rows, interleaved so splits alternate."""
    rows = []  # (class, split, scripted test probabilities or None)
    for c, n in enumerate(train_per_class):
        rows += [(c, "train", None)] * n
    rows += [(c, "test", probs) for c, probs in test_rows]
    order = list(range(len(rows)))
    order = order[::2] + order[1::2]
    rows = [rows[i] for i in order]
    rng = np.random.default_rng(0)
    X = np.column_stack([np.arange(len(rows), dtype=float), rng.normal(size=(len(rows), 4))])
    registry = FeatureRegistry(features=[
        FeatureEntry(column_index=i, variant_id=f"15_{i}_A_G", chrom="15", pos=i, ref="A",
                     alt="G", maf=0.25) for i in range(X.shape[1])])
    fm = FeatureMatrix(X=X, y=np.array([c for c, _, _ in rows]),
                       sample_ids=[f"S{i:03d}" for i in range(len(rows))],
                       splits=[s for _, s, _ in rows], registry=registry)
    # Each test sample's (by row number) scripted probabilities.
    fm._test_probs = {i: probs for i, (_, s, probs) in enumerate(rows) if s == "test"}
    return fm


def _fold_probs(instance: int, row: int) -> list[float]:
    """Training-row probabilities that differ per model instance and per sample."""
    base = [0.5, 0.3, 0.2]
    shift = (row + instance) % 3
    return base[shift:] + base[:shift]


class Recorder:
    """Stands in for ``xgb.XGBClassifier``; records every call with the rows it received."""

    def __init__(self, fm: FeatureMatrix, best_iterations=BEST_ITERATIONS, override=None):
        self.matrix = fm
        self.best_iterations = list(best_iterations)
        self.override = override or {}  # (instance index, row) → probabilities
        self.instances: list[dict] = []

    def factory(self):
        rec = self

        class FakeClassifier:
            def __init__(self, **kwargs):
                self.index = len(rec.instances)
                self.log = {"kwargs": kwargs, "calls": []}
                rec.instances.append(self.log)
                self.best_iteration = None

            def fit(self, X, y, eval_set=None, **kwargs):
                self.log["calls"].append(("fit", X[:, 0].astype(int).tolist(), eval_set,
                                          kwargs))
                if eval_set and self.log["kwargs"].get("early_stopping_rounds"):
                    its = rec.best_iterations
                    self.best_iteration = its[self.index] if self.index < len(its) else 0
                return self

            def predict_proba(self, X):
                rows = X[:, 0].astype(int).tolist()
                self.log["calls"].append(("predict_proba", rows))
                out = []
                for r in rows:
                    if (self.index, r) in rec.override:
                        out.append(rec.override[(self.index, r)])
                    elif r in rec.matrix._test_probs:
                        out.append(rec.matrix._test_probs[r])
                    else:
                        out.append(_fold_probs(self.index, r))
                try:
                    return np.array(out, dtype=float)
                except ValueError:  # rows of different lengths
                    return out

            def predict(self, X):
                rows = X[:, 0].astype(int).tolist()
                self.log["calls"].append(("predict", rows))
                return np.argmax(self.predict_proba(X), axis=1)

        return FakeClassifier


@pytest.fixture
def run(monkeypatch):
    """Train on a matrix with the recording classifier; returns (result, recorder, fm)."""
    def _run(fm=None, k_folds=3, **recorder_kw):
        fm = fm if fm is not None else _matrix()
        rec = Recorder(fm, **recorder_kw)
        monkeypatch.setattr(training.xgb, "XGBClassifier", rec.factory())
        result = training.train(fm, label_encoder=LABELS, k_folds=k_folds)
        return result, rec, fm
    return _run


def _ids(fm, split):
    return [i for i, s in enumerate(fm.splits) if s == split]


# ── No leakage, one test call ───────────────────────────────────────────────────


# @spec TRAIN-PROC-007
def test_no_test_row_reaches_any_model_before_the_single_test_call(run):
    _, rec, fm = run()
    test = set(_ids(fm, "test"))
    touching = []
    for i, inst in enumerate(rec.instances):
        for call in inst["calls"]:
            rows = set(call[1])
            if call[0] == "fit" and call[2]:
                for X_eval, _ in call[2]:
                    rows |= set(X_eval[:, 0].astype(int).tolist())
            if rows & test:
                touching.append((i, call[0], rows))
    assert len(touching) == 1, touching
    index, kind, rows = touching[0]
    assert index == len(rec.instances) - 1 and kind == "predict_proba"
    assert rows == test


# @spec TRAIN-PROC-011
def test_test_metrics_use_most_probable_class_from_one_probability_call(run):
    (_, report, _), _, fm = run()
    expected = np.zeros((3, 3), dtype=int)
    for true, probs in TEST_ROWS:
        expected[true][int(np.argmax(probs))] += 1
    assert report.test_set.confusion_matrix == expected.tolist()


# ── Folds and out-of-fold predictions ──────────────────────────────────────────


def _fold_calls(rec):
    """Per fold instance: (validation rows, probabilities it returned)."""
    out = []
    for i, inst in enumerate(rec.instances[:-1]):
        calls = [c for c in inst["calls"] if c[0] == "predict_proba"]
        assert len(calls) == 1, f"fold {i} must predict probabilities once"
        rows = calls[0][1]
        out.append((rows, [_fold_probs(i, r) for r in rows]))
    return out


# @spec TRAIN-PROC-009
def test_fold_metrics_use_most_probable_class(run):
    (_, report, _), rec, fm = run()
    for fold, (rows, probs) in zip(report.folds, _fold_calls(rec), strict=True):
        expected = np.zeros((3, 3), dtype=int)
        for r, p in zip(rows, probs, strict=True):
            expected[fm.y[r]][int(np.argmax(p))] += 1
        assert fold.confusion_matrix == expected.tolist()


# @spec TRAIN-PROC-010
def test_every_training_sample_has_one_out_of_fold_prediction_from_its_fold(run):
    (_, report, preds), rec, fm = run()
    by_id = {p.sample_id: p for p in preds.oof.predictions}
    assert sorted(by_id) == sorted(fm.sample_ids[i] for i in _ids(fm, "train"))
    for fold, (rows, probs) in zip(report.folds, _fold_calls(rec), strict=True):
        for r, p in zip(rows, probs, strict=True):
            entry = by_id[fm.sample_ids[r]]
            assert entry.fold == fold.fold_index
            assert entry.probabilities == pytest.approx(p)


# @spec TRAIN-PROC-018
def test_no_out_of_fold_predictions_when_cv_cannot_run(run, caplog):
    fm = _matrix(train_per_class=(10, 10, 1))
    with caplog.at_level(logging.WARNING):
        (_, report, preds), _, _ = run(fm=fm)
    assert preds.oof is None
    assert report.folds == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("cross-validation" in m.lower() and "1" in m for m in warnings), warnings


# ── Final retrain ───────────────────────────────────────────────────────────────


# @spec TRAIN-PROC-004
def test_final_model_uses_mean_tree_count_of_folds(run):
    _, rec, _ = run()
    final = rec.instances[-1]
    # best_iteration 8, 9, 11 → 9, 10, 12 trees → mean 10.33 → 10.
    assert final["kwargs"]["n_estimators"] == 10


# @spec TRAIN-PROC-004
def test_final_fit_has_no_early_stopping_and_no_eval_set(run):
    _, rec, _ = run()
    final = rec.instances[-1]
    assert final["kwargs"].get("early_stopping_rounds") is None
    fits = [c for c in final["calls"] if c[0] == "fit"]
    assert len(fits) == 1 and fits[0][2] is None


# ── Calibration ─────────────────────────────────────────────────────────────────


def _expected_calibration():
    """Independent computation of TRAIN-PROC-013..015 from TEST_ROWS."""
    bins = [[] for _ in range(10)]
    for true, probs in TEST_ROWS:
        conf = max(probs)
        bins[min(math.floor(conf * 10), 9)].append((conf, int(np.argmax(probs)) == true))
    out = []
    for i, members in enumerate(bins):
        if members:
            out.append({"lower": i / 10, "upper": (i + 1) / 10, "count": len(members),
                        "mean_confidence": sum(c for c, _ in members) / len(members),
                        "accuracy": sum(ok for _, ok in members) / len(members)})
        else:
            out.append({"lower": i / 10, "upper": (i + 1) / 10, "count": 0,
                        "mean_confidence": None, "accuracy": None})
    ece = sum(b["count"] / len(TEST_ROWS) * abs(b["accuracy"] - b["mean_confidence"])
              for b in out if b["count"])
    return out, ece


# @spec TRAIN-PROC-012, TRAIN-PROC-013, TRAIN-PROC-014
def test_calibration_bins(run):
    (_, report, _), _, _ = run()
    cal = report.test_set.calibration
    expected, _ = _expected_calibration()
    got = [b.model_dump() for b in cal.bins]
    assert len(got) == 10
    for g, e in zip(got, expected, strict=True):
        assert (g["lower"], g["upper"], g["count"]) == pytest.approx(
            (e["lower"], e["upper"], e["count"]))
        for key in ("mean_confidence", "accuracy"):
            assert (g[key] is None) == (e[key] is None)
            if e[key] is not None:
                assert g[key] == pytest.approx(e[key])
    counts = [b["count"] for b in got]
    # Hand-checked: bins 0–2 empty; 0.70 in bin 7; 0.6999… in bin 6; 1.0 in bin 9.
    assert counts == [0, 0, 0, 1, 2, 2, 2, 1, 2, 2]


# @spec TRAIN-PROC-015
def test_expected_calibration_error(run):
    (_, report, _), _, _ = run()
    _, ece = _expected_calibration()
    assert report.test_set.calibration.ece == pytest.approx(ece)


# ── Probability rows and empty test split ───────────────────────────────────────


@pytest.mark.parametrize(
    ("bad", "where"),
    [
        pytest.param([0.6, 0.3, 0.2], "test", id="test-sum"),
        pytest.param([0.5, 0.5], "test", id="test-length"),
        pytest.param([float("nan"), 0.5, 0.5], "test", id="test-nan"),
        pytest.param([1.2, -0.2, 0.0], "test", id="test-out-of-range"),
        pytest.param([0.5, 0.5, 0.5], "oof", id="oof-sum"),
        pytest.param([float("inf"), 0.0, 0.0], "oof", id="oof-infinite"),
    ],
)
# @spec TRAIN-PROC-017
def test_bad_probability_row_raises_naming_split_and_sample(monkeypatch, bad, where):
    fm = _matrix()
    if where == "test":
        row = _ids(fm, "test")[0]
        fm._test_probs[row] = bad
        override = {}
    else:
        rec_probe = Recorder(fm)
        monkeypatch.setattr(training.xgb, "XGBClassifier", rec_probe.factory())
        training.train(fm, label_encoder=LABELS, k_folds=3)
        row = next(c for c in rec_probe.instances[0]["calls"]
                   if c[0] == "predict_proba")[1][0]  # a validation row of fold 0
        override = {(0, row): bad}
    rec = Recorder(fm, override=override)
    monkeypatch.setattr(training.xgb, "XGBClassifier", rec.factory())
    with pytest.raises(training.TrainingError) as exc:
        training.train(fm, label_encoder=LABELS, k_folds=3)
    message = str(exc.value).lower()
    assert fm.sample_ids[row].lower() in message
    assert ("test" in message) if where == "test" else ("out-of-fold" in message)


# @spec TRAIN-PROC-019
def test_empty_test_split_raises(run):
    fm = _matrix(test_rows=[])
    with pytest.raises(training.TrainingError, match="test split is empty"):
        run(fm=fm)


# ── Prediction files ────────────────────────────────────────────────────────────


def _save(result, fm, monkeypatch):
    """Run save_artifact on a train() result; return {file name: body} in upload order."""
    booster, report, preds = result
    uploaded: list[tuple[str, bytes]] = []

    class _S3:
        def put_object(self, Bucket, Key, Body, **kw):  # noqa: N803
            uploaded.append((Key.rsplit("/", 1)[-1], Body))

    monkeypatch.setattr(training.boto3, "client", lambda *a, **k: _S3())
    monkeypatch.setattr(booster, "save_model",
                        lambda path: open(path, "w").write("{}"), raising=False)
    training.save_artifact(
        booster=booster, registry=fm.registry, imputation_medians={},
        label_encoder=LABELS, evaluation_report=report, bucket="b", run_id="r",
        test_predictions=preds.test, oof_predictions=preds.oof)
    return uploaded


def _body(uploaded, name):
    return json.loads(next(b for n, b in uploaded if n == name))


# @spec TRAIN-DATA-004, TRAIN-DATA-005
def test_test_predictions_file(run, monkeypatch):
    result, _, fm = run()
    body = _body(_save(result, fm, monkeypatch), "test_predictions.json")
    assert set(body) == {"model_artifact_version", "predictions"}
    rows = _ids(fm, "test")
    assert [p["sample_id"] for p in body["predictions"]] == [fm.sample_ids[r] for r in rows]
    for p, r in zip(body["predictions"], rows, strict=True):
        assert set(p) == {"sample_id", "population", "probabilities"}
        assert p["population"] == LABELS[int(fm.y[r])]
        assert p["probabilities"] == pytest.approx(fm._test_probs[r])


# @spec TRAIN-DATA-004, TRAIN-DATA-006
def test_oof_predictions_file(run, monkeypatch):
    result, _, fm = run()
    body = _body(_save(result, fm, monkeypatch), "oof_predictions.json")
    rows = _ids(fm, "train")
    assert [p["sample_id"] for p in body["predictions"]] == [fm.sample_ids[r] for r in rows]
    for p, r in zip(body["predictions"], rows, strict=True):
        assert set(p) == {"sample_id", "population", "fold", "probabilities"}
        assert p["population"] == LABELS[int(fm.y[r])]
        assert p["probabilities"] == pytest.approx(_fold_probs(p["fold"], r))


# @spec TRAIN-DATA-004, TRAIN-PROC-018
def test_no_oof_file_when_cv_did_not_run(run, monkeypatch):
    result, _, fm = run(fm=_matrix(train_per_class=(10, 10, 1)))
    names = [n for n, _ in _save(result, fm, monkeypatch)]
    assert "test_predictions.json" in names and "oof_predictions.json" not in names


# @spec TRAIN-DATA-008
def test_prediction_files_uploaded_before_inference_files(run, monkeypatch):
    result, _, fm = run()
    names = [n for n, _ in _save(result, fm, monkeypatch)]
    inference = {"model.json", "feature_registry.json", "imputation_medians.json",
                 "evaluation_report.json", "label_encoder.json"}
    first_inference = min(names.index(n) for n in inference)
    assert names.index("test_predictions.json") < first_inference
    assert names.index("oof_predictions.json") < first_inference


# ── Model version ───────────────────────────────────────────────────────────────


# @spec TRAIN-PROC-016
def test_entry_point_records_model_version_in_all_three_files(monkeypatch):
    from genomic_ancestry_pipeline import sagemaker_train

    fm = _matrix()
    rec = Recorder(fm)
    monkeypatch.setattr(training.xgb, "XGBClassifier", rec.factory())
    monkeypatch.setenv("PHENO_S3_BUCKET", "b")
    monkeypatch.setenv("MODEL_RUN_ID", "20990101-abc123")
    clean = SimpleNamespace(
        metadata=SimpleNamespace(phenotype_labels={f"x{i}": c for i, c in LABELS.items()}),
        imputation_medians={})
    saved = {}
    with patch.object(sagemaker_train, "load_raw_dataset", return_value=None), \
         patch.object(sagemaker_train, "preprocess", return_value=clean), \
         patch.object(sagemaker_train, "build_feature_matrix", return_value=fm), \
         patch.object(sagemaker_train, "save_artifact",
                      side_effect=lambda **kw: saved.update(kw)):
        sagemaker_train.main()
    assert saved["evaluation_report"].model_artifact_version == VERSION
    assert saved["test_predictions"].model_artifact_version == VERSION
    assert saved["oof_predictions"].model_artifact_version == VERSION
    assert json.loads(saved["evaluation_report"].model_dump_json())[
        "model_artifact_version"] == VERSION


# ── Report model ────────────────────────────────────────────────────────────────


# @spec TRAIN-DATA-007
def test_report_without_version_or_calibration_still_validates():
    old = {
        "folds": [],
        "aggregate": {"f1_macro_mean": 0.3, "f1_macro_std": 0.02, "confusion_matrix_mean": []},
        "test_set": {"f1_per_class": {"0": 0.5}, "f1_macro": 0.5, "confusion_matrix": [[1]]},
    }
    report = EvaluationReport.model_validate(old)
    assert report.model_artifact_version is None
    assert report.test_set.calibration is None


# @spec TRAIN-DATA-007
def test_report_with_version_and_calibration_round_trips(run):
    (_, report, _), _, _ = run()
    report.model_artifact_version = VERSION
    again = EvaluationReport.model_validate_json(report.model_dump_json())
    assert again.model_artifact_version == VERSION
    assert again.test_set.calibration == report.test_set.calibration
    assert isinstance(again.test_set, models.TestSetMetrics)
    assert isinstance(again.aggregate, AggregateMetrics)
