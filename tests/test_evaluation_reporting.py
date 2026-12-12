"""Tests for Evaluation Reporting — EVAL-* specs (docs/specs/08_evaluation-reporting.md).

The fixture model has six populations across three super-populations, with a
hand-built test confusion matrix whose derived figures are worked out below,
so every expected value is checkable by hand. Stored F1 values come from
scikit-learn, independently of the code under test.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import tomllib
from pathlib import Path

import boto3
import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parent.parent
WRAPPER = REPO / "bin" / "07_report_evaluation.py"
RUN_ID = "20990101-abc123"
VERSION = f"models/{RUN_ID}/"

# Label-encoder order (alphabetical, as training builds it).
LABELS = ["CHB", "CHS", "GBR", "JPT", "TSI", "YRI"]
# Rows = true population, columns = predicted population.
CM = [
    [5, 3, 0, 1, 0, 0],  # CHB  support 9
    [3, 3, 0, 1, 0, 0],  # CHS  support 7
    [1, 0, 2, 0, 1, 0],  # GBR  support 4
    [1, 0, 0, 6, 0, 0],  # JPT  support 7
    [0, 0, 4, 0, 3, 0],  # TSI  support 7
    [0, 0, 0, 0, 3, 0],  # YRI  support 3, never predicted
]
N = 37
# Super-population order AFR, AMR, EAS, EUR, SAS; codes alphabetical within each.
ORDER = ["YRI", "CHB", "CHS", "JPT", "GBR", "TSI"]
SUPER = {"YRI": "AFR", "CHB": "EAS", "CHS": "EAS", "JPT": "EAS", "GBR": "EUR", "TSI": "EUR"}
SUPPORT = {"CHB": 9, "CHS": 7, "GBR": 4, "JPT": 7, "TSI": 7, "YRI": 3}
# Pair totals: CHB-CHS 6 (3/3), GBR-TSI 5 (TSI→GBR 4, GBR→TSI 1), TSI-YRI 3 (YRI→TSI 3),
# CHB-JPT 2 (1/1), then a tie at 1 between CHB-GBR and CHS-JPT: CHB-GBR sorts first.
PAIRS = [
    {"a": "CHB", "b": "CHS", "total": 6, "a_to_b": 3, "b_to_a": 3, "a_support": 9, "b_support": 7},
    {"a": "TSI", "b": "GBR", "total": 5, "a_to_b": 4, "b_to_a": 1, "a_support": 7, "b_support": 4},
    {"a": "YRI", "b": "TSI", "total": 3, "a_to_b": 3, "b_to_a": 0, "a_support": 3, "b_support": 7},
    {"a": "CHB", "b": "JPT", "total": 2, "a_to_b": 1, "b_to_a": 1, "a_support": 9, "b_support": 7},
    {"a": "GBR", "b": "CHB", "total": 1, "a_to_b": 1, "b_to_a": 0, "a_support": 4, "b_support": 9},
]
PAIR_LINES = [
    "CHB ↔ CHS: 6 (3 / 3)",
    "TSI ↔ GBR: 5 (4 / 1)",
    "YRI ↔ TSI: 3 (3 / 0)",
    "CHB ↔ JPT: 2 (1 / 1)",
    "GBR ↔ CHB: 1 (1 / 0)",
]
CONFIDENCE_SENTENCE = (
    "Confidence is the model's probability for the predicted population, out of 6 populations."
)
README_TEMPLATE = (
    "# Project\n\nIntro text.\n\n## Evaluation\n\n"
    "<!-- evaluation:start -->\nold generated text\n<!-- evaluation:end -->\n\n"
    "## Afterwards\n\nTrailing text.\n"
)


def _y(cm):
    y_true, y_pred = [], []
    for i, row in enumerate(cm):
        for j, count in enumerate(row):
            y_true += [i] * count
            y_pred += [j] * count
    return np.array(y_true), np.array(y_pred)


def _report(calibration: dict | None = None) -> dict:
    y_true, y_pred = _y(CM)
    f1 = f1_score(y_true, y_pred, labels=range(6), average=None, zero_division=0)
    test_set = {
        "f1_per_class": {str(i): float(f1[i]) for i in range(6)},
        "f1_macro": float(f1.mean()),
        "confusion_matrix": CM,
    }
    if calibration is not None:
        test_set["calibration"] = calibration
    return {
        "folds": [{"fold_index": 0, "f1_per_class": {}, "f1_macro": 0.4,
                   "confusion_matrix": [[0] * 6 for _ in range(6)]}],
        "aggregate": {"f1_macro_mean": 0.41234, "f1_macro_std": 0.03456,
                      "confusion_matrix_mean": [[0.0] * 6 for _ in range(6)]},
        "test_set": test_set,
    }


def _bins(spec: dict[int, tuple[int, float | None, float | None]]) -> list[dict]:
    """Ten equal-width bins; ``spec`` maps bin index → (count, mean_confidence, accuracy)."""
    out = []
    for i in range(10):
        count, conf, acc = spec.get(i, (0, None, None))
        out.append({"lower": i / 10, "upper": (i + 1) / 10, "count": count,
                    "mean_confidence": conf, "accuracy": acc})
    return out


# Bins with ≥10 samples: 50–60% (conf .55, acc .40, gap .15) and 80–90% (conf .85, acc .78,
# gap .07). Count-weighted gap = (12·.15 + 18·.07) / 30 = .102 → over-confident.
OVER = {"ece": 0.11, "bins": _bins({2: (2, 0.25, 0.5), 3: (5, 0.35, 0.4),
                                    5: (12, 0.55, 0.40), 8: (18, 0.85, 0.78)})}
UNDER = {"ece": 0.11, "bins": _bins({2: (2, 0.25, 0.5), 3: (5, 0.35, 0.4),
                                     5: (12, 0.55, 0.70), 8: (18, 0.85, 0.92)})}
CLOSE = {"ece": 0.01, "bins": _bins({2: (2, 0.25, 0.5), 3: (5, 0.35, 0.4),
                                     5: (12, 0.55, 0.54), 8: (18, 0.85, 0.86)})}
SPARSE = {"ece": 0.2, "bins": _bins({1: (9, 0.15, 0.1), 3: (9, 0.35, 0.3), 5: (9, 0.55, 0.5),
                                     7: (9, 0.75, 0.7), 9: (1, 0.95, 1.0)})}


class Env:
    """A temp workspace: input files, an output directory and a README."""

    def __init__(self, tmp_path: Path, report: dict | None = None):
        self.root = tmp_path
        self.inputs = tmp_path / "inputs"
        self.inputs.mkdir()
        self.out = tmp_path / "reports" / "evaluation"
        self.readme = tmp_path / "README.md"
        self.readme.write_text(README_TEMPLATE)
        self.write_inputs(report if report is not None else _report())

    def write_inputs(self, report: dict, labels: list[str] = LABELS) -> None:
        (self.inputs / "evaluation_report.json").write_text(json.dumps(report))
        (self.inputs / "label_encoder.json").write_text(
            json.dumps({str(i): code for i, code in enumerate(labels)}))

    def args(self, *extra: str, run_id: str | None = RUN_ID, from_dir: bool = True) -> list[str]:
        a = ["--out", str(self.out), "--readme", str(self.readme)]
        if run_id is not None:
            a += ["--run-id", run_id]
        if from_dir:
            a += ["--from-dir", str(self.inputs)]
        return a + list(extra)

    def run(self, *extra: str, **kw) -> int:
        from genomic_ancestry_pipeline import evaluation_reporting
        return evaluation_reporting.main(self.args(*extra, **kw))

    def evaluation(self) -> dict:
        return json.loads((self.out / "evaluation.json").read_text())

    def section(self) -> str:
        text = self.readme.read_text()
        return text.split("<!-- evaluation:start -->", 1)[1].split("<!-- evaluation:end -->", 1)[0]

    def seed_previous_output(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "previous.txt").write_text("from an earlier run")

    def snapshot(self) -> dict:
        files = {}
        if self.out.exists():
            files = {p.name: p.read_bytes() for p in sorted(self.out.iterdir())}
        return {"out": files, "readme": self.readme.read_bytes()}


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


@pytest.fixture
def no_s3(monkeypatch):
    """Fail the test if any boto3 client or resource is created."""
    def _forbidden(*args, **kwargs):
        raise AssertionError("S3 access attempted")
    monkeypatch.setattr(boto3, "client", _forbidden)
    monkeypatch.setattr(boto3, "resource", _forbidden)


@pytest.fixture
def figures(monkeypatch):
    """Record every figure the script saves: its texts, lines, image data and save kwargs."""
    import matplotlib
    import matplotlib.figure
    from matplotlib.text import Text

    saved: dict[str, dict] = {}
    original = matplotlib.figure.Figure.savefig

    def _record(fig, fname, *args, **kwargs):
        name = Path(str(fname)).name
        saved[name] = {
            "texts": [t.get_text() for t in fig.findobj(Text) if t.get_text()],
            "lines": [(list(map(float, ln.get_xdata())), list(map(float, ln.get_ydata())))
                      for ax in fig.axes for ln in ax.get_lines()],
            "images": [np.asarray(im.get_array()) for ax in fig.axes for im in ax.get_images()],
            "size": tuple(float(v) for v in fig.get_size_inches()),
            "kwargs": dict(kwargs),
            "backend": matplotlib.get_backend().lower(),
        }
        return original(fig, fname, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _record)
    return saved


# ── Inputs ──────────────────────────────────────────────────────────────────────


class _FakeS3:
    def __init__(self, objects: dict[tuple[str, str], bytes]):
        self.objects = objects
        self.requested: list[tuple[str, str]] = []

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803 — boto3 kwarg names
        self.requested.append((Bucket, Key))
        import io
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:  # noqa: N803
        self.requested.append((Bucket, Key))
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])


def _fake_s3(monkeypatch, bucket: str) -> _FakeS3:
    objects = {
        (bucket, f"models/{RUN_ID}/evaluation_report.json"): json.dumps(_report()).encode(),
        (bucket, f"models/{RUN_ID}/label_encoder.json"):
            json.dumps({str(i): c for i, c in enumerate(LABELS)}).encode(),
    }
    fake = _FakeS3(objects)
    monkeypatch.setattr(boto3, "client", lambda service, *a, **k: fake)
    return fake


# @spec EVAL-PROC-001
def test_reads_inputs_from_bucket_given_by_flag(env, monkeypatch):
    fake = _fake_s3(monkeypatch, "flag-bucket")
    monkeypatch.setenv("PHENO_S3_BUCKET", "env-bucket")
    assert env.run("--bucket", "flag-bucket", from_dir=False) == 0
    assert set(fake.requested) == {
        ("flag-bucket", f"models/{RUN_ID}/evaluation_report.json"),
        ("flag-bucket", f"models/{RUN_ID}/label_encoder.json"),
    }
    assert env.evaluation()["model_artifact_version"] == VERSION


# @spec EVAL-PROC-001
def test_reads_inputs_from_env_bucket_when_flag_absent(env, monkeypatch):
    fake = _fake_s3(monkeypatch, "env-bucket")
    monkeypatch.setenv("PHENO_S3_BUCKET", "env-bucket")
    assert env.run(from_dir=False) == 0
    assert {b for b, _ in fake.requested} == {"env-bucket"}


# @spec EVAL-PROC-002
def test_from_dir_reads_local_files_without_s3(env, no_s3):
    assert env.run() == 0
    assert env.evaluation()["n"] == N


# @spec EVAL-PROC-002
def test_command_line_wrapper_runs_the_report(env):
    proc = subprocess.run([sys.executable, str(WRAPPER), *env.args()],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert env.evaluation()["model_artifact_version"] == VERSION


# @spec EVAL-PROC-003
def test_model_version_stamped_on_json_readme_and_figures(env, no_s3, figures):
    assert env.run() == 0
    assert env.evaluation()["model_artifact_version"] == VERSION
    assert VERSION in env.section()
    assert "confusion_matrix.png" in figures
    for name, fig in figures.items():
        assert any(VERSION in t for t in fig["texts"]), name


# @spec EVAL-PROC-003
def test_model_version_stamped_on_reliability_figure(tmp_path, no_s3, figures):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    assert any(VERSION in t for t in figures["reliability.png"]["texts"])


# @spec EVAL-PROC-036
@pytest.mark.parametrize("from_dir", [True, False], ids=["from-dir", "s3"])
def test_missing_run_id_is_rejected_without_side_effects(env, no_s3, capsys, from_dir):
    from genomic_ancestry_pipeline import evaluation_reporting
    env.seed_previous_output()
    before = env.snapshot()
    with pytest.raises(SystemExit) as exc:
        evaluation_reporting.main(env.args(run_id=None, from_dir=from_dir))
    assert exc.value.code != 0
    assert "--run-id" in capsys.readouterr().err
    assert env.snapshot() == before


# ── Input validation ─────────────────────────────────────────────────────────────


def _no_test_set(r):
    del r["test_set"]


def _non_square(r):
    r["test_set"]["confusion_matrix"] = [row[:5] for row in CM]


def _bad_f1(r):
    r["test_set"]["f1_per_class"]["2"] += 0.01


@pytest.mark.parametrize(
    ("mutate", "labels", "token"),
    [
        pytest.param(_no_test_set, LABELS, "test", id="EVAL-PROC-004-no-test-set"),
        pytest.param(_non_square, LABELS, "5", id="EVAL-PROC-005-non-square"),
        pytest.param(None, LABELS[:5], "5", id="EVAL-PROC-005-encoder-size"),
        pytest.param(None, LABELS[:5] + ["XYZ"], "XYZ", id="EVAL-PROC-006-unknown-code"),
        pytest.param(_bad_f1, LABELS, "GBR", id="EVAL-PROC-007-f1-mismatch"),
    ],
)
# @spec EVAL-PROC-004, EVAL-PROC-005, EVAL-PROC-006, EVAL-PROC-007, EVAL-PROC-040
def test_invalid_input_fails_and_changes_nothing(env, no_s3, caplog, mutate, labels, token):
    report = _report()
    if mutate:
        mutate(report)
    env.write_inputs(report, labels)
    env.seed_previous_output()
    before = env.snapshot()
    with caplog.at_level(logging.ERROR):
        assert env.run() != 0
    assert env.snapshot() == before
    errors = " ".join(r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
    assert token in errors


def _cal(mutator) -> dict:
    cal = json.loads(json.dumps(OVER))
    mutator(cal)
    return cal


@pytest.mark.parametrize(
    "calibration",
    [
        pytest.param(_cal(lambda c: c.pop("ece")), id="missing-ece"),
        pytest.param(_cal(lambda c: c.update(ece="high")), id="ece-wrong-type"),
        pytest.param(_cal(lambda c: c.update(ece=1.5)), id="ece-out-of-range"),
        pytest.param(_cal(lambda c: c["bins"][4].update(lower=0.45)), id="bins-not-contiguous"),
        pytest.param(_cal(lambda c: c["bins"].pop()), id="bins-not-covering-0-1"),
        pytest.param(_cal(lambda c: (c["bins"][0].update(upper=0.05),
                                     c["bins"][1].update(lower=0.05))), id="bins-not-equal-width"),
        pytest.param(_cal(lambda c: c["bins"][0].update(count=-1)), id="negative-count"),
        pytest.param(_cal(lambda c: c["bins"][5].update(accuracy=None)), id="null-with-count"),
        pytest.param(_cal(lambda c: c["bins"][5].update(accuracy=1.2)), id="accuracy-out-of-range"),
        pytest.param(_cal(lambda c: c["bins"][0].update(mean_confidence=0.05)),
                     id="non-null-without-count"),
        pytest.param(_cal(lambda c: c["bins"][8].update(count=19)), id="counts-not-summing-to-n"),
    ],
)
# @spec EVAL-PROC-008
def test_malformed_calibration_fails_and_changes_nothing(env, no_s3, calibration):
    env.write_inputs(_report(calibration=calibration))
    env.seed_previous_output()
    before = env.snapshot()
    assert env.run() != 0
    assert env.snapshot() == before


# ── Derived metrics ──────────────────────────────────────────────────────────────


def _rows(evaluation: dict) -> dict[str, dict]:
    return {row["population"]: row for row in evaluation["populations"]}


# @spec EVAL-PROC-009
def test_per_population_metrics_match_independent_computation(env, no_s3):
    assert env.run() == 0
    rows = _rows(env.evaluation())
    y_true, y_pred = _y(CM)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(6), zero_division=0)
    for i, code in enumerate(LABELS):
        assert rows[code]["support"] == s[i] == SUPPORT[code]
        assert rows[code]["precision"] == pytest.approx(p[i], abs=1e-12)
        assert rows[code]["recall"] == pytest.approx(r[i], abs=1e-12)
        assert rows[code]["f1"] == pytest.approx(f[i], abs=1e-12)
    # YRI is never predicted: precision, recall and F1 all fall back to 0.
    assert (rows["YRI"]["precision"], rows["YRI"]["recall"], rows["YRI"]["f1"]) == (0, 0, 0)


# @spec EVAL-PROC-010, EVAL-PROC-011
def test_accuracy_and_macro_averages(env, no_s3):
    assert env.run() == 0
    ev = env.evaluation()
    y_true, y_pred = _y(CM)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(6), zero_division=0)
    assert ev["n"] == N
    assert ev["accuracy"] == pytest.approx(19 / 37)
    assert ev["macro_precision"] == pytest.approx(p.mean())
    assert ev["macro_recall"] == pytest.approx(r.mean())
    assert ev["macro_f1"] == pytest.approx(f.mean())


# @spec EVAL-PROC-012
def test_super_population_accuracy(env, no_s3):
    assert env.run() == 0
    # EAS block 9+7+7, EUR block 3+7, AFR block 0 → 33 of 37.
    assert env.evaluation()["super_population_accuracy"] == pytest.approx(33 / 37)


# @spec EVAL-PROC-013, EVAL-PROC-037
def test_chance_baselines(env, no_s3):
    assert env.run() == 0
    ev = env.evaluation()
    assert ev["n_populations"] == 6
    assert ev["chance_baseline"] == pytest.approx(1 / 6)
    assert ev["super_population_chance_baseline"] == pytest.approx(1 / 3)  # AFR, EAS, EUR


# @spec EVAL-PROC-014
def test_cv_macro_f1_copied_verbatim(env, no_s3):
    assert env.run() == 0
    ev = env.evaluation()
    assert (ev["cv_f1_macro_mean"], ev["cv_f1_macro_std"]) == (0.41234, 0.03456)


# @spec EVAL-PROC-015
def test_populations_ordered_by_super_population_then_code(env, no_s3, figures):
    assert env.run() == 0
    assert [row["population"] for row in env.evaluation()["populations"]] == ORDER
    assert [row["super_population"] for row in env.evaluation()["populations"]] == [
        SUPER[c] for c in ORDER]
    table_rows = [ln for ln in (env.out / "metrics.md").read_text().splitlines()
                  if ln.startswith("|") and any(f"| {c} " in ln for c in LABELS)]
    assert [next(c for c in LABELS if f"| {c} " in ln) for ln in table_rows] == ORDER
    texts = figures["confusion_matrix.png"]["texts"]
    positions = [texts.index(c) for c in ORDER]
    assert positions == sorted(positions)


# @spec EVAL-PROC-016
def test_super_population_grouping_constant():
    from genomic_ancestry_pipeline.evaluation_reporting import SUPER_POPULATIONS
    assert {k: tuple(v) for k, v in SUPER_POPULATIONS.items()} == {
        "AFR": ("ACB", "ASW", "ESN", "GWD", "LWK", "MSL", "YRI"),
        "AMR": ("CLM", "MXL", "PEL", "PUR"),
        "EAS": ("CDX", "CHB", "CHS", "JPT", "KHV"),
        "EUR": ("CEU", "FIN", "GBR", "IBS", "TSI"),
        "SAS": ("BEB", "GIH", "ITU", "PJL", "STU"),
    }
    assert list(SUPER_POPULATIONS) == ["AFR", "AMR", "EAS", "EUR", "SAS"]


# @spec EVAL-PROC-017, EVAL-PROC-018, EVAL-PROC-019
def test_confused_pairs_unordered_ranked_oriented_and_tie_broken(env, no_s3):
    assert env.run() == 0
    assert env.evaluation()["confused_pairs"] == PAIRS
    section = env.section()
    positions = [section.index(line) for line in PAIR_LINES]
    assert positions == sorted(positions)
    assert "CHS ↔ JPT" not in section and "JPT ↔ CHS" not in section  # sixth by tie-break


# @spec EVAL-PROC-017
def test_confused_pairs_list_is_short_when_few_pairs_are_non_zero(tmp_path, no_s3):
    cm = [[9 if i == j else 0 for j in range(6)] for i in range(6)]
    cm[0][1] = 2
    y_true, y_pred = _y(cm)
    f1 = f1_score(y_true, y_pred, labels=range(6), average=None, zero_division=0)
    report = _report()
    report["test_set"].update(confusion_matrix=cm,
                              f1_per_class={str(i): float(f1[i]) for i in range(6)})
    e = Env(tmp_path, report)
    assert e.run() == 0
    assert e.evaluation()["confused_pairs"] == [
        {"a": "CHB", "b": "CHS", "total": 2, "a_to_b": 2, "b_to_a": 0,
         "a_support": 11, "b_support": 9}]


# @spec EVAL-PROC-020
def test_support_summary_uses_mean_of_middle_two_for_even_count(env, no_s3):
    assert env.run() == 0
    ev = env.evaluation()
    assert (ev["support_min"], ev["support_max"], ev["support_median"]) == (3, 9, 7)


# ── Calibration ──────────────────────────────────────────────────────────────────


# @spec EVAL-PROC-021
def test_missing_calibration_is_stated_not_omitted(env, no_s3):
    assert env.run() == 0
    assert env.evaluation()["calibration"] is None
    assert not (env.out / "reliability.png").exists()
    assert "Calibration has not been measured for this model." in env.section()


# @spec EVAL-PROC-022
def test_reliability_diagram_plots_non_empty_bins_with_diagonal_and_counts(
        tmp_path, no_s3, figures):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    assert (e.out / "reliability.png").exists()
    fig = figures["reliability.png"]
    assert any(x[0] == 0 and x[-1] == 1 and y[0] == 0 and y[-1] == 1 for x, y in fig["lines"])
    plotted = [(x, y) for x, y in fig["lines"] if len(x) == 4]
    assert plotted and sorted(plotted[0][0]) == pytest.approx([0.25, 0.35, 0.55, 0.85])
    for count in ("2", "5", "12", "18"):
        assert any(count in t for t in fig["texts"]), count
    cal = e.evaluation()["calibration"]
    assert cal["ece"] == 0.11 and len(cal["bins"]) == 10


@pytest.mark.parametrize(
    ("calibration", "direction"),
    [(OVER, "over-confident"), (UNDER, "under-confident"), (CLOSE, "close to calibrated")],
    ids=["over", "under", "close"],
)
# @spec EVAL-PROC-023
def test_calibration_direction_from_count_weighted_gap(tmp_path, no_s3, calibration, direction):
    e = Env(tmp_path, _report(calibration=calibration))
    assert e.run() == 0
    sentence = e.evaluation()["calibration"]["interpretation"]
    assert direction in sentence
    for other in {"over-confident", "under-confident", "close to calibrated"} - {direction}:
        assert other not in sentence
    assert sentence in e.section()


# @spec EVAL-PROC-024
def test_calibration_sentence_names_largest_gap_bin(tmp_path, no_s3):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    sentence = e.evaluation()["calibration"]["interpretation"]
    for token in ("50%", "60%", "40%", "55%"):
        assert token in sentence
    assert "85%" not in sentence  # the 80–90% bin has the smaller gap


# @spec EVAL-PROC-025
def test_calibration_sentence_when_no_bin_has_ten_samples(tmp_path, no_s3):
    e = Env(tmp_path, _report(calibration=SPARSE))
    assert e.run() == 0
    sentence = e.evaluation()["calibration"]["interpretation"]
    assert "too few" in sentence.lower()
    assert "confident" not in sentence and "calibrated" not in sentence


# ── Writing outputs ──────────────────────────────────────────────────────────────


def _leftovers(env: Env) -> list[str]:
    """Entries beside the output directory other than the ones the test created."""
    return sorted(p.name for p in env.out.parent.iterdir() if p.name != env.out.name)


# @spec EVAL-PROC-026, EVAL-PROC-039, EVAL-PROC-027
def test_success_replaces_output_directory_and_leaves_no_backup(env, no_s3):
    env.seed_previous_output()
    assert env.run() == 0
    names = sorted(p.name for p in env.out.iterdir())
    assert names == ["confusion_matrix.png", "evaluation.json", "metrics.md"]
    assert _leftovers(env) == []


# @spec EVAL-PROC-038
@pytest.mark.skipif(getattr(__import__("os"), "geteuid", lambda: 1)() == 0,
                    reason="root ignores file permissions")
def test_readme_write_failure_restores_previous_output(env, no_s3):
    env.seed_previous_output()
    before = env.snapshot()
    env.readme.chmod(0o444)
    try:
        assert env.run() != 0
    finally:
        env.readme.chmod(0o644)
    assert env.snapshot() == before
    assert _leftovers(env) == []


# @spec EVAL-PROC-040
def test_failure_while_drawing_changes_nothing(env, no_s3, monkeypatch):
    import matplotlib.figure

    def _boom(*args, **kwargs):
        raise RuntimeError("cannot draw")
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _boom)
    env.seed_previous_output()
    before = env.snapshot()
    assert env.run() != 0
    assert env.snapshot() == before
    assert _leftovers(env) == []


# @spec EVAL-PROC-028
def test_readme_changes_only_between_markers(env, no_s3):
    assert env.run() == 0
    text = env.readme.read_text()
    head, rest = README_TEMPLATE.split("<!-- evaluation:start -->", 1)
    tail = rest.split("<!-- evaluation:end -->", 1)[1]
    assert text.startswith(head + "<!-- evaluation:start -->")
    assert text.endswith("<!-- evaluation:end -->" + tail)
    assert "old generated text" not in text


@pytest.mark.parametrize(
    "readme",
    [
        "# No markers\n",
        "<!-- evaluation:start -->\n",
        "<!-- evaluation:end -->\n<!-- evaluation:start -->\n",
        "<!-- evaluation:start -->\n<!-- evaluation:end -->\n<!-- evaluation:start -->\n"
        "<!-- evaluation:end -->\n",
    ],
    ids=["none", "start-only", "reversed", "duplicated"],
)
# @spec EVAL-PROC-029
def test_bad_markers_fail_without_writing(env, no_s3, caplog, readme):
    env.readme.write_text(readme)
    env.seed_previous_output()
    before = env.snapshot()
    with caplog.at_level(logging.ERROR):
        assert env.run() != 0
    assert env.snapshot() == before
    assert any(str(env.readme) in r.getMessage() or env.readme.name in r.getMessage()
               for r in caplog.records if r.levelno >= logging.ERROR)


# @spec EVAL-PROC-030
def test_rerun_on_same_inputs_is_byte_identical(tmp_path, no_s3):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    first = e.snapshot()
    assert e.run() == 0
    assert e.snapshot() == first


# @spec EVAL-PROC-031
def test_figures_use_agg_fixed_size_dpi_and_no_software_metadata(tmp_path, no_s3, figures):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    expected_size = {"confusion_matrix.png": (12.0, 10.0), "reliability.png": (6.0, 6.0)}
    assert set(figures) == set(expected_size)
    for name, fig in figures.items():
        assert fig["backend"] == "agg", name
        assert fig["size"] == expected_size[name], name
        assert fig["kwargs"].get("dpi") == 100, name
        assert fig["kwargs"].get("metadata") == {"Software": None}, name


# ── Output contents ──────────────────────────────────────────────────────────────


# @spec EVAL-DATA-001
def test_evaluation_json_fields(env, no_s3):
    assert env.run() == 0
    ev = env.evaluation()
    assert set(ev) == {
        "model_artifact_version", "n_populations", "n", "accuracy", "chance_baseline",
        "super_population_accuracy", "super_population_chance_baseline",
        "macro_precision", "macro_recall", "macro_f1", "cv_f1_macro_mean", "cv_f1_macro_std",
        "support_min", "support_max", "support_median", "populations", "confused_pairs",
        "calibration",
    }
    assert set(ev["populations"][0]) == {"population", "super_population", "precision",
                                         "recall", "f1", "support"}
    assert set(ev["confused_pairs"][0]) == {"a", "b", "total", "a_to_b", "b_to_a",
                                            "a_support", "b_support"}


# @spec EVAL-DATA-001
def test_evaluation_json_calibration_object_shape(tmp_path, no_s3):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    assert set(e.evaluation()["calibration"]) == {"ece", "bins", "interpretation"}


# @spec EVAL-DATA-002
def test_metrics_table_rows_columns_macro_row_and_two_decimals(env, no_s3):
    assert env.run() == 0
    lines = [ln for ln in (env.out / "metrics.md").read_text().splitlines() if ln.startswith("|")]
    header = [c.strip().lower() for c in lines[0].strip("|").split("|")]
    assert header == ["population", "super-population", "precision", "recall", "f1", "n"]
    body = lines[2:]
    assert len(body) == 7
    chb = [c.strip() for c in next(ln for ln in body if "| CHB " in ln).strip("|").split("|")]
    y_true, y_pred = _y(CM)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(6), zero_division=0)
    assert chb == ["CHB", "EAS", f"{p[0]:.2f}", f"{r[0]:.2f}", f"{f[0]:.2f}", "9"]
    macro = [c.strip() for c in body[-1].strip("|").split("|")]
    assert "macro" in macro[0].lower()
    assert macro[2:5] == [f"{p.mean():.2f}", f"{r.mean():.2f}", f"{f.mean():.2f}"]


# @spec EVAL-DATA-003
def test_heatmap_colours_by_row_fraction_with_counts_and_block_lines(env, no_s3, figures):
    assert env.run() == 0
    fig = figures["confusion_matrix.png"]
    idx = [LABELS.index(c) for c in ORDER]
    ordered = np.array(CM, dtype=float)[np.ix_(idx, idx)]
    expected = ordered / ordered.sum(axis=1, keepdims=True)
    assert len(fig["images"]) == 1
    assert np.allclose(np.asarray(fig["images"][0], dtype=float), expected)
    for count in {str(v) for row in CM for v in row}:
        assert count in fig["texts"]
    # Block boundaries after YRI (index 0) and after JPT (index 3), in cell coordinates.
    boundaries = {round(v, 6) for x, y in fig["lines"] for v in (*x, *y)}
    assert {0.5, 3.5} <= boundaries
    for sp in ("AFR", "EAS", "EUR"):
        assert any(sp in t for t in fig["texts"]), sp


# @spec EVAL-DATA-004
def test_readme_section_items_in_order(env, no_s3):
    assert env.run() == 0
    section = env.section()
    markers = [
        VERSION,
        "51%",                         # summary line: 19/37 accuracy
        CONFIDENCE_SENTENCE,
        "chromosome 15",
        "| CHB ",                      # metrics table
        "reports/evaluation/confusion_matrix.png",
        PAIR_LINES[0],
        "Calibration has not been measured for this model.",
    ]
    positions = [section.index(m) for m in markers]
    assert positions == sorted(positions)
    assert f"1. {PAIR_LINES[0]}" in section


# @spec EVAL-DATA-004
def test_readme_metrics_table_is_in_a_closed_details_block(env, no_s3):
    assert env.run() == 0
    section = env.section()
    start, end = section.index("<details>"), section.index("</details>")
    assert section.count("<details") == 1, "exactly one collapsible block, never `open`"
    block = section[start:end]
    assert "<summary>Per-population metrics (6 populations)</summary>" in block
    table = (env.out / "metrics.md").read_text().strip()
    assert table in block
    # The table needs a blank line after </summary> to render as markdown on GitHub.
    assert "</summary>\n\n|" in block
    # Everything else stays visible, outside the block.
    outside = section[:start] + section[end:]
    for visible in ("51%", CONFIDENCE_SENTENCE, "noisy", "confusion_matrix.png", PAIR_LINES[0],
                    "Calibration has not been measured for this model."):
        assert visible in outside, visible


# @spec EVAL-DATA-004
def test_readme_section_shows_reliability_diagram_when_calibrated(tmp_path, no_s3):
    e = Env(tmp_path, _report(calibration=OVER))
    assert e.run() == 0
    section = e.section()
    assert "reports/evaluation/reliability.png" in section
    assert section.index(PAIR_LINES[0]) < section.index("reports/evaluation/reliability.png")
    assert "Calibration has not been measured" not in section


# @spec EVAL-DATA-005
def test_readme_summary_line(env, no_s3):
    assert env.run() == 0
    summary = next(ln for ln in env.section().splitlines() if "51%" in ln)
    for token in ("51%", "17%", "89%", "33%", "0.41 ± 0.03"):
        assert token in summary, token
    y_true, y_pred = _y(CM)
    assert f"{f1_score(y_true, y_pred, average='macro', zero_division=0):.2f}" in summary


# @spec EVAL-DATA-006
def test_readme_confidence_definition_uses_population_count(env, no_s3):
    assert env.run() == 0
    assert CONFIDENCE_SENTENCE in env.section()
    assert "26 populations" not in env.section()


# @spec EVAL-DATA-007
def test_readme_support_caveat(env, no_s3):
    assert env.run() == 0
    caveat = next(ln for ln in env.section().splitlines() if "noisy" in ln)
    for token in ("3", "9", "7", "GBR", "YRI"):
        assert token in caveat, token
    for code in ("CHB", "CHS", "JPT", "TSI"):
        assert code not in caveat, code


# @spec EVAL-DATA-008
def test_readme_chromosome_15_caveat(env, no_s3):
    assert env.run() == 0
    line = next(ln for ln in env.section().splitlines() if "chromosome 15" in ln)
    assert "closely related populations" in line


# ── Dependencies and logging ─────────────────────────────────────────────────────


# @spec EVAL-PROC-032
def test_module_imports_without_matplotlib():
    code = (
        "import sys; sys.modules['matplotlib'] = None\n"
        "import genomic_ancestry_pipeline.evaluation_reporting as m\n"
        "assert 'matplotlib.pyplot' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == 0, proc.stderr


# @spec EVAL-PROC-033
def test_matplotlib_declared_only_in_dev_group():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())

    def _names(deps):
        return {d.split("=")[0].split("[")[0].split(">")[0].split("<")[0].strip().lower()
                for d in deps}
    assert "matplotlib" in _names(pyproject["dependency-groups"]["dev"])
    assert "matplotlib" not in _names(pyproject["project"]["dependencies"])


# @spec EVAL-PROC-034
def test_logs_start_and_each_file_written(env, no_s3, caplog):
    with caplog.at_level(logging.INFO):
        assert env.run() == 0
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any(RUN_ID in m and str(env.inputs) in m for m in info)
    for name in ("evaluation.json", "metrics.md", "confusion_matrix.png"):
        assert any(name in m for m in info), name


# @spec EVAL-PROC-035
def test_failure_logs_operation_run_id_and_exception_type(env, no_s3, caplog):
    env.write_inputs(_report(), LABELS[:5])
    with caplog.at_level(logging.ERROR):
        assert env.run() != 0
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(RUN_ID in m and "Error" in m for m in errors)
