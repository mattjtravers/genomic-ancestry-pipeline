"""Evaluation Reporting: turn a model's stored evaluation into published figures.

Reads a model run's ``evaluation_report.json`` and ``label_encoder.json`` (from
S3 or a local directory), validates them, derives per-population and summary
metrics from the held-out test confusion matrix, and writes
``reports/evaluation/`` (``evaluation.json``, ``metrics.md``,
``confusion_matrix.png`` and, when calibration was recorded,
``reliability.png``) plus the README's generated Evaluation section.

Runs offline only; the Lambda never imports this module. matplotlib is
imported inside the drawing functions, so the metrics alone need only numpy.
See ``docs/llds/08_evaluation-reporting.md``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import boto3
import numpy as np

logger = logging.getLogger(__name__)

# 1000 Genomes super-population grouping, in display order (EVAL-PROC-016).
SUPER_POPULATIONS: dict[str, tuple[str, ...]] = {
    "AFR": ("ACB", "ASW", "ESN", "GWD", "LWK", "MSL", "YRI"),
    "AMR": ("CLM", "MXL", "PEL", "PUR"),
    "EAS": ("CDX", "CHB", "CHS", "JPT", "KHV"),
    "EUR": ("CEU", "FIN", "GBR", "IBS", "TSI"),
    "SAS": ("BEB", "GIH", "ITU", "PJL", "STU"),
}
SUPER_OF: dict[str, str] = {
    code: sp for sp, codes in SUPER_POPULATIONS.items() for code in codes
}

START_MARKER = "<!-- evaluation:start -->"
END_MARKER = "<!-- evaluation:end -->"
NOT_MEASURED = "Calibration has not been measured for this model."
TOO_FEW = "There are too few test samples per calibration bin to interpret calibration."

F1_TOLERANCE = 1e-9
MIN_BIN_COUNT = 10
CALIBRATION_BAND = 0.02
TOP_PAIRS = 5
SMALL_SUPPORT = 5
DPI = 100
HEATMAP_SIZE = (12, 10)
RELIABILITY_SIZE = (6, 6)
PNG_METADATA = {"Software": None}


class ReportError(Exception):
    """An input or README problem that stops the report before anything is written."""


@dataclass
class Inputs:
    """The two artifact files a report is built from."""

    report: dict
    labels: list[str]  # population code per class index


# ── Inputs ──────────────────────────────────────────────────────────────────────


def _parse_labels(encoder: dict) -> list[str]:
    expected = {str(i) for i in range(len(encoder))}
    if set(encoder) != expected:
        raise ReportError(
            "label_encoder.json keys must be the class indices 0.."
            f"{len(encoder) - 1}; got {sorted(encoder)}"
        )
    return [encoder[str(i)] for i in range(len(encoder))]


def read_inputs(run_id: str, bucket: str | None = None, from_dir: Path | None = None) -> Inputs:
    """Read ``evaluation_report.json`` and ``label_encoder.json`` for one run.

    Args:
        run_id: Model run ID; S3 reads come from ``models/{run_id}/``.
        bucket: S3 bucket, used when ``from_dir`` is not given.
        from_dir: Local directory holding both files; no S3 request is made.

    Returns:
        The parsed report and the label list in class-index order.

    Raises:
        ReportError: If no source is available or the encoder keys are malformed.
    """
    names = ("evaluation_report.json", "label_encoder.json")
    if from_dir is not None:
        texts = [(from_dir / name).read_text() for name in names]
    else:
        if not bucket:
            raise ReportError("no S3 bucket: pass --bucket or set PHENO_S3_BUCKET")
        s3 = boto3.client("s3")
        texts = [
            s3.get_object(Bucket=bucket, Key=f"models/{run_id}/{name}")["Body"].read().decode()
            for name in names
        ]
    report, encoder = (json.loads(t) for t in texts)
    return Inputs(report=report, labels=_parse_labels(encoder))


# ── Validation ──────────────────────────────────────────────────────────────────


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _per_population(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Support, precision, recall and F1 per population (zero_division=0)."""
    diag = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, diag / predicted, 0.0)
        recall = np.where(support > 0, diag / support, 0.0)
        total = precision + recall
        f1 = np.where(total > 0, 2 * precision * recall / total, 0.0)
    return {"support": support, "precision": precision, "recall": recall, "f1": f1}


def _validate_calibration(cal, n: int) -> None:
    def fail(condition: str):
        raise ReportError(f"test_set.calibration is malformed: {condition}")

    if not isinstance(cal, dict):
        fail("it is not an object")
    if "ece" not in cal or not _is_number(cal["ece"]):
        fail("ece is missing or not a number")
    if not 0 <= cal["ece"] <= 1:
        fail(f"ece {cal['ece']} is outside [0, 1]")
    bins = cal.get("bins")
    if not isinstance(bins, list) or not bins:
        fail("bins is missing or empty")
    width = 1 / len(bins)
    for i, b in enumerate(bins):
        if not isinstance(b, dict):
            fail(f"bin {i} is not an object")
        for key in ("lower", "upper"):
            if not _is_number(b.get(key)):
                fail(f"bin {i} {key} is missing or not a number")
        if not isinstance(b.get("count"), int) or isinstance(b.get("count"), bool):
            fail(f"bin {i} count is missing or not an integer")
        for key in ("mean_confidence", "accuracy"):
            if key not in b or not (b[key] is None or _is_number(b[key])):
                fail(f"bin {i} {key} is missing or not a number or null")
        expected_lower = 0.0 if i == 0 else bins[i - 1]["upper"]
        if not math.isclose(b["lower"], expected_lower, abs_tol=1e-9):
            fail(f"bin {i} lower edge {b['lower']} does not continue from {expected_lower}")
        if not math.isclose(b["upper"] - b["lower"], width, abs_tol=1e-9):
            fail(f"bin {i} width {b['upper'] - b['lower']} is not {width} (equal-width bins)")
        if b["count"] < 0:
            fail(f"bin {i} count {b['count']} is negative")
        for key in ("mean_confidence", "accuracy"):
            if b["count"] > 0 and b[key] is None:
                fail(f"bin {i} has {b['count']} samples but a null {key}")
            if b["count"] == 0 and b[key] is not None:
                fail(f"bin {i} has no samples but a non-null {key}")
            if b[key] is not None and not 0 <= b[key] <= 1:
                fail(f"bin {i} {key} {b[key]} is outside [0, 1]")
    if not math.isclose(bins[-1]["upper"], 1.0, abs_tol=1e-9):
        fail(f"the last bin ends at {bins[-1]['upper']}, not 1")
    counted = sum(b["count"] for b in bins)
    if counted != n:
        fail(f"bin counts sum to {counted}, but the test set has {n} samples")


# @spec EVAL-PROC-004, EVAL-PROC-005, EVAL-PROC-006, EVAL-PROC-007, EVAL-PROC-008
def validate_inputs(inputs: Inputs) -> np.ndarray:
    """Check the inputs agree with each other; return the test confusion matrix.

    Raises:
        ReportError: Naming the first failed check.
    """
    test_set = inputs.report.get("test_set")
    if not test_set:
        raise ReportError(
            "held-out test metrics are missing: evaluation_report.json has no test_set")
    rows = test_set.get("confusion_matrix")
    if not isinstance(rows, list) or not rows:
        raise ReportError("test_set.confusion_matrix is missing or empty")
    bad = [len(r) for r in rows if not isinstance(r, list) or len(r) != len(rows)]
    if bad:
        raise ReportError(
            f"the test confusion matrix is not square: it has {len(rows)} rows "
            f"but a row of {bad[0]} columns")
    if len(inputs.labels) != len(rows):
        raise ReportError(
            f"label_encoder.json has {len(inputs.labels)} entries but the test confusion "
            f"matrix has {len(rows)} rows")
    for code in inputs.labels:
        if code not in SUPER_OF:
            raise ReportError(
                f"label_encoder.json value {code!r} is not a 1000 Genomes population code")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for r in rows for v in r):
        raise ReportError("the test confusion matrix must hold non-negative integer counts")
    cm = np.array(rows, dtype=np.int64)

    stored = test_set.get("f1_per_class") or {}
    recomputed = _per_population(cm)["f1"]
    for i, code in enumerate(inputs.labels):
        value = stored.get(str(i))
        if not _is_number(value) or abs(value - recomputed[i]) > F1_TOLERANCE:
            raise ReportError(
                f"F1 for {code} recomputed from the test confusion matrix is "
                f"{recomputed[i]!r}, but test_set.f1_per_class stores {value!r}")

    if "calibration" in test_set:
        _validate_calibration(test_set["calibration"], int(cm.sum()))
    return cm


# ── Derived metrics ─────────────────────────────────────────────────────────────


def population_order(labels: list[str]) -> list[int]:
    """Class indices ordered by super-population, then code (EVAL-PROC-015)."""
    ranks = {sp: r for r, sp in enumerate(SUPER_POPULATIONS)}
    return sorted(range(len(labels)), key=lambda i: (ranks[SUPER_OF[labels[i]]], labels[i]))


# @spec EVAL-PROC-017, EVAL-PROC-018, EVAL-PROC-019
def confused_pairs(cm: np.ndarray, labels: list[str], top: int = TOP_PAIRS) -> list[dict]:
    """The most-often-confused unordered population pairs.

    Each pair is oriented so ``a`` is the population of the larger direction
    (the alphabetically earlier code on a tie); pairs with a zero total are
    never listed.
    """
    support = cm.sum(axis=1)
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            i_to_j, j_to_i = int(cm[i][j]), int(cm[j][i])
            if i_to_j + j_to_i == 0:
                continue
            if i_to_j > j_to_i or (i_to_j == j_to_i and labels[i] < labels[j]):
                a, b = i, j
            else:
                a, b = j, i
            pairs.append({
                "a": labels[a], "b": labels[b], "total": i_to_j + j_to_i,
                "a_to_b": int(cm[a][b]), "b_to_a": int(cm[b][a]),
                "a_support": int(support[a]), "b_support": int(support[b]),
            })
    pairs.sort(key=lambda p: (-p["total"], min(p["a"], p["b"]), max(p["a"], p["b"])))
    return pairs[:top]


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


# @spec EVAL-PROC-023, EVAL-PROC-024, EVAL-PROC-025
def interpret_calibration(bins: list[dict]) -> str:
    """One sentence describing calibration, by a fixed rule over bins of ≥ 10 samples."""
    eligible = [b for b in bins if b["count"] >= MIN_BIN_COUNT]
    if not eligible:
        return TOO_FEW
    total = sum(b["count"] for b in eligible)
    gap = sum(b["count"] * (b["mean_confidence"] - b["accuracy"]) for b in eligible) / total
    worst = max(eligible, key=lambda b: abs(b["mean_confidence"] - b["accuracy"]))
    where = (f"between {_pct(worst['lower'])} and {_pct(worst['upper'])} confidence "
             f"(accuracy {_pct(worst['accuracy'])} vs {_pct(worst['mean_confidence'])} "
             "predicted)")
    if gap >= CALIBRATION_BAND:
        return f"The model is over-confident, most {where}."
    if gap <= -CALIBRATION_BAND:
        return f"The model is under-confident, most {where}."
    return f"The model is close to calibrated; its largest gap is {where}."


# @spec EVAL-PROC-009, EVAL-PROC-010, EVAL-PROC-011, EVAL-PROC-012, EVAL-PROC-013
# @spec EVAL-PROC-037, EVAL-PROC-014, EVAL-PROC-015, EVAL-PROC-020, EVAL-PROC-021, EVAL-DATA-001
def derive_metrics(inputs: Inputs, cm: np.ndarray, version: str) -> dict:
    """Build the ``evaluation.json`` body from validated inputs."""
    labels = inputs.labels
    per = _per_population(cm)
    n = int(cm.sum())
    supers = [SUPER_OF[c] for c in labels]
    same_super = sum(int(cm[i][j]) for i in range(len(labels)) for j in range(len(labels))
                     if supers[i] == supers[j])
    support = [int(s) for s in per["support"]]
    median = float(np.median(support))
    aggregate = inputs.report.get("aggregate") or {}

    calibration = inputs.report["test_set"].get("calibration")
    if calibration is not None:
        calibration = {
            "ece": calibration["ece"],
            "bins": calibration["bins"],
            "interpretation": interpret_calibration(calibration["bins"]),
        }

    return {
        "model_artifact_version": version,
        "n_populations": len(labels),
        "n": n,
        "accuracy": float(np.trace(cm)) / n,
        "chance_baseline": 1 / len(labels),
        "super_population_accuracy": same_super / n,
        "super_population_chance_baseline": 1 / len(set(supers)),
        "macro_precision": float(per["precision"].mean()),
        "macro_recall": float(per["recall"].mean()),
        "macro_f1": float(per["f1"].mean()),
        "cv_f1_macro_mean": aggregate.get("f1_macro_mean"),
        "cv_f1_macro_std": aggregate.get("f1_macro_std"),
        "support_min": min(support),
        "support_max": max(support),
        "support_median": int(median) if median.is_integer() else median,
        "populations": [
            {
                "population": labels[i],
                "super_population": supers[i],
                "precision": float(per["precision"][i]),
                "recall": float(per["recall"][i]),
                "f1": float(per["f1"][i]),
                "support": support[i],
            }
            for i in population_order(labels)
        ],
        "confused_pairs": confused_pairs(cm, labels),
        "calibration": calibration,
    }


# ── Rendering ───────────────────────────────────────────────────────────────────


# @spec EVAL-DATA-002
def metrics_table(evaluation: dict) -> str:
    """The README metrics table, one row per population then a macro-average row."""
    lines = [
        "| Population | Super-population | Precision | Recall | F1 | n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in evaluation["populations"]:
        lines.append(
            f"| {row['population']} | {row['super_population']} | {row['precision']:.2f} "
            f"| {row['recall']:.2f} | {row['f1']:.2f} | {row['support']} |")
    lines.append(
        f"| Macro average | | {evaluation['macro_precision']:.2f} "
        f"| {evaluation['macro_recall']:.2f} | {evaluation['macro_f1']:.2f} "
        f"| {evaluation['n']} |")
    return "\n".join(lines) + "\n"


def _new_figure(size: tuple[int, int]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = matplotlib.figure.Figure(figsize=size, dpi=DPI)
    FigureCanvasAgg(fig)
    return fig


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI, metadata=PNG_METADATA)


# @spec EVAL-DATA-003, EVAL-PROC-031
def draw_confusion_matrix(cm: np.ndarray, labels: list[str], version: str, path: Path) -> None:
    """Heatmap in super-population order, coloured by row fraction, annotated with counts."""
    from matplotlib import transforms

    order = population_order(labels)
    codes = [labels[i] for i in order]
    counts = cm[np.ix_(order, order)].astype(float)
    row_sums = counts.sum(axis=1, keepdims=True)
    fractions = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)

    fig = _new_figure(HEATMAP_SIZE)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.14, top=0.93)
    ax = fig.add_subplot()
    image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label("Share of the true population's test samples")

    k = len(codes)
    ticks = list(range(k))
    ax.set_xticks(ticks, codes, rotation=90, fontsize=8)
    ax.set_yticks(ticks, codes, fontsize=8)
    for r in range(k):
        for c in range(k):
            ax.text(c, r, f"{int(counts[r, c])}", ha="center", va="center", fontsize=7,
                    color="white" if fractions[r, c] > 0.5 else "black")

    groups: list[tuple[str, int, int]] = []  # (super-population, first index, last index)
    for idx, code in enumerate(codes):
        sp = SUPER_OF[code]
        if groups and groups[-1][0] == sp:
            groups[-1] = (sp, groups[-1][1], idx)
        else:
            groups.append((sp, idx, idx))
    for _, _, last in groups[:-1]:
        ax.axhline(last + 0.5, color="black", linewidth=1)
        ax.axvline(last + 0.5, color="black", linewidth=1)
    below = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    beside = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for sp, first, last in groups:
        mid = (first + last) / 2
        ax.text(mid, -0.07, sp, transform=below, ha="center", va="top", fontweight="bold")
        ax.text(-0.07, mid, sp, transform=beside, ha="right", va="center", rotation=90,
                fontweight="bold")

    ax.set_xlabel("Predicted population")
    ax.set_ylabel("True population")
    ax.xaxis.set_label_coords(0.5, -0.12)
    ax.yaxis.set_label_coords(-0.12, 0.5)
    ax.set_title(f"Held-out test confusion matrix — {version}")
    _save(fig, path)


# @spec EVAL-PROC-022, EVAL-PROC-031
def draw_reliability(calibration: dict, version: str, path: Path) -> None:
    """Reliability diagram: accuracy against mean confidence per non-empty bin."""
    bins = [b for b in calibration["bins"] if b["count"] > 0]
    fig = _new_figure(RELIABILITY_SIZE)
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    xs = [b["mean_confidence"] for b in bins]
    ys = [b["accuracy"] for b in bins]
    ax.plot(xs, ys, marker="o", color="tab:blue", label="Model")
    for b in bins:
        ax.annotate(f"n={b['count']}", (b["mean_confidence"], b["accuracy"]),
                    textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean confidence (predicted probability)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability — {version}\nECE {calibration['ece']:.2f}", fontsize=10)
    ax.legend(loc="upper left")
    _save(fig, path)


def _fmt_number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


# @spec EVAL-DATA-004, EVAL-DATA-005, EVAL-DATA-006, EVAL-DATA-007, EVAL-DATA-008
def readme_section(evaluation: dict, table: str, image_dir: str) -> str:
    """The generated README body placed between the evaluation markers."""
    ev = evaluation
    k = ev["n_populations"]
    s = round(1 / ev["super_population_chance_baseline"])
    small = [p for p in ev["populations"] if p["support"] < SMALL_SUPPORT]
    small_text = (
        "populations with fewer than 5: "
        + ", ".join(f"{p['population']} ({p['support']})" for p in small)
        if small else "no population has fewer than 5"
    )
    parts = [
        f"Figures below describe model `{ev['model_artifact_version']}` "
        "(generated by `bin/07_report_evaluation.py`).",
        f"**Held-out test set, {ev['n']} samples:** accuracy {_pct(ev['accuracy'])} over "
        f"{k} populations (chance {_pct(ev['chance_baseline'])}); accuracy "
        f"{_pct(ev['super_population_accuracy'])} over {s} super-populations (chance "
        f"{_pct(ev['super_population_chance_baseline'])}); macro F1 {ev['macro_f1']:.2f}; "
        f"cross-validation macro F1 {ev['cv_f1_macro_mean']:.2f} ± {ev['cv_f1_macro_std']:.2f}.",
        f"Confidence is the model's probability for the predicted population, out of {k} "
        "populations.",
        "**Caveats**\n\n"
        f"- Test support per population ranges from {ev['support_min']} to "
        f"{ev['support_max']} samples (median {_fmt_number(ev['support_median'])}); "
        f"{small_text}. Per-population figures are noisy at these sample sizes.\n"
        "- The model uses chromosome 15 only, which limits how well it separates closely "
        "related populations.",
        f"<details>\n<summary>Per-population metrics ({k} populations)</summary>\n\n"
        + table.rstrip("\n") + "\n\n</details>",
        f"![Held-out test confusion matrix, coloured by share of each true population]"
        f"({image_dir}/confusion_matrix.png)",
    ]
    if ev["confused_pairs"]:
        pair_lines = "\n".join(
            f"{i}. {p['a']} ↔ {p['b']}: {p['total']} ({p['a_to_b']} / {p['b_to_a']})"
            for i, p in enumerate(ev["confused_pairs"], start=1))
        parts.append("**Most often confused pairs** (A ↔ B: total (A→B / B→A), where A→B "
                     "counts true A predicted as B):\n\n" + pair_lines)
    else:
        parts.append("**Most often confused pairs:** none; no test sample was misclassified.")
    cal = ev["calibration"]
    if cal is None:
        parts.append(f"**Calibration:** {NOT_MEASURED}")
    else:
        parts.append(
            f"**Calibration**\n\n![Reliability diagram]({image_dir}/reliability.png)\n\n"
            f"{cal['interpretation']} Expected calibration error (ECE): {cal['ece']:.2f}.")
    return "\n" + "\n\n".join(parts) + "\n"


# ── Writing ─────────────────────────────────────────────────────────────────────


# @spec EVAL-PROC-029
def split_readme(text: str, readme: Path) -> tuple[str, str]:
    """Return the README text before and after the generated section."""
    if text.count(START_MARKER) != 1 or text.count(END_MARKER) != 1 or (
            text.index(START_MARKER) > text.index(END_MARKER)):
        raise ReportError(
            f"{readme} must contain exactly one {START_MARKER} followed by exactly one "
            f"{END_MARKER}")
    head, rest = text.split(START_MARKER)
    tail = rest.split(END_MARKER)[1]
    return head + START_MARKER, END_MARKER + tail


# @spec EVAL-PROC-026, EVAL-PROC-027, EVAL-PROC-038, EVAL-PROC-039, EVAL-PROC-040
def publish(build: Path, out: Path, readme: Path, readme_text: str) -> None:
    """Swap ``build`` in as ``out``, then write the README; undo the swap if that fails."""
    backup = None
    if out.exists():
        backup = Path(tempfile.mkdtemp(prefix=f".{out.name}-backup-", dir=out.parent))
        backup.rmdir()
        out.rename(backup)
    build.rename(out)
    try:
        readme.write_bytes(readme_text.encode("utf-8"))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        if backup is not None:
            backup.rename(out)
        raise
    if backup is not None:
        shutil.rmtree(backup)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="07_report_evaluation.py",
        description="Publish a model run's held-out evaluation to reports/evaluation/ "
                    "and the README.")
    parser.add_argument("--run-id", required=True,
                        help="model run ID; outputs are stamped models/<run-id>/")
    parser.add_argument("--bucket", default=None,
                        help="S3 bucket (default: $PHENO_S3_BUCKET)")
    parser.add_argument("--from-dir", type=Path, default=None,
                        help="read evaluation_report.json and label_encoder.json from here "
                             "instead of S3; they must belong to --run-id")
    parser.add_argument("--out", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    return parser


# @spec EVAL-PROC-001, EVAL-PROC-002, EVAL-PROC-003, EVAL-PROC-036, EVAL-PROC-028
# @spec EVAL-PROC-030, EVAL-PROC-034, EVAL-PROC-035
def main(argv: list[str] | None = None) -> int:
    """Run the report.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        0 on success, 1 on any failure (after logging it).

    Raises:
        SystemExit: From argparse, when arguments are missing or invalid.
    """
    args = _parser().parse_args(argv)
    run_id = args.run_id
    version = f"models/{run_id}/"
    bucket = args.bucket or os.environ.get("PHENO_S3_BUCKET")
    source = str(args.from_dir) if args.from_dir is not None else f"s3://{bucket}/{version}"
    logger.info("Evaluation report for run %s from %s", run_id, source)

    operation = "reading inputs"
    build: Path | None = None
    try:
        inputs = read_inputs(run_id, bucket, args.from_dir)
        operation = "validating inputs"
        cm = validate_inputs(inputs)
        operation = "reading the README"
        head, tail = split_readme(args.readme.read_bytes().decode("utf-8"), args.readme)

        operation = "deriving metrics"
        evaluation = derive_metrics(inputs, cm, version)
        table = metrics_table(evaluation)
        image_dir = Path(os.path.relpath(args.out.resolve(), args.readme.resolve().parent))
        section = readme_section(evaluation, table, image_dir.as_posix())

        operation = "writing outputs"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        build = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-new-", dir=args.out.parent))
        build.chmod(0o755)
        written = ["evaluation.json", "metrics.md", "confusion_matrix.png"]
        (build / "evaluation.json").write_text(json.dumps(evaluation, indent=2,
                                                          ensure_ascii=False) + "\n")
        (build / "metrics.md").write_text(table)
        draw_confusion_matrix(cm, inputs.labels, version, build / "confusion_matrix.png")
        if evaluation["calibration"] is not None:
            draw_reliability(evaluation["calibration"], version, build / "reliability.png")
            written.append("reliability.png")

        operation = "publishing outputs and updating the README"
        publish(build, args.out, args.readme, head + section + tail)
        build = None
    except Exception as exc:
        logger.error("Evaluation report failed while %s for run %s: %s: %s",
                     operation, run_id, type(exc).__name__, exc)
        return 1
    finally:
        if build is not None:
            shutil.rmtree(build, ignore_errors=True)

    for name in written:
        logger.info("Wrote %s", args.out / name)
    logger.info("Updated the evaluation section of %s", args.readme)
    return 0
