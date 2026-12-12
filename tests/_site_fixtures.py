"""Fixture builders shared by the site-assembly and browser tests.

They write the inputs `bin/assemble_site.py` reads — an Evaluation Reporting
output directory and a samples directory with provenance — so tests do not
depend on the repository's committed reports or samples unless they mean to.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# A valid 1×1 PNG, enough for an <img> to load.
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

# The committed evaluation's model version, so fixtures agree with the committed
# samples and reports whichever model they describe.
VERSION = json.loads((REPO / "reports" / "evaluation" / "evaluation.json").read_text())[
    "model_artifact_version"]

CALIBRATION = {
    "ece": 0.11,
    "bins": [{"lower": i / 10, "upper": (i + 1) / 10, "count": 0,
              "mean_confidence": None, "accuracy": None} for i in range(10)],
    "interpretation": "The model is over-confident, most between 50% and 60% confidence "
                      "(accuracy 40% vs 55% predicted).",
}


def evaluation_json(version: str = VERSION, calibration: dict | None = None) -> dict:
    """A plausible `evaluation.json` in the shape EVAL-DATA-001 defines."""
    pops = [("YRI", "AFR", 3), ("CHB", "EAS", 9), ("CHS", "EAS", 7), ("JPT", "EAS", 7),
            ("GBR", "EUR", 4), ("TSI", "EUR", 7)]
    return {
        "model_artifact_version": version,
        "n_populations": 6,
        "n": 37,
        "accuracy": 19 / 37,
        "chance_baseline": 1 / 6,
        "super_population_accuracy": 33 / 37,
        "super_population_chance_baseline": 1 / 3,
        "macro_precision": 0.4012,
        "macro_recall": 0.3876,
        "macro_f1": 0.3911,
        "cv_f1_macro_mean": 0.41234,
        "cv_f1_macro_std": 0.03456,
        "support_min": 3,
        "support_max": 9,
        "support_median": 7,
        "populations": [
            {"population": code, "super_population": sp, "precision": 0.5, "recall": 0.25,
             "f1": 0.3333, "support": n}
            for code, sp, n in pops
        ],
        "confused_pairs": [
            {"a": "CHB", "b": "CHS", "total": 6, "a_to_b": 3, "b_to_a": 3,
             "a_support": 9, "b_support": 7},
            {"a": "TSI", "b": "GBR", "total": 5, "a_to_b": 4, "b_to_a": 1,
             "a_support": 7, "b_support": 4},
        ],
        "calibration": calibration,
    }


def write_evaluation(directory: Path, version: str = VERSION,
                     calibration: dict | None = None, body: dict | None = None) -> Path:
    """Write an Evaluation Reporting output directory and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    data = body if body is not None else evaluation_json(version, calibration)
    (directory / "evaluation.json").write_text(json.dumps(data))
    (directory / "metrics.md").write_text("| Population |\n")
    (directory / "confusion_matrix.png").write_bytes(PNG_1PX)
    if data.get("calibration") is not None:
        (directory / "reliability.png").write_bytes(PNG_1PX)
    return directory


def write_samples(directory: Path, numbers=(1, 2, 10), version: str = VERSION,
                  result_for=None, provenance: dict | None = None) -> Path:
    """Write numbered samples with results and `provenance.json` (all `synthetic` by default).

    ``result_for(n)`` may return the result body for sample n; the default is a
    minimal body carrying ``version``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    src = (REPO / "samples" / "sample_snp_upload.vcf").read_text()
    for n in numbers:
        (directory / f"sample_snp_{n}.vcf").write_text(src)
        body = result_for(n) if result_for else {"n": n, "model_artifact_version": version}
        text = body if isinstance(body, str) else json.dumps(body)
        (directory / f"sample_snp_{n}.result.json").write_text(text)
    (directory / "sample_snp_upload.vcf").write_text(src)
    (directory / "README.md").write_text("not a sample")
    prov = provenance if provenance is not None else {
        f"sample_snp_{n}.vcf": {"kind": "synthetic"} for n in numbers}
    (directory / "provenance.json").write_text(json.dumps(prov))
    return directory
