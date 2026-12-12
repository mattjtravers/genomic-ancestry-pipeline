"""Tests for bin/assemble_site.py — the site build shared by CI, 05_ui.sh and tests.

Covers the file-level behaviour of UI-UI-041 (manifest + copied sample files),
UI-UI-042 (config.js), UI-UI-055 (missing result fails the build), and the
build-time parts of the Model performance section (UI-UI-074..088, 106): its
inputs, the checks that fail the build, and the copied figures. What the
rendered section shows is tested in the browser (tests/test_ui_browser.py).
The CI deploy job that calls the script is tested separately.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._site_fixtures import CALIBRATION, VERSION, write_evaluation, write_samples

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "bin" / "assemble_site.py"
PLACEHOLDER_ELEMENT = '<div id="model-performance-placeholder"></div>'


def _samples(tmp_path: Path, numbers=(1, 2, 10), **kw) -> Path:
    return write_samples(tmp_path / "samples", numbers=numbers, **kw)


def _evaluation(tmp_path: Path, **kw) -> Path:
    return write_evaluation(tmp_path / "evaluation", **kw)


def _assemble(out: Path, samples: Path, *extra: str,
              evaluation: Path | None | str = "fixture") -> subprocess.CompletedProcess:
    """Run the assembly; by default against a fixture evaluation directory beside ``out``."""
    args = [sys.executable, str(SCRIPT), "--out", str(out), "--samples", str(samples)]
    if evaluation == "fixture":
        evaluation = out.parent / "evaluation"
        if not evaluation.exists():
            write_evaluation(evaluation)
    if evaluation is not None:
        args += ["--evaluation", str(evaluation)]
    return subprocess.run(args + list(extra), capture_output=True, text=True, timeout=60)


# @spec UI-UI-041
def test_manifest_lists_numbered_samples_in_numeric_order(tmp_path):
    out = tmp_path / "site"
    proc = _assemble(out, _samples(tmp_path), "--endpoint", "https://api.example")
    assert proc.returncode == 0, proc.stderr

    manifest = json.loads((out / "samples" / "manifest.json").read_text())
    assert manifest == [
        {"label": f"Sample SNP {n}", "vcf": f"sample_snp_{n}.vcf",
         "result": f"sample_snp_{n}.result.json", "kind": "synthetic"}
        for n in (1, 2, 10)
    ]


# @spec UI-UI-041
def test_manifest_copies_individual_and_population_when_provenance_has_them(tmp_path):
    out = tmp_path / "site"
    provenance = {
        "sample_snp_1.vcf": {"kind": "synthetic"},
        "sample_snp_2.vcf": {"kind": "1000genomes-heldout", "individual": "HG00512",
                             "population": "CHS", "held_out_from": VERSION},
    }
    samples = _samples(tmp_path, numbers=(1, 2), provenance=provenance)
    assert _assemble(out, samples).returncode == 0
    manifest = json.loads((out / "samples" / "manifest.json").read_text())
    assert manifest[0] == {"label": "Sample SNP 1", "vcf": "sample_snp_1.vcf",
                           "result": "sample_snp_1.result.json", "kind": "synthetic"}
    assert manifest[1] == {"label": "Sample SNP 2", "vcf": "sample_snp_2.vcf",
                           "result": "sample_snp_2.result.json", "kind": "1000genomes-heldout",
                           "individual": "HG00512", "population": "CHS"}


# @spec UI-UI-041
def test_listed_vcf_and_result_files_are_copied_and_nothing_else(tmp_path):
    out = tmp_path / "site"
    assert _assemble(out, _samples(tmp_path)).returncode == 0
    copied = sorted(p.name for p in (out / "samples").iterdir())
    assert copied == sorted(
        ["manifest.json"]
        + [f"sample_snp_{n}.vcf" for n in (1, 2, 10)]
        + [f"sample_snp_{n}.result.json" for n in (1, 2, 10)]
    )


def test_site_source_files_are_copied(tmp_path):
    out = tmp_path / "site"
    assert _assemble(out, _samples(tmp_path)).returncode == 0
    for name in ("app.js", "vcf.js", "styles.css", "populations.js"):
        assert (out / name).read_bytes() == (REPO / "site" / name).read_bytes()


# @spec UI-UI-075
def test_index_html_differs_from_source_only_at_the_placeholder(tmp_path):
    out = tmp_path / "site"
    assert _assemble(out, _samples(tmp_path)).returncode == 0
    source = (REPO / "site" / "index.html").read_text()
    built = (out / "index.html").read_text()
    assert source.count(PLACEHOLDER_ELEMENT) == 1
    before, after = source.split(PLACEHOLDER_ELEMENT)
    assert built.startswith(before) and built.endswith(after)
    rendered = built[len(before):len(built) - len(after)]
    assert 'id="model-performance"' in rendered
    assert "placeholder" not in rendered


# @spec UI-UI-042
def test_config_js_defines_endpoint_global(tmp_path):
    out = tmp_path / "site"
    assert _assemble(out, _samples(tmp_path), "--endpoint", "https://api.example").returncode == 0
    assert (out / "config.js").read_text().strip() == (
        'window.PHENO_API_ENDPOINT = "https://api.example";'
    )


# @spec UI-UI-042
def test_config_js_endpoint_is_empty_when_not_given(tmp_path):
    out = tmp_path / "site"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--samples", str(_samples(tmp_path))],
        capture_output=True, text=True, timeout=60,
        env={k: v for k, v in os.environ.items() if k != "PHENO_API_ENDPOINT"},
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "config.js").read_text().strip() == 'window.PHENO_API_ENDPOINT = "";'


# @spec UI-UI-055
def test_missing_result_file_fails_without_writing_a_site(tmp_path):
    samples = _samples(tmp_path)
    (samples / "sample_snp_2.result.json").unlink()
    out = tmp_path / "site"

    proc = _assemble(out, samples)

    assert proc.returncode != 0
    assert "sample_snp_2" in proc.stderr
    assert not out.exists(), "a failed assembly must not leave a partial site behind"


def test_existing_output_directory_is_replaced(tmp_path):
    out = tmp_path / "site"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    assert _assemble(out, _samples(tmp_path)).returncode == 0
    assert not (out / "stale.txt").exists()


def test_repo_samples_assemble_cleanly(tmp_path):
    """The committed samples/ directory itself assembles (every sample has a result)."""
    out = tmp_path / "site"
    proc = _assemble(out, REPO / "samples")
    assert proc.returncode == 0, proc.stderr
    shutil.rmtree(out)


# ── Model performance section: inputs and build checks ───────────────────────


# @spec UI-UI-074
def test_evaluation_directory_defaults_to_repo_reports(tmp_path):
    out = tmp_path / "site"
    repo_eval = json.loads((REPO / "reports" / "evaluation" / "evaluation.json").read_text())
    samples = _samples(tmp_path, version=repo_eval["model_artifact_version"])
    proc = _assemble(out, samples, evaluation=None)
    assert proc.returncode == 0, proc.stderr
    assert repo_eval["model_artifact_version"] in (out / "index.html").read_text()


# @spec UI-UI-074
def test_evaluation_directory_argument_is_used(tmp_path):
    out = tmp_path / "site"
    ev = _evaluation(tmp_path, version="models/fixture-run/")
    proc = _assemble(out, _samples(tmp_path, version="models/fixture-run/"), evaluation=ev)
    assert proc.returncode == 0, proc.stderr
    assert "models/fixture-run/" in (out / "index.html").read_text()


# @spec UI-UI-075
def test_values_from_evaluation_json_are_html_escaped(tmp_path):
    out = tmp_path / "site"
    cal = {**CALIBRATION, "interpretation": "<script>alert(1)</script> & more"}
    ev = _evaluation(tmp_path, calibration=cal)
    assert _assemble(out, _samples(tmp_path), evaluation=ev).returncode == 0
    html = (out / "index.html").read_text()
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; more" in html


# @spec UI-UI-085
@pytest.mark.parametrize("calibrated", [False, True], ids=["uncalibrated", "calibrated"])
def test_evaluation_figures_are_copied(tmp_path, calibrated):
    out = tmp_path / "site"
    ev = _evaluation(tmp_path, calibration=CALIBRATION if calibrated else None)
    assert _assemble(out, _samples(tmp_path), evaluation=ev).returncode == 0
    copied = sorted(p.name for p in (out / "evaluation").iterdir())
    expected = ["confusion_matrix.png"] + (["reliability.png"] if calibrated else [])
    assert copied == expected
    for name in expected:
        assert (out / "evaluation" / name).read_bytes() == (ev / name).read_bytes()


# @spec UI-UI-086
@pytest.mark.parametrize("problem", ["missing", "unparseable"])
def test_missing_or_unparseable_evaluation_json_fails_the_build(tmp_path, problem):
    out = tmp_path / "site"
    ev = _evaluation(tmp_path)
    if problem == "missing":
        (ev / "evaluation.json").unlink()
    else:
        (ev / "evaluation.json").write_text("{not json")
    proc = _assemble(out, _samples(tmp_path), evaluation=ev)
    assert proc.returncode != 0
    assert "evaluation.json" in proc.stderr
    assert not out.exists()


# @spec UI-UI-087
def test_sample_result_from_another_model_fails_the_build(tmp_path):
    out = tmp_path / "site"
    samples = _samples(tmp_path)
    (samples / "sample_snp_2.result.json").write_text(
        json.dumps({"model_artifact_version": "models/older-run/"}))
    proc = _assemble(out, samples)
    assert proc.returncode != 0
    for token in ("sample_snp_2.result.json", "models/older-run/", VERSION):
        assert token in proc.stderr, token
    assert not out.exists()


# @spec UI-UI-106
@pytest.mark.parametrize("body", ["{not json", json.dumps({"n": 2})],
                         ids=["unparseable", "no-version"])
def test_unreadable_sample_result_fails_the_build(tmp_path, body):
    out = tmp_path / "site"
    samples = _samples(tmp_path)
    (samples / "sample_snp_2.result.json").write_text(body)
    proc = _assemble(out, samples)
    assert proc.returncode != 0
    assert "sample_snp_2.result.json" in proc.stderr
    assert not out.exists()


# @spec UI-UI-088
@pytest.mark.parametrize("problem", ["no-entry", "no-file"])
def test_sample_without_provenance_fails_the_build(tmp_path, problem):
    out = tmp_path / "site"
    samples = _samples(tmp_path)
    if problem == "no-file":
        (samples / "provenance.json").unlink()
    else:
        prov = json.loads((samples / "provenance.json").read_text())
        del prov["sample_snp_10.vcf"]
        (samples / "provenance.json").write_text(json.dumps(prov))
    proc = _assemble(out, samples)
    assert proc.returncode != 0
    assert ("sample_snp_10.vcf" if problem == "no-entry" else "sample_snp_1.vcf") in proc.stderr
    assert not out.exists()


# @spec UI-UI-103
def test_heldout_sample_from_another_model_fails_the_build(tmp_path):
    out = tmp_path / "site"
    provenance = {
        "sample_snp_1.vcf": {"kind": "synthetic"},
        "sample_snp_2.vcf": {"kind": "1000genomes-heldout", "individual": "HG00512",
                             "population": "CHS", "held_out_from": "models/older-run/"},
    }
    samples = _samples(tmp_path, numbers=(1, 2), provenance=provenance)
    proc = _assemble(out, samples)
    assert proc.returncode != 0
    for token in ("sample_snp_2.vcf", "models/older-run/", VERSION):
        assert token in proc.stderr, token
    assert not out.exists()


# @spec UI-UI-103
def test_heldout_sample_from_the_evaluated_model_builds(tmp_path):
    out = tmp_path / "site"
    provenance = {
        "sample_snp_1.vcf": {"kind": "1000genomes-heldout", "individual": "HG00512",
                             "population": "CHS", "held_out_from": VERSION},
    }
    samples = _samples(tmp_path, numbers=(1,), provenance=provenance)
    proc = _assemble(out, samples)
    assert proc.returncode == 0, proc.stderr
