#!/usr/bin/env python3
"""Assemble the static site into a servable directory.

Copies ``site/`` (the committed HTML/JS/CSS), writes ``config.js`` defining
``window.PHENO_API_ENDPOINT``, copies each ``samples/sample_snp_N.vcf`` with
its ``sample_snp_N.result.json`` into ``<out>/samples/``, listed in
``<out>/samples/manifest.json`` in ascending N order with each sample's
provenance ``kind``, and renders the Model performance section into
``index.html`` from the Evaluation Reporting outputs, copying their PNG figures
into ``<out>/evaluation/``.

Fails (exit 1) without touching ``--out`` if a numbered sample has no result
file, no provenance entry, or a result that is unreadable or from a different
model than the evaluation; or if the evaluation JSON is missing or unreadable.
Each of these is a deploy mistake, caught here.

Used by the CI deploy job, ``bin/05_ui.sh``, and the browser tests, so the
published, previewed, and tested sites are built identically. Standard library
only. See ``docs/llds/07_ui.md § Site Structure`` and ``§ Model Performance``.

Usage:
    python bin/assemble_site.py --out DIR [--samples DIR] [--evaluation DIR]
        [--endpoint URL]

``--endpoint`` defaults to the ``PHENO_API_ENDPOINT`` environment variable, or
an empty string (the page then runs samples-only and reports itself
unconfigured). ``--evaluation`` defaults to the repository's
``reports/evaluation/``.
"""
# @spec UI-UI-041, UI-UI-042, UI-UI-055, UI-UI-074, UI-UI-085, UI-UI-086, UI-UI-087
# @spec UI-UI-088, UI-UI-103, UI-UI-106
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SITE_SRC = REPO / "site"
_SAMPLE_RE = re.compile(r"sample_snp_([0-9]+)\.vcf")
_BUILD_OUTPUTS = {"config.js", "samples", "evaluation"}
PLACEHOLDER = '<div id="model-performance-placeholder"></div>'
NOT_MEASURED = "Calibration has not been measured for this model."
SMALL_SUPPORT = 5
_POPULATION_RE = re.compile(r'^\s*([A-Z]{3}): "([^"]*)",?\s*$', re.MULTILINE)


class BuildError(Exception):
    """A problem with the build inputs; the message is shown to the operator."""


def _numbered_samples(samples_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for path in samples_dir.glob("sample_snp_*.vcf"):
        match = _SAMPLE_RE.fullmatch(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def _population_names() -> dict[str, str]:
    """Population code → full name, read from ``site/populations.js`` (one source of names)."""
    return dict(_POPULATION_RE.findall((SITE_SRC / "populations.js").read_text()))


def _read_evaluation(evaluation_dir: Path) -> dict:
    path = evaluation_dir / "evaluation.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise BuildError(
            f"cannot read the evaluation summary {path}: {exc}; "
            "run bin/07_report_evaluation.py and commit reports/evaluation/") from exc


def _read_provenance(samples_dir: Path, samples: list[tuple[int, Path]]) -> dict:
    path = samples_dir / "provenance.json"
    names = [vcf.name for _, vcf in samples]
    try:
        provenance = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise BuildError(
            f"cannot read {path} ({exc}), so there is no provenance for "
            + ", ".join(names)) from exc
    missing = [name for name in names if not isinstance(provenance.get(name), dict)
               or "kind" not in provenance[name]]
    if missing:
        raise BuildError(f"no provenance entry in {path} for " + ", ".join(missing))
    return provenance


def _check_held_out_from(provenance: dict, names: list[str], version: str) -> None:
    """A held-out sample must come from the test split of the model the site describes."""
    for name in names:
        entry = provenance[name]
        if entry["kind"] == "1000genomes-heldout" and entry.get("held_out_from") != version:
            raise BuildError(
                f"{name} was held out from model {entry.get('held_out_from')}, but the "
                f"evaluation describes {version}; rerun bin/08_extract_heldout_samples.py")


def _check_results(samples: list[tuple[int, Path]], version: str) -> None:
    """Every sample result must parse, carry a version, and match the evaluation's."""
    missing = [vcf.name for _, vcf in samples
               if not vcf.with_name(vcf.stem + ".result.json").exists()]
    if missing:
        raise BuildError(
            "no precomputed result for " + ", ".join(missing)
            + "; run bin/06_precompute_samples.sh and commit the results.")
    for _, vcf in samples:
        result = vcf.with_name(vcf.stem + ".result.json")
        try:
            body = json.loads(result.read_text())
        except ValueError as exc:
            raise BuildError(f"{result.name} does not parse as JSON: {exc}") from exc
        found = body.get("model_artifact_version") if isinstance(body, dict) else None
        if not isinstance(found, str):
            raise BuildError(f"{result.name} has no model_artifact_version")
        if found != version:
            raise BuildError(
                f"{result.name} comes from model {found}, but the evaluation describes "
                f"{version}; rerun bin/06_precompute_samples.sh or bin/07_report_evaluation.py")


# ── Model performance section ──────────────────────────────────────────────────


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


# @spec UI-UI-075, UI-UI-076, UI-UI-077, UI-UI-078, UI-UI-079, UI-UI-080, UI-UI-081
# @spec UI-UI-082, UI-UI-083, UI-UI-084
def render_performance(ev: dict, names: dict[str, str]) -> str:
    """The Model performance section as HTML, every JSON-derived value escaped."""
    e = lambda value: escape(str(value), quote=True)  # noqa: E731
    k = ev["n_populations"]
    s = round(1 / ev["super_population_chance_baseline"])
    small = [p for p in ev["populations"] if p["support"] < SMALL_SUPPORT]
    small_text = ("populations with fewer than 5: " + ", ".join(
        f"{e(p['population'])} ({e(p['support'])})" for p in small)
        if small else "no population has fewer than 5")

    if ev["confused_pairs"]:
        pairs = "\n".join(
            f"        <li>{e(p['a'])} ↔ {e(p['b'])}: {e(p['total'])} "
            f"({e(p['a_to_b'])} / {e(p['b_to_a'])})</li>" for p in ev["confused_pairs"])
        pairs_html = f'      <ol id="perf-pairs">\n{pairs}\n      </ol>'
    else:
        pairs_html = ('      <ol id="perf-pairs"></ol>\n'
                      '      <p class="note">No test sample was misclassified.</p>')

    cal = ev.get("calibration")
    if cal:
        calibration = (
            '      <img id="perf-reliability" src="evaluation/reliability.png" width="600" '
            'height="600" alt="Reliability diagram: held-out test accuracy against the '
            'model\'s confidence, per confidence bin, with the line of perfect calibration">\n'
            f'      <p id="perf-calibration">{e(cal["interpretation"])} Expected calibration '
            f'error (ECE): {e(format(cal["ece"], ".2f"))}.</p>')
    else:
        calibration = f'      <p id="perf-calibration">{NOT_MEASURED}</p>'

    rows = "\n".join(
        "            <tr>"
        f"<td>{e(names[p['population']] + ' (' + p['population'] + ')') if p['population'] in names else e(p['population'])}</td>"  # noqa: E501
        f"<td>{e(p['super_population'])}</td><td>{p['precision']:.2f}</td>"
        f"<td>{p['recall']:.2f}</td><td>{p['f1']:.2f}</td><td>{e(p['support'])}</td></tr>"
        for p in ev["populations"])

    return f"""<section id="model-performance" class="panel" aria-labelledby="perf-heading" data-model-version="{e(ev['model_artifact_version'])}">
      <h2 id="perf-heading">Model performance</h2>
      <p id="perf-version" class="source">Figures describe model <code>{e(ev['model_artifact_version'])}</code>, evaluated on {e(ev['n'])} held-out test samples it never trained on.</p>
      <p id="perf-summary">Accuracy <strong>{_pct(ev['accuracy'])}</strong> over {e(k)} populations (chance {_pct(ev['chance_baseline'])}); <strong>{_pct(ev['super_population_accuracy'])}</strong> over {s} super-populations (chance {_pct(ev['super_population_chance_baseline'])}); macro F1 {ev['macro_f1']:.2f}; cross-validation macro F1 {ev['cv_f1_macro_mean']:.2f} ± {ev['cv_f1_macro_std']:.2f}.</p>
      <p id="perf-confidence">Confidence is the model's probability for the predicted population, out of {e(k)} populations.</p>
      <ul id="perf-caveats">
        <li>Test support per population ranges from {e(ev['support_min'])} to {e(ev['support_max'])} samples (median {e(_number(ev['support_median']))}); {small_text}. Per-population figures are noisy at these sample sizes.</li>
        <li>The model uses chromosome 15 only, which limits how well it separates closely related populations.</li>
      </ul>
      <figure>
        <img id="perf-heatmap" src="evaluation/confusion_matrix.png" width="1200" height="1000" alt="Held-out test confusion matrix, populations grouped by super-population; cells coloured by the share of each true population's test samples and labelled with counts">
        <figcaption>Rows are true populations, columns predicted ones. Lines mark super-population blocks; confusion inside a block is between closely related populations.</figcaption>
      </figure>
      <h3>Most often confused pairs</h3>
      <p class="note">A ↔ B: total (A→B / B→A), where A→B counts test samples of A predicted as B.</p>
{pairs_html}
      <h3>Calibration</h3>
{calibration}
      <details id="perf-details">
        <summary>Per-population metrics</summary>
        <div class="table-wrap">
          <table id="perf-table">
            <thead><tr><th>Population</th><th>Super-population</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th></tr></thead>
            <tbody>
{rows}
            </tbody>
          </table>
        </div>
      </details>
    </section>"""  # noqa: E501


# ── Build ──────────────────────────────────────────────────────────────────────


def assemble(out: Path, samples_dir: Path, endpoint: str, evaluation_dir: Path) -> None:
    """Check the inputs, build the site in a temp directory, then move it into place.

    Args:
        out: Destination directory; replaced wholesale on success.
        samples_dir: Directory holding ``sample_snp_N.vcf``, results and ``provenance.json``.
        endpoint: API base URL written into ``config.js`` (may be empty).
        evaluation_dir: Evaluation Reporting output directory.

    Raises:
        BuildError: If an input check fails; ``out`` is left untouched.
    """
    samples = _numbered_samples(samples_dir)
    evaluation = _read_evaluation(evaluation_dir)
    version = evaluation.get("model_artifact_version")
    _check_results(samples, version)
    provenance = _read_provenance(samples_dir, samples)
    _check_held_out_from(provenance, [vcf.name for _, vcf in samples], version)

    source_html = (SITE_SRC / "index.html").read_text()
    if source_html.count(PLACEHOLDER) != 1:
        raise BuildError(f"site/index.html must contain exactly one {PLACEHOLDER}")
    index_html = source_html.replace(
        PLACEHOLDER, render_performance(evaluation, _population_names()))

    out.parent.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix=".site-", dir=out.parent))
    try:
        for item in SITE_SRC.iterdir():
            if item.name in _BUILD_OUTPUTS:
                continue
            dest = build / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)
        (build / "index.html").write_text(index_html)
        (build / "config.js").write_text(f"window.PHENO_API_ENDPOINT = {json.dumps(endpoint)};\n")

        figures = build / "evaluation"
        figures.mkdir()
        for png in sorted(evaluation_dir.glob("*.png")):
            shutil.copy2(png, figures / png.name)

        site_samples = build / "samples"
        site_samples.mkdir()
        manifest = []
        for n, vcf in samples:
            result = vcf.with_name(vcf.stem + ".result.json")
            shutil.copy2(vcf, site_samples / vcf.name)
            shutil.copy2(result, site_samples / result.name)
            entry = {"label": f"Sample SNP {n}", "vcf": vcf.name, "result": result.name,
                     "kind": provenance[vcf.name]["kind"]}
            for key in ("individual", "population"):
                if key in provenance[vcf.name]:
                    entry[key] = provenance[vcf.name][key]
            manifest.append(entry)
        (site_samples / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        if out.exists():
            shutil.rmtree(out)
        build.rename(out)
    except BaseException:
        shutil.rmtree(build, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and assemble the site.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success, 1 when an input check fails).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samples", type=Path, default=REPO / "samples")
    parser.add_argument("--evaluation", type=Path, default=REPO / "reports" / "evaluation")
    parser.add_argument("--endpoint", default=os.environ.get("PHENO_API_ENDPOINT", ""))
    args = parser.parse_args(argv)
    try:
        assemble(args.out.resolve(), args.samples.resolve(), args.endpoint,
                 args.evaluation.resolve())
    except BuildError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    print(f"Assembled site in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
