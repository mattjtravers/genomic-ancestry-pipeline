"""Held-out sample extraction: replace the bundled samples with real test-split individuals.

For model run R, rebuilds R's train/test split from the public 1000 Genomes
sources, predicts every rebuilt test individual with R's artifact bundle, and
verifies membership by reproducing R's stored test confusion matrix cell for
cell. It then picks up to three individuals by a fixed rule (a typical correct
prediction, a close call within a super-population, and a wrong population in
the right super-population) and writes them to ``samples/`` with their
provenance.

Runs offline only. See ``docs/llds/07_ui.md § Held-out Samples``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path

import boto3
import numpy as np
import xgboost as xgb
from botocore import UNSIGNED
from botocore.config import Config

from genomic_ancestry_pipeline import evaluation_reporting
from genomic_ancestry_pipeline.ingest import _parse_metadata
from genomic_ancestry_pipeline.models import FeatureRegistry, PredictionResult
from genomic_ancestry_pipeline.prediction import load_artifact, predict
from genomic_ancestry_pipeline.preprocessing import _stratified_split

logger = logging.getLogger(__name__)

PUBLIC_BUCKET = "1000genomes"
VCF_KEY = ("release/20130502/"
           "ALL.chr15.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz")
SAMPLE_INFO_KEY = "technical/working/20130606_sample_info/20130606_sample_info.txt"
TEST_SIZE = 0.2
MIN_TYPICAL_CONFIDENCE = 0.50
MAX_CLOSE_CALL_GAP = 0.10
# Probabilities are floats: 0.55 - 0.45 is 0.10000000000000003, which is "at most 0.10".
_GAP_TOLERANCE = 1e-12
_NUMBERED = re.compile(r"sample_snp_([0-9]+)\.(vcf|result\.json)")
_SUPER_OF = evaluation_reporting.SUPER_OF


class ExtractionError(Exception):
    """A verification, selection or input problem; ``samples/`` is left untouched."""


@dataclass
class Individual:
    """One rebuilt test individual and the model's prediction for it."""

    id: str
    population: str  # true population, from the sample info
    vcf: str  # single-sample VCF over every registry variant
    result: PredictionResult | None = None

    @property
    def predicted(self) -> str:
        return self.result.predicted_phenotype

    @property
    def confidence(self) -> float:
        return self.result.confidence_score

    def top_two(self) -> list[tuple[str, float]]:
        probs = self.result.class_probabilities
        return sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[:2]


# ── Inputs ──────────────────────────────────────────────────────────────────────


def _load_bundle_from_dir(directory: Path) -> dict:
    """The artifact bundle from local copies of its files, in ``load_artifact``'s shape."""
    booster = xgb.Booster()
    booster.load_model(str(directory / "model.json"))

    def _json(name: str):
        return json.loads((directory / name).read_text())

    return {
        "booster": booster,
        "feature_registry": FeatureRegistry(**_json("feature_registry.json")),
        "imputation_medians": _json("imputation_medians.json"),
        "label_encoder": {int(k): v for k, v in _json("label_encoder.json").items()},
        "evaluation_report": _json("evaluation_report.json"),
    }


def _read_test_genotypes(s3, registry: FeatureRegistry, population: dict[str, str],
                         random_state: int) -> tuple[list[str], dict[str, list[str]]]:
    """Stream the public VCF once; rebuild the split; keep test individuals' registry genotypes.

    Returns:
        The rebuilt test individuals (header order) and, per individual, the
        genotype string at each registry variant in registry order.
    """
    wanted = {(f.pos, f.ref, f.alt): i for i, f in enumerate(registry.features)}
    body = s3.get_object(Bucket=PUBLIC_BUCKET, Key=VCF_KEY)["Body"]
    test_ids: list[str] = []
    columns: list[int] = []
    found: dict[int, list[str]] = {}
    with gzip.GzipFile(fileobj=body) as stream:
        for raw in stream:
            if raw.startswith(b"##"):
                continue
            if raw.startswith(b"#CHROM"):
                header = raw.decode().rstrip("\r\n").split("\t")
                samples = header[9:]
                splits = _stratified_split(samples, population, TEST_SIZE, random_state)
                test_ids = [s for s in samples if splits.get(s) == "test"]
                columns = [9 + samples.index(s) for s in test_ids]
                logger.info("Rebuilt split: %d individuals, %d in the test split",
                            len(samples), len(test_ids))
                continue
            head = raw.split(b"\t", 5)
            if head[0] not in (b"15", b"chr15"):
                continue
            key = (int(head[1]), head[3].decode(), head[4].decode())
            index = wanted.get(key)
            if index is None or index in found:
                continue
            fields = raw.decode().rstrip("\r\n").split("\t")
            found[index] = [fields[c] for c in columns]
    if not columns:
        raise ExtractionError("the public VCF has no #CHROM header line")
    missing = len(registry.features) - len(found)
    if missing:
        raise ExtractionError(
            f"{missing} of the model's {len(registry.features)} registry variants are not in "
            "the public VCF")
    genotypes = {ind: [found[v][k] for v in range(len(registry.features))]
                 for k, ind in enumerate(test_ids)}
    return test_ids, genotypes


def sample_vcf(individual: str, registry: FeatureRegistry, genotypes: list[str]) -> str:
    """A single-sample VCF over every registry variant, in registry order (UI-UI-098)."""
    lines = [
        "##fileformat=VCFv4.2",
        "##reference=GRCh37",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + individual,
    ]
    lines += [f"15\t{f.pos}\t.\t{f.ref}\t{f.alt}\t.\tPASS\t.\tGT\t{gt}"
              for f, gt in zip(registry.features, genotypes, strict=True)]
    return "\n".join(lines) + "\n"


# ── Verification and selection ──────────────────────────────────────────────────


# @spec UI-UI-092
def verify_membership(individuals: list[Individual], labels: list[str],
                      stored: list[list[int]]) -> None:
    """Require the rebuilt test predictions to reproduce the stored test confusion matrix."""
    index = {code: i for i, code in enumerate(labels)}
    rebuilt = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for ind in individuals:
        if ind.population not in index:
            raise ExtractionError(
                f"{ind.id}'s population {ind.population} is not one of the model's labels")
        rebuilt[index[ind.population], index[ind.predicted]] += 1
    stored_cm = np.asarray(stored, dtype=np.int64)
    if stored_cm.shape != rebuilt.shape:
        raise ExtractionError(
            f"the stored test confusion matrix is {stored_cm.shape}, not {rebuilt.shape}")
    differing = int((stored_cm != rebuilt).sum())
    if differing:
        raise ExtractionError(
            f"the rebuilt test predictions differ from the stored test confusion matrix in "
            f"{differing} cells, so these are not the individuals the model was tested on")


def _closest_to_median(group: list[Individual]) -> list[Individual]:
    median = statistics.median(ind.confidence for ind in group)
    return sorted(group, key=lambda ind: (abs(ind.confidence - median), ind.id))


def _first_unchosen(ranked: list[Individual], chosen: list[Individual]) -> Individual | None:
    return next((ind for ind in ranked if ind not in chosen), None)


# @spec UI-UI-093, UI-UI-094, UI-UI-095, UI-UI-096, UI-UI-097
def select(individuals: list[Individual], pairs: list[dict]) -> list[Individual]:
    """Pick the samples: typical correct, close call, then (if available) a within-super error."""
    chosen: list[Individual] = []

    typical = [ind for ind in individuals if ind.predicted == ind.population
               and ind.confidence >= MIN_TYPICAL_CONFIDENCE]
    pick = _first_unchosen(_closest_to_median(typical), chosen) if typical else None
    if pick is None:
        raise ExtractionError(
            "no individual qualifies for pick 1 (typical correct prediction: correct with "
            f"confidence at least {MIN_TYPICAL_CONFIDENCE:.2f})")
    chosen.append(pick)

    confused = {frozenset((p["a"], p["b"])) for p in pairs}
    close: list[tuple[float, str, Individual]] = []
    for ind in individuals:
        (first, p1), (second, p2) = ind.top_two()
        if (ind.population in (first, second)
                and _SUPER_OF.get(first) is not None
                and _SUPER_OF.get(first) == _SUPER_OF.get(second)
                and p1 - p2 <= MAX_CLOSE_CALL_GAP + _GAP_TOLERANCE
                and frozenset((first, second)) in confused):
            close.append((p1 - p2, ind.id, ind))
    pick = _first_unchosen([ind for *_, ind in sorted(close, key=lambda c: c[:2])], chosen)
    if pick is None:
        raise ExtractionError(
            "no individual qualifies for pick 2 (close call within a super-population: true "
            "population in the top two, both in one super-population, at most "
            f"{MAX_CLOSE_CALL_GAP:.2f} apart, and one of the model's most-often-confused pairs)")
    chosen.append(pick)

    within = [ind for ind in individuals if ind.predicted != ind.population
              and _SUPER_OF.get(ind.predicted) is not None
              and _SUPER_OF.get(ind.predicted) == _SUPER_OF.get(ind.population)]
    pick = _first_unchosen(_closest_to_median(within), chosen) if within else None
    if pick is not None:
        chosen.append(pick)
    else:
        logger.info("No unchosen within-super-population error: writing two samples")
    return chosen


# ── Writing ─────────────────────────────────────────────────────────────────────


def _write_atomic(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False,
                                     prefix=f".{path.name}-", encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


# @spec UI-UI-098, UI-UI-099, UI-UI-100
def write_samples(samples_dir: Path, picks: list[Individual], version: str) -> None:
    """Write the picked samples and their provenance; remove stale numbered files."""
    provenance = {}
    for n, ind in enumerate(picks, start=1):
        name = f"sample_snp_{n}.vcf"
        _write_atomic(samples_dir / name, ind.vcf)
        provenance[name] = {"kind": "1000genomes-heldout", "individual": ind.id,
                            "population": ind.population, "held_out_from": version}
        logger.info("Wrote %s: %s (%s), predicted %s at %.3f", samples_dir / name, ind.id,
                    ind.population, ind.predicted, ind.confidence)
    _write_atomic(samples_dir / "provenance.json", json.dumps(provenance, indent=2) + "\n")
    for path in sorted(samples_dir.iterdir()):
        match = _NUMBERED.fullmatch(path.name)
        if match and (match.group(2) == "result.json" or int(match.group(1)) > len(picks)):
            path.unlink()
            logger.info("Removed %s", path)


# ── Entry point ─────────────────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="08_extract_heldout_samples.py",
        description="Replace samples/ with real held-out test individuals of a model run.")
    parser.add_argument("--run-id", required=True, help="model run ID")
    parser.add_argument("--from-dir", type=Path, default=None,
                        help="read the run's bundle files and evaluation_report.json from here "
                             "instead of s3://$PHENO_S3_BUCKET/models/<run-id>/")
    parser.add_argument("--random-state", type=int, default=42,
                        help="split seed the run was trained with (default 42)")
    parser.add_argument("--samples", type=Path, default=Path("samples"),
                        help="samples directory to rewrite (default samples/)")
    return parser


# @spec UI-UI-089, UI-UI-090, UI-UI-091, UI-UI-101, UI-UI-104, UI-UI-105
def main(argv: list[str] | None = None) -> int:
    """Run the extraction.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        0 on success, 1 on any failure (after logging it; ``samples/`` unchanged).

    Raises:
        SystemExit: From argparse, when arguments are missing or invalid.
    """
    args = _parser().parse_args(argv)
    run_id = args.run_id
    version = f"models/{run_id}/"
    operation = "loading the artifact bundle"
    try:
        if args.from_dir is not None:
            logger.info("Held-out extraction for run %s from %s", run_id, args.from_dir)
            artifact = _load_bundle_from_dir(args.from_dir)
        else:
            bucket = os.environ.get("PHENO_S3_BUCKET")
            if not bucket:
                raise ExtractionError("PHENO_S3_BUCKET is not set and --from-dir was not given")
            logger.info("Held-out extraction for run %s from s3://%s/%s", run_id, bucket,
                        version)
            artifact = load_artifact(bucket, run_id)
        registry = artifact["feature_registry"]
        labels = [artifact["label_encoder"][i] for i in range(len(artifact["label_encoder"]))]
        stored = (artifact["evaluation_report"].get("test_set") or {}).get("confusion_matrix")
        if stored is None:
            raise ExtractionError("the run's evaluation_report.json has no test confusion matrix")

        operation = "reading the public 1000 Genomes sources"
        public = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        info = public.get_object(Bucket=PUBLIC_BUCKET, Key=SAMPLE_INFO_KEY)["Body"].read()
        population = _parse_metadata(info).population
        test_ids, genotypes = _read_test_genotypes(public, registry, population,
                                                   args.random_state)

        operation = "predicting the rebuilt test individuals"
        individuals = []
        for k, ind_id in enumerate(test_ids, start=1):
            ind = Individual(ind_id, population.get(ind_id, ""),
                             sample_vcf(ind_id, registry, genotypes[ind_id]))
            ind.result = predict(ind.vcf.encode(), artifact=artifact,
                                 model_artifact_version=version)
            individuals.append(ind)
            if k % 100 == 0:
                logger.info("Predicted %d of %d test individuals", k, len(test_ids))

        operation = "verifying test-split membership"
        verify_membership(individuals, labels, stored)
        logger.info("Verified: %d rebuilt test predictions reproduce the stored matrix",
                    len(individuals))

        operation = "selecting samples"
        pairs = evaluation_reporting.confused_pairs(np.asarray(stored), labels)
        picks = select(individuals, pairs)

        operation = "writing samples"
        write_samples(args.samples, picks, version)
    except Exception as exc:
        logger.error("Held-out extraction failed while %s for run %s: %s: %s",
                     operation, run_id, type(exc).__name__, exc)
        return 1
    logger.info("Done: run bin/06_precompute_samples.sh next, then commit samples/")
    return 0
