"""Tests for held-out sample extraction — UI-UI-089..101, 104, 105 (docs/specs/07_ui.md).

The fixture world is a tiny 1000 Genomes: five populations of ten individuals
each in a gzipped chromosome-15 VCF, a sample-info file, and a run's artifact
bundle over the five-variant registry from conftest. The rebuilt test split
comes from ``preprocessing._stratified_split`` itself, the function the spec
names, so the tests never restate the allocation rule.

Most tests replace ``heldout_samples.predict`` with a scripted fake that maps
each individual to class probabilities, so the selection rules can be checked
against hand-worked cases. One test runs the real ``predict()`` end to end on
a real (tiny) XGBoost model loaded from the bundle files.
"""
from __future__ import annotations

import builtins
import gzip
import io
import json
import logging
import subprocess
import sys
from pathlib import Path

import boto3
import numpy as np
import pytest
import xgboost as xgb
from botocore import UNSIGNED

from genomic_ancestry_pipeline import evaluation_reporting
from genomic_ancestry_pipeline.models import MarkerContribution, PredictionResult
from genomic_ancestry_pipeline.preprocessing import _stratified_split
from tests.conftest import VARIANTS_DEF

REPO = Path(__file__).resolve().parent.parent
WRAPPER = REPO / "bin" / "08_extract_heldout_samples.py"
RUN_ID = "20990101-abc123"
VERSION = f"models/{RUN_ID}/"
PROJECT_BUCKET = "project-bucket"
PUBLIC_BUCKET = "1000genomes"
VCF_KEY = ("release/20130502/"
           "ALL.chr15.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz")
INFO_KEY = "technical/working/20130606_sample_info/20130606_sample_info.txt"

LABELS = ["CHB", "CHS", "GBR", "TSI", "YRI"]  # label-encoder order (alphabetical)
SUPER = {"CHB": "EAS", "CHS": "EAS", "GBR": "EUR", "TSI": "EUR", "YRI": "AFR"}
# Ten individuals per population, interleaved in the VCF header.
INDIVIDUALS = {pop: [f"HG{100 + 10 * p + i:05d}" for i in range(10)]
               for p, pop in enumerate(LABELS)}
POPULATION_OF = {ind: pop for pop, inds in INDIVIDUALS.items() for ind in inds}
HEADER_ORDER = [INDIVIDUALS[pop][i] for i in range(10) for pop in LABELS]
# In the sample info but not in the VCF: must not enter the split.
NOT_SEQUENCED = {"HG09001": "CHB", "HG09002": "CHB", "HG09003": "YRI"}
REGISTRY_ROWS = [(v["pos"], v["ref"], v["alt"]) for v in VARIANTS_DEF]


def test_split(random_state: int = 42) -> dict[str, list[str]]:
    """The rebuilt test individuals per population, sorted by ID."""
    splits = _stratified_split(HEADER_ORDER, POPULATION_OF, 0.2, random_state)
    out = {pop: [] for pop in LABELS}
    for ind, part in splits.items():
        if part == "test":
            out[POPULATION_OF[ind]].append(ind)
    return {pop: sorted(inds) for pop, inds in out.items()}


test_split.__test__ = False  # a helper, not a test


def _genotype(ind: str, v: int) -> str:
    """A deterministic, varied genotype string (both phasings of a heterozygote occur)."""
    return ["0|0", "0|1", "1|0", "1|1"][(int(ind[2:]) + 3 * v) % 4]


# ── The fixture world ───────────────────────────────────────────────────────────


def _vcf_gz() -> bytes:
    lines = [
        "##fileformat=VCFv4.1",
        "##source=fixture",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(HEADER_ORDER),
    ]

    def row(pos, ref, alt, gts, rsid="."):
        return "\t".join(["15", str(pos), rsid, ref, alt, "100", "PASS", "AC=1", "GT", *gts])

    # Same position as the first registry variant but different alleles: a decoy.
    pos0, ref0, alt0 = REGISTRY_ROWS[0]
    lines.append(row(pos0, ref0, "T" if alt0 != "T" else "C",
                     ["1|1"] * len(HEADER_ORDER), "decoy"))
    for v, (pos, ref, alt) in enumerate(REGISTRY_ROWS):
        lines.append(row(pos, ref, alt, [_genotype(ind, v) for ind in HEADER_ORDER],
                         f"rs{v}"))
    lines.append(row(99999999, "A", "G", ["0|1"] * len(HEADER_ORDER)))  # not in registry
    lines.append(row(99999998, "A", "G,T", ["0|2"] * len(HEADER_ORDER)))  # multi-allelic
    return gzip.compress(("\n".join(lines) + "\n").encode())


def _sample_info() -> bytes:
    rows = ["Sample\tFamily ID\tPopulation\tPopulation Description\tGender"]
    for ind in sorted({**POPULATION_OF, **NOT_SEQUENCED}):
        pop = POPULATION_OF.get(ind) or NOT_SEQUENCED[ind]
        rows.append(f"{ind}\t{ind}\t{pop}\tdescription\tfemale")
    return ("\n".join(rows) + "\n").encode()


@pytest.fixture(scope="session")
def model_json(tmp_path_factory) -> bytes:
    """A real five-class XGBoost model over the five registry variants, as training saves it."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(50, len(VARIANTS_DEF))).astype(float)
    y = np.repeat(np.arange(len(LABELS)), 10)
    clf = xgb.XGBClassifier(n_estimators=2, max_depth=2, objective="multi:softprob")
    clf.fit(X, y)
    path = tmp_path_factory.mktemp("model") / "model.json"
    clf.save_model(str(path))
    return path.read_bytes()


def _cm(predicted: dict[str, str]) -> list[list[int]]:
    """Confusion matrix (rows true, columns predicted) in label-encoder order."""
    cm = [[0] * len(LABELS) for _ in LABELS]
    for ind, pred in predicted.items():
        cm[LABELS.index(POPULATION_OF[ind])][LABELS.index(pred)] += 1
    return cm


def _bundle(model_json: bytes, cm: list[list[int]]) -> dict[str, bytes]:
    registry = {"features": [
        {"column_index": i, "variant_id": f"{v['chrom']}_{v['pos']}_{v['ref']}_{v['alt']}",
         "chrom": v["chrom"], "pos": v["pos"], "ref": v["ref"], "alt": v["alt"], "maf": 0.25}
        for i, v in enumerate(VARIANTS_DEF)]}
    report = {
        "folds": [],
        "aggregate": {"f1_macro_mean": 0.5, "f1_macro_std": 0.1,
                      "confusion_matrix_mean": [[0.0] * 5 for _ in range(5)]},
        "test_set": {"f1_per_class": {str(i): 0.5 for i in range(5)}, "f1_macro": 0.5,
                     "confusion_matrix": cm},
    }
    return {
        "model.json": model_json,
        "feature_registry.json": json.dumps(registry).encode(),
        "imputation_medians.json": json.dumps(
            {f"{v['chrom']}_{v['pos']}_{v['ref']}_{v['alt']}": 1.0 for v in VARIANTS_DEF}
        ).encode(),
        "label_encoder.json": json.dumps({str(i): c for i, c in enumerate(LABELS)}).encode(),
        "evaluation_report.json": json.dumps(report).encode(),
    }


class _FakeS3:
    """One boto3 S3 client; records every request with whether the client was unsigned."""

    def __init__(self, objects: dict, log: list, unsigned: bool):
        self.objects, self.log, self.unsigned = objects, log, unsigned

    def _get(self, bucket: str, key: str) -> bytes:
        self.log.append({"bucket": bucket, "key": key, "unsigned": self.unsigned})
        return self.objects[(bucket, key)]

    def get_object(self, Bucket, Key, **kwargs):  # noqa: N803 — boto3 kwarg names
        return {"Body": io.BytesIO(self._get(Bucket, Key))}

    def download_file(self, Bucket, Key, Filename, **kwargs):  # noqa: N803
        Path(Filename).write_bytes(self._get(Bucket, Key))

    def download_fileobj(self, Bucket, Key, Fileobj, **kwargs):  # noqa: N803
        Fileobj.write(self._get(Bucket, Key))


class World:
    """Inputs on fake S3 and on disk, a samples directory, and the extraction entry point."""

    def __init__(self, tmp_path: Path, monkeypatch, model_json: bytes, predicted: dict,
                 cm: list[list[int]] | None = None):
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.bundle = _bundle(model_json, cm if cm is not None else _cm(predicted))
        self.bundle_dir = tmp_path / "bundle"
        self.bundle_dir.mkdir()
        for name, data in self.bundle.items():
            (self.bundle_dir / name).write_bytes(data)
        self.samples = tmp_path / "samples"
        self.samples.mkdir()
        upload = (REPO / "samples" / "sample_snp_upload.vcf").read_bytes()
        (self.samples / "sample_snp_upload.vcf").write_bytes(upload)
        (self.samples / "README.md").write_text("samples readme\n")
        for n in (1, 2, 3, 4):
            (self.samples / f"sample_snp_{n}.vcf").write_text(f"old sample {n}\n")
            (self.samples / f"sample_snp_{n}.result.json").write_text("{}")
        (self.samples / "provenance.json").write_text(json.dumps(
            {f"sample_snp_{n}.vcf": {"kind": "synthetic"} for n in (1, 2, 3, 4)}))

        objects = {(PUBLIC_BUCKET, VCF_KEY): _vcf_gz(), (PUBLIC_BUCKET, INFO_KEY): _sample_info()}
        objects.update({(PROJECT_BUCKET, f"models/{RUN_ID}/{k}"): v
                        for k, v in self.bundle.items()})
        self.requests: list[dict] = []

        def _client(service, *args, config=None, **kwargs):
            assert service == "s3"
            unsigned = config is not None and config.signature_version is UNSIGNED
            return _FakeS3(objects, self.requests, unsigned)

        monkeypatch.setattr(boto3, "client", _client)
        monkeypatch.setenv("PHENO_S3_BUCKET", PROJECT_BUCKET)

    def run(self, *extra: str, from_dir: bool = True) -> int:
        from genomic_ancestry_pipeline import heldout_samples
        args = ["--run-id", RUN_ID, "--samples", str(self.samples), *extra]
        if from_dir:
            args += ["--from-dir", str(self.bundle_dir)]
        return heldout_samples.main(args)

    def snapshot(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(self.samples.iterdir())}

    def provenance(self) -> dict:
        return json.loads((self.samples / "provenance.json").read_text())

    def chosen(self) -> list[str]:
        """The individual in each written sample, in sample order."""
        prov = self.provenance()
        return [prov[f"sample_snp_{n}.vcf"]["individual"] for n in range(1, len(prov) + 1)]


# ── Scripted predictions ────────────────────────────────────────────────────────


def _probs(**p: float) -> dict[str, float]:
    return {code: p.get(code, 0.0) for code in LABELS}


def _parse_vcf(vcf: bytes) -> tuple[str, dict[tuple[int, str, str], str]]:
    sample, rows = None, {}
    for line in vcf.decode().splitlines():
        if line.startswith("#CHROM"):
            cols = line.split("\t")
            assert len(cols) == 10, "predict() must get a single-sample VCF"
            sample = cols[9]
        elif line and not line.startswith("#"):
            f = line.split("\t")
            rows[(int(f[1]), f[3], f[4])] = f[9]
    return sample, rows


class ScriptedPredict:
    """Stands in for ``prediction.predict``: probabilities come from a per-individual script."""

    def __init__(self, script: dict[str, dict[str, float]]):
        self.script = script
        self.calls: list[dict] = []

    def __call__(self, vcf_bytes, *args, artifact=None, model_artifact_version=None, **kwargs):
        sample, rows = _parse_vcf(vcf_bytes)
        self.calls.append({"sample": sample, "rows": rows, "artifact": artifact,
                           "version": model_artifact_version})
        probs = self.script.get(sample, _probs(YRI=0.9, CHB=0.1))
        top = max(probs, key=lambda c: (probs[c], -LABELS.index(c)))
        return PredictionResult(
            sample_id=sample, predicted_phenotype=top, confidence_score=probs[top],
            class_probabilities=probs,
            top_markers=[MarkerContribution(variant_id="15_1_A_G", chrom="15", pos=1, ref="A",
                                            alt="G", shap_contribution=0.1, rank=1)],
            model_artifact_version=model_artifact_version,
            variants_observed=len(VARIANTS_DEF), variants_total=len(VARIANTS_DEF),
            variant_coverage=1.0)


def _predicted(script: dict[str, dict[str, float]]) -> dict[str, str]:
    return {ind: max(p, key=lambda c: (p[c], -LABELS.index(c))) for ind, p in script.items()}


T = test_split()
# Worked scenario over the 10 rebuilt test individuals (two per population, a < b by ID):
#   correct, confidence ≥ 0.50: CHB_a .50, CHS_a .52, GBR_a .70, TSI_a .80, YRI_a .90
#     → median .70 → pick 1 = GBR_a
#   close calls (true pop in top two, same super-pop, gap ≤ .10, a confused pair):
#     CHS_a (CHS .52 / CHB .45, gap .07), TSI_b (GBR .48 / TSI .45, gap .03),
#     CHB_b (CHS .46 / CHB .44, gap .02); GBR_b's gap is .15 → pick 2 = CHB_b
#   wrong within the super-pop: GBR_b .55, TSI_b .48, CHB_b .46 → median .48
#     → pick 3 = TSI_b
SCRIPT = {
    T["CHB"][0]: _probs(CHB=0.50, CHS=0.30, YRI=0.20),
    T["CHB"][1]: _probs(CHS=0.46, CHB=0.44, YRI=0.10),
    T["CHS"][0]: _probs(CHS=0.52, CHB=0.45, YRI=0.03),
    T["CHS"][1]: _probs(YRI=0.55, CHS=0.40, CHB=0.05),
    T["GBR"][0]: _probs(GBR=0.70, TSI=0.20, YRI=0.10),
    T["GBR"][1]: _probs(TSI=0.55, GBR=0.40, YRI=0.05),
    T["TSI"][0]: _probs(TSI=0.80, GBR=0.15, YRI=0.05),
    T["TSI"][1]: _probs(GBR=0.48, TSI=0.45, YRI=0.07),
    T["YRI"][0]: _probs(YRI=0.90, CHB=0.10),
    T["YRI"][1]: _probs(CHB=0.40, YRI=0.35, GBR=0.25),
}
EXPECTED = [T["GBR"][0], T["CHB"][1], T["TSI"][1]]


@pytest.fixture
def world_for(tmp_path, monkeypatch, model_json):
    """Build a world from a script; installs the scripted predict and returns (world, fake)."""
    from genomic_ancestry_pipeline import heldout_samples

    def _make(script: dict = SCRIPT, cm=None, random_state: int = 42):
        fake = ScriptedPredict(script)
        monkeypatch.setattr(heldout_samples, "predict", fake)
        full = {ind: _predicted(script).get(ind, "YRI")
                for pop in LABELS for ind in test_split(random_state)[pop]}
        return World(tmp_path, monkeypatch, model_json, full, cm), fake
    return _make


# ── Inputs ──────────────────────────────────────────────────────────────────────


# @spec UI-UI-089
def test_public_sources_are_read_unsigned(world_for):
    world, _ = world_for()
    assert world.run() == 0
    public = [r for r in world.requests if r["bucket"] == PUBLIC_BUCKET]
    assert {r["key"] for r in public} == {VCF_KEY, INFO_KEY}
    assert all(r["unsigned"] for r in public)


# @spec UI-UI-090
def test_split_is_rebuilt_from_vcf_header_individuals(world_for):
    # Sample-info individuals missing from the VCF would change the split if included;
    # verification then fails, so success shows only header individuals were split.
    world, fake = world_for()
    assert world.run() == 0
    expected_test = {ind for inds in T.values() for ind in inds}
    assert {c["sample"] for c in fake.calls} == expected_test
    assert not expected_test & set(NOT_SEQUENCED)


# @spec UI-UI-090, UI-UI-092
def test_random_state_flag_selects_the_split(world_for):
    t7 = test_split(7)
    assert t7 != T, "fixture needs seeds 42 and 7 to give different test individuals"
    world, fake = world_for(script={ind: _probs(**{POPULATION_OF[ind]: 0.9, "YRI": 0.1})
                                    for inds in t7.values() for ind in inds},
                            random_state=7)
    before = world.snapshot()
    assert world.run() != 0          # default seed 42 does not reproduce seed 7's matrix
    assert world.snapshot() == before
    fake.calls.clear()
    world.run("--random-state", "7")
    assert {c["sample"] for c in fake.calls} == {i for inds in t7.values() for i in inds}


# @spec UI-UI-105
def test_from_dir_makes_no_project_bucket_request(world_for):
    world, fake = world_for()
    assert world.run() == 0
    assert not [r for r in world.requests if r["bucket"] == PROJECT_BUCKET]
    labels = fake.calls[0]["artifact"]["label_encoder"]
    assert [labels[i] for i in range(len(LABELS))] == LABELS


# @spec UI-UI-105
def test_bundle_read_from_project_bucket_without_from_dir(world_for):
    world, fake = world_for()
    assert world.run(from_dir=False) == 0
    keys = {r["key"] for r in world.requests if r["bucket"] == PROJECT_BUCKET}
    assert {f"models/{RUN_ID}/{name}" for name in
            ("model.json", "feature_registry.json", "imputation_medians.json",
             "label_encoder.json", "evaluation_report.json")} <= keys
    assert world.chosen() == EXPECTED


# @spec UI-UI-091
def test_predict_runs_on_every_test_individual_with_all_registry_genotypes(world_for):
    world, fake = world_for()
    assert world.run() == 0
    assert len(fake.calls) == sum(len(v) for v in T.values())
    for call in fake.calls:
        assert call["version"] == VERSION
        assert isinstance(call["artifact"]["booster"], xgb.Booster)
        expected = {row: _genotype(call["sample"], v) for v, row in enumerate(REGISTRY_ROWS)}
        assert call["rows"] == expected, call["sample"]


# ── Verification ────────────────────────────────────────────────────────────────


# @spec UI-UI-092
def test_matrix_mismatch_fails_naming_cell_count_and_changes_nothing(world_for, caplog):
    cm = _cm({ind: _predicted(SCRIPT)[ind] for ind in SCRIPT})
    cm[0][0] -= 1  # one CHB test individual moved from "CHB" to "CHS": two cells differ
    cm[0][1] += 1
    world, _ = world_for(cm=cm)
    before = world.snapshot()
    with caplog.at_level(logging.ERROR):
        assert world.run() != 0
    assert world.snapshot() == before
    errors = " ".join(r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
    assert "2" in errors and "cell" in errors


# ── Selection ───────────────────────────────────────────────────────────────────


# @spec UI-UI-093, UI-UI-094, UI-UI-095
def test_worked_scenario_selects_typical_close_call_and_within_super_population_error(
        world_for):
    world, _ = world_for()
    assert world.run() == 0
    assert world.chosen() == EXPECTED


# @spec UI-UI-104
def test_confused_pairs_come_from_the_stored_report_via_evaluation_reporting(
        world_for, monkeypatch):
    calls = []
    real = evaluation_reporting.confused_pairs

    def _spy(cm, labels, *args, **kwargs):
        calls.append((np.asarray(cm).tolist(), list(labels)))
        return real(cm, labels, *args, **kwargs)
    monkeypatch.setattr(evaluation_reporting, "confused_pairs", _spy)

    real_open, real_io_open = builtins.open, io.open

    def _guarded(opener):
        def _open(file, *args, **kwargs):
            if str(file).replace("\\", "/").endswith("reports/evaluation/evaluation.json"):
                raise AssertionError("read the committed evaluation.json")
            return opener(file, *args, **kwargs)
        return _open
    monkeypatch.setattr(builtins, "open", _guarded(real_open))
    monkeypatch.setattr(io, "open", _guarded(real_io_open))

    world, _ = world_for()
    assert world.run() == 0
    stored = json.loads(world.bundle["evaluation_report.json"])["test_set"]["confusion_matrix"]
    assert calls == [(stored, LABELS)]


# @spec UI-UI-094
def test_close_call_requires_a_confused_pair(world_for):
    # Remove every CHB/CHS confusion: CHB_b becomes correct (CHB .46 / CHS .44), so the
    # CHB-CHS pair has a zero total and CHS_a no longer qualifies either; TSI_b wins.
    script = {**SCRIPT, T["CHB"][1]: _probs(CHB=0.46, CHS=0.44, YRI=0.10)}
    world, _ = world_for(script=script)
    assert world.run() == 0
    assert world.chosen()[1] == T["TSI"][1]


# @spec UI-UI-094
def test_close_call_requires_true_population_in_top_two(world_for):
    # YRI_b's top two become CHB .47 / CHS .46: same super-population, a confused pair, and
    # the smallest gap (.01) of all — but its true population, YRI, is third. CHB_b stays.
    script = {**SCRIPT, T["YRI"][1]: _probs(CHB=0.47, CHS=0.46, YRI=0.07)}
    world, _ = world_for(script=script)
    assert world.run() == 0
    assert world.chosen()[1] == T["CHB"][1]


# @spec UI-UI-096
def test_ties_broken_by_individual_id(world_for):
    # Exactly representable probabilities so the gaps are exactly equal.
    script = {**SCRIPT,
              T["CHB"][1]: _probs(CHS=0.5, CHB=0.4375, YRI=0.0625),   # gap .0625
              T["TSI"][1]: _probs(GBR=0.5, TSI=0.4375, YRI=0.0625)}   # gap .0625
    world, _ = world_for(script=script)
    assert world.run() == 0
    assert world.chosen()[1] == min(T["CHB"][1], T["TSI"][1])


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        # Middle pair: CHS_b .6875 (lower value, lower ID) and GBR_a .70 → CHS_b.
        # Using the upper middle value alone would pick GBR_a.
        pytest.param({T["CHS"][1]: _probs(CHS=0.6875, YRI=0.3125)}, T["CHS"][1],
                     id="lower-value-wins-by-id"),
        # Middle pair: TSI_a .6875 (lower value, higher ID) and GBR_a .70 → GBR_a.
        # Using the lower middle value alone would pick TSI_a.
        pytest.param({T["TSI"][0]: _probs(TSI=0.6875, GBR=0.3125),
                      T["CHS"][1]: _probs(CHS=0.80, YRI=0.20)}, T["GBR"][0],
                     id="upper-value-wins-by-id"),
    ],
)
# @spec UI-UI-093, UI-UI-096
def test_even_group_median_is_mean_of_middle_two(world_for, override, expected):
    # Six correct predictions at ≥ .50: the two middle ones are equidistant from their mean,
    # so the individual-ID tie-break decides.
    world, _ = world_for(script={**SCRIPT, **override})
    assert world.run() == 0
    assert world.chosen()[0] == expected


# @spec UI-UI-096
def test_individual_already_chosen_is_skipped_for_next_best(world_for):
    # CHS_a becomes both pick 1 (median of the correct group) and the smallest-gap close
    # call (.015625), so pick 2 must skip it.
    script = {**SCRIPT,
              T["CHS"][0]: _probs(CHS=0.5078125, CHB=0.4921875),  # gap .015625, correct
              T["GBR"][0]: _probs(GBR=0.505, TSI=0.3, YRI=0.195),
              T["TSI"][0]: _probs(TSI=0.51, GBR=0.3, YRI=0.19)}
    # Correct ≥ .50: CHB_a .50, GBR_a .505, CHS_a .5078125, TSI_a .51, YRI_a .90
    # → median .5078125 → pick 1 = CHS_a, which is also the smallest-gap close call.
    world, _ = world_for(script=script)
    assert world.run() == 0
    chosen = world.chosen()
    assert chosen[0] == T["CHS"][0]
    assert chosen[1] == T["CHB"][1]  # next-best close call (gap .02)
    assert len(set(chosen)) == len(chosen)


# @spec UI-UI-095
def test_third_sample_omitted_when_its_only_candidate_is_already_chosen(world_for):
    # GBR_b and TSI_b become correct; the only within-super-population error left is
    # CHB_b, already pick 2 → two samples.
    script = {**SCRIPT,
              T["GBR"][1]: _probs(GBR=0.55, TSI=0.40, YRI=0.05),
              T["TSI"][1]: _probs(TSI=0.48, GBR=0.45, YRI=0.07)}
    world, _ = world_for(script=script)
    assert world.run() == 0
    assert world.chosen()[1] == T["CHB"][1]
    assert len(world.chosen()) == 2
    assert not (world.samples / "sample_snp_3.vcf").exists()


def _below_half(pop: str) -> dict[str, float]:
    """Still predicted as ``pop``, but with confidence under 0.50."""
    others = [c for c in LABELS if c != pop]
    return _probs(**{pop: 0.49, others[0]: 0.26, others[1]: 0.25})


@pytest.mark.parametrize(
    ("override", "token"),
    [
        pytest.param({ind: _below_half(POPULATION_OF[ind]) for ind in SCRIPT
                      if _predicted(SCRIPT)[ind] == POPULATION_OF[ind]},
                     "typical", id="no-pick-1"),
        pytest.param({T["CHB"][1]: _probs(CHB=0.46, CHS=0.44, YRI=0.10),
                      T["CHS"][0]: _probs(CHS=0.70, CHB=0.25, YRI=0.05),
                      T["TSI"][1]: _probs(GBR=0.60, TSI=0.35, YRI=0.05)},
                     "close call", id="no-pick-2"),
    ],
)
# @spec UI-UI-097, UI-UI-101
def test_missing_required_pick_fails_naming_rule_and_changes_nothing(
        world_for, caplog, override, token):
    world, _ = world_for(script={**SCRIPT, **override})
    before = world.snapshot()
    with caplog.at_level(logging.ERROR):
        assert world.run() != 0
    assert world.snapshot() == before
    errors = " ".join(r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
    assert token in errors.lower()


# ── Writing samples ─────────────────────────────────────────────────────────────


# @spec UI-UI-098
def test_sample_vcf_format(world_for):
    world, _ = world_for()
    assert world.run() == 0
    ind = EXPECTED[0]
    lines = (world.samples / "sample_snp_1.vcf").read_text().splitlines()
    assert lines[0] == "##fileformat=VCFv4.2"
    assert "##reference=GRCh37" in lines
    chrom = [ln for ln in lines if ln.startswith("#CHROM")]
    assert chrom == ["#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + ind]
    body = lines[lines.index(chrom[0]) + 1:]
    assert body == [
        f"15\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\tGT\t{_genotype(ind, v)}"
        for v, (pos, ref, alt) in enumerate(REGISTRY_ROWS)
    ]


# @spec UI-UI-098
def test_written_samples_are_numbered_in_selection_order(world_for):
    world, _ = world_for()
    assert world.run() == 0
    for n, ind in enumerate(EXPECTED, start=1):
        text = (world.samples / f"sample_snp_{n}.vcf").read_text()
        assert f"FORMAT\t{ind}\n" in text


# @spec UI-UI-099
def test_provenance_rewritten_for_written_samples(world_for):
    world, _ = world_for()
    assert world.run() == 0
    assert world.provenance() == {
        f"sample_snp_{n}.vcf": {"kind": "1000genomes-heldout", "individual": ind,
                                "population": POPULATION_OF[ind], "held_out_from": VERSION}
        for n, ind in enumerate(EXPECTED, start=1)
    }


# @spec UI-UI-100
def test_old_results_and_extra_samples_removed_upload_kept(world_for):
    world, _ = world_for()
    upload = (world.samples / "sample_snp_upload.vcf").read_bytes()
    assert world.run() == 0
    names = sorted(p.name for p in world.samples.iterdir())
    assert names == ["README.md", "provenance.json", "sample_snp_1.vcf", "sample_snp_2.vcf",
                     "sample_snp_3.vcf", "sample_snp_upload.vcf"]
    assert (world.samples / "sample_snp_upload.vcf").read_bytes() == upload
    assert (world.samples / "README.md").read_text() == "samples readme\n"


# @spec UI-UI-101
def test_unreadable_public_source_changes_nothing(world_for, monkeypatch):
    world, _ = world_for()
    before = world.snapshot()
    original = boto3.client

    def _broken(service, *args, config=None, **kwargs):
        client = original(service, *args, config=config, **kwargs)
        if config is not None:  # the public-bucket client
            client.objects = {k: (v[:100] if k[1] == VCF_KEY else v)
                              for k, v in client.objects.items()}
        return client
    monkeypatch.setattr(boto3, "client", _broken)
    assert world.run() != 0
    assert world.snapshot() == before


# ── End to end with the real predict() ─────────────────────────────────────────


def _uniform_booster_predict(proba: list[float]):
    contribs = np.zeros((1, len(VARIANTS_DEF) + 1))
    contribs[0, :len(VARIANTS_DEF)] = [0.3, 0.2, 0.1, 0.05, 0.02]

    def _predict(self, data, *args, pred_contribs=False, **kwargs):
        return contribs if pred_contribs else np.array([proba])
    return _predict


# @spec UI-UI-091, UI-UI-093, UI-UI-094, UI-UI-095, UI-UI-098
def test_end_to_end_with_real_predict(tmp_path, monkeypatch, model_json):
    # Every individual gets CHB .52 / CHS .44: all predicted CHB. Pick 1 is the lower-ID
    # CHB test individual; pick 2 the lower-ID of the rest whose true population is CHB or
    # CHS; pick 3 the lowest-ID CHS individual not yet chosen.
    monkeypatch.setattr(xgb.Booster, "predict",
                        _uniform_booster_predict([0.52, 0.44, 0.02, 0.01, 0.01]))
    predicted = {ind: "CHB" for inds in T.values() for ind in inds}
    world = World(tmp_path, monkeypatch, model_json, predicted)
    assert world.run() == 0
    eas = sorted(T["CHB"] + T["CHS"])
    pick1 = T["CHB"][0]
    pick2 = next(i for i in eas if i != pick1)
    pick3 = next(i for i in T["CHS"] if i not in (pick1, pick2))
    assert world.chosen() == [pick1, pick2, pick3]


# ── Command line ────────────────────────────────────────────────────────────────


def test_command_line_wrapper_requires_run_id():
    proc = subprocess.run([sys.executable, str(WRAPPER)], capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode != 0
    assert "--run-id" in proc.stderr
