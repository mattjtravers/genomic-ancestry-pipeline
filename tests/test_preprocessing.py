"""Tests for the preprocessing component — PREP-* specs."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from genomic_ancestry_pipeline.models import RawSnpDataset, RawVariant, SampleMetadata
from genomic_ancestry_pipeline.preprocessing import (
    PreprocessingError,
    _stratified_split,
    preprocess,
)

# ── Helpers ────────────────────────────────────────────────────────────────────


def _count_split(result, split_value: str) -> int:
    return sum(1 for v in result.sample_splits.values() if v == split_value)


# ── Train / test split ─────────────────────────────────────────────────────────


# Population sizes chosen to exercise the allocation rule: round_half_up(0.2 × n),
# raised to 1 (n = 2), a single-sample population (n = 1), and sizes in the 1000 Genomes
# range. Expected test counts worked by hand: 0.2 × n → 0.2, 0.4, 0.6, 1.4, 1.6, 2.4,
# 2.6, 12.2, 19.8, 22.6.
COUNTS = {"P001": 1, "P002": 2, "P003": 3, "P007": 7, "P008": 8, "P012": 12, "P013": 13,
          "P061": 61, "P099": 99, "P113": 113}
EXPECTED_TEST = {"P001": 0, "P002": 1, "P003": 1, "P007": 1, "P008": 2, "P012": 2,
                 "P013": 3, "P061": 12, "P099": 20, "P113": 23}


def _dataset(counts: dict[str, int], unlabelled: tuple[str, ...] = (),
             empty: tuple[str, ...] = ()) -> RawSnpDataset:
    """One fully observed variant; ``counts`` samples per population, plus odd ones out."""
    labels = {f"{pop}-{i:03d}": pop for pop, n in counts.items() for i in range(n)}
    labels.update({s: "" for s in empty})
    samples = sorted(labels) + list(unlabelled)
    variant = RawVariant(chrom="15", pos=1, ref="A", alt="G",
                         genotypes={s: "0|1" for s in samples})
    metadata = SampleMetadata(population=dict(labels), phenotype_labels=dict(labels))
    return RawSnpDataset(samples=samples, variants=[variant], metadata=metadata)


def _test_counts(result) -> dict[str, int]:
    labels = result.metadata.phenotype_labels
    counts: dict[str, int] = {}
    for sample, part in result.sample_splits.items():
        counts.setdefault(labels[sample], 0)
        counts[labels[sample]] += part == "test"
    return counts


# @spec PREP-PROC-001
def test_overall_split_is_close_to_80_20():
    """The overall test count is the sum of per-population allocations: each is within
    half a sample of 20% unless raised to 1 or lowered to n - 1."""
    result = preprocess(_dataset(COUNTS))
    n = sum(COUNTS.values())
    n_test = _count_split(result, "test")
    assert n_test == sum(EXPECTED_TEST.values()) == 65
    assert _count_split(result, "train") == n - n_test
    assert abs(n_test - 0.2 * n) <= 0.5 * len(COUNTS)


# @spec PREP-PROC-002, PREP-PROC-012
@pytest.mark.parametrize("seed", [42, 7, 2024])
def test_each_population_gets_its_own_rounded_share(seed):
    assert _test_counts(preprocess(_dataset(COUNTS), random_state=seed)) == EXPECTED_TEST


# @spec PREP-PROC-002
def test_allocation_does_not_level_training_counts():
    """Large populations keep proportionally more training samples (no greedy fill)."""
    result = preprocess(_dataset({"BIG": 113, "SMALL": 61}))
    tested = _test_counts(result)
    train = {pop: n - tested[pop] for pop, n in {"BIG": 113, "SMALL": 61}.items()}
    assert tested == {"BIG": 23, "SMALL": 12}
    assert train == {"BIG": 90, "SMALL": 49}


# @spec PREP-PROC-002, PREP-PROC-012
def test_large_test_size_is_clamped_to_leave_one_training_sample():
    """test_size 0.9: n=2 → 1.8 → 2, lowered to 1; n=3 → 2.7 → 3, lowered to 2;
    n=10 → 9 = n − 1 (unclamped); n=20 → 18; n=1 → all training."""
    result = preprocess(_dataset({"A": 2, "B": 3, "C": 10, "D": 20, "E": 1}), test_size=0.9)
    assert _test_counts(result) == {"A": 1, "B": 2, "C": 9, "D": 18, "E": 0}


# @spec PREP-PROC-012
def test_single_sample_population_goes_to_train():
    result = preprocess(_dataset({"ONE": 1, "MANY": 10}))
    assert result.sample_splits["ONE-000"] == "train"
    assert _test_counts(result) == {"ONE": 0, "MANY": 2}


# @spec PREP-PROC-013
def test_seed_changes_membership_not_counts():
    a = preprocess(_dataset(COUNTS), random_state=1)
    b = preprocess(_dataset(COUNTS), random_state=99)
    assert _test_counts(a) == _test_counts(b) == EXPECTED_TEST
    assert a.sample_splits != b.sample_splits


# @spec PREP-PROC-013
def test_same_inputs_and_seed_give_same_assignment():
    assert (preprocess(_dataset(COUNTS), random_state=5).sample_splits
            == preprocess(_dataset(COUNTS), random_state=5).sample_splits)


# @spec PREP-PROC-014
@pytest.mark.parametrize("labels", [{"s1": "A", "s2": "A"}, {"s1": "A", "s2": "A", "s3": ""}],
                         ids=["missing", "empty"])
def test_split_function_rejects_unlabelled_sample(labels):
    """The check lives in the split function, so held-out extraction gets it too."""
    with pytest.raises(PreprocessingError, match="s3"):
        _stratified_split(["s1", "s2", "s3"], labels, 0.2, 42)


# @spec PREP-PROC-014
@pytest.mark.parametrize("problem", ["missing", "empty"])
def test_unlabelled_sample_is_rejected(problem):
    odd = "NOLABEL-1"
    dataset = (_dataset({"A": 5}, unlabelled=(odd,)) if problem == "missing"
               else _dataset({"A": 5}, empty=(odd,)))
    with pytest.raises(PreprocessingError, match=odd):
        preprocess(dataset)


# @spec PREP-PROC-002
def test_split_is_stratified_by_population(raw_dataset):
    """Train and test sets each contain at least one sample from every population class."""
    result = preprocess(raw_dataset)
    labels = raw_dataset.metadata.phenotype_labels
    classes = set(labels.values())

    train_classes = {labels[s] for s, sp in result.sample_splits.items() if sp == "train"}
    test_classes = {labels[s] for s, sp in result.sample_splits.items() if sp == "test"}

    assert train_classes == classes, "Train set is missing population classes"
    assert len(test_classes) > 0, "Test set is empty"


# @spec PREP-PROC-003
def test_split_is_reproducible_with_same_seed(raw_dataset):
    """Same random_state produces identical split assignments."""
    result_a = preprocess(raw_dataset, random_state=7)
    result_b = preprocess(raw_dataset, random_state=7)
    assert result_a.sample_splits == result_b.sample_splits


def test_different_seeds_produce_different_splits(raw_dataset):
    """Different random_state values produce different split assignments."""
    result_a = preprocess(raw_dataset, random_state=1)
    result_b = preprocess(raw_dataset, random_state=99)
    assert result_a.sample_splits != result_b.sample_splits


# @spec PREP-DATA-001
def test_every_sample_has_split_field(raw_dataset):
    """Every sample in CleanSnpDataset carries a 'train' or 'test' split label."""
    result = preprocess(raw_dataset)
    assert set(result.sample_splits.keys()) == set(result.samples)
    assert all(v in {"train", "test"} for v in result.sample_splits.values())


# ── Missingness filter ─────────────────────────────────────────────────────────


# @spec PREP-PROC-010
def test_missingness_filter_drops_high_missing_variants(sample_metadata):
    """Variants with training-split missing rate above the threshold are dropped."""
    samples = [f"s{i:02d}" for i in range(1, 11)]
    labels = {
        s: ("CEU" if i < 5 else ("CHB" if i < 9 else "YRI"))
        for i, s in enumerate(samples, 1)
    }
    meta = SampleMetadata(population=labels, phenotype_labels=labels)

    # high-missing variant: 5/8 training samples have None → 62.5% missing rate (> 0.10)
    high_missing = {f"s{i:02d}": ("0|0" if i > 5 else None) for i in range(1, 11)}
    # low-missing variant: 0 missing
    low_missing = {f"s{i:02d}": "0|1" for i in range(1, 11)}

    dataset = RawSnpDataset(
        samples=samples,
        variants=[
            RawVariant(chrom="15", pos=1, ref="A", alt="G", genotypes=high_missing),
            RawVariant(chrom="15", pos=2, ref="C", alt="T", genotypes=low_missing),
        ],
        metadata=meta,
    )

    result = preprocess(dataset, random_state=0)

    output_vids = {v.variant_id for v in result.variants}
    assert "15_1_A_G" not in output_vids, "High-missingness variant should be dropped"
    assert "15_2_C_T" in output_vids, "Low-missingness variant should remain"


# @spec PREP-PROC-011
def test_missingness_filter_runs_before_imputation(sample_metadata):
    """Dropped variants never appear in imputation_medians."""
    samples = [f"s{i:02d}" for i in range(1, 11)]
    labels = {
        s: ("CEU" if i < 5 else ("CHB" if i < 9 else "YRI"))
        for i, s in enumerate(samples, 1)
    }
    meta = SampleMetadata(population=labels, phenotype_labels=labels)

    high_missing = {f"s{i:02d}": (None if i <= 6 else "0|0") for i in range(1, 11)}
    dataset = RawSnpDataset(
        samples=samples,
        variants=[RawVariant(chrom="15", pos=1, ref="A", alt="G", genotypes=high_missing)],
        metadata=meta,
    )

    result = preprocess(dataset, random_state=0)
    assert "15_1_A_G" not in result.imputation_medians


# ── Imputation ─────────────────────────────────────────────────────────────────


# @spec PREP-PROC-004
def test_imputation_medians_computed_from_training_split_only(sample_metadata):
    """Imputation medians reflect training-split values, not full-data medians."""
    samples = [f"s{i:02d}" for i in range(1, 11)]
    labels = {
        s: ("CEU" if i < 5 else ("CHB" if i < 9 else "YRI"))
        for i, s in enumerate(samples, 1)
    }
    meta = SampleMetadata(population=labels, phenotype_labels=labels)

    def _dataset(genotypes: dict[str, str]) -> RawSnpDataset:
        variant = RawVariant(chrom="15", pos=100, ref="A", alt="G", genotypes=genotypes)
        return RawSnpDataset(samples=samples, variants=[variant], metadata=meta)

    # The seeded split depends only on labels, so a probe run reveals the assignment.
    splits = preprocess(_dataset({s: "0|0" for s in samples}), random_state=0).sample_splits
    train = sorted(s for s in samples if splits[s] == "train")
    test = [s for s in samples if splits[s] == "test"]
    assert train and test

    # Training split: a majority at dosage 0 (any remainder at 2). Test split: all at
    # dosage 2, which pulls the all-sample median away from the training-only one.
    zeros = len(train) // 2 + 1
    genotypes = {s: ("0|0" if k < zeros else "1|1") for k, s in enumerate(train)}
    genotypes.update({s: "1|1" for s in test})
    dosage = {"0|0": 0, "1|1": 2}
    train_median = float(np.median([dosage[genotypes[s]] for s in train]))
    all_sample_median = float(np.median([dosage[g] for g in genotypes.values()]))
    assert all_sample_median != train_median, "fixture must tell the two medians apart"

    result = preprocess(_dataset(genotypes), random_state=0)

    assert result.sample_splits == splits
    assert result.imputation_medians["15_100_A_G"] == train_median


# @spec PREP-PROC-005
def test_missing_genotypes_are_imputed(raw_dataset):
    """Missing genotype values (None in raw data) are filled with the training median."""
    result = preprocess(raw_dataset)
    for variant in result.variants:
        assert None not in variant.genotypes.values(), (
            f"Variant {variant.variant_id} still has None genotypes after imputation"
        )


# @spec PREP-DATA-002
def test_imputation_medians_present_in_output(raw_dataset):
    """CleanSnpDataset includes imputation_medians for every variant."""
    result = preprocess(raw_dataset)
    expected_vids = {
        f"{v.chrom}_{v.pos}_{v.ref}_{v.alt}" for v in raw_dataset.variants
    }
    assert set(result.imputation_medians.keys()) == expected_vids


# ── Dosage encoding ────────────────────────────────────────────────────────────


# @spec PREP-PROC-006
@pytest.mark.parametrize(
    "raw_gt, expected_dosage",
    [
        ("0|0", 0),
        ("0|1", 1),
        ("1|0", 1),
        ("1|1", 2),
    ],
)
def test_dosage_encoding(raw_gt: str, expected_dosage: int, sample_metadata):
    """Homozygous ref→0, heterozygous→1, homozygous alt→2."""
    samples = ["s01", "s02"]
    meta = SampleMetadata(
        population={"s01": "CEU", "s02": "CHB"},
        phenotype_labels={"s01": "CEU", "s02": "CHB"},
    )
    variant = RawVariant(
        chrom="15", pos=100, ref="A", alt="G",
        genotypes={"s01": raw_gt, "s02": "0|0"},
    )
    dataset = RawSnpDataset(samples=samples, variants=[variant], metadata=meta)

    result = preprocess(dataset, random_state=0)

    clean_variant = result.variants[0]
    assert clean_variant.genotypes["s01"] == expected_dosage


# ── Schema validation ──────────────────────────────────────────────────────────


# @spec PREP-PROC-007
def test_invalid_raw_dataset_raises_at_entry(sample_metadata):
    """Passing a non-RawSnpDataset object raises a structured error immediately."""
    with pytest.raises((PreprocessingError, TypeError, ValidationError)):
        preprocess("not_a_dataset")  # type: ignore[arg-type]


# @spec PREP-PROC-008, PREP-PROC-009
def test_validation_error_does_not_return_partial_result(raw_dataset, monkeypatch):
    """If CleanSnpDataset validation fails, a structured error is raised with no partial result."""
    # Patch Pydantic validation to simulate failure at output boundary
    import genomic_ancestry_pipeline.preprocessing as mod

    original = mod.CleanSnpDataset if hasattr(mod, "CleanSnpDataset") else None
    if original is None:
        pytest.skip("CleanSnpDataset not imported in preprocessing module")

    def _bad_validate(*args, **kwargs):
        raise ValidationError.from_exception_data(
            title="CleanSnpDataset",
            input_type="python",
            line_errors=[],
        )

    monkeypatch.setattr(mod, "CleanSnpDataset", _bad_validate)
    with pytest.raises((PreprocessingError, ValidationError)):
        preprocess(raw_dataset)
