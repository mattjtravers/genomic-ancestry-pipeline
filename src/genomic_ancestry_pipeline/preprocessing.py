"""Preprocessing: stratified split, missingness filter, imputation, dosage encoding."""
from __future__ import annotations

import logging
import math

import numpy as np

from genomic_ancestry_pipeline.models import CleanSnpDataset, CleanVariant, RawSnpDataset


class PreprocessingError(Exception):
    """Raised when preprocessing input or output validation fails."""


_DOSAGE = {"0|0": 0, "0|1": 1, "1|0": 1, "1|1": 2}

logger = logging.getLogger(__name__)


# @spec PREP-PROC-001, PREP-PROC-002, PREP-PROC-003, PREP-PROC-004, PREP-PROC-005,
# @spec PREP-PROC-006, PREP-PROC-007, PREP-PROC-008, PREP-PROC-009,
# @spec PREP-PROC-010, PREP-PROC-011, PREP-PROC-014, PREP-DATA-001, PREP-DATA-002
def preprocess(
    dataset: RawSnpDataset,
    random_state: int = 42,
    test_size: float = 0.2,
    missingness_threshold: float = 0.10,
) -> CleanSnpDataset:
    """Splits, filters, imputes, encodes, and validates the raw dataset.

    Args:
        dataset: Raw SNP dataset produced by the ingestion step.
        random_state: RNG seed for reproducible stratified splits. Defaults to 42.
        test_size: Fraction of samples to assign to the held-out test split.
            Defaults to 0.2.
        missingness_threshold: Maximum allowable fraction of training-split samples
            with a missing genotype for a variant to be retained. Defaults to 0.10.

    Returns:
        CleanSnpDataset containing dosage-encoded variants (training medians
        imputed), per-variant imputation medians, and train/test split assignments.

    Raises:
        PreprocessingError: If ``dataset`` is not a :class:`RawSnpDataset`.
    """
    if not isinstance(dataset, RawSnpDataset):
        logger.error(
            "preprocess type_error [expected=RawSnpDataset got=%s]",
            type(dataset).__name__,
        )
        raise PreprocessingError(
            f"preprocess() expected RawSnpDataset, got {type(dataset).__name__}"
        )
    logger.info(
        "preprocess start [n_samples=%d n_variants=%d test_size=%.2f missingness_threshold=%.2f]",
        len(dataset.samples), len(dataset.variants), test_size, missingness_threshold,
    )

    sample_splits = _stratified_split(
        samples=dataset.samples,
        labels=dataset.metadata.phenotype_labels,
        test_size=test_size,
        random_state=random_state,
    )
    train_samples = [s for s, sp in sample_splits.items() if sp == "train"]

    kept_variants = _apply_missingness_filter(
        variants=dataset.variants,
        train_samples=train_samples,
        threshold=missingness_threshold,
    )

    clean_variants, imputation_medians = _impute_and_encode(
        variants=kept_variants,
        all_samples=dataset.samples,
        train_samples=train_samples,
    )

    result = CleanSnpDataset(
        samples=dataset.samples,
        variants=clean_variants,
        metadata=dataset.metadata,
        imputation_medians=imputation_medians,
        sample_splits=sample_splits,
    )
    logger.info(
        "preprocess complete [n_samples=%d n_kept_variants=%d]",
        len(result.samples), len(result.variants),
    )
    return result


# @spec PREP-PROC-002, PREP-PROC-012, PREP-PROC-013, PREP-PROC-014
def _stratified_split(
    samples: list[str],
    labels: dict[str, str],
    test_size: float,
    random_state: int,
) -> dict[str, str]:
    """Split each population proportionally into train and test.

    A population of ``n`` samples puts ``round_half_up(test_size × n)`` of them in
    the test split, raised to 1 and lowered to ``n − 1`` so it appears in both
    splits; a single-sample population goes entirely to training. Which samples
    go to test is chosen by shuffling each population's samples (sorted first, so
    the input order does not matter) with a generator seeded from
    ``random_state``. Shared by :func:`preprocess` and held-out sample extraction.
    See ``docs/llds/02_preprocessing.md § Train/Test Split``.

    Args:
        samples: Sample IDs to split.
        labels: Sample ID → population label; every sample must have a non-empty one.
        test_size: Test fraction per population, e.g. 0.2.
        random_state: Seed for the per-population shuffles.

    Returns:
        Sample ID → ``"train"`` or ``"test"``.

    Raises:
        PreprocessingError: If a sample has no population label or an empty one.
    """
    unlabelled = [s for s in samples if not (labels.get(s) or "").strip()]
    if unlabelled:
        shown = ", ".join(unlabelled[:10]) + (" …" if len(unlabelled) > 10 else "")
        logger.error("preprocess unlabelled samples [n=%d first=%s]",
                     len(unlabelled), unlabelled[0])
        raise PreprocessingError(
            f"{len(unlabelled)} sample(s) have no population label: {shown}")

    by_label: dict[str, list[str]] = {}
    for s in samples:
        by_label.setdefault(labels[s], []).append(s)

    rng = np.random.default_rng(random_state)
    splits: dict[str, str] = {}
    for label in sorted(by_label):
        members = sorted(by_label[label])
        rng.shuffle(members)
        n = len(members)
        k = 0 if n < 2 else min(max(math.floor(test_size * n + 0.5), 1), n - 1)
        for s in members[: n - k]:
            splits[s] = "train"
        for s in members[n - k:]:
            splits[s] = "test"
    return splits


def _apply_missingness_filter(
    variants,
    train_samples: list[str],
    threshold: float,
):
    """Return variants whose training-split missingness rate is at or below threshold."""
    if not train_samples:
        return list(variants)
    n_train = len(train_samples)
    kept = []
    for variant in variants:
        n_missing = sum(1 for s in train_samples if variant.genotypes.get(s) is None)
        if (n_missing / n_train) > threshold:
            continue
        kept.append(variant)
    return kept


def _impute_and_encode(
    variants,
    all_samples: list[str],
    train_samples: list[str],
) -> tuple[list[CleanVariant], dict[str, float]]:
    """Compute training-split medians, impute missing values, and encode all samples to dosage ints.
    """
    clean_variants: list[CleanVariant] = []
    imputation_medians: dict[str, float] = {}

    for variant in variants:
        vid = f"{variant.chrom}_{variant.pos}_{variant.ref}_{variant.alt}"
        train_dosages = [
            _DOSAGE[gt]
            for s in train_samples
            if (gt := variant.genotypes.get(s)) in _DOSAGE
        ]
        median = float(np.median(train_dosages)) if train_dosages else 0.0
        imputation_medians[vid] = median

        sample_dosages: dict[str, int] = {}
        impute_value = int(round(median))
        for s in all_samples:
            gt = variant.genotypes.get(s)
            sample_dosages[s] = _DOSAGE[gt] if gt in _DOSAGE else impute_value

        clean_variants.append(CleanVariant(variant_id=vid, genotypes=sample_dosages))

    return clean_variants, imputation_medians
