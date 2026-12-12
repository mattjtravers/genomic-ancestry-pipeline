# Preprocessing

## Context and Design Philosophy

This component accepts the raw `RawSnpDataset` from data ingestion and produces a clean, schema-validated dataset ready for feature engineering. Two responsibilities: impute missing genotype values and enforce Pydantic schemas at the pipeline boundary.

Pydantic validation runs at the entry point of this component, not in data ingestion, because ingestion only guarantees structural VCF validity. Genotype-level validity (valid allele codes, expected value ranges) is a domain constraint that belongs to the preprocessing layer.

## Train/Test Split

The train/test split is owned by this component and applied at the entry point, before any statistics are fit. This prevents leakage from the test set into imputation medians, missingness filtering, or downstream feature engineering.

Split ratio: **80% train / 20% test**, stratified by population label. The split is seeded for reproducibility (`random_state` configurable via pipeline parameter).

**Per-population allocation.** Stratification is proportional within each population: a population with `n` samples puts `round_half_up(test_size × n)` of them in the test split (`test_size` 0.2 by default), but always at least 1 and at most `n − 1`, so every population is represented in both splits. A population with a single sample goes entirely to training. Which samples go to test is chosen by shuffling each population's samples with the seeded generator. Each population's test share is therefore within half a sample of 20%, and test support is roughly proportional to population size (for the 1000 Genomes cohorts, about 12 to 23 per population). The overall test count is the sum of the per-population counts, which can differ slightly from 20% of the total.

Every sample must have a population label. The split function checks this, so every caller of it (`preprocess()` and held-out sample extraction, `docs/llds/07_ui.md § Held-out Samples`) gets the same check. A sample with no label, or an empty one, stops the split with `PreprocessingError` naming the sample: it cannot be stratified, and silently grouping unlabelled samples as a class of their own would put them in training and evaluation under a label that does not exist.

A single `CleanSnpDataset` is emitted with a per-sample `sample_splits` dict mapping each `sample_id` to `"train"` or `"test"`. Downstream components (feature engineering, model training) are responsible for respecting this mapping — they must fit only on samples marked `"train"`.

## Pipeline order

Operations within preprocessing run in this order:

1. **Train/test split** — assign every sample to "train" or "test"
2. **Missingness filter** — drop variants whose missing rate in the training split exceeds the threshold (default 10%, configurable)
3. **Imputation median fit** — compute per-variant medians on remaining variants using training-split samples only
4. **Imputation apply** — fill missing genotype values with the stored medians
5. **Dosage encoding** — map 0|0→0, 0|1/1|0→1, 1|1→2

Missingness filtering lives in preprocessing (not feature engineering) because the raw, pre-imputation genotype state is only visible here — feature engineering receives an already-imputed dataset and would have no way to recover the original missing rates.

## Imputation Strategy

Missing genotype values (encoded as `./.` in VCF) are imputed using the **per-variant median** across all samples. This is the simplest robust strategy for SNP data: median is insensitive to outliers, and per-variant imputation preserves population-level allele frequency signals better than a global constant.

Imputation is fit on the **training split only** and applied to validation/test splits using the stored training medians. This prevents data leakage.

## Schema Validation

All data structures are defined as Pydantic models. Validation runs at two points:

1. **Input** — `RawSnpDataset` validated on arrival from data ingestion
2. **Output** — `CleanSnpDataset` validated before passing to feature engineering

If validation fails, the component raises a structured `ValidationError` with the offending field and value. The pipeline does not silently drop invalid records.

### Key Pydantic Models

```
RawSnpDataset
  samples: list[str]
  variants: list[RawVariant]
  metadata: SampleMetadata

RawVariant
  chrom: str
  pos: int
  ref: str
  alt: str
  genotypes: dict[str, str | None]   # sample_id → "0|0" | "0|1" | "1|1" | None

CleanSnpDataset
  samples: list[str]
  variants: list[CleanVariant]
  metadata: SampleMetadata
  imputation_medians: dict[str, float]              # variant_id → training-split median
  sample_splits: dict[str, Literal["train","test"]] # sample_id → assigned subset

CleanVariant
  variant_id: str   # "{chrom}_{pos}_{ref}_{alt}"
  genotypes: dict[str, int]  # sample_id → 0 | 1 | 2 (dosage encoding)
```

Dosage encoding (0/1/2 = homozygous ref / het / homozygous alt) is applied during cleaning, not feature engineering, because it is a canonical representation for bi-allelic SNPs.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|---|---|---|---|
| Imputation method | Per-variant median | Mean, mode, KNN imputation | Median is robust to rare variants with skewed allele frequencies; simpler than KNN; mode would bias toward reference allele |
| Missingness filter location | Preprocessing | Feature engineering | Pre-imputation missing rates are only observable here; placing the filter in feature engineering would require leaking raw genotype state across the segment boundary |
| Per-population test allocation | Proportional per population (`round_half_up(test_size × n)`, clamped to [1, n − 1]) | Fill a global 20% quota greedily, giving each slot to the population with the most training samples left; scikit-learn `StratifiedShuffleSplit` | The greedy quota fill evens out training counts instead of splitting each population 80/20, leaving small populations with one or two test samples and per-population metrics with no meaning. `StratifiedShuffleSplit` rejects classes too small to appear in both splits. Per-population rounding is simple, keeps every population in both splits, and makes each population's test share predictable from its size. |
| Split ownership | Preprocessing (first component to fit statistics) | Feature engineering, model training | Splitting here is the earliest safe point; ensures no downstream component accidentally fits on test data |
| Imputation scope | Training split only | All data together | Prevents leakage of test-split information into imputation statistics |
| Dosage encoding location | Preprocessing | Feature engineering | Dosage encoding is a data normalization step (0/1/2), not a feature design choice; belongs with cleaning |
| Validation framework | Pydantic | Pandera, manual assertions | Pydantic is already the project-wide schema tool; consistency over introducing a second framework |

## Open Questions & Future Decisions

### Resolved
1. ✅ Median imputation chosen for robustness and simplicity
2. ✅ Pydantic selected as sole schema enforcement tool
3. ✅ `imputation_medians` persisted in the model artifact bundle (see `04_model-training.md`) for inference-time reuse without re-fitting

### Deferred
_(none)_

## References

- `docs/llds/01_data-ingestion.md` — upstream producer of `RawSnpDataset`
- `docs/llds/03_feature-engineering.md` — downstream consumer of `CleanSnpDataset`
