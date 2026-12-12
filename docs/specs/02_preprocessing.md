# Preprocessing Specs

## Train/Test Split

- [x] **PREP-PROC-001**: The system shall split the `RawSnpDataset` into train (80%) and test (20%) subsets before fitting any statistics, to prevent leakage of test-split information into imputation or feature selection.
- [x] **PREP-PROC-002**: The train/test split shall assign to the test subset, for each population label with `n` ≥ 2 samples, `round_half_up(test_size × n)` of that population's samples, where `test_size` is the split's test fraction (default 0.2), raised to 1 if smaller and lowered to `n − 1` if larger.
- [x] **PREP-PROC-012**: The train/test split shall assign every sample of a population label with exactly 1 sample to the train subset.
- [x] **PREP-PROC-014**: If any sample given to the train/test split has no population label or an empty one, then the split function (`_stratified_split`, shared by `preprocess()` and held-out sample extraction) shall raise `PreprocessingError` naming that sample, so that `preprocess()` produces no `CleanSnpDataset`.
- [x] **PREP-PROC-013**: The train/test split shall choose which of a population's samples go to the test subset by shuffling that population's samples with a generator seeded from `random_state`, so that the same inputs and seed always produce the same assignment.
- [x] **PREP-PROC-003**: The train/test split shall use a configurable random seed (`random_state` pipeline parameter) for reproducibility.
- [x] **PREP-DATA-001**: The `CleanSnpDataset` shall carry a `sample_splits` mapping of every `sample_id` to its assigned subset (`"train"` or `"test"`).

## Missingness Filter

- [x] **PREP-PROC-010**: The system shall drop variants whose missing rate exceeds the configured threshold (default 0.10, configurable via pipeline parameter), where the missing rate is measured on raw genotype values in the training split, before imputation.
- [x] **PREP-PROC-011**: The missingness filter shall run after the train/test split and before imputation, so that dropped variants are never imputed and never appear in `imputation_medians`.

## Imputation

- [x] **PREP-PROC-004**: The system shall compute per-variant median genotype values using training-split samples only, after the missingness filter has been applied.
- [x] **PREP-PROC-005**: The system shall impute missing genotype values (VCF `./.` encoding) using the per-variant median computed from the training split.
- [x] **PREP-DATA-002**: The `CleanSnpDataset` shall include an `imputation_medians` mapping of variant ID to the median value used, for use at inference time.

## Encoding

- [x] **PREP-PROC-006**: The system shall apply dosage encoding to all genotype values, mapping homozygous reference to 0, heterozygous to 1, and homozygous alternate to 2.

## Schema Validation

- [x] **PREP-PROC-007**: The system shall validate the `RawSnpDataset` using its Pydantic schema at the entry point of preprocessing, before any processing begins.
- [x] **PREP-PROC-008**: The system shall validate the `CleanSnpDataset` using its Pydantic schema before passing it to feature engineering.
- [x] **PREP-PROC-009**: If Pydantic validation fails on either input or output, then the system shall raise a `ValidationError` identifying the offending field and value without silently dropping invalid records.
