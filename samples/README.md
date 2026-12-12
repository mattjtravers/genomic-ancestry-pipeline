# samples/

Bundled single-sample VCF files for the demo site. The numbered samples appear under "Don't have a file? Try a sample" and show their result instantly; upload [sample_snp_upload.vcf](sample_snp_upload.vcf) to try the live file-upload path.

## Held-out samples

Each numbered sample (`sample_snp_N.vcf`) is a real 1000 Genomes individual from the held-out test split of the model named in [provenance.json](provenance.json) (`held_out_from`). The model never saw these individuals in training, so their results show how it performs on unseen people, close calls and mistakes included.

[provenance.json](provenance.json) records each sample's 1000 Genomes ID (`individual`) and true population (`population`). The site shows both beside the sample's result.

The samples are chosen by a fixed rule (`docs/llds/07_ui.md § Held-out Samples`), each a different individual:

1. **Typical correct prediction:** among correct predictions with confidence of at least 50%, the one whose confidence is closest to that group's median.
2. **Close call within a super-population:** the individual whose two most likely populations are closest in probability (at most 10 points apart), where the true population is one of the two, both belong to one super-population, and the pair is one of the model's five most-often-confused pairs.
3. **Wrong population, right super-population** (when one remains after picks 1 and 2): among those predictions, the one whose confidence is closest to that group's median.

Before writing anything, the extraction verifies that the rebuilt test individuals reproduce the model's stored test confusion matrix cell for cell, which proves they are the individuals the model was tested on.

They are produced by [bin/08_extract_heldout_samples.py](../bin/08_extract_heldout_samples.py), and must be re-extracted after every retrain: a new model has a new test split, and the site build fails if a sample was held out from a different model than the one it describes.

## Format notes

- VCF 4.2, GRCh37 reference, chromosome 15
- One row per variant in the model's feature registry, in registry order, with the individual's genotype exactly as in the 1000 Genomes phase 3 release, so every registry variant is observed (100% coverage)
- Confidence values are model predictions; minor variation is expected across deployments

## Precomputed results

Each numbered sample has a `sample_snp_N.result.json` beside it: the exact `POST /predict` response from the deployed model, which the site renders without calling the API. Extraction deletes them, so regenerate them with `bin/06_precompute_samples.sh` after every extraction and after every deploy that binds a new `ModelRunId`, and commit them. All result files must carry the same `model_artifact_version` (a test checks this), and the site build fails if a numbered sample has no result file.
