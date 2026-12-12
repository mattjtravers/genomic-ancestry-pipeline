#!/usr/bin/env python3
"""Replace samples/ with real held-out test individuals of a model run.

Thin entry point for ``genomic_ancestry_pipeline.heldout_samples``; see
``docs/llds/07_ui.md § Held-out Samples``.

Usage:
    uv run python bin/08_extract_heldout_samples.py --run-id RUN_ID
        [--from-dir DIR] [--random-state 42] [--samples DIR]

Without ``--from-dir``, reads the run's bundle from
``s3://$PHENO_S3_BUCKET/models/RUN_ID/`` (needs ``s3:GetObject`` there). The
public 1000 Genomes files are read anonymously. Afterwards, run
``bin/06_precompute_samples.sh`` and commit ``samples/``.
"""
# @spec UI-UI-089, UI-UI-105
from __future__ import annotations

import sys

from genomic_ancestry_pipeline.heldout_samples import main
from genomic_ancestry_pipeline.logging_config import configure_logging

if __name__ == "__main__":
    configure_logging()
    sys.exit(main())
