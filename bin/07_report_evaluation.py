#!/usr/bin/env python3
"""Publish a model run's held-out evaluation to reports/evaluation/ and the README.

Thin entry point for ``genomic_ancestry_pipeline.evaluation_reporting``; see
``docs/llds/08_evaluation-reporting.md``.

Usage:
    uv run python bin/07_report_evaluation.py --run-id RUN_ID
        [--bucket BUCKET] [--from-dir DIR] [--out DIR] [--readme FILE]

Without ``--from-dir``, reads ``s3://$PHENO_S3_BUCKET/models/RUN_ID/`` (needs
``s3:GetObject`` on that prefix).
"""
# @spec EVAL-PROC-001, EVAL-PROC-002
from __future__ import annotations

import sys

from genomic_ancestry_pipeline.evaluation_reporting import main
from genomic_ancestry_pipeline.logging_config import configure_logging

if __name__ == "__main__":
    configure_logging()
    sys.exit(main())
