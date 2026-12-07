"""Deprecated legacy ETL dataset entry points.

New fine-tuning uses verified folders produced by generate_verified_corpus.py.
This module remains importable for downstream compatibility; ELT generation has
been removed from the product and training paths.
"""
from __future__ import annotations

import random
from typing import Any, Dict

import pandas as pd

from core.schema import WorkflowType
from training.generate_verified_corpus import build_synthetic_dataset


def create_synthetic_dataframe(seed: int = 42) -> pd.DataFrame:
    """Create one reproducible synthetic frame for older scripts/tests."""
    return build_synthetic_dataset(seed % 100 + 1, seed)[0]


def generate_training_sample(workflow: WorkflowType, seed: int) -> Dict[str, Any]:
    """Legacy samples are intentionally disabled; deterministic heuristics are not gold labels."""
    if workflow != WorkflowType.ETL:
        raise ValueError("Only ETL is supported")
    raise RuntimeError("Use training/generate_verified_corpus.py for teacher-authored, verified targets")


def generate_dataset_files(output_dir: str = "Training Data", num_samples_per_workflow: int = 100) -> Dict[str, str]:
    """Prevent accidentally creating synthetic heuristic labels as training gold."""
    raise RuntimeError("Legacy heuristic generation is disabled; use training/generate_verified_corpus.py")
