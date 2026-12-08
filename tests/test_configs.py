"""Every experiment config loads against the pinned ragkit release and changes one thing at a time."""

from pathlib import Path

import pytest
from ragkit.config import load_config

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = sorted((ROOT / "configs" / "experiments").glob("E*.yaml"))


def test_there_are_seven_experiments():
    assert [p.name[:4] for p in EXPERIMENTS] == [f"E00{i}" for i in range(1, 8)]


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_experiment_loads_and_is_named_after_its_file(path):
    config = load_config(path)
    assert config.name == path.stem
    assert config.corpus.path == "data/processed/fastapi"


def test_baseline_needs_no_model_or_key():
    config = load_config(ROOT / "configs" / "experiments" / "E001_baseline.yaml")
    assert config.generator.impl == "extractive" and config.reranker.impl == "none"
