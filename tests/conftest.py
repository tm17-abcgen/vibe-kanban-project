"""Pytest configuration and fixtures."""

import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def setup_test_environment(tmp_path: Path) -> None:
    """Set up test environment with temporary directories."""
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "features").mkdir(parents=True)
    (tmp_path / "data" / "validation").mkdir(parents=True)
    (tmp_path / "mlruns").mkdir(parents=True)
    (tmp_path / "artifacts").mkdir(parents=True)

    os.chdir(tmp_path)

    from src.config import Config, set_config

    config = Config()
    config.data.raw_data_path = str(tmp_path / "data" / "raw")
    config.data.processed_data_path = str(tmp_path / "data" / "processed")
    config.data.validation_results_path = str(tmp_path / "data" / "validation")
    config.features.feature_store_path = str(tmp_path / "data" / "features")
    config.registry.tracking_uri = str(tmp_path / "mlruns")
    config.validation.fail_on_error = False

    set_config(config)
