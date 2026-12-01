"""Shared fixtures for training pipeline tests."""

import pytest

from mini_mlops.config.training_config import TrainingConfig


@pytest.fixture
def training_config():
    """Return a valid configuration for training a new model."""
    return TrainingConfig(
        dataset_name="wine",
        test_size=0.2,
        random_state=42,
        model_name="logistic_regression",
        preprocessing="standard_scaler",
        metrics=["accuracy", "precision", "recall", "f1"],
        artifact_dir="artifacts",
        model_source="new",
        model_uri="",
        experiment_name="test-experiment",
        model_params={"max_iter": 1000},
        enable_tracking=True,
    )
