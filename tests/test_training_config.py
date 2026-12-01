"""Tests for training configuration loading and validation."""

import json

import pytest

from mini_mlops.config.exceptions import ConfigurationError
from mini_mlops.config.loader import load_training_config
from mini_mlops.config.training_config import TrainingConfig


@pytest.fixture
def valid_config_data():
    """Return a complete, valid training configuration dictionary."""
    return {
        "dataset_name": "wine",
        "test_size": 0.2,
        "random_state": 42,
        "model_name": "logistic_regression",
        "preprocessing": "standard_scaler",
        "metrics": ["accuracy", "precision", "recall", "f1"],
        "experiment_name": "test-experiment",
        "artifact_dir": "artifacts",
        "model_source": "new",
        "model_uri": "",
        "data_source": "local",
        "model_params": {"max_iter": 1000},
        "enable_tracking": True,
    }


@pytest.fixture
def valid_config_file(tmp_path, valid_config_data):
    """Create a temporary JSON configuration file."""
    path = tmp_path / "training_config.json"
    path.write_text(json.dumps(valid_config_data), encoding="utf-8")
    return path


def test_valid_configuration(valid_config_file, valid_config_data):
    """Load a complete configuration and preserve its fields."""
    config = load_training_config(valid_config_file)

    assert isinstance(config, TrainingConfig)
    for field, expected in valid_config_data.items():
        assert getattr(config, field) == expected


@pytest.mark.parametrize(
    ("source", "uri"),
    [
        ("new", ""),
        ("mlflow", "models:/try_registry@champion"),
        ("local", "artifacts/model.pkl"),
    ],
)
def test_model_source_configuration(valid_config_data, source, uri):
    """Preserve model source and URI in the loaded configuration."""
    config_data = {**valid_config_data, "model_source": source, "model_uri": uri}

    config = TrainingConfig.from_dict(config_data)

    assert config.model_source == source
    assert config.model_uri == uri


@pytest.mark.parametrize("test_size", [0, 1, -0.2, 1.5])
def test_invalid_test_size(valid_config_data, test_size):
    """Reject test sizes outside the open interval from zero to one."""
    config_data = {**valid_config_data, "test_size": test_size}

    with pytest.raises(ConfigurationError, match="test_size must be between"):
        TrainingConfig.from_dict(config_data)


def test_negative_random_state(valid_config_data):
    """Reject negative random seeds."""
    config_data = {**valid_config_data, "random_state": -1}

    with pytest.raises(ConfigurationError, match="random_state must be"):
        TrainingConfig.from_dict(config_data)


@pytest.mark.parametrize("model_name", ["", "   "])
def test_empty_model_name(valid_config_data, model_name):
    """Reject empty or whitespace-only model names."""
    config_data = {**valid_config_data, "model_name": model_name}

    with pytest.raises(ConfigurationError, match="model_name cannot be empty"):
        TrainingConfig.from_dict(config_data)


def test_empty_metrics(valid_config_data):
    """Reject empty metric lists."""
    config_data = {**valid_config_data, "metrics": []}

    with pytest.raises(ConfigurationError, match="metrics cannot be empty"):
        TrainingConfig.from_dict(config_data)


def test_duplicate_metrics(valid_config_data):
    """Reject repeated metric names."""
    config_data = {
        **valid_config_data,
        "metrics": ["accuracy", "precision", "accuracy"],
    }

    with pytest.raises(ConfigurationError, match="Duplicate metrics"):
        TrainingConfig.from_dict(config_data)


def test_missing_json_file(tmp_path):
    """Report a missing configuration file."""
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_training_config(tmp_path / "missing.json")


def test_invalid_json_syntax(tmp_path):
    """Report malformed JSON configuration content."""
    path = tmp_path / "invalid.json"
    path.write_text('{"dataset_name": "wine",', encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Invalid JSON format"):
        load_training_config(path)


@pytest.mark.parametrize("field", ["model_name", "model_source", "model_uri"])
def test_missing_required_field(tmp_path, valid_config_data, field):
    """Reject configurations missing a required field."""
    config_data = valid_config_data.copy()
    del config_data[field]
    path = tmp_path / "missing_field.json"
    path.write_text(json.dumps(config_data), encoding="utf-8")

    with pytest.raises(ConfigurationError, match=field):
        load_training_config(path)
