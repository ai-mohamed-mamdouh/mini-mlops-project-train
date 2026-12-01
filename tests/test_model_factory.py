"""Tests for model creation and loader selection."""

from unittest.mock import Mock

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from mini_mlops.factories.model_factory import ModelFactory


def test_logistic_regression_creation():
    """Create logistic regression with the requested parameters."""
    model = ModelFactory.create("logistic_regression", max_iter=1000)

    assert isinstance(model, LogisticRegression)
    assert model.max_iter == 1000


def test_random_forest_creation():
    """Create random forest with the requested parameters."""
    model = ModelFactory.create("random_forest", n_estimators=100, random_state=42)

    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 100
    assert model.random_state == 42


def test_linear_regression_creation():
    """Create linear regression with the requested parameters."""
    model = ModelFactory.create("linear_regression", fit_intercept=False)

    assert isinstance(model, LinearRegression)
    assert model.fit_intercept is False


def test_unsupported_model():
    """Reject unregistered model names."""
    with pytest.raises(ValueError, match="Unknown model: unsupported_model"):
        ModelFactory.create("unsupported_model")


def test_invalid_model_parameters():
    """Propagate errors for unsupported estimator parameters."""
    with pytest.raises(TypeError):
        ModelFactory.create("logistic_regression", unknown_parameter=1)


@pytest.mark.parametrize(
    ("source", "params"),
    [
        ("local", {"path": "artifacts/model.pkl"}),
        ("mlflow", {"model_uri": "models:/try_registry@champion"}),
    ],
)
def test_load_dispatches_to_correct_loader(monkeypatch, source, params):
    """Pass source-specific parameters and return the loaded model."""
    local_loader = Mock()
    mlflow_loader = Mock()
    loaders = {"local": local_loader, "mlflow": mlflow_loader}
    monkeypatch.setattr(ModelFactory, "_loaders", loaders)
    selected = loaders[source]
    other = loaders["mlflow" if source == "local" else "local"]
    expected = object()
    selected.return_value.load.return_value = expected

    model = ModelFactory.load(source, **params)

    assert model is expected
    selected.assert_called_once_with(**params)
    selected.return_value.load.assert_called_once_with()
    other.assert_not_called()


def test_unsupported_source():
    """Reject unsupported model loading sources."""
    with pytest.raises(ValueError, match="Unknown source: unsupported"):
        ModelFactory.load("unsupported")


def test_load_propagates_error(monkeypatch):
    """Propagate loader failures to the caller."""
    loader = Mock()
    loader.return_value.load.side_effect = RuntimeError("Load failed")
    monkeypatch.setitem(ModelFactory._loaders, "mlflow", loader)

    with pytest.raises(RuntimeError, match="Load failed"):
        ModelFactory.load("mlflow", model_uri="models:/try_registry@champion")
