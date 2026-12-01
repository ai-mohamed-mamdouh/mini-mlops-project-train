"""Tests for local and MLflow model loading."""

from unittest.mock import patch

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from mini_mlops.models.loader import LocalModelLoader, MLflowModelLoader


def test_local_loader_roundtrip(tmp_path):
    """Load a serialized fitted estimator and preserve its predictions."""
    features = [[0], [1], [2], [3]]
    targets = [0, 0, 1, 1]
    original = LogisticRegression(random_state=42).fit(features, targets)
    path = tmp_path / "model.pkl"
    joblib.dump(original, path)

    loaded = LocalModelLoader(path=str(path)).load()

    assert isinstance(loaded, LogisticRegression)
    assert loaded.predict(features).tolist() == original.predict(features).tolist()


def test_local_loader_missing_file(tmp_path):
    """Propagate a missing model file error."""
    loader = LocalModelLoader(path=str(tmp_path / "missing.pkl"))

    with pytest.raises(FileNotFoundError):
        loader.load()


def test_mlflow_loader():
    """Pass the registry URI to MLflow without a live server."""
    uri = "models:/try_registry@champion"
    expected = object()
    with patch("mini_mlops.models.loader.mlflow.sklearn.load_model") as load:
        load.return_value = expected

        model = MLflowModelLoader(model_uri=uri).load()

        assert model is expected
        load.assert_called_once_with(uri)


def test_mlflow_loader_propagates_error():
    """Propagate MLflow loading failures to the caller."""
    uri = "models:/try_registry@champion"
    with patch("mini_mlops.models.loader.mlflow.sklearn.load_model") as load:
        load.side_effect = RuntimeError("Artifact unavailable")

        with pytest.raises(RuntimeError, match="Artifact unavailable"):
            MLflowModelLoader(model_uri=uri).load()
