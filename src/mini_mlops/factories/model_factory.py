from typing import ClassVar

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from mini_mlops.models.loader import (
    LocalModelLoader,
    MLflowModelLoader,
)
from mini_mlops.models.protocols import ModelLoader


class ModelFactory:
    _models: ClassVar[dict[str, type[BaseEstimator]]] = {
        "logistic_regression": LogisticRegression,
        "linear_regression": LinearRegression,
        "random_forest": RandomForestClassifier,
    }

    _loaders: ClassVar[dict[str, type[ModelLoader]]] = {
        "local": LocalModelLoader,
        "mlflow": MLflowModelLoader,
    }

    @classmethod
    def create(cls, name: str, **params):
        if name not in cls._models:
            raise ValueError(f"Unknown model: {name}")

        return cls._models[name](**params)

    @classmethod
    def load(cls, source: str, **params):
        if source not in cls._loaders:
            raise ValueError(f"Unknown source: {source}")

        loader = cls._loaders[source](**params)

        return loader.load()
