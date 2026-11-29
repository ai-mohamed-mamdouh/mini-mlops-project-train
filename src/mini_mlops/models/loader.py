import joblib
import mlflow


class LocalModelLoader:
    def __init__(self, path: str):
        self.path = path

    def load(self):
        return joblib.load(self.path)


class MLflowModelLoader:
    def __init__(self, model_uri: str):
        self.model_uri = model_uri

    def load(self):
        return mlflow.sklearn.load_model(self.model_uri)
