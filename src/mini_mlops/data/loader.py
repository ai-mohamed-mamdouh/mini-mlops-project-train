from pathlib import Path

import dvc.api
import pandas as pd
from sklearn.datasets import load_wine


class SklearnWineDatasetLoader:
    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        dataset = load_wine(as_frame=True)
        X = dataset.data
        y = dataset.target
        return (X, y)


class LocalDatasetLoader:
    def __init__(self, data_path: Path | str):
        self.data_path = data_path

    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.read_csv(self.data_path)
        X = df.drop(columns=["target"])
        y = df["target"]
        return (X, y)


class DVCDatasetLoader:
    def __init__(self, repo, path, rev, remote, remote_url=None):
        self.repo = repo
        self.path = path
        self.rev = rev
        self.remote = remote
        self.remote_url = remote_url

    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        with dvc.api.open(
            path=self.path,
            repo=self.repo,
            rev=self.rev,
            remote=self.remote,
            remote_config=({"url": self.remote_url} if self.remote_url else None),
            mode="r",
        ) as f:
            df = pd.read_csv(f)

        X = df.drop(columns=["target"])
        y = df["target"]

        return X, y
