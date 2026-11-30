from mini_mlops.data.loader import SklearnWineDatasetLoader


def test_dataset_loading():
    loader = SklearnWineDatasetLoader()

    X, _y = loader.load_data()

    assert X.shape[0] == 178


def test_dataset_features():
    loader = SklearnWineDatasetLoader()

    X, _y = loader.load_data()

    assert X.shape[1] == 13


def test_target_loading():
    loader = SklearnWineDatasetLoader()

    _X, y = loader.load_data()

    assert len(y) == 178


def test_local_loader_separates_features_and_target(tmp_path):
    import pandas as pd

    from mini_mlops.data.loader import LocalDatasetLoader

    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "target": [0, 1]})
    path = tmp_path / "dataset.csv"
    df.to_csv(path, index=False)
    X, y = LocalDatasetLoader(path).load_data()
    pd.testing.assert_frame_equal(X, df.drop(columns="target"))
    pd.testing.assert_series_equal(y, df["target"])


def test_local_loader_missing_target(tmp_path):
    import pytest

    from mini_mlops.data.loader import LocalDatasetLoader

    path = tmp_path / "dataset.csv"
    path.write_text("feature\n1\n")
    with pytest.raises(KeyError):
        LocalDatasetLoader(path).load_data()


def test_local_loader_missing_file(tmp_path):
    import pytest

    from mini_mlops.data.loader import LocalDatasetLoader

    with pytest.raises(FileNotFoundError):
        LocalDatasetLoader(tmp_path / "missing.csv").load_data()


from io import StringIO
from unittest.mock import patch

import pandas as pd
import pytest

from mini_mlops.data.loader import DVCDatasetLoader


@pytest.fixture
def dvc_loader():
    return DVCDatasetLoader(
        repo="/fake/data-registry",
        path="data/dataset.csv",
        rev="v1.0",
        remote="storage",
        remote_url="/fake/dvc-storage",
    )


def test_dvc_loader_separates_features_and_target(dvc_loader):
    df = pd.DataFrame(
        {
            "a": [1, 2],
            "b": [3, 4],
            "target": [0, 1],
        }
    )

    with patch("mini_mlops.data.loader.dvc.api.open") as mock_open:
        mock_open.return_value = StringIO(df.to_csv(index=False))

        X, y = dvc_loader.load_data()

    pd.testing.assert_frame_equal(X, df.drop(columns="target"))
    pd.testing.assert_series_equal(y, df["target"])


def test_dvc_loader_passes_correct_config(dvc_loader):
    with patch("mini_mlops.data.loader.dvc.api.open") as mock_open:
        mock_open.return_value = StringIO("a,target\n1,0\n")

        dvc_loader.load_data()

        mock_open.assert_called_once_with(
            path="data/dataset.csv",
            repo="/fake/data-registry",
            rev="v1.0",
            remote="storage",
            remote_config={"url": "/fake/dvc-storage"},
            mode="r",
        )


def test_dvc_loader_missing_target(dvc_loader):
    with patch("mini_mlops.data.loader.dvc.api.open") as mock_open:
        mock_open.return_value = StringIO("feature\n1\n")

        with pytest.raises(KeyError):
            dvc_loader.load_data()


def test_dvc_loader_missing_file(dvc_loader):
    with patch("mini_mlops.data.loader.dvc.api.open") as mock_open:
        mock_open.side_effect = FileNotFoundError()

        with pytest.raises(FileNotFoundError):
            dvc_loader.load_data()
