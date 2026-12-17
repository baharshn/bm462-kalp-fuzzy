import numpy as np
import pandas as pd
import pytest

from heart_fuzzy.data import DEFAULT_PATH, load_dataset


@pytest.fixture
def raw():
    return pd.read_csv(DEFAULT_PATH, sep="\t")


def save(df, tmp_path):
    path = tmp_path / "heart.tsv.gz"
    df.to_csv(path, sep="\t", index=False)
    return path


def test_shape_and_class_counts():
    X, y, names = load_dataset()
    assert names == ["age", "trestbps", "chol", "thalach", "oldpeak"]
    assert X.shape == (303, 5) and X.dtype == float
    assert np.bincount(y).tolist() == [165, 138]  # sağlıklı, hasta


def test_first_rows_and_target_flip():
    X, y, _ = load_dataset()
    assert X[0].tolist() == [63, 145, 233, 150, 2.3]
    assert y[:4].tolist() == [0, 1, 1, 0]  # ham dosyada 1, 0, 0, 1


def test_already_flipped_target_is_rejected(raw, tmp_path):
    raw["target"] = 1 - raw["target"]
    with pytest.raises(ValueError, match="Hedef yönü"):
        load_dataset(save(raw, tmp_path))


@pytest.mark.parametrize("value, message", [(999, "aralığı dışında"), (np.nan, "Boş değer")])
def test_bad_value_is_rejected(raw, tmp_path, value, message):
    raw.loc[0, "chol"] = value
    with pytest.raises(ValueError, match=message):
        load_dataset(save(raw, tmp_path))


def test_missing_column_is_rejected(raw, tmp_path):
    with pytest.raises(ValueError, match="Eksik sütunlar"):
        load_dataset(save(raw.drop(columns="oldpeak"), tmp_path))
