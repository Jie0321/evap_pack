import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from evap_pack.features import (
    add_features,
    add_humidity_difference,
    split_features_target,
    split_train_test,
    split_train_validation_test,
)


@pytest.fixture
def sample_data():
    """Create a small dataframe used by the feature tests."""
    return pd.DataFrame(
        {
            "Ttray": np.arange(20, dtype=float),
            "vAir": np.linspace(0.1, 2.0, 20),
            "RH": np.linspace(0.40, 0.80, 20),
            "es": np.linspace(2.0, 3.0, 20),
            "m_dot": np.linspace(0.01, 0.20, 20),
        }
    )


def test_split_features_target_uses_default_features(sample_data):
    X, y = split_features_target(sample_data)

    assert list(X.columns) == ["Ttray", "vAir", "RH", "es"]
    assert_series_equal(y, sample_data["m_dot"])


def test_split_features_target_accepts_custom_features(sample_data):
    X, y = split_features_target(
        sample_data,
        feature_cols=["Ttray", "RH"],
    )

    assert list(X.columns) == ["Ttray", "RH"]
    assert_series_equal(y, sample_data["m_dot"])


def test_split_features_target_raises_for_missing_column(sample_data):
    with pytest.raises(ValueError, match="Missing required columns"):
        split_features_target(
            sample_data,
            feature_cols=["Ttray", "unknown_feature"],
        )


def test_split_train_test_has_correct_sizes(sample_data):
    X, y = split_features_target(sample_data)

    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    assert len(X_train) == len(y_train) == 16
    assert len(X_test) == len(y_test) == 4
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_train_validation_test_has_correct_sizes(sample_data):
    X, y = split_features_target(sample_data)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_train_validation_test(
            X,
            y,
            test_size=0.2,
            validation_size=0.2,
            random_state=42,
        )
    )

    assert len(X_train) == len(y_train) == 12
    assert len(X_val) == len(y_val) == 4
    assert len(X_test) == len(y_test) == 4

    all_indices = (
        set(X_train.index)
        | set(X_val.index)
        | set(X_test.index)
    )
    assert len(all_indices) == len(sample_data)
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)


@pytest.mark.parametrize(
    ("test_size", "validation_size"),
    [
        (0, 0.2),
        (0.2, 0),
        (0.6, 0.4),
        (0.8, 0.3),
    ],
)
def test_split_train_validation_test_rejects_invalid_sizes(
    sample_data,
    test_size,
    validation_size,
):
    X, y = split_features_target(sample_data)

    with pytest.raises(ValueError):
        split_train_validation_test(
            X,
            y,
            test_size=test_size,
            validation_size=validation_size,
        )


def test_add_features_returns_independent_copy(sample_data):
    result = add_features(sample_data)

    assert_frame_equal(result, sample_data)
    assert result is not sample_data


def test_add_humidity_difference(sample_data):
    result = add_humidity_difference(sample_data)
    expected = sample_data["es"] * (1 - sample_data["RH"])

    assert_series_equal(
        result["humidity_difference"],
        expected,
        check_names=False,
    )
    assert "humidity_difference" not in sample_data.columns
