import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from evap_pack.model import (
    load_model,
    predict,
    save_model,
    train_neural_network,
)


def make_regression_data(n_samples=100, random_state=42):
    """Create a small reproducible dataset for model tests."""
    rng = np.random.default_rng(random_state)

    X = pd.DataFrame(
        {
            "Ttray": rng.uniform(15.0, 35.0, n_samples),
            "vAir": rng.uniform(0.0, 2.0, n_samples),
            "RH": rng.uniform(0.3, 0.9, n_samples),
            "es": rng.uniform(1.5, 5.5, n_samples),
        }
    )

    y = (
        0.04 * X["Ttray"]
        + 0.30 * X["vAir"]
        - 0.50 * X["RH"]
        + 0.20 * X["es"]
    )

    return X, y


def test_train_neural_network():
    X, y = make_regression_data()

    model = train_neural_network(
        X,
        y,
        random_state=42,
        hidden_layer_sizes=(8, 4),
        max_iter=200,
    )

    assert isinstance(model, TransformedTargetRegressor)
    assert isinstance(model.regressor_, Pipeline)
    assert list(model.regressor_.named_steps) == ["scaler", "mlp"]

    mlp = model.regressor_.named_steps["mlp"]
    assert mlp.hidden_layer_sizes == (8, 4)
    assert mlp.activation == "relu"
    assert mlp.random_state == 42


def test_predict_returns_finite_values():
    X, y = make_regression_data()

    model = train_neural_network(
        X,
        y,
        random_state=42,
        max_iter=200,
    )
    y_pred = predict(model, X.iloc[:10])

    assert isinstance(y_pred, np.ndarray)
    assert y_pred.shape == (10,)
    assert np.isfinite(y_pred).all()


def test_save_and_load_model(tmp_path):
    X, y = make_regression_data()

    model = train_neural_network(
        X,
        y,
        random_state=42,
        max_iter=200,
    )
    filepath = tmp_path / "models" / "evaporation_model.joblib"
    filepath.parent.mkdir()

    expected = predict(model, X.iloc[:10])
    save_model(model, filepath)
    loaded_model = load_model(filepath)
    result = predict(loaded_model, X.iloc[:10])

    assert filepath.exists()
    assert_allclose(result, expected)
