import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import evap_pack.evaluate as evaluate_module
from evap_pack.evaluate import (
    calculate_permutation_importance,
    compare_feature_sets,
    evaluate_model,
)


def make_dataset(n_samples=120, random_state=42):
    """Create a small reproducible dataset with a known Ttray-driven signal."""
    rng = np.random.default_rng(random_state)

    df = pd.DataFrame(
        {
            "Ttray": rng.uniform(15.0, 35.0, n_samples),
            "vAir": rng.uniform(0.0, 2.0, n_samples),
            "RH": rng.uniform(0.3, 0.9, n_samples),
            "es": rng.uniform(1.5, 5.5, n_samples),
        }
    )

    df["m_dot"] = (
        0.04 * df["Ttray"]
        + 0.30 * df["vAir"]
        - 0.50 * df["RH"]
        + 0.20 * df["es"]
    )

    return df


def test_evaluate_model_matches_sklearn_metrics():
    rng = np.random.default_rng(0)
    y_true = rng.uniform(0.0, 5.0, 50)
    y_pred = y_true + rng.normal(0.0, 0.2, 50)

    metrics = evaluate_model(y_true, y_pred)

    assert set(metrics.keys()) == {"MAE", "RMSE", "R2"}
    assert_allclose(metrics["MAE"], mean_absolute_error(y_true, y_pred))
    assert_allclose(metrics["RMSE"], np.sqrt(mean_squared_error(y_true, y_pred)))
    assert_allclose(metrics["R2"], r2_score(y_true, y_pred))


def test_evaluate_model_perfect_predictions():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    metrics = evaluate_model(y_true, y_true.copy())

    assert_allclose(metrics["MAE"], 0.0)
    assert_allclose(metrics["RMSE"], 0.0)
    assert_allclose(metrics["R2"], 1.0)


def test_calculate_permutation_importance_ranks_informative_feature_first():
    rng = np.random.default_rng(7)
    n_samples = 300

    X_val = pd.DataFrame(
        {
            "informative": rng.uniform(-3.0, 3.0, n_samples),
            "noise": rng.uniform(-3.0, 3.0, n_samples),
        }
    )
    y_val = 5.0 * X_val["informative"] + rng.normal(0.0, 0.05, n_samples)

    model = LinearRegression().fit(X_val, y_val)

    result = calculate_permutation_importance(
        model,
        X_val,
        y_val,
        n_repeats=20,
        random_state=42,
    )

    assert list(result.columns) == ["Feature", "Importance Mean", "Importance Std"]
    assert set(result["Feature"]) == {"informative", "noise"}
    assert list(result.index) == list(range(len(result)))
    assert (result["Importance Std"] >= 0).all()
    assert result["Importance Mean"].is_monotonic_decreasing
    assert result.iloc[0]["Feature"] == "informative"


def test_compare_feature_sets_builds_expected_summary(monkeypatch):
    feature_sets = {
        "Ttray only": ["Ttray"],
        "Ttray + vAir": ["Ttray", "vAir"],
        "All features": ["Ttray", "vAir", "RH", "es"],
    }
    monkeypatch.setattr(evaluate_module, "FEATURE_SETS", feature_sets)

    df = make_dataset()

    results_df, trained_models, evaluation_data = compare_feature_sets(
        df,
        target_col="m_dot",
        validation_size=0.2,
        random_state=42,
    )

    expected_models = list(feature_sets.keys())

    # Basic shape and bookkeeping
    assert list(results_df["Model"]) == expected_models
    assert set(trained_models.keys()) == set(expected_models)
    assert set(evaluation_data.keys()) == set(expected_models)
    assert list(results_df["Number of features"]) == [1, 2, 4]
    assert list(results_df["Features"]) == [
        "Ttray",
        "Ttray, vAir",
        "Ttray, vAir, RH, es",
    ]

    # RMSE Gap is exactly Validation RMSE - Train RMSE
    assert_allclose(
        results_df["RMSE Gap"],
        results_df["Validation RMSE"] - results_df["Train RMSE"],
    )

    # First row has nothing to diff against, so change/improved columns are NA
    assert pd.isna(results_df.loc[0, "Train RMSE Change"])
    assert pd.isna(results_df.loc[0, "Validation RMSE Change"])
    assert pd.isna(results_df.loc[0, "Train Loss Improved"])
    assert pd.isna(results_df.loc[0, "Validation Loss Improved"])
    assert str(results_df["Train Loss Improved"].dtype) == "boolean"
    assert str(results_df["Validation Loss Improved"].dtype) == "boolean"

    # Remaining rows: Change/Improved must be consistent with the RMSE values
    for i in range(1, len(results_df)):
        expected_train_change = (
            results_df.loc[i, "Train RMSE"] - results_df.loc[i - 1, "Train RMSE"]
        )
        expected_val_change = (
            results_df.loc[i, "Validation RMSE"]
            - results_df.loc[i - 1, "Validation RMSE"]
        )

        assert_allclose(results_df.loc[i, "Train RMSE Change"], expected_train_change)
        assert_allclose(
            results_df.loc[i, "Validation RMSE Change"], expected_val_change
        )
        assert bool(results_df.loc[i, "Train Loss Improved"]) == (
            expected_train_change < 0
        )
        assert bool(results_df.loc[i, "Validation Loss Improved"]) == (
            expected_val_change < 0
        )

    # Per-model evaluation data lines up with the requested feature columns
    n_val = round(len(df) * 0.2)
    n_train = len(df) - n_val

    for model_name, feature_cols in feature_sets.items():
        data = evaluation_data[model_name]

        assert data["features"] == feature_cols
        assert list(data["X_train"].columns) == feature_cols
        assert list(data["X_val"].columns) == feature_cols
        assert len(data["X_train"]) == n_train
        assert len(data["X_val"]) == n_val
        assert len(data["y_train_pred"]) == len(data["y_train"])
        assert len(data["y_val_pred"]) == len(data["y_val"])