import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(y_true, y_pred):
    """
    Evaluate regression model.
    """

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


def calculate_permutation_importance(
    model,
    X_val,
    y_val,
    n_repeats=30,
    random_state=42,
):
    """
    Calculate permutation feature importance using validation data.
    """

    importance = permutation_importance(
        estimator=model,
        X=X_val,
        y=y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    results = pd.DataFrame(
        {
            "Feature": X_val.columns,
            "Importance Mean": importance.importances_mean,
            "Importance Std": importance.importances_std,
        }
    )

    return results.sort_values(
        by="Importance Mean",
        ascending=False,
    ).reset_index(drop=True)


from evap_pack.features import (
    split_features_target,
    split_train_test,
    FEATURE_SETS,
)


from evap_pack.model import (
    train_neural_network,
    predict,
)



def compare_feature_sets(
    df,
    target_col="m_dot",
    validation_size=0.2,
    random_state=42,
):
    """
    Compare different feature sets using training and validation data.

    For each feature set:
    1. Split the data into training and validation sets.
    2. Train a neural network.
    3. Calculate final training and validation metrics.
    4. Compare whether loss decreases as features are added.
    """

    results = []
    trained_models = {}
    evaluation_data = {}

    for model_name, feature_cols in FEATURE_SETS.items():

        # Select the current feature set
        X, y = split_features_target(
            df=df,
            target_col=target_col,
            feature_cols=feature_cols,
        )

        # Split into train and validation sets
        X_train, X_val, y_train, y_val = split_train_test(
            X=X,
            y=y,
            test_size=validation_size,
            random_state=random_state,
        )

        # Train model
        model = train_neural_network(
            X_train=X_train,
            y_train=y_train,
            random_state=random_state,
        )

        # Predict training data
        y_train_pred = predict(
            model,
            X_train,
        )

        # Predict validation data
        y_val_pred = predict(
            model,
            X_val,
        )

        # Calculate final training metrics
        train_metrics = evaluate_model(
            y_true=y_train,
            y_pred=y_train_pred,
        )

        # Calculate final validation metrics
        validation_metrics = evaluate_model(
            y_true=y_val,
            y_pred=y_val_pred,
        )

        results.append(
            {
                "Model": model_name,
                "Features": ", ".join(feature_cols),
                "Number of features": len(feature_cols),
                "Train RMSE": train_metrics["RMSE"],
                "Validation RMSE": validation_metrics["RMSE"],
                "Train MAE": train_metrics["MAE"],
                "Validation MAE": validation_metrics["MAE"],
                "Train R2": train_metrics["R2"],
                "Validation R2": validation_metrics["R2"],
                "RMSE Gap": (
                    validation_metrics["RMSE"]
                    - train_metrics["RMSE"]
                ),
            }
        )

        trained_models[model_name] = model

        evaluation_data[model_name] = {
            "features": feature_cols,
            "X_train": X_train,
            "y_train": y_train,
            "y_train_pred": y_train_pred,
            "X_val": X_val,
            "y_val": y_val,
            "y_val_pred": y_val_pred,
        }

    results_df = pd.DataFrame(results)

    # Keep the original feature-set order
    results_df["Train RMSE Change"] = (
        results_df["Train RMSE"].diff()
    )

    results_df["Validation RMSE Change"] = (
        results_df["Validation RMSE"].diff()
    )


    results_df["Train Loss Improved"] = (
        results_df["Train RMSE Change"]
        .lt(0)
        .astype("boolean")
    )

    results_df["Validation Loss Improved"] = (
        results_df["Validation RMSE Change"]
        .lt(0)
        .astype("boolean")
    )


    results_df.loc[
        results_df["Train RMSE Change"].isna(),
        "Train Loss Improved",
    ] = pd.NA

    results_df.loc[
        results_df["Validation RMSE Change"].isna(),
        "Validation Loss Improved",
    ] = pd.NA

    return (
        results_df,
        trained_models,
        evaluation_data,
    )