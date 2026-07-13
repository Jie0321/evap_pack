import joblib
import pandas as pd
import os

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def train_neural_network(
    X_train,
    y_train,
    random_state=42,
    hidden_layer_sizes=(64, 32),
    alpha=0.001,
    learning_rate_init=0.0005,
    max_iter=3000,
):
    """
    Train a neural network regression model.

    StandardScaler is used because neural networks are sensitive
    to feature scales.
    """
    base_model = Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "mlp",
            MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                activation="relu",
                solver="adam",
                alpha=alpha,
                learning_rate_init=learning_rate_init,
                max_iter=max_iter,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=30,
                random_state=random_state,
            ),
        ),
    ])

    model = TransformedTargetRegressor(
        regressor=base_model,
        transformer=StandardScaler(),
    )

    model.fit(X_train, y_train)

    return model


def predict(model, X):
    """
    Predict evaporation rate.
    """
    return model.predict(X)


def save_model(model, filepath="../results/nn_model.joblib"):
    """
    Save trained model to file.
    """
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)
    joblib.dump(model, filepath)


def load_model(filepath):
    """
    Load trained model from file.
    """
    return joblib.load(filepath)