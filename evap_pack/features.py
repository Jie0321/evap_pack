import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

DEFAULT_FEATURES = [
    "Ttray",
    "vAir",
    "RH",
    "es",
]


FEATURE_SETS = {
    "T, v, RH": [
        "Ttray",
        "vAir",
        "RH",
    ],
    "T, v, RH + es": [
        "Ttray",
        "vAir",
        "RH",
        "es",
    ],
    "T, v, RH + es + humidity difference": [
        "Ttray",
        "vAir",
        "RH",
        "es",
        "humidity_difference",
    ],
}


def split_features_target(
        df,
        target_col="m_dot",
        feature_cols=None):
    """
    Split dataframe into model inputs and target.
    """

    if feature_cols is None:
        feature_cols = DEFAULT_FEATURES

    missing_columns = [
        column
        for column in feature_cols + [target_col]
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    return X, y


def split_train_test(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and test sets.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

def split_train_validation_test(
    X,
    y,
    test_size=0.2,
    validation_size=0.2,
    random_state=42,
):
    """
    Split data into training, validation, and test sets.

    By default, the final proportions are:

    - Training set: 60%
    - Validation set: 20%
    - Test set: 20%

    """

    if test_size <= 0 or validation_size <= 0:
        raise ValueError(
            "test_size and validation_size must be greater than 0."
        )

    if test_size + validation_size >= 1:
        raise ValueError(
            "test_size + validation_size must be less than 1."
        )

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    validation_ratio = validation_size / (1 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_ratio,
        random_state=random_state,
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    )

def add_features(df):
    """
    Return the original dataframe.
    No additional features are generated.
    """
    return df.copy()


def add_humidity_difference(df):
    """
    Add humidity difference feature.

    Δe = es × (1 - RH/100)

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    """

    df = df.copy()

    df["humidity_difference"] = (
        df["es"] * (1 - df["RH"])
    )

    return df