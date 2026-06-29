"""
Functions for loading, cleaning, and saving evaporation data.
"""

from pathlib import Path

import pandas as pd


def load_data(filepath):
    """
    Load evaporation dataset from a CSV file.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """
    return pd.read_csv(filepath)


def clean_data(df):
    """
    Clean the evaporation dataset.

    Operations
    ----------
    - Remove duplicated rows.
    - Remove rows containing missing values.
    - Reset the index.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw dataset.

    Returns
    -------
    pandas.DataFrame
        Cleaned dataset.
    """
    df = df.copy()

    df = df.drop_duplicates()

    df = df.dropna()

    df = df.reset_index(drop=True)

    return df


def save_data(df, filepath):
    """
    Save processed dataset to CSV.

    Parameters
    ----------
    df : pandas.DataFrame
        Data to save.
    filepath : str or Path
        Output file path.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(filepath, index=False)