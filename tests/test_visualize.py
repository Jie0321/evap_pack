import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from evap_pack.model import train_neural_network
from evap_pack.visualize import (
    plot_error_distribution,
    plot_residuals,
    plot_training_loss,
    plot_true_vs_predicted,
)


def make_regression_data(n_samples=100, random_state=42):
    """Create a small reproducible dataset for model training."""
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


def make_true_pred_pair(n_samples=100, noise=0.05, random_state=0):
    """Create a small reproducible y_true / y_pred pair for plotting tests."""
    rng = np.random.default_rng(random_state)

    y_true = rng.uniform(0.0, 5.0, n_samples)
    y_pred = y_true + rng.normal(0.0, noise, n_samples)

    return y_true, y_pred


@pytest.fixture(autouse=True)
def close_figures():
    """Close any figures created during a test so they don't pile up."""
    yield
    plt.close("all")


def test_plot_true_vs_predicted_saves_file_and_labels_axes(tmp_path):
    y_true, y_pred = make_true_pred_pair()

    fig, ax = plot_true_vs_predicted(
        y_true,
        y_pred,
        save_dir=str(tmp_path),
        filename="true_vs_predicted.png",
    )

    assert (tmp_path / "true_vs_predicted.png").exists()
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Measured $m_{dot}$"
    assert ax.get_ylabel() == "Predicted $m_{dot}$"
    assert ax.get_title() == "Measured vs Predicted"


def test_plot_true_vs_predicted_diagonal_spans_data_range(tmp_path):
    y_true, y_pred = make_true_pred_pair()

    _, ax = plot_true_vs_predicted(y_true, y_pred, save_dir=str(tmp_path))

    expected_min = min(y_true.min(), y_pred.min())
    expected_max = max(y_true.max(), y_pred.max())
    diagonal = ax.lines[0]

    assert_allclose(diagonal.get_xdata(), [expected_min, expected_max])
    assert_allclose(diagonal.get_ydata(), [expected_min, expected_max])


def test_plot_error_distribution_saves_file_and_labels_axes(tmp_path):
    y_true, y_pred = make_true_pred_pair()

    fig, ax = plot_error_distribution(
        y_true,
        y_pred,
        bins=15,
        save_dir=str(tmp_path),
        filename="error_distribution.png",
    )

    assert (tmp_path / "error_distribution.png").exists()
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Prediction Error"
    assert ax.get_ylabel() == "Frequency"
    assert len(ax.patches) == 15


def test_plot_residuals_saves_file_and_labels_axes(tmp_path):
    y_true, y_pred = make_true_pred_pair()

    fig, ax = plot_residuals(
        y_true,
        y_pred,
        save_dir=str(tmp_path),
        filename="residual_plot.png",
    )

    assert (tmp_path / "residual_plot.png").exists()
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Measured $m_{dot}$"
    assert ax.get_ylabel() == "Residual"

    plotted_residuals = np.asarray(ax.collections[0].get_offsets())[:, 1]
    assert_allclose(plotted_residuals, y_true - y_pred)


def test_plot_residuals_zero_reference_line(tmp_path):
    y_true, y_pred = make_true_pred_pair()

    _, ax = plot_residuals(y_true, y_pred, save_dir=str(tmp_path))

    zero_line = ax.lines[0]
    assert_allclose(zero_line.get_ydata(), [0.0, 0.0])


def test_plot_training_loss_saves_file_and_labels_axes(tmp_path):
    X, y = make_regression_data()
    model = train_neural_network(
        X,
        y,
        random_state=42,
        hidden_layer_sizes=(8, 4),
        max_iter=50,
    )

    fig, ax = plot_training_loss(
        model,
        save_dir=str(tmp_path),
        filename="training_loss.png",
    )

    assert (tmp_path / "training_loss.png").exists()
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Iteration"
    assert ax.get_ylabel() == "Loss"

    mlp = model.regressor_.named_steps["mlp"]
    plotted_loss = ax.lines[0].get_ydata()
    assert_allclose(plotted_loss, mlp.loss_curve_)


def test_plot_functions_create_missing_save_dir(tmp_path):
    y_true, y_pred = make_true_pred_pair(n_samples=20)
    save_dir = tmp_path / "nested" / "figures"

    assert not save_dir.exists()

    plot_true_vs_predicted(y_true, y_pred, save_dir=str(save_dir))

    assert save_dir.exists()
    assert (save_dir / "true_vs_predicted.png").exists()