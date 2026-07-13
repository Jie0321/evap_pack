import os

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np


def plot_true_vs_predicted(
    y_true,
    y_pred,
    save_dir="../results/figures",
    filename="true_vs_predicted.png",
    dpi=300,
):
    """
    Plot measured vs predicted evaporation rate.
    """

    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_true, y_pred, alpha=0.7)

    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        "r--",
        linewidth=1.5,
    )

    ax.set_xlabel("Measured $m_{dot}$")
    ax.set_ylabel("Predicted $m_{dot}$")
    ax.set_title("Measured vs Predicted")
    
    from matplotlib.ticker import ScalarFormatter, MaxNLocator

    # Use scientific notation
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))

    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)

    # Reduce the number of ticks
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, filename),
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.show()

    return fig, ax


def plot_error_distribution(
    y_true,
    y_pred,
    bins=30,
    save_dir="../results/figures",
    filename="error_distribution.png",
    dpi=300,
):
    """
    Plot histogram of prediction errors.
    """

    os.makedirs(save_dir, exist_ok=True)

    errors = y_true - y_pred

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(
        errors,
        bins=bins,
    )

    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")
    ax.set_title("Error Distribution")

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, filename),
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.show()

    return fig, ax


def plot_residuals(
    y_true,
    y_pred,
    save_dir="../results/figures",
    filename="residual_plot.png",
    dpi=300,
):
    """
    Plot residuals against measured values.
    """

    os.makedirs(save_dir, exist_ok=True)

    residuals = y_true - y_pred

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.scatter(
        y_true,
        residuals,
        alpha=0.7,
    )

    ax.axhline(
        y=0,
        color="red",
        linestyle="--",
        linewidth=1.5,
    )

    ax.set_xlabel("Measured $m_{dot}$")
    ax.set_ylabel("Residual")
    ax.set_title("Residual Plot")
    
    from matplotlib.ticker import ScalarFormatter, MaxNLocator

    # Use scientific notation
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))

    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)

    # Reduce the number of ticks
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, filename),
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.show()

    return fig, ax


def plot_training_loss(
    model,
    save_dir="../results/figures",
    filename="training_loss.png",
    dpi=300,
):
    """
    Plot neural network training loss.
    """

    os.makedirs(save_dir, exist_ok=True)

    mlp = model.regressor_.named_steps["mlp"]

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(mlp.loss_curve_)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curve")

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, filename),
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.show()

    return fig, ax

