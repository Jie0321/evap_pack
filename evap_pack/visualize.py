import matplotlib.pyplot as plt


def plot_true_vs_predicted(y_true, y_pred):
    """
    Plot measured evaporation rate against predicted evaporation rate.
    """
    plt.figure(figsize=(6, 6))

    plt.scatter(y_true, y_pred)

    plt.xlabel("True m_dot")
    plt.ylabel("Predicted m_dot")
    plt.title("Measured vs Predicted Evaporation Rate")

    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())

    plt.plot([min_value, max_value], [min_value, max_value])

    plt.tight_layout()
    plt.show()


def plot_error_distribution(y_true, y_pred, bins=30):
    """
    Plot distribution of prediction errors.
    """
    errors = y_true - y_pred

    plt.figure(figsize=(6, 4))

    plt.hist(errors, bins=bins)

    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
    plt.title("Error Distribution")

    plt.tight_layout()
    plt.show()


def plot_prediction_over_index(y_true, y_pred):
    """
    Plot Measured vs predicted evaporation rate over sample index.
    """
    plt.figure(figsize=(8, 4))

    plt.plot(y_true.values[:200], label="True")
    plt.plot(y_pred[:200], label="Predicted")

    plt.xlabel("Sample Index")
    plt.ylabel("m_dot")
    plt.title("Measured vs Predicted Evaporation Rate")

    plt.legend()
    plt.tight_layout()
    plt.show()
    
    
def plot_training_loss(model):
    """
    Plot the training loss curve of the neural network model.
    """

    mlp = model.regressor_.named_steps["mlp"]

    plt.figure(figsize=(6, 4))

    plt.plot(mlp.loss_curve_)

    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")

    plt.tight_layout()
    plt.show()

from matplotlib.ticker import ScalarFormatter


def plot_feature_comparison(
    summary_results,
    metric="Mean_RMSE",
    error="Std_RMSE",
    figsize=(8, 5),
    model_labels=None,
    show_values=True,
    save_path=None,
    dpi=300,
):
    """
    Plot the mean model performance with standard-deviation error bars.

    Parameters
   
    """
    required_columns = ["Model", metric, error]

    missing_columns = [
        column
        for column in required_columns
        if column not in summary_results.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in summary_results: {missing_columns}"
        )

    plot_data = (
        summary_results
        .sort_values(metric, ascending=True)
        .copy()
    )

    if model_labels is None:
        model_labels = {
            "T, v, RH": "Base",
            "T, v, RH + es": "Base + es",
            "T, v, RH + es + humidity difference": "Base + VPD",
        }

    plot_data["Display label"] = (
        plot_data["Model"]
        .replace(model_labels)
    )

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(
        plot_data["Display label"],
        plot_data[metric],
        yerr=plot_data[error],
        capsize=5,
    )

    metric_label = metric.replace("_", " ")
    error_label = error.replace("_", " ")

    ax.set_xlabel("Feature set")
    ax.set_ylabel(metric_label)
    ax.set_title(f"{metric_label} Comparison")

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    ax.set_axisbelow(True)

    # Scientific notation is useful for small values such as RMSE.
    if "RMSE" in metric.upper() or "MAE" in metric.upper():
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        ax.yaxis.set_major_formatter(formatter)

    if show_values:
        maximum_value = (
            plot_data[metric] + plot_data[error]
        ).max()

        label_offset = maximum_value * 0.015

        for bar, value in zip(
            bars,
            plot_data[metric],
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + label_offset,
                f"{value:.3e}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_ylim(
            0,
            maximum_value * 1.12,
        )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
        )

    return fig, ax