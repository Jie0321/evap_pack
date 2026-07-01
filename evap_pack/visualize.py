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

