# Evaporation Model

A Python package for predicting the evaporation rate during **Black Soldier Fly Larvae (BSFL) rearing** using a neural network surrogate model trained on experimental measurements.

The package provides a complete workflow for data preprocessing, feature engineering, model training, evaluation, and visualization, making it suitable for developing surrogate models for CFD simulations and environmental analysis.

---

## Features

- Data loading and preprocessing
- Feature engineering for evaporation prediction
- Neural network regression model
- Model evaluation using multiple performance metrics
- Visualization of prediction results and model performance
- Example notebooks for model training and feature comparison

---

## Project Structure

```text
evap_pack_project/
│
├── data/
│   ├── processed/
│   └── EvaData_v6_11-12.csv
│
├── evap_pack/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── evaluate.py
│   └── visualize.py
│
├── examples/
│   ├── train_example.ipynb
│   └── feature_set_comparison_example.ipynb
│
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_model.py
│   ├── test_evaluate.py
│   └── test_visualize.py
│
├── results/
│
├── pyproject.toml
├── README.md
└── LICENSE

```

---

## Model Overview

The neural network is implemented using **Scikit-learn's MLPRegressor**.

### Input Features

The model uses four environmental variables:

- Tray temperature ($T_{tray}$)
- Air velocity ($v_{air}$)
- Relative humidity (RH)
- Saturation vapour pressure ($e_s$)

### Output

- Evaporation rate ($\dot{m}$)

### Network Architecture

```
Input (4)

      │

Hidden Layer (64, ReLU)

      │

Hidden Layer (32, ReLU)

      │

Output (Evaporation Rate)
```

---

## Package Modules

### `data.py`

Functions for loading and preprocessing experimental datasets.

### `features.py`

Feature engineering, including generation of derived variables and preparation of training data.

### `model.py`

Construction and prediction of the neural network model.

### `evaluate.py`

Performance evaluation including:

- RMSE
- MAE
- R² score

### `visualize.py`

Visualization functions including:

- Measured vs Predicted
- Residual Plot
- Error Distribution
- Training Loss Curve

---

## Installation

Clone the repository

```bash
git clone <repository_url>
cd evap_pack_project
```

Install the package

```bash
pip install -e .
```

---

## Example Usage

```python
from evap_pack.data import load_data
from evap_pack.features import create_features
from evap_pack.model import train_model

df = load_data("data/EvaData_v6_11-12.csv")

X, y = create_features(df)

model = train_model(X, y)
```

Complete examples are available in:

- `examples/train_example.ipynb`
- `examples/feature_set_comparison_example.ipynb`

---

## Dependencies

- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

All dependencies are automatically installed through `pyproject.toml`.

---

## Applications

This package was developed to construct a surrogate evaporation model for CFD simulations of the microclimate during Black Soldier Fly Larvae rearing.

The trained neural network can rapidly predict evaporation rates from environmental conditions without repeatedly performing laboratory experiments.

---

## Author

Jie Yuan

---

## License

This project is released under the MIT License.