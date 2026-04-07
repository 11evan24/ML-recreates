# ML-recreates

Recreating core machine learning algorithms from scratch using Python and NumPy.

## Project structure

```
ML-recreates/
├── data/               # Datasets and data loading utilities
├── models/
│   ├── linear_regression.py    # Linear regression (gradient descent)
│   ├── logistic_regression.py  # Binary logistic regression
│   └── neural_network.py       # Feedforward neural network (1 hidden layer)
├── utils/
│   ├── preprocessing.py        # Normalisation, train/test split
│   └── metrics.py              # MSE, R², accuracy
├── examples/
│   └── linear_regression_example.py
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Run example

```bash
python examples/linear_regression_example.py
```
