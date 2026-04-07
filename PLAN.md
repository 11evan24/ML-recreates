# ML-recreates — Implementation Plan

A phased plan for recreating core Machine Learning algorithms from scratch using **Python**, **SQL**, and **Mathematics**.

---

## Phase 1 — Math & Statistics Foundations

> Goal: Build the mathematical toolkit needed for every algorithm that follows.

### 1.1 Linear Algebra
- [ ] Vector operations (dot product, cross product, norms)
- [ ] Matrix operations (multiplication, transpose, inverse)
- [ ] Eigenvalues and eigenvectors
- [ ] Singular Value Decomposition (SVD)

### 1.2 Calculus
- [ ] Derivatives and partial derivatives
- [ ] Gradient computation (numerical & analytical)
- [ ] Chain rule for backpropagation
- [ ] Optimization via gradient descent (batch, stochastic, mini-batch)

### 1.3 Probability & Statistics
- [ ] Descriptive statistics (mean, variance, std, skewness, kurtosis)
- [ ] Probability distributions (Normal, Binomial, Poisson, Bernoulli)
- [ ] Bayes' theorem
- [ ] Maximum Likelihood Estimation (MLE)
- [ ] Hypothesis testing and confidence intervals

**Deliverables:** `01_math_foundations/` — pure-Python utility modules with unit tests.

---

## Phase 2 — Data Preprocessing & SQL

> Goal: Learn to clean, transform, and explore data using SQL and Python.

### 2.1 SQL for ML
- [ ] Exploratory Data Analysis (EDA) queries (group by, aggregations)
- [ ] Handling missing values in SQL
- [ ] Feature engineering with SQL window functions
- [ ] Joining datasets and creating training/test splits via SQL

### 2.2 Python Preprocessing
- [ ] Missing value imputation (mean, median, mode, KNN)
- [ ] Outlier detection (IQR, Z-score)
- [ ] Feature scaling (Min-Max normalization, Standardization)
- [ ] Encoding categorical variables (one-hot, label, target encoding)
- [ ] Train/validation/test split utilities

**Deliverables:** `02_data_preprocessing/` — SQL scripts and Python preprocessing pipeline.

---

## Phase 3 — Supervised Learning

> Goal: Implement and evaluate classical supervised learning algorithms.

### 3.1 Regression
- [ ] Simple Linear Regression (OLS closed form)
- [ ] Multiple Linear Regression
- [ ] Ridge Regression (L2 regularization)
- [ ] Lasso Regression (L1 regularization)
- [ ] Polynomial Regression

### 3.2 Classification
- [ ] Logistic Regression (binary and multiclass via softmax)
- [ ] Naive Bayes (Gaussian, Multinomial, Bernoulli)
- [ ] K-Nearest Neighbors (KNN)
- [ ] Decision Tree (CART algorithm — Gini impurity & entropy)
- [ ] Support Vector Machine (SVM) with kernel trick

### 3.3 Evaluation Metrics
- [ ] Regression: MAE, MSE, RMSE, R²
- [ ] Classification: Accuracy, Precision, Recall, F1, ROC-AUC
- [ ] Cross-validation (k-fold, stratified k-fold)
- [ ] Confusion matrix

**Deliverables:** `03_supervised_learning/` — one module per algorithm with a demo notebook.

---

## Phase 4 — Unsupervised Learning

> Goal: Implement algorithms that find structure in unlabelled data.

### 4.1 Clustering
- [ ] K-Means (Lloyd's algorithm)
- [ ] K-Means++ initialization
- [ ] DBSCAN (density-based clustering)
- [ ] Hierarchical Agglomerative Clustering

### 4.2 Dimensionality Reduction
- [ ] Principal Component Analysis (PCA) — via SVD
- [ ] t-SNE (t-distributed Stochastic Neighbor Embedding)
- [ ] Linear Discriminant Analysis (LDA)

### 4.3 Density Estimation
- [ ] Kernel Density Estimation (KDE)
- [ ] Gaussian Mixture Models (GMM) via EM algorithm

**Deliverables:** `04_unsupervised_learning/` — modules + visualisation notebooks.

---

## Phase 5 — Neural Networks

> Goal: Build neural networks from scratch — no PyTorch or TensorFlow.

### 5.1 Fundamentals
- [ ] Perceptron (single neuron)
- [ ] Multi-Layer Perceptron (MLP) — forward pass
- [ ] Backpropagation algorithm (chain rule applied)
- [ ] Activation functions: Sigmoid, ReLU, Tanh, Softmax, Leaky ReLU

### 5.2 Training Techniques
- [ ] Loss functions: MSE, Binary Cross-Entropy, Categorical Cross-Entropy
- [ ] Optimizers: SGD, Momentum, RMSProp, Adam
- [ ] Batch normalization
- [ ] Dropout regularization
- [ ] Early stopping

### 5.3 Architectures
- [ ] Feedforward network for regression
- [ ] Feedforward network for classification (MNIST digit recognition)
- [ ] Convolutional layer (Conv2D) implementation
- [ ] Simple CNN for image classification

**Deliverables:** `05_neural_networks/` — a mini deep-learning framework built step by step.

---

## Phase 6 — Advanced & Ensemble Methods

> Goal: Combine models and explore modern techniques.

### 6.1 Ensemble Methods
- [ ] Bagging (Bootstrap Aggregation)
- [ ] Random Forest (bagging + feature subsampling)
- [ ] AdaBoost (adaptive boosting)
- [ ] Gradient Boosting Machine (GBM)
- [ ] XGBoost (simplified version from scratch)

### 6.2 Probabilistic & Bayesian Methods
- [ ] Bayesian Linear Regression
- [ ] Gaussian Processes (GP) — regression
- [ ] Markov Chain Monte Carlo (MCMC) sampling

### 6.3 Sequence & Time-Series
- [ ] Moving average and exponential smoothing
- [ ] ARIMA model
- [ ] Recurrent Neural Network (RNN) from scratch
- [ ] Long Short-Term Memory (LSTM) from scratch

**Deliverables:** `06_advanced_methods/` — implementations with comparison notebooks.

---

## Conventions

| Item | Convention |
|------|-----------|
| Language | Python 3.10+ |
| Dependencies | NumPy and Pandas only (no sklearn, no torch) |
| Code style | PEP 8, type hints encouraged |
| Tests | `pytest` unit tests alongside each module |
| Notebooks | One Jupyter notebook per algorithm for demo/visualisation |
| SQL | SQLite compatible; scripts stored in `02_data_preprocessing/sql/` |

---

## Progress Legend

| Symbol | Meaning |
|--------|---------|
| 🔲 | Not started |
| 🚧 | In progress |
| ✅ | Complete |

---

*Last updated: 2026-04-07*
