# Regularization and Stability

This repository contains the implementation and experimental analysis for **Assignment 3 — Regularization and Stability** from the course *Statistical Methods for Machine Learning*.

The goal of this project is to study the relationship between regularization, algorithmic stability, and generalization performance, following the framework introduced in:

> Bousquet, O., & Elisseeff, A. (2002). *Stability and Generalization*. Journal of Machine Learning Research.

---

## Overview

In supervised learning, models are trained to minimize empirical risk, but good performance on training data does not always guarantee good generalization.

This project explores an alternative perspective based on **algorithmic stability**, which measures how sensitive a learning algorithm is to small changes in the training dataset.

We study how:

* increasing regularization affects stability
* stability relates to test error
* dataset size influences robustness

---

## Implemented Methods

The following models are implemented from scratch:

* **Ordinary Least Squares (OLS)**
* **Ridge Regression (L2 regularization)**

OLS is treated as a special case of ridge regression with λ = 0.

---

## Experiments

We perform experiments on:

### 1. Synthetic Dataset

* Generated using a linear model with Gaussian features
* Correlated features and additive noise
* Allows controlled analysis of model behavior

### 2. Real Dataset

* **Diabetes dataset** from `sklearn.datasets`

---

## Evaluation Metrics

For each value of the regularization parameter λ, we compute:

* Training MSE
* Test MSE
* Stability

### Stability Definition

Stability is estimated using a leave-one-out approach:

* Remove one training sample
* Retrain the model
* Measure change in predictions on a fixed test set

We use a transformed metric where:

* higher values = higher stability

---

## Experimental Setup

* Train/test split: **80/20**
* Multiple runs with different random seeds (averaged results)
* Regularization grid:

```bash
λ ∈ {0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100}
```

---

## Project Structure

```bash
.
├── src/
│   ├── data_utils.py
│   ├── models.py
│   ├── metrics.py
│   ├── experiments.py
│   ├── stability.py
│   └── plotting.py
│
├── results/
│   ├── synthetic/
│   ├── diabetes/
│   └── extension_*/
│
├── figures/
│   ├── synthetic_*.png
│   ├── diabetes_*.png
│   └── extension_*.png
│
├── report/
│   └── report.tex
│
├── main.py
├── requirements.txt
└── README.md
```

---

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run experiments:

```bash
python main.py
```

This will:

* generate datasets
* train models for different λ values
* compute metrics
* save results in `results/`
* generate plots in `figures/`

---

## Key Findings

* Increasing regularization improves stability
* Moderate stability leads to best generalization
* Too much regularization leads to underfitting
* Larger datasets naturally improve stability

---

## Report

The full report is available in:

```bash
report/report.pdf
```

---

## Declaration

This project is entirely my own work and follows the academic integrity guidelines of the course.

---

## Author

Maša Bulajić
University of Milan
Statistical Methods for Machine Learning
