import numpy as np


def add_intercept(X):
    n_samples = X.shape[0]
    intercept = np.ones((n_samples, 1))
    return np.hstack((intercept, X))


def fit_ridge_regression(X, y, lambda_):
    X_aug = add_intercept(X)
    n_features_aug = X_aug.shape[1]

    if lambda_ == 0.0:
        w, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
        return w

    D = np.eye(n_features_aug)
    D[0, 0] = 0.0  

    A = X_aug.T @ X_aug + lambda_ * D
    b = X_aug.T @ y

    w = np.linalg.solve(A, b)
    return w


def predict(X, w):
    X_aug = add_intercept(X)
    return X_aug @ w