import numpy as np
from src.models import fit_ridge_regression, predict


def compute_stability(X_train, y_train, X_test, lambda_):
    n = X_train.shape[0]

    w_full = fit_ridge_regression(X_train, y_train, lambda_)
    y_pred_full = predict(X_test, w_full)

    prediction_changes = []

    for i in range(n):
        X_train_minus_i = np.delete(X_train, i, axis=0)
        y_train_minus_i = np.delete(y_train, i, axis=0)

        w_minus_i = fit_ridge_regression(X_train_minus_i, y_train_minus_i, lambda_)
        y_pred_minus_i = predict(X_test, w_minus_i)

        change_i = np.mean((y_pred_minus_i - y_pred_full) ** 2)
        prediction_changes.append(change_i)

    avg_change = float(np.mean(prediction_changes))

    stability = 1.0 / (1.0 + avg_change)

    return stability