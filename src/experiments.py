import os
import numpy as np
import pandas as pd

from src.models import fit_ridge_regression, predict
from src.metrics import mean_squared_error
from src.stability import compute_stability


def run_ridge_experiment(X_train, y_train, X_test, y_test, lambda_grid):
    
    results = {
        "lambda": [],
        "train_mse": [],
        "test_mse": [],
        "stability": [],
    }

    for lambda_ in lambda_grid:
        w = fit_ridge_regression(X_train, y_train, lambda_)

        y_train_pred = predict(X_train, w)
        y_test_pred = predict(X_test, w)

        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        stability = compute_stability(X_train, y_train, X_test, lambda_)

        results["lambda"].append(float(lambda_))
        results["train_mse"].append(float(train_mse))
        results["test_mse"].append(float(test_mse))
        results["stability"].append(float(stability))

        print(
            f"lambda={lambda_:>8} | "
            f"train_mse={train_mse:.6f} | "
            f"test_mse={test_mse:.6f} | "
            f"stability={stability:.6f}"
        )

    return results

def average_results(list_of_results):
    averaged = {
        "lambda": list_of_results[0]["lambda"],
        "train_mse": [],
        "test_mse": [],
        "stability": [],
    }

    n_runs = len(list_of_results)

    for i in range(len(averaged["lambda"])):
        averaged["train_mse"].append(
            float(np.mean([res["train_mse"][i] for res in list_of_results]))
        )
        averaged["test_mse"].append(
            float(np.mean([res["test_mse"][i] for res in list_of_results]))
        )
        averaged["stability"].append(
            float(np.mean([res["stability"][i] for res in list_of_results]))
        )

    return averaged

def save_results_to_csv(results, save_path):
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)