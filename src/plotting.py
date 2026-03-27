import os
import numpy as np
import matplotlib.pyplot as plt


def plot_metric_vs_lambda(lambda_values, metric_values, metric_name, save_path=None):
    lambda_values = np.array(lambda_values, dtype=float)
    metric_values = np.array(metric_values, dtype=float)

    plt.figure(figsize=(7, 5))
    plt.plot(lambda_values, metric_values, marker="o")
    plt.xscale("symlog", linthresh=1e-4)
    plt.xlabel("Lambda")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} vs Lambda")
    plt.grid(True)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def plot_stability_vs_test_mse(stability_values, test_mse_values, save_path=None):
    stability_values = np.array(stability_values, dtype=float)
    test_mse_values = np.array(test_mse_values, dtype=float)

    plt.figure(figsize=(7, 5))
    plt.scatter(stability_values, test_mse_values)
    plt.xlabel("Stability")
    plt.ylabel("Test MSE")
    plt.title("Stability vs Test MSE")
    plt.grid(True)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def plot_multiple_stability_curves(results_dict, save_path=None):
    plt.figure(figsize=(7, 5))

    for label, results in results_dict.items():
        lambda_values = np.array(results["lambda"], dtype=float)
        stability_values = np.array(results["stability"], dtype=float)

        plt.plot(lambda_values, stability_values, marker="o", label=label)

    plt.xscale("symlog", linthresh=1e-4)
    plt.xlabel("Lambda")
    plt.ylabel("Stability")
    plt.title("Stability vs Lambda for Different Dataset Sizes")
    plt.grid(True)
    plt.legend()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()