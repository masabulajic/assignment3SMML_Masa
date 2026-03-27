import numpy as np

from src.data_utils import (
    generate_synthetic_regression,
    load_real_regression_dataset,
    train_test_split_custom,
    standardize_train_test,
)
from src.experiments import run_ridge_experiment, save_results_to_csv, average_results
from src.plotting import (
    plot_metric_vs_lambda,
    plot_stability_vs_test_mse,
    plot_multiple_stability_curves,
)

lambda_grid = [0.0] + list(np.logspace(-4, 3, 10))

# 1. SYNTHETIC DATASET
print("\n SYNTHETIC DATASET")

synthetic_runs = []
synthetic_seeds = [42, 52, 62, 72, 82]

for seed in synthetic_seeds:
    X_syn, y_syn, w_true = generate_synthetic_regression(
        n_samples=80,
        n_features=80,
        n_informative=10,
        noise_std=5.0,
        correlation=0.9,
        random_seed=seed
    )

    X_train_syn, X_test_syn, y_train_syn, y_test_syn = train_test_split_custom(
        X_syn, y_syn, test_size=0.2, random_seed=seed
    )

    X_train_syn_std, X_test_syn_std, _, _ = standardize_train_test(
        X_train_syn, X_test_syn
    )

    results_syn_single = run_ridge_experiment(
        X_train_syn_std,
        y_train_syn,
        X_test_syn_std,
        y_test_syn,
        lambda_grid
    )

    synthetic_runs.append(results_syn_single)

results_syn = average_results(synthetic_runs)
save_results_to_csv(results_syn, "results/synthetic/results.csv")

plot_metric_vs_lambda(
    results_syn["lambda"],
    results_syn["train_mse"],
    "Synthetic Train MSE",
    save_path="figures/synthetic_train_mse.png"
)

plot_metric_vs_lambda(
    results_syn["lambda"],
    results_syn["test_mse"],
    "Synthetic Test MSE",
    save_path="figures/synthetic_test_mse.png"
)

plot_metric_vs_lambda(
    results_syn["lambda"],
    results_syn["stability"],
    "Synthetic Stability",
    save_path="figures/synthetic_stability.png"
)

plot_stability_vs_test_mse(
    results_syn["stability"],
    results_syn["test_mse"],
    save_path="figures/synthetic_stability_vs_test_mse.png"
)

# 2. DIABETES DATASET
print("\n DIABETES DATASET")

real_runs = []
real_seeds = [42, 52, 62, 72, 82]

for seed in real_seeds:
    X_real, y_real = load_real_regression_dataset()

    X_train_real, X_test_real, y_train_real, y_test_real = train_test_split_custom(
        X_real, y_real, test_size=0.2, random_seed=seed
    )

    X_train_real_std, X_test_real_std, _, _ = standardize_train_test(
        X_train_real, X_test_real
    )

    results_real_single = run_ridge_experiment(
        X_train_real_std,
        y_train_real,
        X_test_real_std,
        y_test_real,
        lambda_grid
    )

    real_runs.append(results_real_single)

results_real = average_results(real_runs)
save_results_to_csv(results_real, "results/diabetes/results.csv")

plot_metric_vs_lambda(
    results_real["lambda"],
    results_real["train_mse"],
    "Diabetes Train MSE",
    save_path="figures/diabetes_train_mse.png"
)

plot_metric_vs_lambda(
    results_real["lambda"],
    results_real["test_mse"],
    "Diabetes Test MSE",
    save_path="figures/diabetes_test_mse.png"
)

plot_metric_vs_lambda(
    results_real["lambda"],
    results_real["stability"],
    "Diabetes Stability",
    save_path="figures/diabetes_stability.png"
)

plot_stability_vs_test_mse(
    results_real["stability"],
    results_real["test_mse"],
    save_path="figures/diabetes_stability_vs_test_mse.png"
)

# 3. EXTENSION: EFFECT OF DATASET SIZE
print("\n EXTENSION: EFFECT OF DATASET SIZE ")

dataset_sizes = [40, 80, 160]
extension_results = {}
extension_seeds = [42, 52, 62, 72, 82]

for n_samples in dataset_sizes:
    print(f"\nSynthetic dataset with n_samples = {n_samples} ")

    ext_runs = []

    for seed in extension_seeds:
        X_ext, y_ext, _ = generate_synthetic_regression(
            n_samples=n_samples,
            n_features=80,
            n_informative=10,
            noise_std=5.0,
            correlation=0.9,
            random_seed=seed
        )

        X_train_ext, X_test_ext, y_train_ext, y_test_ext = train_test_split_custom(
            X_ext, y_ext, test_size=0.2, random_seed=seed
        )

        X_train_ext_std, X_test_ext_std, _, _ = standardize_train_test(
            X_train_ext, X_test_ext
        )

        results_ext_single = run_ridge_experiment(
            X_train_ext_std,
            y_train_ext,
            X_test_ext_std,
            y_test_ext,
            lambda_grid
        )

        ext_runs.append(results_ext_single)

    results_ext = average_results(ext_runs)
    extension_results[f"n={n_samples}"] = results_ext
    save_results_to_csv(results_ext, f"results/extension_n_{n_samples}/results.csv")

plot_multiple_stability_curves(
    extension_results,
    save_path="figures/extension_stability_vs_lambda.png"
)