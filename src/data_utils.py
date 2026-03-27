import numpy as np
from sklearn.datasets import load_diabetes


def generate_synthetic_regression(
    n_samples=120,
    n_features=50,
    n_informative=10,
    noise_std=3.0,
    correlation=0.8,
    random_seed=42
):
    rng = np.random.default_rng(random_seed)

    idx = np.arange(n_features)
    cov = correlation ** np.abs(np.subtract.outer(idx, idx))

    X = rng.multivariate_normal(
        mean=np.zeros(n_features),
        cov=cov,
        size=n_samples
    )

    w_true = np.zeros(n_features)
    w_true[:n_informative] = np.linspace(3.0, 0.5, n_informative)

    noise = rng.normal(loc=0.0, scale=noise_std, size=n_samples)
    y = X @ w_true + noise

    return X, y, w_true


def load_real_regression_dataset():
    data = load_diabetes()
    X = data.data
    y = data.target
    return X, y


def train_test_split_custom(X, y, test_size=0.2, random_seed=42, shuffle=True):
    n_samples = X.shape[0]
    indices = np.arange(n_samples)

    if shuffle:
        rng = np.random.default_rng(random_seed)
        rng.shuffle(indices)

    test_count = int(n_samples * test_size)

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


def standardize_train_test(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0

    X_train_std = (X_train - mean) / std
    X_test_std = (X_test - mean) / std

    return X_train_std, X_test_std, mean, std