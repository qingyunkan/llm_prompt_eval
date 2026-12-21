"""Test whether the accuracy gaps between strategies are larger than chance"""

from itertools import combinations

import numpy as np
from scipy.stats import binomtest

from src.analyse import load_predictions

SEED = 42
N_BOOTSTRAP = 10_000


def bootstrap_ci(value: np.ndarray) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval for the mean."""
    rng = np.random.default_rng(SEED)
    samples = rng.choice(value, size=(N_BOOTSTRAP, len(value)), replace=True)
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return low, high


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar text on two paried arrays of 0/1 outcomes."""
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue
    return only_a, only_b, p_value


def main() -> None:
    outcomes = load_predictions().pivot(index="id", columns="strategy", values="correct")

    print("Accuracy with 95% confidence interval")
    for name in outcomes.columns:
        values = outcomes[name].to_numpy()
        low, high = bootstrap_ci(values)
        print(f"{name:10s} {values.mean():.3f} [{low:.3f}, {high:.3f}]")

    print("\nPaired comparisons")
    for first, second in combinations(outcomes.columns, 2):
        a, b = outcomes[first].to_numpy(), outcomes[second].to_numpy()
        only_a, only_b, p_value = mcnemar_exact(a, b)
        low, high = bootstrap_ci(a - b)
        print(
            f"{first} vs {second}: only {first} right = {only_a}, "
            f"only {second} right = {only_b}, p = {p_value:.3f}, "
            f"difference CI [{low:+.3f}, {high:+.3f}]"
        )


if __name__ == "__main__":
    main()