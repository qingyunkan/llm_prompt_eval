import numpy as np
import pytest

from src.significance import bootstrap_ci, mcnemar_exact


def test_mcnemar_counts_and_p_value():
    a = np.array([1] * 5 + [0] * 2 + [1] * 3)
    b = np.array([0] * 5 + [1] * 2 + [1] * 3)
    only_a, only_b, p_value = mcnemar_exact(a, b)
    assert (only_a, only_b) == (5, 2)
    assert p_value == pytest.approx(0.453, abs=0.001)


def test_mcnemar_with_no_disagreements_gives_p_one():
    a = np.array([1, 0, 1])
    assert mcnemar_exact(a, a) == (0, 0, 1.0)


def test_bootstrap_interval_contains_the_mean():
    values = np.array([1] * 90 + [0] * 10)
    low, high = bootstrap_ci(values)
    assert low < 0.9 < high