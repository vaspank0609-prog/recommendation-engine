import pytest

from src.evaluation.metrics import precision_at_k, recall_at_k


def test_precision_at_k_counts_relevant_recommendations_in_top_k():
    assert precision_at_k([1, 2, 3, 4], {2, 3, 9}, k=3) == pytest.approx(2 / 3)


def test_recall_at_k_counts_found_relevant_items_over_all_relevant_items():
    assert recall_at_k([1, 2, 3, 4], {2, 3, 9, 10}, k=3) == pytest.approx(2 / 4)


def test_metrics_return_zero_for_empty_recommendations():
    assert precision_at_k([], {1, 2}, k=10) == 0.0
    assert recall_at_k([], {1, 2}, k=10) == 0.0


def test_recall_returns_zero_when_there_are_no_relevant_items():
    assert recall_at_k([1, 2], set(), k=2) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_metrics_return_zero_for_nonpositive_k(k):
    assert precision_at_k([1], {1}, k=k) == 0.0
    assert recall_at_k([1], {1}, k=k) == 0.0


def test_metrics_truncate_recommendations_at_k():
    recommendations = [1, 2, 3, 4]
    relevant = {3, 4}

    assert precision_at_k(recommendations, relevant, k=2) == 0.0
    assert recall_at_k(recommendations, relevant, k=2) == 0.0
