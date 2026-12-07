import numpy as np
import pandas as pd

from src.train import make_split_indices, train_baselines


def test_train_and_held_out_indices_do_not_overlap():
    labels = pd.Series([0, 1] * 50)
    train_indices, test_indices = make_split_indices(
        labels, test_size=0.2, random_state=42
    )

    assert set(train_indices).isdisjoint(set(test_indices))
    assert set(train_indices) | set(test_indices) == set(range(len(labels)))


def test_split_is_reproducible_with_fixed_seed():
    labels = np.array([0, 1] * 40)
    first = make_split_indices(labels, random_state=42)
    second = make_split_indices(labels, random_state=42)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_training_result_exposes_only_indices_for_held_out_partition():
    result = train_baselines()

    train_indices = set(result["train_indices"].tolist())
    held_out_indices = set(result["test_indices"].tolist())

    assert train_indices.isdisjoint(held_out_indices)
    assert train_indices | held_out_indices == set(range(1_000))
    # The return contract intentionally contains no held-out feature/label data.
    assert "X_test" not in result
    assert "y_test" not in result
    assert "test_predictions" not in result
    assert "test_metrics" not in result
