from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.train import DEFAULT_DATA_PATH, load_dataset, train_baselines


def test_load_dataset_uses_risk_target_and_drops_exported_index():
    data = load_dataset(DEFAULT_DATA_PATH)

    assert "Risk" in data.columns
    assert not any(str(column).startswith("Unnamed:") for column in data.columns)
    assert set(data["Risk"].unique()) == {"good", "bad"}


def test_two_baseline_pipelines_train_on_german_credit_data():
    result = train_baselines()

    assert set(result["models"]) == {"logistic_regression", "random_forest"}
    assert len(result["train_indices"]) == 800
    assert len(result["test_indices"]) == 200
    for pipeline in result["models"].values():
        assert isinstance(pipeline, Pipeline)
        assert hasattr(pipeline.named_steps["classifier"], "classes_")
        assert list(pipeline.named_steps["classifier"].classes_) == [0, 1]


def test_target_mapping_encodes_bad_as_positive_class(tmp_path: Path):
    fixture = pd.DataFrame(
        {
            "Age": [21, 30, 42, 55, 24, 38, 49, 61, 27, 33],
            "Housing": ["rent", "own"] * 5,
            "Risk": ["bad", "good"] * 5,
        }
    )
    csv_path = tmp_path / "small_credit.csv"
    fixture.to_csv(csv_path, index=False)

    result = train_baselines(csv_path, test_size=0.2, random_state=7)

    assert result["target_mapping"] == {"good": 0, "bad": 1}
    assert set(result["models"]) == {"logistic_regression", "random_forest"}


def test_loader_rejects_unknown_risk_label(tmp_path: Path):
    csv_path = tmp_path / "invalid.csv"
    pd.DataFrame({"Age": [25, 30], "Risk": ["good", "unknown"]}).to_csv(
        csv_path, index=False
    )

    with pytest.raises(ValueError, match="Risk labels"):
        load_dataset(csv_path)
