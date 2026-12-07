"""Train baseline credit-risk pipelines on the German Credit dataset.

The held-out partition is reserved for a later evaluation milestone. This
module creates its row indices for isolation checks but never reads held-out
feature rows, predicts on them, or calculates test metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "german_credit_data.csv"
TARGET_COLUMN = "Risk"
TARGET_MAPPING = {"good": 0, "bad": 1}
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_dataset(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the German Credit CSV and remove its exported row-number column."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    unnamed_columns = [
        column for column in data.columns if str(column).startswith("Unnamed:")
    ]
    if unnamed_columns:
        data = data.drop(columns=unnamed_columns)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'.")
    if data.empty:
        raise ValueError("Dataset must contain at least one row.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'Risk' must not contain missing values.")

    unexpected_labels = set(data[TARGET_COLUMN].unique()) - set(TARGET_MAPPING)
    if unexpected_labels:
        raise ValueError(
            "Risk labels must be 'good' or 'bad'; "
            f"unexpected values: {sorted(unexpected_labels, key=str)}"
        )
    return data


def make_split_indices(
    labels: pd.Series | np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stratified row indices without materialising held-out features."""
    labels_array = np.asarray(labels)
    if labels_array.ndim != 1:
        raise ValueError("labels must be one-dimensional.")
    if len(labels_array) < 2:
        raise ValueError("At least two rows are required for a train/test split.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1.")

    indices = np.arange(len(labels_array))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels_array,
    )
    return train_indices, test_indices


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build type-aware preprocessing that will be fitted inside each pipeline."""
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("At least one feature column is required.")
    return ColumnTransformer(transformers=transformers)


def train_baselines(
    data_path: str | Path = DEFAULT_DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fit logistic-regression and random-forest baselines on training rows.

    The returned test indices support split-isolation verification only. The
    held-out feature rows are deliberately not selected or passed to a model.
    No test predictions or test metrics are produced here.
    """
    data = load_dataset(data_path)
    y = data[TARGET_COLUMN].map(TARGET_MAPPING).astype("int64")
    X = data.drop(columns=[TARGET_COLUMN])

    train_indices, test_indices = make_split_indices(
        y, test_size=test_size, random_state=random_state
    )

    # Only training rows are selected for model fitting.
    X_train = X.iloc[train_indices].copy()
    y_train = y.iloc[train_indices].copy()

    models: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(X_train)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1_000, random_state=random_state),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(X_train)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return {
        "models": models,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "target_mapping": TARGET_MAPPING.copy(),
        "random_state": random_state,
        "test_size": test_size,
    }


if __name__ == "__main__":
    result = train_baselines()
    print(f"Trained {len(result['models'])} baseline pipelines.")
    print(f"Training rows: {len(result['train_indices'])}")
    print(f"Held-out rows reserved: {len(result['test_indices'])}")
    print("No held-out predictions or evaluation metrics were calculated.")
