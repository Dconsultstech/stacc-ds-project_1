# Baseline training design

## Components

- `german_credit_data.csv`: the repository's 1,000-row German Credit dataset. `Risk` is the target (`good` / `bad`).
- `src/train.py`: validates and loads the data, maps the target, creates deterministic stratified row indices, builds preprocessing/model pipelines and fits the two baselines.
- `tests/test_train.py`: checks the dataset contract, target mapping, and successful fitting of both baseline pipelines.
- `tests/test_split_isolation.py`: checks that training and held-out row indices are disjoint, exhaustive and reproducible.
- `.github/workflows/ci.yml`: runs pytest in the existing GitHub Actions job named `test`.

## Data flow

1. Read the CSV and remove the exported `Unnamed: 0` row-number column.
2. Validate that `Risk` exists, has no missing values and contains only `good` or `bad`.
3. Map `good` to `0` and `bad` to `1`; keep the target separate from the features.
4. Create a stratified 80/20 split of row indices with `random_state=42`.
5. Select only training rows for model fitting. The held-out feature rows are not selected, transformed, predicted on or scored in this milestone.
6. Fit two independent scikit-learn pipelines. Numeric columns receive median imputation and standardisation; categorical columns receive most-frequent imputation and one-hot encoding. Each model's preprocessing is fitted within its pipeline on training rows only.
7. Return the fitted pipelines and split indices. The held-out indices exist solely to verify split isolation and reserve those rows for a later evaluation milestone.

## Failure modes

- Missing dataset file, missing `Risk` column, empty dataset, missing target labels or unexpected target values stop execution with a clear error.
- Missing feature values are imputed within the training-fitted preprocessing pipeline. Unseen categorical values are ignored by the one-hot encoder rather than causing prediction-time failure.
- A too-small or invalid split, or a split that cannot be stratified, is rejected by input validation or scikit-learn rather than silently changing the split.
- The dataset's field-timing metadata is not included. If a feature was recorded after the intended prediction point, it could cause leakage; feature availability must be verified before operational use.
- The dataset is small and its labels are historical categories. Performance and generalisability are not established by fitting these baselines.
- No held-out performance, threshold or deployment claim is made in this milestone.

## Cost

A false negative is a `bad` applicant predicted as `good`, potentially exposing the lender to credit loss. A false positive is a `good` applicant predicted as `bad`, potentially excluding or delaying a creditworthy applicant. The repository and dataset do not provide defensible monetary costs for either error. Business stakeholders must supply cost assumptions in declared units before cost-based threshold selection. This milestone trains baselines only and does not choose a threshold.
