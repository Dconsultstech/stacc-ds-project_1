# Problem framing

## User

The primary user is a credit/risk analyst reviewing an applicant's credit-risk profile. The model is a decision-support tool; it does not make or automatically approve or reject a credit application.

## Target

The target is the dataset's `Risk` column. The existing labels are `good` and `bad`; the training code maps `good` to `0` and `bad` to `1`. The positive class therefore represents the higher-risk (`bad`) outcome in this dataset. This is a prediction of the supplied historical label, not a guarantee of future repayment behaviour.

## Prediction time

For this learning exercise, the intended prediction point is during application assessment, before a credit decision is made. Candidate inputs are the fields supplied in `german_credit_data.csv`: age, sex, job, housing, savings account, checking account, credit amount, duration and purpose. This timing is an explicit modelling assumption; the repository does not include a data dictionary establishing when every field was recorded. Before operational use, the organisation must verify that every feature was available at the stated decision time and remove any post-decision information.

## Cost of errors

- **False negative:** an applicant labelled `bad` is predicted `good`. A risky application may receive less scrutiny, creating potential credit loss.
- **False positive:** an applicant labelled `good` is predicted `bad`. A potentially creditworthy applicant may face delay, additional checks or an unjustified decline.

Both errors matter. Their monetary costs are not supplied by this dataset or repository, so no currency amounts or cost ratio are claimed. A business owner must define and document the cost assumptions before threshold selection. Correct classifications have zero error cost in the later decision-cost exercise.

## Baseline

Train two reproducible scikit-learn pipelines using the same stratified 80/20 split and fixed random seed (`42`):

1. Logistic Regression, with median/mode imputation, standardisation of numeric features and one-hot encoding of categorical features.
2. Random Forest, using the same preprocessing and a fixed random seed.

Preprocessing is part of each pipeline and is fitted only on the training partition. The held-out 20% is reserved for a later evaluation milestone; this milestone does not calculate test predictions or metrics and does not select a model based on held-out performance.
