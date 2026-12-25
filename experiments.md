# Experiments

## Setup

- Dataset: Titanic
- Metric: Accuracy
- Validation: Stratified 5-Fold CV
- Seed: 42

## Results

| ID | Model | Features | CV Accuracy | CV Std |
|---|---|---|---:|---:|
| 01 | DummyClassifier | Baseline | 0.6162 | 0.0023 |
| 02 | LogisticRegression | Baseline | 0.7935 | 0.0193 |

## Notes

### 01. DummyClassifier

Majority class prediction. Used as a reference baseline.

### 02. LogisticRegression

Features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked.

Preprocessing:
- Median imputation and standard scaling for numerical features.
- Most frequent imputation and one-hot encoding for categorical features.
- Default model hyperparameters.

Accuracy improved by 17.74 percentage points compared to the dummy baseline.