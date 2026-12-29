
# Experiments

## 1. Setup

- **Dataset:** Titanic
- **Task:** Binary Classification
- **Metric:** Accuracy
- **Validation:** Stratified 5-Fold CV
- **Random seed:** 42

This document summarizes the most relevant experiments.
Intermediate experiments are omitted for readability.
Original experiment IDs are preserved.

### Preprocessing

- Numerical: median imputation + StandardScaler
- Categorical: most frequent imputation + OneHotEncoder
- Ordinal: passthrough
- Unknown categories: ignored

All data-dependent preprocessing is fitted independently
within each training fold to prevent data leakage.

## 2. Feature Sets

### V1 — Baseline

7 features:

- Numerical: `Age`, `Fare`, `SibSp`, `Parch`
- Categorical: `Sex`, `Embarked`
- Ordinal: `Pclass`

### V2 — Selected Engineered Features (EXP-060)

8 features:

- Numerical: `Age`, `Fare`, `FamilySize`, `AgeMissing`
- Categorical: `Sex`, `Embarked`, `FamilyCategory`
- Ordinal: `Pclass`

### V3 — Final Feature Set (EXP-085)

9 features:

- Numerical: `Age`, `Fare`, `FamilySize`, `AgeMissing`,
  `FarePclassRatio`
- Categorical: `Sex`, `Embarked`, `FamilyCategory`
- Ordinal: `Pclass`

V3 was selected for subsequent model comparison,
hyperparameter tuning and ensemble experiments.

## 3. Baseline Model Comparison

All models were evaluated using V1 features.

| ID | Model | CV Accuracy | CV Std |
|---|---|---:|---:|
| EXP-001 | DummyClassifier | 0.6162 | 0.0023 |
| EXP-002 | Logistic Regression | 0.7935 | 0.0193 |
| EXP-003 | KNN | 0.8103 | 0.0241 |
| EXP-004 | SVM | 0.8294 | 0.0185 |
| EXP-005 | Decision Tree | 0.7845 | 0.0284 |
| EXP-006 | Random Forest | 0.8226 | 0.0167 |
| EXP-007 | Decision Tree (depth=7) | 0.8249 | 0.0188 |
| EXP-008 | Random Forest (depth=7) | 0.8350 | 0.0132 |
| EXP-009 | CatBoost | 0.8238 | 0.0168 |
| EXP-010 | LightGBM | **0.8417** | 0.0230 |
| EXP-011 | XGBoost | 0.8383 | 0.0298 |
| EXP-020 | DNN | 0.8328 | 0.0263 |

### Findings

- Nonlinear models generally outperformed Logistic Regression.
- Limiting tree depth improved Decision Tree and Random Forest.
- LightGBM achieved the highest baseline CV accuracy.
- Depth-limited Random Forest showed relatively low fold variability.
- LightGBM was selected for feature engineering experiments.

## 4. Deep Learning Experiments

A PyTorch MLP was implemented and evaluated using V1 features.

### Selected Results

| ID | Configuration | CV Accuracy | CV Std |
|---|---|---:|---:|
| EXP-012 | Baseline MLP [32] | 0.8047 | 0.0167 |
| EXP-013 | MLP [32, 16] | 0.8181 | 0.0260 |
| EXP-014 | BatchNorm | 0.8272 | 0.0186 |
| EXP-017 | Dropout 0.1 | 0.8271 | 0.0234 |
| EXP-019 | Narrow MLP [16, 8] | 0.8148 | 0.0071 |
| EXP-020 | Wide MLP [64, 32] | **0.8328** | 0.0263 |
| EXP-021 | MLP [128, 64] | 0.8249 | 0.0219 |
| EXP-022 | LeakyReLU | 0.8283 | 0.0245 |
| EXP-027 | AdamW | 0.8238 | 0.0232 |
| EXP-030 | CosineAnnealingLR | 0.8271 | 0.0154 |
| EXP-034 | Learning rate 0.003 | 0.8294 | 0.0182 |
| EXP-036 | Batch size 16 | 0.8305 | 0.0205 |
| EXP-039 | 15 epochs | 0.8294 | 0.0185 |
| EXP-041 | 100 epochs | 0.8216 | 0.0228 |
| EXP-042 | Early stopping | 0.8305 | 0.0162 |

### Best DNN Configuration — EXP-020

- Hidden dimensions: `[64, 32]`
- Output dimension: `1`
- Activation: ReLU
- BatchNorm: enabled
- Dropout: 0.0
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0
- Batch size: 32
- Epochs: 30
- Loss: BCEWithLogitsLoss
- Classification threshold: 0.5
- Scheduler: disabled
- Early stopping: disabled

### Findings

- Additional hidden layers and BatchNorm improved the baseline MLP.
- Increasing network width beyond [64, 32] did not improve accuracy.
- Alternative activation functions, optimizers and dropout rates
  did not outperform EXP-020.
- Longer training showed signs of overfitting.
- Early stopping reduced fold variability but did not exceed
  the best mean accuracy.

EXP-042 used the same validation fold for early stopping and
final scoring. Its estimated performance may therefore be optimistic.

## 5. Feature Engineering

Feature engineering was implemented through a configurable pipeline,
allowing individual features to be enabled or disabled.

### Implemented Features

| Feature | Description |
|---|---|
| FamilySize | SibSp + Parch + 1 |
| IsAlone | Indicator of travelling without listed relatives |
| FamilyCategory | Alone, Small or Large family |
| AgeMissing | Indicator of missing age |
| Title | Extracted and grouped passenger titles |
| Deck | Cabin deck extracted from Cabin |
| HasCabin | Indicator of available cabin information |
| LogFare | log(1 + Fare) |
| TicketPrefix | Normalized ticket prefix |
| TicketGroupSize | Ticket frequency within the training fold |
| FarePerFamilyMember | Fare / FamilySize |
| FarePerTicketMember | Fare / TicketGroupSize |
| AgeGroup | Discretized age categories |
| IsChild | Age threshold indicator |
| Sex_Pclass | Combination of Sex and Pclass |
| Sex_FamilyCategory | Combination of Sex and FamilyCategory |
| Sex_AgeGroup | Combination of Sex and AgeGroup |
| FarePclassProduct | Fare * Pclass |
| FarePclassRatio | Fare / Pclass |
| AgePclass | Age * Pclass |

### Stateful Transformations

Custom sklearn-compatible transformers were implemented using
BaseEstimator and TransformerMixin.

- **Ticket group transformer:** learns ticket frequencies from
  the training fold.
- **GroupAgeImputer:** fills missing ages using group-specific
  medians, with a global median as fallback.

Both transformations are integrated into the preprocessing
pipeline and fitted independently within each training fold.

### 5.1. Initial Feature Engineering and Feature Selection

All experiments in this section use LightGBM.

| ID | Configuration | CV Accuracy | CV Std |
|---|---|---:|---:|
| EXP-010 | V1 baseline | 0.8417 | 0.0230 |
| EXP-043 | Initial engineered features | 0.84285 | 0.02177 |
| EXP-044 | V1 + family features + AgeMissing | 0.84509 | 0.01552 |
| EXP-045 | V1 + Title | 0.84622 | 0.01463 |
| EXP-046 | V1 + Deck + HasCabin | 0.84398 | 0.02532 |
| EXP-047 | V1 + AgeMissing | 0.84173 | 0.01941 |
| EXP-049 | All initial engineered features | 0.85071 | 0.01977 |
| EXP-051 | V1 + family features + Title + AgeMissing | 0.85071 | 0.01121 |
| EXP-053 | EXP-051 without FamilySize | 0.84286 | 0.01715 |
| EXP-054 | EXP-051 without IsAlone | 0.85071 | 0.01121 |
| EXP-059 | EXP-051 without SibSp, Parch and Title | 0.85297 | 0.01645 |
| EXP-060 | EXP-059 without IsAlone (V2) | **0.85297** | 0.01645 |
| EXP-061 | V2 without AgeMissing | 0.84511 | 0.01771 |
| EXP-062 | V2 without FamilyCategory | 0.84398 | 0.01105 |
| EXP-063 | V2 without FamilySize | 0.84961 | 0.02313 |

### Findings

- FamilySize and FamilyCategory improved the selected feature set.
- IsAlone was redundant in the tested feature combinations.
- AgeMissing provided limited individual improvement but was
  useful in combination with other features.
- Title improved several intermediate configurations but was
  excluded from the final selected feature set.
- Removing redundant features sometimes improved CV accuracy.
- V2 improved mean CV accuracy by approximately 1.13 percentage
  points over V1.

### 5.2. Ticket, Fare and Age Features

All experiments are based on V2.

| ID | Added Features | CV Accuracy | CV Std |
|---|---|---:|---:|
| EXP-064 | TicketPrefix | 0.84061 | 0.01665 |
| EXP-065 | TicketGroupSize | 0.85074 | 0.01394 |
| EXP-066 | FarePerFamilyMember | 0.85184 | 0.01054 |
| EXP-067 | TicketGroupSize + FarePerTicketMember | 0.84174 | 0.00840 |
| EXP-069 | All ticket and fare features | 0.83275 | 0.01547 |
| EXP-071 | AgeGroup | 0.84623 | 0.01805 |
| EXP-073 | IsChild (threshold=16) | 0.85185 | 0.01493 |
| EXP-074 | IsChild (threshold=18) | 0.85297 | 0.01645 |

### Findings

- Ticket-related features did not improve the V2 baseline.
- Ticket frequencies learned within training folds represent
  observed frequencies rather than complete passenger group sizes.
- FarePerFamilyMember achieved competitive accuracy with
  lower fold variability.
- AgeGroup and IsChild provided no additional accuracy improvement.
- Combining multiple engineered features could reduce performance.

### 5.3. Group-Based Age Imputation

| ID | Grouping | CV Accuracy | CV Std |
|---|---|---:|---:|
| EXP-060 | Global median (baseline) | **0.85297** | 0.01645 |
| EXP-076 | Sex | 0.84174 | 0.00912 |
| EXP-077 | Pclass | 0.84511 | 0.01458 |
| EXP-078 | Sex + Pclass | 0.84285 | 0.01865 |
| EXP-079 | Title | 0.84400 | 0.01681 |
| EXP-080 | Title + Pclass | 0.84511 | 0.01107 |

None of the tested group-based imputation strategies improved
mean CV accuracy.

Global median imputation was retained for the selected feature set.

### 5.4. Feature Importance

Split and Gain Importance were extracted from five independently
trained LightGBM models using the V2 feature set.

Importance values were normalized within each fold and averaged
across folds. One-hot encoded categories were aggregated by
their original feature for interpretation.

| Feature | Split Importance | Gain Importance |
|---|---:|---:|
| Sex | 6.02% | 32.82% |
| Fare | 40.71% | 24.81% |
| Age | 32.49% | 20.95% |
| Pclass | 5.68% | 11.15% |
| Embarked | 5.86% | 3.86% |
| FamilySize | 5.48% | 3.79% |
| FamilyCategory | 2.16% | 1.83% |
| AgeMissing | 1.60% | 0.79% |

### Findings

- Fare and Age accounted for approximately 73.2% of tree splits.
- Sex contributed the largest share of total Gain.
- Sex, Fare, Age and Pclass accounted for approximately
  89.7% of total Gain.
- Low importance did not necessarily indicate that a feature
  was redundant.
- Despite its low Gain Importance, removing AgeMissing reduced
  mean CV accuracy during ablation experiments.

### 5.5. Feature Interactions

All experiments are based on V2.

| ID | Added Feature | CV Accuracy | CV Std |
|---|---|---:|---:|
| EXP-081 | Sex_Pclass | 0.847360 | 0.014406 |
| EXP-082 | Sex_FamilyCategory | 0.841730 | 0.022711 |
| EXP-083 | Sex_AgeGroup | 0.846231 | 0.011683 |
| EXP-084 | FarePclassProduct | **0.852978** | 0.011397 |
| EXP-085 | FarePclassRatio (V3) | **0.852978** | 0.009592 |
| EXP-086 | AgePclass | 0.841736 | 0.017669 |
| EXP-087 | All interaction features | 0.840625 | 0.013610 |

### Findings

- Most explicit feature interactions did not improve accuracy.
- FarePclassProduct and FarePclassRatio achieved approximately
  the same mean accuracy as V2 with lower fold variability.
- FarePclassRatio was selected for V3 because it achieved
  lower CV standard deviation than FarePclassProduct.
- Further feature engineering was stopped to limit
  repeated configuration selection on the same validation folds.

## 6. Best Results

### Overall — EXP-085 (LightGBM)

- **Features:** V3
- **CV Accuracy:** 0.852978
- **CV Std:** 0.009592
- **Improvement over DummyClassifier:** approximately +23.68 pp
- **Improvement over Logistic Regression:** approximately +5.95 pp
- **Improvement over LightGBM V1:** approximately +1.13 pp

### LightGBM Parameters

```python
{
    'n_estimators': 100,
    'learning_rate': 0.1,
    'min_child_samples': 20,
    'max_depth': 6,
    'num_leaves': 10,
    'objective': 'binary',
    'subsample': 0.8,
    'subsample_freq': 1,
    'n_jobs': 1,
    'random_state': 42,
    'verbosity': -1
}
```

### Best DNN — EXP-020

- **Features:** V1
- **CV Accuracy:** 0.8328
- **CV Std:** 0.0263
- **Architecture:** MLP [64, 32] with BatchNorm

The DNN has not yet been re-evaluated using V3 features.

### Feature Engineering Summary

| Feature Set | Features | CV Accuracy | CV Std |
|---|---:|---:|---:|
| V1 | 7 | 0.8417 | 0.0230 |
| V2 | 8 | 0.852972 | 0.016451 |
| V3 | 9 | **0.852978** | **0.009592** |

The selected feature engineering pipeline improved mean
LightGBM CV accuracy by approximately 1.13 percentage points
and reduced the observed standard deviation across folds
by approximately 58% relative to V1.