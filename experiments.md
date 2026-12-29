# Experiments

## 1. Experimental Setup

- **Dataset:** Titanic
- **Task:** Binary Classification
- **Metric:** Accuracy
- **Validation:** Stratified 5-Fold CV
- **Random seed:** 42

Only representative experiments are included.
Original experiment IDs are preserved.

### Preprocessing

- Numerical: median imputation + StandardScaler
- Categorical: most frequent imputation + OneHotEncoder
- Ordinal: passthrough
- Unknown categories: ignored

Data-dependent preprocessing is fitted independently
within each training fold.

## 2. Feature Sets

### V1 — Baseline

- Numerical: `Age`, `Fare`, `SibSp`, `Parch`
- Categorical: `Sex`, `Embarked`
- Ordinal: `Pclass`

### V2 — Engineered Features

- Numerical: `Age`, `Fare`, `FamilySize`, `AgeMissing`
- Categorical: `Sex`, `Embarked`, `FamilyCategory`
- Ordinal: `Pclass`

### V3 — Final Feature Set

- Numerical: `Age`, `Fare`, `FamilySize`, `AgeMissing`,
  `FarePclassRatio`
- Categorical: `Sex`, `Embarked`, `FamilyCategory`
- Ordinal: `Pclass`

## 3. Model Comparison

| Model | V1 Accuracy | V1 Std | V3 Accuracy | V3 Std |
|---|---:|---:|---:|---:|
| DummyClassifier | 0.6162 | 0.0023 | — | — |
| Logistic Regression | 0.7935 | 0.0193 | 0.8137 | 0.0178 |
| KNN | 0.8103 | 0.0241 | 0.7946 | 0.0245 |
| SVM | 0.8294 | 0.0185 | 0.8249 | 0.0174 |
| Decision Tree | 0.8249 | 0.0188 | 0.8148 | 0.0178 |
| Random Forest | 0.8350 | 0.0132 | 0.8395 | 0.0221 |
| CatBoost | 0.8238 | 0.0168 | 0.8260 | 0.0198 |
| XGBoost | 0.8383 | 0.0298 | 0.8317 | 0.0273 |
| DNN | 0.8328 | 0.0263 | 0.8215 | 0.0154 |
| LightGBM | **0.8417** | 0.0230 | **0.8530** | **0.0096** |

LightGBM achieved the highest mean CV accuracy on both
baseline and engineered features.

Feature engineering improved four of the nine evaluated
non-dummy models.

## 4. Deep Learning

Selected PyTorch MLP experiments using V1 features.

| ID | Configuration | Accuracy | Std |
|---|---|---:|---:|
| EXP-012 | Baseline MLP [32] | 0.8047 | 0.0167 |
| EXP-013 | MLP [32, 16] | 0.8181 | 0.0260 |
| EXP-014 | BatchNorm | 0.8272 | 0.0186 |
| EXP-017 | Dropout 0.1 | 0.8271 | 0.0234 |
| EXP-020 | MLP [64, 32] | **0.8328** | 0.0263 |
| EXP-041 | 100 epochs | 0.8216 | 0.0228 |
| EXP-042 | Early stopping | 0.8305 | 0.0162 |

### Best DNN Configuration

- Hidden dimensions: `[64, 32]`
- Activation: ReLU
- BatchNorm: enabled
- Dropout: 0.0
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- Epochs: 30
- Loss: BCEWithLogitsLoss
- Classification threshold: 0.5

Alternative architectures, activation functions, optimizers,
learning rates, schedulers and regularization strategies
did not outperform EXP-020.

## 5. Feature Engineering

Feature engineering was implemented through a configurable
pipeline with individual feature switches.

### Tested Feature Groups

- Family features
- Passenger titles and cabin information
- Missing value indicators
- Ticket prefixes and ticket group frequencies
- Fare transformations
- Age groups
- Group-based age imputation
- Feature interactions

Custom sklearn-compatible transformers were implemented
for ticket frequencies and group-based age imputation.

### Selected Experiments

All experiments use LightGBM.

| ID | Configuration | Accuracy | Std |
|---|---|---:|---:|
| EXP-010 | V1 baseline | 0.84170 | 0.02300 |
| EXP-044 | V1 + family features + AgeMissing | 0.84509 | 0.01552 |
| EXP-045 | V1 + Title | 0.84622 | 0.01463 |
| EXP-049 | All initial engineered features | 0.85071 | 0.01977 |
| EXP-054 | Selected family and title features | 0.85071 | 0.01121 |
| EXP-060 | V2 | 0.85297 | 0.01645 |
| EXP-061 | V2 without AgeMissing | 0.84511 | 0.01771 |
| EXP-062 | V2 without FamilyCategory | 0.84398 | 0.01105 |
| EXP-066 | V2 + FarePerFamilyMember | 0.85184 | 0.01054 |
| EXP-080 | V2 + group-based age imputation | 0.84511 | 0.01107 |
| EXP-084 | V2 + FarePclassProduct | 0.85298 | 0.01140 |
| EXP-085 | V3 | **0.85298** | **0.00959** |

### Findings

- Family features and AgeMissing were useful in combination.
- Ticket features and age discretization did not improve V2.
- Group-based age imputation did not outperform global
  median imputation.
- Adding more features did not necessarily improve performance.
- V3 achieved comparable accuracy to V2 with lower
  observed fold variability.

## 6. Feature Importance

Split and Gain Importance were calculated using five
LightGBM models trained on V2.

Values were normalized within each fold and averaged
across folds. One-hot encoded categories were aggregated
by their original feature.

| Feature | Split | Gain |
|---|---:|---:|
| Sex | 6.02% | 32.82% |
| Fare | 40.71% | 24.81% |
| Age | 32.49% | 20.95% |
| Pclass | 5.68% | 11.15% |
| Embarked | 5.86% | 3.86% |
| FamilySize | 5.48% | 3.79% |
| FamilyCategory | 2.16% | 1.83% |
| AgeMissing | 1.60% | 0.79% |

Sex, Fare, Age and Pclass accounted for approximately
89.7% of total Gain Importance.

Despite its low Gain Importance, AgeMissing improved
CV accuracy in ablation experiments.

## 7. Hyperparameter Tuning

Manual hyperparameter tuning was performed using
configuration-driven experiments.

Tested parameters:

- Number of estimators
- Learning rate
- Maximum tree depth
- Number of leaves
- Minimum child samples
- L1 and L2 regularization

None of the tested configurations improved EXP-085.

The original LightGBM parameters were retained.

## 8. Ensembles

Base estimators:

- LightGBM
- Random Forest
- XGBoost

All ensembles were evaluated using V3 features.

| ID | Model | Accuracy | Std |
|---|---|---:|---:|
| EXP-085 | LightGBM | **0.85298** | **0.00959** |
| EXP-102 | Hard Voting | 0.84287 | 0.01465 |
| EXP-103 | Soft Voting | 0.84512 | 0.01308 |
| EXP-104 | Stacking | 0.83950 | 0.01162 |

Stacking used Logistic Regression as the meta-model
and internal 5-fold cross-validation.

None of the tested ensembles outperformed LightGBM.

## 9. Final Results

### Kaggle Submissions

| Model | Features | CV Accuracy | Kaggle Score |
|---|---|---:|---:|
| Random Forest | V3 | 0.83950 | **0.77990** |
| LightGBM | V3 | **0.85298** | 0.76315 |
| LightGBM | V1 | 0.84170 | 0.76076 |
| Logistic Regression | V3 | 0.81370 | 0.75598 |

### Best Cross-Validation Model

- Experiment: EXP-085
- Model: LightGBM
- Features: V3
- CV Accuracy: 0.852978
- CV Std: 0.009592

### Best Kaggle Submission

- Model: Random Forest
- Features: V3
- CV Accuracy: 0.839495
- Kaggle Score: 0.77990

### Findings

- LightGBM achieved the highest cross-validation accuracy.
- Random Forest achieved the highest Kaggle score.
- Feature engineering improved LightGBM performance
  in both cross-validation and Kaggle evaluation.
- Higher cross-validation accuracy did not guarantee
  a higher leaderboard score.
- Repeated experiment selection on the same folds
  may have introduced selection bias.