# Experiments

## Setup

- **Dataset:** Titanic
- **Task:** Binary Classification
- **Metric:** Accuracy
- **Validation:** Stratified 5-Fold CV
- **Random seed:** 42

### Baseline Features (V1)

- Numerical: `Age`, `Fare`, `SibSp`, `Parch`
- Categorical: `Sex`, `Embarked`
- Ordinal: `Pclass`

### Preprocessing

- Numerical: median imputation + StandardScaler
- Categorical: most frequent imputation + OneHotEncoder
- Ordinal: passthrough
- Unknown categories: ignored
- No feature engineering

Preprocessing is fitted independently within each training fold to prevent data leakage.

## Results

| ID | Model | Features | CV Accuracy | CV Std | Kaggle Score |
|---|---|---|---:|---:|---:|
| EXP-001 | DummyClassifier | V1 | 0.6162 | 0.0023 | — |
| EXP-002 | LogisticRegression | V1 | 0.7935 | 0.0193 | — |
| EXP-003 | KNN | V1 | 0.8103 | 0.0241 | — |
| EXP-004 | SVM | V1 | 0.8294 | 0.0185 | — |
| EXP-005 | Decision Tree | V1 | 0.7845 | 0.0284 | — |
| EXP-006 | Random Forest | V1 | 0.8226 | 0.0167 | — |
| EXP-007 | Decision Tree | V1 | 0.8249 | 0.0188 | — |
| EXP-008 | Random Forest | V1 | 0.8350 | 0.0132 | — |
| EXP-009 | CatBoost | V1 | 0.8238 | 0.0168 | — |
| EXP-010 | LightGBM | V1 | **0.8417** | 0.0230 | — |
| EXP-011 | XGBoost | V1 | 0.8383 | 0.0298 | — |
| EXP-012 | DNN | V1 | 0.7591 | 0.0756 | — |

## Experiment Log

### EXP-001 — DummyClassifier

**Parameters:** `strategy=most_frequent`

**Notes:** Majority class prediction. Used as a reference baseline.

---

### EXP-002 — LogisticRegression

**Parameters:** `alpha=1.0`, `max_iter=100`

**Notes:** First linear model using baseline features. Improved accuracy by 17.74 pp over DummyClassifier.

---

### EXP-003 — KNN

**Parameters:** `n_neighbors=5`, `weights=uniform`, `metric=minkowski`, `p=2`

**Notes:** Outperformed LogisticRegression by 1.68 pp, but showed higher variability across folds.

---

### EXP-004 — SVM

**Parameters:** `C=1.0`, `kernel=rbf`, `gamma=scale`, `degree=3`

**Notes:** Improved accuracy by 1.91 pp over KNN while reducing the standard deviation across folds.

---

### EXP-005 — Decision Tree

**Parameters:** `criterion=gini`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `random_state=42`, `ccp_alpha=0.0`

**Notes:** Unrestricted decision tree. Lower accuracy and higher variability than SVM, suggesting possible overfitting.

---

### EXP-006 — Random Forest

**Parameters:** `n_estimators=100`, `criterion=gini`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=sqrt`, `bootstrap=True`, `random_state=42`

**Notes:** Outperformed the unrestricted decision tree by 3.82 pp.

---

### EXP-007 — Decision Tree (Limited Depth)

**Based on:** EXP-005

**Changes:** `max_depth=None` → `max_depth=7`

**Notes:** Accuracy improved by 4.04 pp. Limiting tree depth also reduced variability across folds.

---

### EXP-008 — Random Forest (Limited Depth)

**Based on:** EXP-006

**Changes:** `max_depth=None` → `max_depth=7`

**Notes:** Accuracy improved by 1.24 pp. Achieved the lowest CV standard deviation among the non-dummy models.

---

### EXP-009 — CatBoost

**Parameters:** `iterations=100`, `depth=6`, `learning_rate=0.1`, `l2_leaf_reg=3.0`, `loss_function=Logloss`, `random_seed=42`, `verbose=False`, `allow_writing_files=False`, `thread_count=1`

**Notes:** First gradient boosting experiment. Used the shared preprocessing pipeline instead of CatBoost's native categorical feature handling.

---

### EXP-010 — LightGBM

**Parameters:** `n_estimators=100`, `learning_rate=0.1`, `min_child_samples=20`, `max_depth=6`, `num_leaves=10`, `objective=binary`, `subsample=0.8`, `subsample_freq=1`, `n_jobs=1`, `random_state=42`, `verbosity=-1`

**Notes:** Best CV accuracy so far. Outperformed the depth-limited Random Forest by 0.67 pp, but showed higher variability across folds.

---

### EXP-011 — XGBoost

**Parameters:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`, `subsample=0.8`, `objective=binary:logistic`, `random_state=42`, `verbosity=0`, `n_jobs=1`, `reg_alpha=0.0`, `reg_lambda=1.0`, `gamma=0.0`, `min_child_weight=1`, `colsample_bytree=1.0`, `tree_method=hist`

**Notes:** Achieved the second-highest CV accuracy, but showed greater variability across folds than LightGBM and Random Forest.

---

### EXP-012 — DNN (Baseline MLP)

**Architecture:** Linear(input_dim, 32) → ReLU → Linear(32, 1)

**Parameters:** `optimizer=Adam`, `lr=0.001`,
`batch_size=32`, `epochs=30`,
`loss_fn=BCEWithLogitsLoss`, `threshold=0.5`

**Notes:** First PyTorch baseline. Lower CV accuracy
and higher variability across folds compared to
classical ML models. Further training analysis
and optimization are required.

## Best Result

- **Experiment:** EXP-010
- **Model:** LightGBM
- **Features:** V1
- **CV Accuracy:** 0.8417
- **CV Std:** 0.0230
- **Improvement over DummyClassifier:** +22.56 pp
- **Improvement over LogisticRegression:** +4.82 pp

## Current Findings

- Nonlinear models generally outperform LogisticRegression on the baseline features.
- Limiting tree depth improved both Decision Tree and Random Forest.
- LightGBM achieved the highest mean CV accuracy.
- Random Forest with limited depth showed the lowest variability among the non-dummy models.
- Small differences in CV accuracy do not necessarily indicate better generalization.
