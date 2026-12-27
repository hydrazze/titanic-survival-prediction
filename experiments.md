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
| EXP-012 | DNN | V1 | 0.8047 | 0.0167 | — |
| EXP-013 | DNN | V1 | 0.8181 | 0.0260 | — |
| EXP-014 | DNN | V1 | 0.8272 | 0.0186 | — |
| EXP-015 | DNN | V1 | 0.8170 | 0.0214 | — |
| EXP-016 | DNN | V1 | 0.8204 | 0.0199 | — |
| EXP-017 | DNN | V1 | 0.8271 | 0.0234 | — |
| EXP-018 | DNN | V1 | 0.8103 | 0.0131 | — |
| EXP-019 | DNN | V1 | 0.8148 | 0.0071 | — |
| EXP-020 | DNN | V1 | 0.8328 | 0.0263 | — |
| EXP-021 | DNN | V1 | 0.8249 | 0.0219 | — |
| EXP-022 | DNN | V1 | 0.8283 | 0.0245 | — |
| EXP-023 | DNN | V1 | 0.8238 | 0.0232 | — |
| EXP-024 | DNN | V1 | 0.8126 | 0.0116 | — |
| EXP-025 | DNN | V1 | 0.8227 | 0.0135 | — |
| EXP-026 | DNN | V1 | 0.8137 | 0.0170 | — |
| EXP-027 | DNN | V1 | 0.8238 | 0.0232 | — |
| EXP-028 | DNN | V1 | 0.8215 | 0.0208 | — |
| EXP-029 | DNN | V1 | 0.8215 | 0.0258 | — |
| EXP-030 | DNN | V1 | 0.8271 | 0.0154 | — |
| EXP-031 | DNN | V1 | 0.8283 | 0.0195 | — |
| EXP-032 | DNN | V1 | 0.8148 | 0.0205 | — |
| EXP-033 | DNN | V1 | 0.8294 | 0.0252 | — |
| EXP-034 | DNN | V1 | 0.8294 | 0.0182 | — |
| EXP-035 | DNN | V1 | 0.8160 | 0.0236 | — |
| EXP-036 | DNN | V1 | 0.8305 | 0.0205 | — |
| EXP-037 | DNN | V1 | 0.8249 | 0.0206 | — |
| EXP-038 | DNN | V1 | 0.8271 | 0.0228 | — |
| EXP-039 | DNN | V1 | 0.8294 | 0.0185 | — |
| EXP-040 | DNN | V1 | 0.8204 | 0.0169 | — |
| EXP-041 | DNN | V1 | 0.8216 | 0.0228 | — |
| EXP-042 | DNN | V1 | 0.8305 | 0.0162 | — |

## Experiment Log

### EXP-001 — DummyClassifier

**Parameters:** `strategy=most_frequent`

**Notes:** Majority class prediction. Used as a reference baseline.

---

### EXP-002 — LogisticRegression

**Parameters:** `alpha=1.0`, `max_iter=100`

**Notes:** First linear model using baseline features. Improved accuracy by approximately 17.74 pp over DummyClassifier.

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

**Notes:** Accuracy improved by 1.24 pp. Achieved the lowest CV standard deviation among the classical non-dummy models.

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

---

### EXP-013 — DNN (Deeper MLP)

**Based on:** EXP-012

**Changes:** `hidden_dims=[32, 16]`

**Notes:** Adding a second hidden layer improved CV

accuracy by 1.34 pp, but increased variability

across folds.

---

### EXP-014 — DNN (BatchNorm)

**Based on:** EXP-013

**Changes:** `batch_norm=True`

**Notes:** Batch normalization improved CV accuracy

by 0.90 pp and reduced variability across folds.

Validation loss plateaued during later epochs.

---

### EXP-015 — DNN (Dropout)

**Based on:** EXP-014

**Changes:** `dropout=0.2`

**Notes:** Dropout reduced CV accuracy by 1.01 pp

and slightly increased variability across folds.

Further experiments with different dropout rates

are required.

---

### EXP-016 — DNN (Dropout 0.05)

**Based on:** EXP-014

**Changes:** `dropout=0.05`

**Notes:** Slightly lower accuracy than the model

without dropout.

---

### EXP-017 — DNN (Dropout 0.1)

**Based on:** EXP-014

**Changes:** `dropout=0.1`

**Notes:** Best result among non-zero dropout rates.

Nearly identical accuracy to EXP-014, but higher

variability across folds.

---

### EXP-018 — DNN (Dropout 0.3)

**Based on:** EXP-014

**Changes:** `dropout=0.3`

**Notes:** Reduced variability across folds at the

cost of lower mean accuracy.

---

### EXP-019 — DNN (Narrow MLP)

**Based on:** EXP-014

**Changes:** `hidden_dims=[16, 8]`

**Notes:** Lower mean accuracy, but the lowest

variability across folds among DNN experiments.

---

### EXP-020 — DNN (Wide MLP)

**Based on:** EXP-014

**Changes:** `hidden_dims=[64, 32]`

**Notes:** Best DNN result so far. Training reached

a plateau quickly and remained relatively stable.

---

### EXP-021 — DNN (Very Wide MLP)

**Based on:** EXP-014

**Changes:** `hidden_dims=[128, 64]`

**Notes:** Increasing model width further reduced

CV accuracy. Training curves showed more fluctuations.

---

### EXP-022 — DNN (LeakyReLU)

**Based on:** EXP-020

**Changes:** `activation=LeakyReLU`

**Notes:** Comparable performance to ReLU, with

slightly lower accuracy and variability.

---

### EXP-023 — DNN (GELU)

**Based on:** EXP-020

**Changes:** `activation=GELU`

**Notes:** Lower CV accuracy than ReLU.

No improvement from smoother activation.

---

### EXP-024 — DNN (Tanh)

**Based on:** EXP-020

**Changes:** `activation=Tanh`

**Notes:** Lowest variability among the tested

activations, but also the lowest mean accuracy.

---

### EXP-025 — DNN (SiLU)

**Based on:** EXP-020

**Changes:** `activation=SiLU`

**Notes:** Reduced variability across folds at

the cost of lower mean accuracy.

---

### EXP-026 — DNN (Adam + Weight Decay)

**Based on:** EXP-020

**Changes:** `weight_decay=0.01`

**Notes:** Lower mean accuracy but reduced

variability across folds.

---

### EXP-027 — DNN (AdamW)

**Based on:** EXP-020

**Changes:** `optimizer=AdamW`, `weight_decay=0.01`

**Notes:** Outperformed Adam with weight decay,

but did not improve over the baseline Adam.

---

### EXP-028 — DNN (SGD)

**Based on:** EXP-020

**Changes:** `optimizer=SGD`, `lr=0.01`,

`momentum=0.0`

**Notes:** Competitive performance, but lower

accuracy than Adam.

---

### EXP-029 — DNN (SGD + Momentum)

**Based on:** EXP-028

**Changes:** `momentum=0.9`

**Notes:** Nearly identical mean accuracy,

but higher variability across folds.

---

### EXP-030 — DNN (CosineAnnealingLR)

**Based on:** EXP-020

**Changes:** `scheduler=CosineAnnealingLR`, `T_max=30`, `eta_min=0.00001`

**Notes:** Reduced variability across folds but did not improve mean CV accuracy.

---

### EXP-031 — DNN (StepLR)

**Based on:** EXP-020

**Changes:** `scheduler=StepLR`, `step_size=10`, `gamma=0.5`

**Notes:** Slightly higher mean accuracy than cosine annealing, but below the constant learning rate baseline.

---

### EXP-032 — DNN (LR 0.0001)

**Based on:** EXP-020

**Changes:** `lr=0.0001`

**Notes:** Lower accuracy within the fixed 30-epoch training budget.

---

### EXP-033 — DNN (LR 0.0005)

**Based on:** EXP-020

**Changes:** `lr=0.0005`

**Notes:** Comparable performance to the baseline, but slightly lower mean accuracy.

---

### EXP-034 — DNN (LR 0.003)

**Based on:** EXP-020

**Changes:** `lr=0.003`

**Notes:** Competitive accuracy with lower variability across folds.

---

### EXP-035 — DNN (LR 0.01)

**Based on:** EXP-020

**Changes:** `lr=0.01`

**Notes:** Fast initial improvement followed by noticeable loss fluctuations and signs of overfitting.

---

### EXP-036 — DNN (Batch Size 16)

**Based on:** EXP-020

**Changes:** `batch_size=16`

**Notes:** Comparable accuracy with lower variability, but nearly twice as many optimizer updates per epoch.

---

### EXP-037 — DNN (Batch Size 64)

**Based on:** EXP-020

**Changes:** `batch_size=64`

**Notes:** Lower mean accuracy and fewer optimizer updates per epoch.

---

### EXP-038 — DNN (Batch Size 128)

**Based on:** EXP-020

**Changes:** `batch_size=128`

**Notes:** Slightly better mean accuracy than batch size 64, but below the baseline.

---

### EXP-039 — DNN (15 Epochs)

**Based on:** EXP-020

**Changes:** `epochs=15`

**Notes:** Comparable accuracy with fewer training epochs and lower variability across folds.

---

### EXP-040 — DNN (50 Epochs)

**Based on:** EXP-020

**Changes:** `epochs=50`

**Notes:** Additional training reduced mean CV accuracy.

---

### EXP-041 — DNN (100 Epochs)

**Based on:** EXP-020

**Changes:** `epochs=100`

**Notes:** Clear signs of overfitting: training loss continued decreasing while validation loss gradually increased. Additional epochs did not improve accuracy.

---

### EXP-042 — DNN (Early Stopping)

**Based on:** EXP-020

**Changes:** `epochs=100`, `early_stopping.enabled=True`, `patience=10`, `min_delta=0.0001`; restore the best model state based on validation loss

**Notes:** Comparable accuracy to the best DNN baseline with lower variability across folds. The same validation fold was used for epoch selection and final evaluation, so this score may be optimistic.

## Best Result

### Overall — EXP-010 (LightGBM)

- **Features:** V1
- **CV Accuracy:** 0.8417
- **CV Std:** 0.0230
- **Improvement over DummyClassifier:** +22.56 pp
- **Improvement over LogisticRegression:** +4.82 pp

### Best DNN — EXP-020

- **Features:** V1
- **CV Accuracy:** 0.8328
- **CV Std:** 0.0263
- **Hidden dimensions:** [64, 32]
- **Activation:** ReLU
- **BatchNorm:** enabled
- **Dropout:** 0.0
- **Optimizer:** Adam
- **Learning rate:** 0.001
- **Weight decay:** 0.0
- **Batch size:** 32
- **Epochs:** 30
- **Loss:** BCEWithLogitsLoss
- **Threshold:** 0.5
- **Scheduler:** disabled
- **Early stopping:** disabled

## Current Findings

- Nonlinear models generally outperform LogisticRegression on the baseline features.
- Limiting tree depth improved both Decision Tree and Random Forest.
- LightGBM achieved the highest mean CV accuracy, followed by XGBoost and Random Forest.
- The depth-limited Random Forest showed the lowest variability among the classical non-dummy models; EXP-019 had the lowest variability among all non-dummy experiments.
- Adding a second hidden layer and batch normalization improved the DNN baseline. The [64, 32] architecture achieved the best DNN mean CV accuracy.
- None of the tested dropout rates, alternative activations, optimizers, schedulers, learning rates or batch sizes exceeded EXP-020.
- Training for 50 or 100 epochs reduced mean accuracy relative to 30 epochs. The 100-epoch learning curves showed signs of overfitting.
- Early stopping improved mean accuracy compared with fixed 100-epoch training and reduced fold variability relative to EXP-020, but did not exceed its mean accuracy.
- Small differences in CV accuracy do not necessarily indicate better generalization. Repeated configuration selection on the same folds can introduce selection bias.
- EXP-042 uses the outer validation fold for both early stopping and scoring; an inner validation split would provide a cleaner evaluation.
- No Kaggle submissions have been recorded yet.

## Next Steps

- Implement feature engineering and compare new feature sets against V1 using the same stratified folds.
- Re-evaluate the classical models, gradient boosting models and DNN on engineered features.
- Explore categorical embeddings after feature engineering.
- Tune hyperparameters and evaluate ensembles.
- Train final models, generate Kaggle submissions and compare leaderboard results.
- Finalize project documentation and reproducibility checks.
