# Titanic Survival Prediction

[Русский](#русский) | [English](#english)

## Русский

ML-проект по соревнованию [Titanic — Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic). Цель – предсказать выживание пассажиров (`Survived`) и сравнить классические модели, градиентный бустинг, нейронную сеть и ансамбли в едином экспериментальном пайплайне.

### Результаты

| Модель | Признаки | CV Accuracy | CV Std | Kaggle Score |
|---|---|---:|---:|---:|
| LightGBM | V3 | **0.85298** | 0.00959 | 0.76315 |
| Random Forest | V3 | 0.83950 | 0.02215 | **0.77990** |
| Logistic Regression | V3 | 0.81370 | 0.01779 | 0.75598 |
| LightGBM | V1 | 0.84172 | 0.02302 | — |
| LightGBM | 5 базовых признаков | 0.84510 | 0.01703 | 0.76076 |

Лучший результат кросс-валидации – LightGBM (EXP-085), лучший отправленный результат Kaggle – Random Forest. Для LightGBM переход от V1 к V3 повысил среднюю CV accuracy примерно на 1.13 п.п. Ансамбли не превзошли лучшую отдельную модель.

Подробности: [experiments.md](experiments.md). CV и результаты публичного лидерборда не являются независимой оценкой после многократного выбора конфигураций; их расхождение следует учитывать.

### Что реализовано

- EDA в Jupyter Notebook, обработка пропусков, масштабирование и One-Hot Encoding.
- Stratified 5-Fold CV (seed 42), предобработка внутри тренировочных фолдов.
- Dummy, Logistic Regression, KNN, SVM, Decision Tree, Random Forest, CatBoost, LightGBM, XGBoost.
- MLP на PyTorch с BatchNorm, Dropout, настраиваемыми оптимизаторами, scheduler и early stopping.
- Конфигурируемый Feature Engineering, собственные sklearn-трансформеры для частот билетов и групповой импутации возраста, ablation study, Split/Gain Importance для LightGBM.
- Ручной подбор гиперпараметров, регуляризация, Hard/Soft Voting и Stacking.
- Обучение классических моделей на полном train и генерация CSV для Kaggle.

### Структура проекта

```text
titanic-survival-prediction/
├── data/                 # train.csv, test.csv (локально)
├── notebooks/eda.ipynb   # исследовательский анализ
├── outputs/              # CSV для Kaggle (создаётся при запуске)
├── src/
│   ├── config.py          # настройки экспериментов
│   ├── data.py            # загрузка данных
│   ├── features.py        # создание признаков
│   ├── transformers.py    # sklearn-трансформеры
│   ├── preprocessing.py   # ColumnTransformer и Pipeline
│   ├── validation.py      # кросс-валидация
│   ├── feature_importance.py
│   ├── plots.py
│   ├── submission.py
│   ├── models/            # классические модели, MLP, ансамбли
│   └── training/          # обучение и оценка MLP
├── experiments.md
├── requirements.txt
└── main.py
```

### Установка и запуск

```bash
git clone https://github.com/hydrazze/titanic-survival-prediction.git
cd titanic-survival-prediction
conda create -n titanic python=3.12 -y
conda activate titanic
python -m pip install -r requirements.txt
```

Скачайте `train.csv` и `test.csv` со [страницы данных Kaggle](https://www.kaggle.com/competitions/titanic/data) и поместите их в `data/`.

В `src/config.py` выберите модель и набор признаков. Для воспроизведения EXP-085:

- `model_name = 'LGBMClassifier'`;
- `feature_engineering.enabled = True`;
- включены `FamilySize`, `FamilyCategory`, `AgeMissing`, `FarePclassRatio`, остальные новые признаки отключены;
- `preprocessing.numerical_features = ['Age', 'Fare']`, `age_imputation.enabled = False`;
- параметры LightGBM: `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`, `num_leaves=10`, `min_child_samples=20`, `subsample=0.8`, `subsample_freq=1`, seed 42.

Для лучшего сабмита Random Forest используйте тот же набор V3 и `model_name = 'RandomForestClassifier'` (100 деревьев, глубина 7, остальные параметры из конфигурации).

```bash
python main.py
```

Программа выводит среднюю CV accuracy и стандартное отклонение. При `submission.enabled = True` в ветке классических моделей создаётся файл `outputs/<filename>` с колонками `PassengerId` и `Survived`. Для DNN доступны графики обучения; для LightGBM реализованы отдельные функции визуализации важности признаков.

**Стек:** Python, NumPy, Pandas, scikit-learn, PyTorch, LightGBM, XGBoost, CatBoost, Matplotlib, OmegaConf, Jupyter.

---

## English

A Machine learning project for the [Titanic — Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) competition. The goal is to predict passenger survival (`Survived`) and compare classical ML models, gradient boosting, a neural network and ensembles within a shared experimental pipeline.

### Results

| Model | Features | CV Accuracy | CV Std | Kaggle Score |
|---|---|---:|---:|---:|
| LightGBM | V3 | **0.85298** | 0.00959 | 0.76315 |
| Random Forest | V3 | 0.83950 | 0.02215 | **0.77990** |
| Logistic Regression | V3 | 0.81370 | 0.01779 | 0.75598 |
| LightGBM | V1 | 0.84172 | 0.02302 | — |
| LightGBM | 5 baseline features | 0.84510 | 0.01703 | 0.76076 |

LightGBM (EXP-085) achieved the highest cross-validation accuracy, while Random Forest achieved the best submitted Kaggle score. Moving from V1 to V3 improved LightGBM mean CV accuracy by approximately 1.13 percentage points. The tested ensembles did not outperform the best individual model.

See [experiments.md](experiments.md) for details. CV and public leaderboard results are not independent performance estimates after repeated configuration selection; the gap between them should be interpreted with caution.

### Implemented features

- Exploratory data analysis in Jupyter Notebook, missing value imputation, scaling and one-hot encoding.
- Stratified 5-fold cross-validation (seed 42), with preprocessing fitted within training folds.
- Dummy, Logistic Regression, KNN, SVM, Decision Tree, Random Forest, CatBoost, LightGBM and XGBoost classifiers.
- PyTorch MLP with BatchNorm, Dropout, configurable optimizers, learning rate schedulers and early stopping.
- Configurable feature engineering, custom sklearn transformers for ticket frequencies and group-based age imputation, ablation study, and LightGBM Split/Gain Importance.
- Manual hyperparameter tuning, regularization, hard/soft voting and stacking.
- Full-training-set fitting and Kaggle CSV generation for classical models.

### Project structure

```text
titanic-survival-prediction/
├── data/                 # local train.csv and test.csv
├── notebooks/eda.ipynb   # exploratory data analysis
├── outputs/              # generated Kaggle submissions
├── src/
│   ├── config.py          # experiment configuration
│   ├── data.py            # data loading
│   ├── features.py        # feature engineering
│   ├── transformers.py    # custom sklearn transformers
│   ├── preprocessing.py   # ColumnTransformer and Pipeline
│   ├── validation.py      # cross-validation
│   ├── feature_importance.py
│   ├── plots.py
│   ├── submission.py
│   ├── models/            # classical models, MLP and ensembles
│   └── training/          # MLP training and evaluation
├── experiments.md
├── requirements.txt
└── main.py
```

### Installation and usage

```bash
git clone https://github.com/hydrazze/titanic-survival-prediction.git
cd titanic-survival-prediction
conda create -n titanic python=3.12 -y
conda activate titanic
python -m pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [Kaggle data page](https://www.kaggle.com/competitions/titanic/data) and place them in `data/`. Datasets and generated outputs are excluded from Git using `.gitignore`.

Select a model and feature set in `src/config.py`. To reproduce EXP-085:

- `model_name = 'LGBMClassifier'`;
- `feature_engineering.enabled = True`;
- enable `FamilySize`, `FamilyCategory`, `AgeMissing` and `FarePclassRatio`; disable other engineered features;
- `preprocessing.numerical_features = ['Age', 'Fare']`, `age_imputation.enabled = False`;
- LightGBM parameters: `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`, `num_leaves=10`, `min_child_samples=20`, `subsample=0.8`, `subsample_freq=1`, seed 42.

For the best Random Forest submission, use the same V3 feature set and `model_name = 'RandomForestClassifier'` (100 trees, depth 7, remaining parameters as configured).

```bash
python main.py
```

The program reports mean CV accuracy and standard deviation. With `submission.enabled = True`, the classical-model branch writes `outputs/<filename>` with `PassengerId` and `Survived` columns. DNN training plots and separate LightGBM feature importance plotting functions are available.

**Tech stack:** Python, NumPy, Pandas, scikit-learn, PyTorch, LightGBM, XGBoost, CatBoost, Matplotlib, OmegaConf, Jupyter.
