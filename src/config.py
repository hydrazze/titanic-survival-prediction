from omegaconf import OmegaConf
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

config = {
    'seed': 42,
    'model_name': 'DNN',
    'metric': 'accuracy',

    'paths': {
        'train': str(ROOT_DIR / 'data' / 'train.csv'),
        'test': str(ROOT_DIR / 'data' / 'test.csv'),
        'outputs': str(ROOT_DIR / 'outputs')
    },
    
    'models': {
        'LogisticRegression': {
            'max_iter': 100,
            'alpha': 1.0
        },
        'DummyClassifier': {
            'strategy': 'most_frequent'
        },
        'KNeighborsClassifier': {
            'n_neighbors': 5,
            'weights': 'uniform',
            'metric': 'minkowski',
            'p': 2
        },
        'SVM': {
            'C': 1,
            'kernel': 'rbf',
            'gamma': 'scale',
            'degree': 3
        },
        'DecisionTreeClassifier': {
            'criterion': 'gini',
            'max_depth': 7,
            'min_samples_split': 2,
            'min_samples_leaf': 1, 
            'max_features': None,
            'random_state': '${seed}',
            'ccp_alpha': 0.0
        },
        'RandomForestClassifier': {
            'n_estimators': 100,
            'criterion': 'gini',
            'max_depth': 7,
            'min_samples_split': 2,
            'min_samples_leaf': 1, 
            'max_features': 'sqrt',
            'bootstrap': True,
            'random_state': '${seed}'
        },
        'CatBoostClassifier': {
            'iterations': 100,
            'depth': 6,
            'learning_rate': 0.1,
            'l2_leaf_reg': 3.0,
            'loss_function': 'Logloss',
            'random_seed': '${seed}',
            'verbose': False,
            'allow_writing_files': False,
            'thread_count': 1
        },
        'LGBMClassifier': {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'min_child_samples': 20,
            'max_depth': 6,
            'num_leaves': 10,
            'objective': 'binary',
            'subsample': 0.8,
            'subsample_freq': 1,
            'n_jobs': 1,
            'random_state': '${seed}',
            'verbosity': -1
        },
        'XGBClassifier': {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 6,
            'subsample': 0.8,
            'objective': 'binary:logistic',
            'random_state': '${seed}',
            'verbosity': 0,
            'n_jobs': 1,
            'reg_alpha': 0.0,
            'reg_lambda': 1.0, 
            'gamma': 0.0,
            'min_child_weight': 1,
            'colsample_bytree': 1.0,
            'tree_method': 'hist'
        }
    },
    
    'dnn': {
        'architecture': {
            'hidden_dims': [64, 32],
            'output_dim': 1,
            'activation': 'ReLU',
            'batch_norm': True,
            'dropout': 0.0
        },
        'training': {
            'batch_size': 32,
            'epochs': 30,
            'shuffle': True,
            'loss_fn': 'BCEWithLogitsLoss',

            'optimizer': 'Adam',

            'optimizers': {
                'Adam': {
                    'lr': 0.001,
                    'weight_decay': 0.0
                },
                'AdamW': {
                    'lr': 0.001,
                    'weight_decay': 0.01
                },
                'SGD': {
                    'lr': 0.01,
                    'momentum': 0.0,
                    'weight_decay': 0.0
                }
            }
        },
        'scheduler': 'StepLR',

        'schedulers': {
            'CosineAnnealingLR': {
                'T_max': '${dnn.training.epochs}',
                'eta_min': 0.00001
            },
            'StepLR': {
                'step_size': 10,
                'gamma': 0.5
            }
        },
        'early_stopping': {
            'enabled': False,
            'patience': 10,
            'min_delta': 0.0001
        },
        'inference': {
            'threshold': 0.5
        }
    },

    'data': {
        'target': 'Survived',
        'id_column': 'PassengerId'
    },

    'validation': {
        'n_splits': 5,
        'shuffle': True
    },
    
    'preprocessing': {
        'numerical_features': ['Age', 'Fare', 'SibSp', 'Parch'],
        'categorical_features': ['Sex', 'Embarked'],
        'ordinal_features': ['Pclass']
    }
}

config = OmegaConf.create(config)