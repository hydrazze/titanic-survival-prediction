from omegaconf import OmegaConf
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

config = {
    'seed': 42,
    'model_name': 'LogisticRegression',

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