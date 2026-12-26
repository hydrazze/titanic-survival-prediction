from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

def build_model(model_name, params):
    model_dict = {
                    'DummyClassifier': DummyClassifier,
                    'LogisticRegression': LogisticRegression,
                    'KNeighborsClassifier': KNeighborsClassifier,
                    'SVM': SVC,
                    'DecisionTreeClassifier': DecisionTreeClassifier,
                    'RandomForestClassifier': RandomForestClassifier,
                    'CatBoostClassifier': CatBoostClassifier,
                    'LGBMClassifier': LGBMClassifier,
                    'XGBClassifier': XGBClassifier
                }
    
    return model_dict[model_name](**params)