from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

def build_model(model_name, params):
    model_dict = {
                    'DummyClassifier': DummyClassifier,
                    'LogisticRegression': LogisticRegression
                }
    
    return model_dict[model_name](**params)