import pandas as pd

def get_feature_importance(pipeline):
    model = pipeline.named_steps['model']
    
    preprocessor = (pipeline.named_steps['preprocessing'].named_steps['preprocessing'])
    feature_names = preprocessor.get_feature_names_out()
    
    split_importnace = model.booster_.feature_importance(importance_type='split')
    gain_importance = model.booster_.feature_importance(importance_type='gain')
    
    return pd.DataFrame(data={'Split': split_importnace, 'Gain': gain_importance}, 
                        index=pd.Index(feature_names, name='Feature')
                       )

def get_mean_feature_importance(estimators):
    X_fi = []
    for estimator in estimators:
        fi = get_feature_importance(estimator)
        fi = fi / fi.sum()
        X_fi.append(fi)
    res = pd.concat(X_fi)
    
    return res.groupby(level=0).mean()