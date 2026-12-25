from sklearn.model_selection import StratifiedKFold, cross_val_score

def validation(cfg, pipeline, X, y):  
    cv = StratifiedKFold(n_splits=cfg.validation.n_splits, shuffle=cfg.validation.shuffle, random_state=cfg.seed)
    cross_score = cross_val_score(
                    estimator=pipeline,
                    X=X, 
                    y=y, 
                    cv=cv, 
                    scoring='accuracy',
                    n_jobs=-1,
                    error_score='raise'
                  )
    
    return cross_score.mean(), cross_score.std()