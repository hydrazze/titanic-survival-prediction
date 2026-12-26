from sklearn.model_selection import StratifiedKFold, cross_val_score, StratifiedShuffleSplit

def validation(cfg, pipeline, X, y):  
    cv = StratifiedKFold(n_splits=cfg.validation.n_splits, shuffle=cfg.validation.shuffle, random_state=cfg.seed)
    # cv = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    cross_score = cross_val_score(
                    estimator=pipeline,
                    X=X,
                    y=y,
                    cv=cv, 
                    scoring=cfg.metric,
                    n_jobs=-1,
                    error_score='raise'
                  )
    
    return cross_score.mean(), cross_score.std()