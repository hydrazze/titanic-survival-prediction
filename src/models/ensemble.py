from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from omegaconf import OmegaConf

from src.models.classical import build_model

def build_ensemble(cfg, preprocessing_pipeline):
    estimators = []

    for model_name in cfg.ensemble.models:
        params = OmegaConf.to_container(
            cfg.models[model_name],
            resolve=True
        )

        model = build_model(model_name, params)

        pipeline = Pipeline([
            ('preprocessing', clone(preprocessing_pipeline)),
            ('model', model)
        ])

        estimators.append((model_name, pipeline))

    if cfg.model_name == 'VotingClassifier':
        return VotingClassifier(
            estimators=estimators,
            voting=cfg.ensemble.voting,
            weights=cfg.ensemble.weights,
            n_jobs=1
        )

    if cfg.model_name == 'StackingClassifier':
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                max_iter=1000
            ),
            cv=StratifiedKFold(
                n_splits=cfg.ensemble.stacking_cv,
                shuffle=True,
                random_state=cfg.seed
            ),
            stack_method='predict_proba',
            passthrough=False,
            n_jobs=1
        )

    raise ValueError(f'Unknown ensemble: {cfg.model_name}')