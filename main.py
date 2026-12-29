from src.config import config as cfg
from src.data import load_data
from src.preprocessing import build_preprocessing
from src.validation import validation, validation_dnn
from src.models.classical import build_model
from sklearn.pipeline import Pipeline
from omegaconf import OmegaConf
from src.plots import plot_history, barh_feature_importance
from src.features import build_features
from src.transformers import GroupTransformer, GroupAgeImputer
from src.feature_importance import get_mean_feature_importance
from src.models.ensemble import build_ensemble
from src.submission import generate_submission

if __name__ == '__main__':
    X_train, y_train, X_test, test_pass_id = load_data(cfg)
    if cfg.feature_engineering.enabled:
        X_train = build_features(cfg, X_train)
        X_test = build_features(cfg, X_test)
        
    group_transformer = 'passthrough'
    if cfg.feature_engineering.enabled and (cfg.feature_engineering.TicketGroupSize.enabled or cfg.feature_engineering.FarePerTicketMember.enabled):
        group_transformer = GroupTransformer(
            ticket_group_size=cfg.feature_engineering.TicketGroupSize.enabled,
            fare_per_ticket_member=cfg.feature_engineering.FarePerTicketMember.enabled
        )
    
    age_transformer = 'passthrough'

    if cfg.age_imputation.enabled:
        age_transformer = GroupAgeImputer(
            group_columns=list(cfg.age_imputation.group_columns)
        )
    
    transformer = build_preprocessing(cfg)
    preprocessing_pipeline = Pipeline([
        ('group_features', group_transformer),
        ('age_imputation', age_transformer),
        ('preprocessing', transformer)
    ])

    if cfg.model_name == 'DNN':
        accuracy, std, train_loss, val_loss, val_accuracy = validation_dnn(
            cfg, preprocessing_pipeline, X_train, y_train
        )
        plot_history(train_loss, val_loss, val_accuracy)
    elif cfg.model_name in ['VotingClassifier', 'StackingClassifier']:
        pipeline = build_ensemble(cfg, preprocessing_pipeline)
        accuracy, std, estimators = validation(cfg, pipeline, X_train, y_train)
    else:    
        model = build_model(cfg.model_name, OmegaConf.to_container(cfg.models[cfg.model_name], resolve=True))
        pipeline = Pipeline([
                                ('preprocessing', preprocessing_pipeline), 
                                ('model', model)
                            ])

        accuracy, std, estimators = validation(cfg, pipeline, X_train, y_train)
        
        if cfg.submission.enabled:
            generate_submission(
                cfg,
                pipeline,
                X_train,
                y_train,
                X_test,
                test_pass_id
            )
        
        # importance = get_mean_feature_importance(estimators)
        
        # print(importance)
        # barh_feature_importance(importance)

    print(f'Model: {cfg.model_name}, accuracy: {accuracy}, std: {std}')