from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

def build_preprocessing(cfg):
    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    num_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    num_features = list(cfg.preprocessing.numerical_features)
    cat_features = list(cfg.preprocessing.categorical_features)
    ord_features = list(cfg.preprocessing.ordinal_features)
    
    if cfg.feature_engineering.enabled:
        for feature in cfg.feature_engineering:
            if feature == 'enabled':
                continue
            if cfg.feature_engineering[feature].enabled:
                if cfg.feature_engineering[feature].num_feat:
                    num_features.append(cfg.feature_engineering[feature].name)
                elif cfg.feature_engineering[feature].cat_feat:
                    cat_features.append(cfg.feature_engineering[feature].name)
                else:
                    ord_features.append(cfg.feature_engineering[feature].name)
    print('Numerical:', num_features)
    print('Categorical:', cat_features)
    print('Ordinal:', ord_features)
    transformer = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_features),
            ('cat', cat_pipeline, cat_features),
            ('ord', 'passthrough', ord_features)
        ],
        remainder='drop'
    )
    
    return transformer