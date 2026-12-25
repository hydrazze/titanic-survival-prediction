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

    transformer = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, list(cfg.preprocessing.numerical_features)),
            ('cat', cat_pipeline, list(cfg.preprocessing.categorical_features)),
            ('ord', 'passthrough', list(cfg.preprocessing.ordinal_features))
        ],
        remainder='drop'
    )
    
    return transformer