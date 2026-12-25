import pandas as pd

def load_data(cfg):
    train_data = pd.read_csv(cfg.paths.train)
    test_data = pd.read_csv(cfg.paths.test)
    
    X_train = train_data.drop(columns=[cfg.data.id_column, cfg.data.target])
    y_train = train_data[cfg.data.target].copy()
    
    X_test = test_data.drop(columns=cfg.data.id_column)
    test_pass_id = test_data[cfg.data.id_column].copy()
    
    return X_train, y_train, X_test, test_pass_id
    
    