from src.config import config as cfg
from src.data import load_data
from src.preprocessing import build_preprocessing
from src.validation import validation, validation_dnn
from src.models.classical import build_model
from sklearn.pipeline import Pipeline
from omegaconf import OmegaConf
from src.plots import plot_history

if __name__ == '__main__':
    X_train, y_train, X_test, test_pass_id = load_data(cfg)
    transformer = build_preprocessing(cfg)

    if cfg.model_name == 'DNN':
        accuracy, std, train_loss, val_loss, val_accuracy = validation_dnn(
            cfg, transformer, X_train, y_train
        )
        plot_history(train_loss, val_loss, val_accuracy)
    else:    
        model = build_model(cfg.model_name, OmegaConf.to_container(cfg.models[cfg.model_name], resolve=True))
        pipeline = Pipeline([
                                ('preprocessing', transformer), 
                                ('model', model)
                            ])

        accuracy, std = validation(cfg, pipeline, X_train, y_train)

    print(f'Model: {cfg.model_name}, accuracy: {accuracy}, std: {std}')