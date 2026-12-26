from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.training.dataset import build_dataloader
from src.models.dnn import MLP
from src.models.deep_learning import build_optimizer, build_loss
from src.training.train import train_one_epoch
from src.training.evaluate import evaluate_model
import torch
import numpy as np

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
  
  
def validation_dnn(cfg, transformer, X, y):  
    accuracy_folds = []
    
    cv = StratifiedKFold(n_splits=cfg.validation.n_splits, shuffle=cfg.validation.shuffle, random_state=cfg.seed)
    for (train_idx, val_idx) in cv.split(X, y):
      X_train = transformer.fit_transform(X.iloc[train_idx])
      X_val = transformer.transform(X.iloc[val_idx])

      y_train = y.iloc[train_idx]
      y_val = y.iloc[val_idx]
      
      loader_train = build_dataloader(X_train, y_train, batch_size=cfg.dnn.training.batch_size, shuffle=True)
      loader_val = build_dataloader(X_val, y_val, batch_size=cfg.dnn.training.batch_size, shuffle=False)
      
      torch.manual_seed(cfg.seed)
      
      model = MLP(cfg, X_train.shape[1])
      
      optimizer = build_optimizer(cfg, model, cfg.dnn.training.optimizer)
      criterion = build_loss(cfg.dnn.training.loss_fn)
      
      train_loss, val_accuracy = [], []
      
      for epoch in range(cfg.dnn.training.epochs):
        train_loss_epoch = train_one_epoch(model, loader_train, optimizer, criterion)
        val_accuracy_epoch = evaluate_model(model, loader_val, criterion, cfg.dnn.inference.threshold)
      
        train_loss.append(train_loss_epoch)
        val_accuracy.append(val_accuracy_epoch)
      
      accuracy_folds.append(val_accuracy)
    
    return np.mean(accuracy_folds), np.std(accuracy_folds)
  