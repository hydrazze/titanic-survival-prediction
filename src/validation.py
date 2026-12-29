from sklearn.model_selection import StratifiedKFold, cross_validate
from src.training.dataset import build_dataloader
from src.models.dnn import MLP
from src.models.deep_learning import build_optimizer, build_loss, build_scheduler
from src.training.train import train_one_epoch
from src.training.evaluate import evaluate_model
from src.training.early_stopping import EarlyStopping
from omegaconf import OmegaConf
import torch
import numpy as np

def validation(cfg, pipeline, X, y):  
    cv = StratifiedKFold(n_splits=cfg.validation.n_splits, shuffle=cfg.validation.shuffle, random_state=cfg.seed)
    # cv = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    results = cross_validate(
                    estimator=pipeline,
                    X=X,
                    y=y,
                    cv=cv, 
                    scoring=cfg.metric,
                    n_jobs=-1,
                    error_score='raise',
                    return_estimator=True
                  )
    cross_score = results['test_score']
    
    return cross_score.mean(), cross_score.std(), results['estimator']
  
  
def validation_dnn(cfg, transformer, X, y):  
    val_accuracy_folds, accuracy_folds, train_loss_folds, val_loss_folds = [], [], [], []
    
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
      
      optimizer = build_optimizer(model, cfg.dnn.training.optimizer, OmegaConf.to_container(cfg.dnn.training.optimizers[cfg.dnn.training.optimizer], resolve=True))
      criterion = build_loss(cfg.dnn.training.loss_fn)
      if cfg.dnn.scheduler_enable:
        scheduler = build_scheduler(cfg.dnn.scheduler, optimizer, OmegaConf.to_container(cfg.dnn.schedulers[cfg.dnn.scheduler], resolve=True))
      early_stopping = EarlyStopping(
          patience=cfg.dnn.early_stopping.patience,
          min_delta=cfg.dnn.early_stopping.min_delta
      )
      
      train_loss, val_loss, val_accuracy = [], [], []
      
      for epoch in range(cfg.dnn.training.epochs):
        train_loss_epoch = train_one_epoch(model, loader_train, optimizer, criterion)
        val_accuracy_epoch, val_loss_epoch = evaluate_model(model, loader_val, criterion, cfg.dnn.inference.threshold)
        if cfg.dnn.scheduler_enable:
          scheduler.step()
      
        train_loss.append(train_loss_epoch)
        val_accuracy.append(val_accuracy_epoch)
        val_loss.append(val_loss_epoch)
        
        if cfg.dnn.early_stopping.enabled:
          if early_stopping.step(val_loss_epoch, model, epoch):
              break
      
      train_loss_folds.append(train_loss)
      val_loss_folds.append(val_loss)
      val_accuracy_folds.append(val_accuracy)

      if cfg.dnn.early_stopping.enabled:
        model.load_state_dict(early_stopping.best_state)
        accuracy_folds.append(val_accuracy[early_stopping.best_epoch])
      else:
        accuracy_folds.append(val_accuracy[-1])
    
    min_epochs = min(len(history) for history in train_loss_folds)

    train_loss_folds = [h[:min_epochs] for h in train_loss_folds]
    val_loss_folds = [h[:min_epochs] for h in val_loss_folds]
    val_accuracy_folds = [h[:min_epochs] for h in val_accuracy_folds]
    
    mean_train_loss = np.mean(train_loss_folds, axis=0)
    mean_val_loss = np.mean(val_loss_folds, axis=0)
    mean_val_accuracy = np.mean(val_accuracy_folds, axis=0)
    
    return (
      np.mean(accuracy_folds),
      np.std(accuracy_folds),
      mean_train_loss,
      mean_val_loss,
      mean_val_accuracy
  )