from copy import deepcopy

class EarlyStopping:
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.best_state = None
        self.best_epoch = None
        self.counter = 0
        
    def step(self, val_loss, model, epoch):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            self.best_state = deepcopy(model.state_dict())
        else:
            self.counter += 1
        
        return self.counter >= self.patience