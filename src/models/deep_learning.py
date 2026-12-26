import torch.nn as nn
import torch.optim as optim

def build_activation(activation_name):
    activation_dict = {
        'ReLU': nn.ReLU,
        'GeLU': nn.GELU,
        'Tanh': nn.Tanh,
        'Sigmoid': nn.Sigmoid
    }
    
    return activation_dict[activation_name]()

def build_optimizer(cfg, model, optimizer_name):
    optimizer_dict = {
        'Adam': optim.Adam,
        'AdamW': optim.AdamW
    }
    
    return optimizer_dict[optimizer_name](model.parameters(), lr=cfg.dnn.training.lr)

def build_loss(loss_name):
    loss_dict = {
        'BCEWithLogitsLoss': nn.BCEWithLogitsLoss
    }
    
    return loss_dict[loss_name]()