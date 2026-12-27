import torch.nn as nn
import torch.optim as optim

def build_activation(activation_name):
    activation_dict = {
        'ReLU': nn.ReLU,
        'GeLU': nn.GELU,
        'Tanh': nn.Tanh,
        'Sigmoid': nn.Sigmoid,
        'LeakyReLU': nn.LeakyReLU,
        'SiLU': nn.SiLU
    }
    
    return activation_dict[activation_name]()

def build_optimizer(model, optimizer_name, params):
    optimizer_dict = {
        'Adam': optim.Adam,
        'AdamW': optim.AdamW,
        'SGD': optim.SGD
    }
    
    return optimizer_dict[optimizer_name](model.parameters(), **params)

def build_loss(loss_name):
    loss_dict = {
        'BCEWithLogitsLoss': nn.BCEWithLogitsLoss
    }
    
    return loss_dict[loss_name]()

def build_scheduler(scheduler_name, optimizer, params):
    scheduler_dict = {
        'CosineAnnealingLR': optim.lr_scheduler.CosineAnnealingLR,
        'StepLR': optim.lr_scheduler.StepLR
    }
    
    return scheduler_dict[scheduler_name](optimizer, **params)