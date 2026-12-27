import torch.nn as nn
from src.models.deep_learning import build_activation

class MLP(nn.Module):
    def __init__(self, cfg, input_dim):
        super().__init__()
        
        layers, last_hidden_dim = [], input_dim
        for hidden_dim in cfg.dnn.architecture.hidden_dims:
            layers.append(nn.Linear(last_hidden_dim, hidden_dim))
            if cfg.dnn.architecture.batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(build_activation(cfg.dnn.architecture.activation))
            if cfg.dnn.architecture.dropout > 0.0:
                layers.append(nn.Dropout(cfg.dnn.architecture.dropout))
            last_hidden_dim = hidden_dim
        layers.append(nn.Linear(last_hidden_dim, cfg.dnn.architecture.output_dim))
            
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)