import torch.nn as nn
from src.models.deep_learning import build_activation

class MLP(nn.Module):
    def __init__(self, cfg, input_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, cfg.dnn.architecture.hidden_dim), 
                            build_activation(cfg.dnn.architecture.activation), 
                            nn.Linear(cfg.dnn.architecture.hidden_dim, cfg.dnn.architecture.output_dim))
    
    def forward(self, x):
        return self.net(x)