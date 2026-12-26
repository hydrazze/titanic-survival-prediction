import torch
from torch.utils.data import TensorDataset, DataLoader

def build_dataloader(X, y, batch_size, shuffle):
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y.to_numpy(), dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)
    
    return loader