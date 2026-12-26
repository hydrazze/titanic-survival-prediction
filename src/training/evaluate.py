import torch

def evaluate_model(model, loader, criterion, threshold):
    correct = 0
    total_samples = 0
    
    model.eval()
    for Xb, yb in loader:
        with torch.no_grad():
            logit = model(Xb)
            loss = criterion(logit, yb)         
            
        p = torch.sigmoid(logit)
        pred = torch.where(p >= threshold, 1, 0)
            
        accuracy = (pred == yb).float().mean()

        correct += (pred == yb).sum().item()
        total_samples += Xb.shape[0]
        
    return correct / total_samples