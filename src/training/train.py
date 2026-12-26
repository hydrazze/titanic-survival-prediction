def train_one_epoch(model, loader, optimizer, criterion):
    total_loss, total_samples = 0.0, 0
    
    model.train()
    for Xb, yb in loader:
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        total_loss += loss.item() * Xb.shape[0]
        total_samples += Xb.shape[0]
            
        loss.backward()
        optimizer.step()
            
    return total_loss / total_samples