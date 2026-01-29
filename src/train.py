
import torch
from tqdm.auto import tqdm
import torch.nn.functional as F

def train_one_epoch(model, loader, optimizer, device):
    """Train the model for one epoch."""
    model.train()
    total_loss = 0
    
    for batch in tqdm(loader, desc="Training"):
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        # returns dict of logits: {layer_idx: logits, ..., 'final': logits}
        outputs = model(input_ids, attention_mask)
        
        loss = 0
        # Simple loss: sum of CE loss at all exits
        # You might want to weigh them differently or use knowledge distillation (Self-Distillation)
        for key, logits in outputs.items():
            loss += F.cross_entropy(logits, labels)
            
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(loader)
    print(f"Training Loss: {avg_loss:.4f}")
    return avg_loss

def eval_full(model, loader, device):
    """Evaluate accuracy at all exits."""
    model.eval()
    correct = {k: 0 for k in model.exit_layers + ['final']}
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask)
            
            total += labels.size(0)
            
            for key, logits in outputs.items():
                preds = logits.argmax(dim=-1)
                correct[str(key) if isinstance(key, int) else key] += (preds == labels).sum().item()
                
    accuracies = {k: v / total for k, v in correct.items()}
    print("Accuracies:", accuracies)
    return accuracies
