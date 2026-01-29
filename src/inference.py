
import torch
import time
import numpy as np
from tqdm.auto import tqdm
from .utils import entropy_np

def run_policy(model, loader, device, policy="entropy", ent_thr=0.4, margin_thr=0.3):
    """
    Run inference with dynamic early exiting.
    policy: 'entropy' or 'margin'
    """
    model.eval()
    all_preds = []
    all_labels = []
    exit_counts = {k: 0 for k in model.exit_layers + ['final']}
    
    start_time = time.time()
    
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Inference ({policy})"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # For each sample, we need to process layer by layer or run forward and check hidden states.
            # To be truly efficient, we should forward pass layer by layer. 
            # But HuggingFace BERT implementation usually does full forward.
            # Ideally we modify the model to stop early, but here we simulate it or use the return_hidden=True
            
            outputs, hidden_states = model(input_ids, attention_mask, return_hidden=True)
            # outputs contains logits for all exits
            # We iterate over samples in the batch to decide where to exit
            
            bs = input_ids.size(0)
            
            batch_preds = []
            
            # This loop is slow in python, better vectorized, but logic is complex
            # Vectorized approach:
            
            # Gather all logits: [Batch, Layers, NumLabels]
            # But exits are irregular.
            
            for i in range(bs):
                exited = False
                for layer_idx in model.exit_layers:
                    logits = outputs[layer_idx][i] # [NumLabels]
                    probs = torch.softmax(logits, dim=-1)
                    
                    # Check criteria
                    if policy == "entropy":
                        # Compute entropy
                        p_np = probs.cpu().numpy()
                        ent = entropy_np(p_np)
                        if ent < ent_thr:
                            pred = logits.argmax().item()
                            batch_preds.append(pred)
                            exit_counts[layer_idx] += 1
                            exited = True
                            break
                    elif policy == "margin":
                        # Compute margin (top1 - top2)
                        top2 = torch.topk(probs, 2).values
                        margin = top2[0] - top2[1]
                        if margin > margin_thr:
                            pred = logits.argmax().item()
                            batch_preds.append(pred)
                            exit_counts[layer_idx] += 1
                            exited = True
                            break
                            
                if not exited:
                    # Final exit
                    logits = outputs['final'][i]
                    pred = logits.argmax().item()
                    batch_preds.append(pred)
                    exit_counts['final'] += 1
            
            all_preds.extend(batch_preds)
            all_labels.extend(labels.cpu().numpy())
            
    end_time = time.time()
    elapsed = end_time - start_time
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()
    
    print(f"Policy: {policy} | Acc: {acc:.4f} | Time: {elapsed:.2f}s")
    print("Exit counts:", exit_counts)
    
    return acc, elapsed, exit_counts

def measure_full_depth_latency(model, loader, device):
    """Measure latency if we always go to the end."""
    model.eval()
    start_time = time.time()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Full Depth Latency"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            _ = model(input_ids, attention_mask)
    return time.time() - start_time
