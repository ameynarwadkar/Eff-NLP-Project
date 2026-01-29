
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class BertMultiExit(nn.Module):
    def __init__(self, model_name, exit_layers, num_labels=2):
        super().__init__()
        self.exit_layers = sorted(exit_layers)
        self.num_labels = num_labels
        
        # Load base model config and model
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.output_hidden_states = True
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        
        # Create classifiers for each exit layer + final layer
        # If exit_layers are [2, 6], we have exits at 2, 6, and 12 (final)
        self.classifiers = nn.ModuleDict()
        
        # Classifier structure: simple linear layer on top of CLS token
        # You might want more complex heads (Pooler + Linear), but let's stick to simple for now
        hidden_size = self.config.hidden_size
        
        for layer_idx in self.exit_layers:
            self.classifiers[str(layer_idx)] = nn.Linear(hidden_size, num_labels)
            
        # Final classifier (standard BERT output)
        self.final_classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, return_hidden=False):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        # pooled_output = outputs.pooler_output # Only for final layer usually
        hidden_states = outputs.hidden_states # Tuple of (embeddings + 12 layers)
        
        # hidden_states[0] = embeddings
        # hidden_states[1] = layer 1 output
        # ...
        # hidden_states[12] = layer 12 output
        
        results = {}
        
        # Early exits
        for layer_idx in self.exit_layers:
            # We take the output of the specified layer.
            # hidden_states index is layer_idx (because index 0 is embeddings)
            # Actually, hidden_states includes embeddings at index 0, so layer 1 output is at index 1.
            # So layer N output is at index N.
            h = hidden_states[layer_idx] 
            # CLS token is at index 0 of sequence dim
            cls_out = h[:, 0, :]
            logits = self.classifiers[str(layer_idx)](cls_out)
            results[layer_idx] = logits
            
        # Final exit
        # Use the last hidden state's CLS
        last_h = outputs.last_hidden_state
        last_cls = last_h[:, 0, :]
        final_logits = self.final_classifier(last_cls)
        results['final'] = final_logits
        
        if return_hidden:
            return results, hidden_states
        return results
