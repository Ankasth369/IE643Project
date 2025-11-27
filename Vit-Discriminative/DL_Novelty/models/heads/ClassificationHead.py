# ClassificationHead.py
import torch
import torch.nn as nn

class ClassificationHead(nn.Module):
    """
    Discriminative head for binary anomaly classification. 
    Added Dropout for final regularization.
    """
    # --- CHANGE 1: Accept dropout_rate and use default 0.1 ---
    def __init__(self, vit_embedding_dim: int = 768, dropout_rate: float = 0.1):
        super().__init__()
        
        # Simple two-layer MLP for classification
        self.head = nn.Sequential(
            nn.Linear(vit_embedding_dim, 256),
            nn.ReLU(),
            # --- CHANGE 2: Use the passed dropout_rate parameter ---
            nn.Dropout(dropout_rate), 
            nn.Linear(256, 1) 
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)