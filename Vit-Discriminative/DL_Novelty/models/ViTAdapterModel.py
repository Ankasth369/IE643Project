# ViTAdapterModel.py
import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights 
import numpy as np

# --- Import Project Modules ---
try:
    from .heads.ClassificationHead import ClassificationHead
except ImportError:
    try:
        from models.heads.ClassificationHead import ClassificationHead
    except ImportError as e:
        print(f"Error importing ClassificationHead module in ViTAdapterModel: {e}")
        exit()


class ViTAdapterAnomalyModel(nn.Module):
    """
    The main anomaly detection model using ViT-Base-16 (Transfer Learning).
    Implements the Discriminative Objective.
    """
    # --- CHANGE 1: Accept dropout_rate in __init__ ---
    def __init__(self, time_window_len: int, max_vars: int, dropout_rate: float = 0.1):
        super().__init__()
        
        self.time_window_len = time_window_len
        self.max_vars = max_vars
        self.dropout_rate = dropout_rate # Store the rate
        
        # --- 1. Stable ViT Backbone (ImageNet Transfer Learning) ---
        print("Initializing **ViT-Base-16 with ImageNet Weights (Stable)**...")
        vit_weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.vit_backbone = vit_b_16(weights=vit_weights) 

        # --- 2. Adapt the ViT Input Layer (Patch Embedding) ---
        original_conv_proj = self.vit_backbone.conv_proj
        has_bias = original_conv_proj.bias is not None
        
        self.total_channels = self.max_vars * 2 
        
        new_conv_proj = nn.Conv2d(
            in_channels=self.total_channels,
            out_channels=original_conv_proj.out_channels,
            kernel_size=original_conv_proj.kernel_size,
            stride=original_conv_proj.stride,
            padding=original_conv_proj.padding,
            bias=has_bias
        )

        with torch.no_grad():
            new_conv_proj.weight.data[:, :3, :, :] = original_conv_proj.weight.data
            new_conv_proj.weight.data[:, 3:, :, :].fill_(0)
            if has_bias:
                new_conv_proj.bias.data.copy_(original_conv_proj.bias.data)

        self.vit_backbone.conv_proj = new_conv_proj
        
        # --- 3. Trainable Output Head (Discriminative) ---
        self.vit_output_dim = self.vit_backbone.hidden_dim
        
        # --- CHANGE 2: Pass dropout_rate to the ClassificationHead ---
        self.classification_head = ClassificationHead(
            vit_embedding_dim=self.vit_output_dim,
            dropout_rate=self.dropout_rate
        )

    def freeze_vit_backbone(self):
        """
        FINAL STRUCTURAL FIX: Unfreeze the input adapter, first 3 encoder blocks, 
        and the Classification Head to break logit saturation.
        """
        print("--- INFO: Freezing ViT body, UNFREEZING adapter, first 3 encoder blocks, and HEAD. ---")
        
        # 1. Freeze all ViT parameters initially
        for param in self.vit_backbone.parameters():
            param.requires_grad = False
            
        # 2. Unfreeze the Input Adapter (conv_proj)
        for param in self.vit_backbone.conv_proj.parameters():
             param.requires_grad = True
             
        # 3. Unfreeze the first 3 Transformer Encoder blocks
        for i, block in enumerate(self.vit_backbone.encoder.layers):
            if i < 3: 
                for param in block.parameters():
                    param.requires_grad = True
                    
        # 4. CRITICAL FIX: Unfreeze the Classification Head
        for param in self.classification_head.parameters():
            param.requires_grad = True
            
    def forward(self, x_image: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass using the standard ViT logic.
        """
        x_features = self.vit_backbone._process_input(x_image)
        cls_token = self.vit_backbone.class_token
        cls_tokens = cls_token.expand(x_features.shape[0], -1, -1)
        x_features = torch.cat([cls_tokens, x_features], dim=1)
        x_features = self.vit_backbone.encoder(x_features)
        x_pooled = x_features[:, 0] # [CLS] token
        
        logits = self.classification_head(x_pooled)
        return logits.squeeze(1)