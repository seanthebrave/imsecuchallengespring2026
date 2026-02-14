"""
Model architectures for ImSecu2026 Challenge

Team: Antonello Di Pede, Dario Gosmar, Andrea Gaudino
Course: IMSECU 2026 - Eurecom
"""

import torch
import torch.nn as nn
from transformers import CLIPModel

import warnings
warnings.filterwarnings('ignore')

class CLIPDetector(nn.Module):
    """
    CLIP-based detector with frozen backbone
    
    Args:
        model_name: CLIP model variant (default: ViT-B/16)
        freeze_backbone: If True, only train classifier head
    """
    
    def __init__(self, model_name="openai/clip-vit-base-patch16", freeze_backbone=True):
        super().__init__()
        
        print(f"Loading {model_name}...")
        self.clip = CLIPModel.from_pretrained(model_name)
        
        # Freeze backbone weights
        if freeze_backbone:
            for param in self.clip.parameters():
                param.requires_grad = False
            print("✓ Backbone frozen (only classifier trainable)")
        
        # Get feature dimension
        feature_dim = self.clip.config.vision_config.hidden_size
        
        # Simple classifier head
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
        # Count trainable parameters
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"✓ Parameters: {trainable:,} trainable / {total:,} total")
    
    def forward(self, images):
        """
        Forward pass
        
        Args:
            images: Tensor of shape (batch, 3, 448, 448)
            
        Returns:
            logits: Tensor of shape (batch, 1)
        """
        # Extract features from CLIP (no gradients)
        with torch.no_grad():
            outputs = self.clip.vision_model(pixel_values=images,interpolate_pos_encoding=True)
            features = outputs.pooler_output  # (batch, feature_dim)
        
        # Classify
        logits = self.classifier(features)
        return logits