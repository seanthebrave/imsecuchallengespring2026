"""
Model architectures for ImSecu2026 Challenge

Team: Antonello Di Pede, Dario Gosmar, Andrea Gaudino, Sean Kim
Course: IMSECU 2026 - Eurecom
"""

import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, AutoImageProcessor, AutoModel
import torchvision.models as standard_models

import warnings
warnings.filterwarnings('ignore')

class FrequencyExtractor(nn.Module):
    """
    Translates spatial RGB images into Log-Magnitude Frequency maps
    to expose hidden generative artifacts.
    """
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, C, H, W) containing RGB images.
        Returns:
            log_magnitude: Tensor of shape (B, C, H, W) containing frequency maps.
        """
        # This converts the image from the spatial domain to the frequency domain.
        fft_x = torch.fft.fft2(x)
        
        # This puts the low frequencies in the middle and high frequencies on the edges,
        # which makes it much easier for a CNN to learn the patterns.
        fft_x_shifted = torch.fft.fftshift(fft_x, dim=(-2, -1))
        
        # The FFT outputs complex numbers (real + imaginary). We just want the amplitude.
        magnitude = torch.abs(fft_x_shifted)
        
        # Apply a Logarithmic transformation
        log_magnitude = torch.log(magnitude + self.epsilon)
        
        return log_magnitude
    


class Resnet_Freq(nn.Module):
    """
    ResNet18(pretrained) detector with FFT images for Binary Classification
    """
    def __init__(self):
        super().__init__()          
        self.freq_extractor = FrequencyExtractor()

        # 1. Load the pre-trained ResNet18 backbone
        resnet = standard_models.resnet18(weights=standard_models.ResNet18_Weights.DEFAULT)
        
        # Strip the original pooling and fully connected layers
        self.freq_backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # 2. Add the Pooling Layer
        # This crushes the (B, 512, 14, 14) spatial grid into a single (B, 512, 1, 1) vector
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 3. Add the Classifier Head
        self.classifier = nn.Sequential(
            nn.Flatten(),                  
            nn.Linear(512, 256),         
            nn.ReLU(),                     
            nn.Dropout(0.3),               
            nn.Linear(256, 1)              
        )

    def forward(self, images):
        """
        Forward pass
        
        Args:
            images: Tensor of shape (batch, 3, 448, 448)
        Returns:
            logits: Tensor of shape (batch, 1)
        """
        # Convert crisp images to log-magnitude frequency maps
        freq_maps = self.freq_extractor(images)
        
        # Pass through ResNet. Output: (B, 512, 14, 14)
        freq_features = self.freq_backbone(freq_maps)
        
        # Pool features down to a single vector per image: (B, 512, 1, 1)
        pooled = self.pool(freq_features)
        
        # Pass through the linear head to get the final prediction: (B, 1)
        logits = self.classifier(pooled)

        return logits