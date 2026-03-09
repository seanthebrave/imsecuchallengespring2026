"""
Dataset loader for NTIRE 2026 Robust AI-Generated Image Detection
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

import warnings
warnings.filterwarnings('ignore', category=UserWarning)


class NTIRETrainDataset(Dataset):
    """
    Load training images from shards with labels.csv
    
    Args:
        shard_dir: Base directory containing shard_0, shard_1, ...
        shard_nums: List of shard indices to use (None = all 6 shards)
        transform: Albumentations transform pipeline
    """
    
    def __init__(self, shard_dir, shard_nums=None, transform=None):
        self.shard_dir = shard_dir
        self.transform = transform
        
        # Select shard directories
        if shard_nums is None:
            shard_nums = list(range(6))  # All shards
        
        self.shard_dirs = [
            os.path.join(shard_dir, f'shard_{i}') 
            for i in shard_nums 
            if os.path.isdir(os.path.join(shard_dir, f'shard_{i}'))
        ]
        
        # Load and concatenate all labels.csv
        label_dfs = []
        for shard_path in self.shard_dirs:
            csv_path = os.path.join(shard_path, 'labels.csv')
            df = pd.read_csv(csv_path)
            df['shard_path'] = shard_path
            label_dfs.append(df)
        
        self.label_df = pd.concat(label_dfs, ignore_index=True)
        
        # Print dataset info
        n_real = (self.label_df['label'] == 0).sum()
        n_fake = (self.label_df['label'] == 1).sum()
        print(f"Loaded {len(self.shard_dirs)} shards: {len(self.label_df)} images")
        print(f"  Real: {n_real} | Fake: {n_fake}")
    
    def __len__(self):
        return len(self.label_df)
    
    def __getitem__(self, idx):
        row = self.label_df.iloc[idx]
        
        # Build path to image
        img_path = os.path.join(row['shard_path'], 'images', row['image_name'])
        
        # Load image as RGB numpy array
        try:
            image = np.array(Image.open(img_path).convert('RGB'))
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = np.zeros((504, 504, 3), dtype=np.uint8)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image=image)['image']
        
        label = int(row['label'])
        return image, label

def get_transforms():
    """
    Get training and validation transforms
    
    Returns:
        train_transform: Aggressive augmentation for robustness
        val_transform: Minimal transforms for validation
    """
    
    # Training: simulate real-world degradations
    train_transform = A.Compose([
        # Resize smallest side to 512 (preserves aspect ratio)
        A.SmallestMaxSize(max_size=512, interpolation=1),
        
        # Random crop 448 (compatible with both CLIP-16 and DINOv2-14)
        A.RandomCrop(448, 448),
        A.HorizontalFlip(p=0.5),
        
        # Post-processing simulation (70% probability)
        A.OneOf([
            A.ImageCompression(quality_range=(40, 95), p=1.0),
            A.GaussianBlur(blur_limit=(3, 9), p=1.0),
            A.Downscale(scale_range=(0.3, 0.7), p=1.0),
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
        ], p=0.7),
        
        # Normalize and convert to tensor
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    # Validation: minimal transforms
    val_transform = A.Compose([
        A.SmallestMaxSize(max_size=512, interpolation=1),
        A.CenterCrop(448, 448),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return train_transform, val_transform

def get_freq_transforms():
    """
    Mild augmentations that preserve high-frequency artifacts for the FFT stream.
    No blur, no downscaling, no heavy compression.
    """
    train_freq_transform = A.Compose([
        A.SmallestMaxSize(max_size=512, interpolation=1),
        A.RandomCrop(448, 448),
        A.HorizontalFlip(p=0.5),
        # Light noise is okay, but NO blur or downscaling!
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    val_freq_transform = A.Compose([
        A.SmallestMaxSize(max_size=512, interpolation=1),
        A.CenterCrop(448, 448),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    return train_freq_transform, val_freq_transform

class TransformSubset(Dataset):
    """
    Apply specific transform to subset of dataset
    
    Allows using different transforms for train/val from same base dataset
    """
    
    def __init__(self, base_dataset, indices, transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # Get image from base dataset (without transform)
        actual_idx = self.indices[idx]
        row = self.base_dataset.label_df.iloc[actual_idx]
        
        # Build path and load image
        img_path = os.path.join(row['shard_path'], 'images', row['image_name'])
        
        try:
            image = np.array(Image.open(img_path).convert('RGB'))
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = np.zeros((504, 504, 3), dtype=np.uint8)
        
        # Apply THIS subset's transform
        if self.transform:
            image = self.transform(image=image)['image']
        
        label = int(row['label'])
        return image, label


class DualTransformSubset(Dataset):
    """
    Returns TWO versions of the image: (spatial_image, freq_image)
    """
    def __init__(self, base_dataset, indices, spatial_transform, freq_transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.spatial_transform = spatial_transform
        self.freq_transform = freq_transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        row = self.base_dataset.label_df.iloc[actual_idx]
        img_path = os.path.join(row['shard_path'], 'images', row['image_name'])
        
        try:
            image = np.array(Image.open(img_path).convert('RGB'))
        except Exception as e:
            image = np.zeros((504, 504, 3), dtype=np.uint8)
        
        # Apply the aggressive transform for CLIP/DINO
        img_spatial = self.spatial_transform(image=image)['image']
        # Apply the crisp transform for the FFT Extractor
        img_freq = self.freq_transform(image=image)['image']
        
        label = int(row['label'])
        return (img_spatial, img_freq), label