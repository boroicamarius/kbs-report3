"""
PyTorch Dataset class for boundary prediction modeling.
"""

import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Tuple, Optional


class BoundaryPredictionDataset(Dataset):
    """
    PyTorch Dataset for boundary prediction.
    
    Args:
        X: Feature sequences of shape (N, lookback, features)
        y_high: Target high boundaries
        y_low: Target low boundaries
        normalize_targets: Whether to normalize targets
    """
    
    def __init__(self, X: np.ndarray, y_high: np.ndarray, y_low: np.ndarray,
                 normalize_targets: bool = False):
        """
        Initialize dataset.
        
        Args:
            X: Input features of shape (N, lookback, features)
            y_high: High boundary targets
            y_low: Low boundary targets
            normalize_targets: If True, normalize targets to [0, 1]
        """
        self.X = torch.FloatTensor(X)
        self.y_high = torch.FloatTensor(y_high)
        self.y_low = torch.FloatTensor(y_low)
        
        # Store original targets for denormalization
        self.y_high_original = y_high.copy()
        self.y_low_original = y_low.copy()
        
        if normalize_targets:
            # Normalize targets to [0, 1] range
            self.high_min = y_high.min()
            self.high_max = y_high.max()
            self.low_min = y_low.min()
            self.low_max = y_low.max()
            
            self.y_high = torch.FloatTensor(
                (y_high - self.high_min) / (self.high_max - self.high_min + 1e-8)
            )
            self.y_low = torch.FloatTensor(
                (y_low - self.low_min) / (self.low_max - self.low_min + 1e-8)
            )
        else:
            self.high_min = None
            self.high_max = None
            self.low_min = None
            self.low_max = None
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get item from dataset.
        
        Args:
            idx: Index
        
        Returns:
            (X, y_high, y_low) tensors
        """
        return self.X[idx], self.y_high[idx], self.y_low[idx]
    
    def denormalize_targets(self, y_high: np.ndarray, 
                           y_low: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Denormalize target predictions back to original scale.
        
        Args:
            y_high: Normalized high predictions
            y_low: Normalized low predictions
        
        Returns:
            Denormalized high and low predictions
        """
        if self.high_min is None or self.high_max is None:
            return y_high, y_low
        
        y_high_denorm = y_high * (self.high_max - self.high_min) + self.high_min
        y_low_denorm = y_low * (self.low_max - self.low_min) + self.low_min
        
        return y_high_denorm, y_low_denorm


class DataSplitter:
    """Utility for splitting time series data into train/val/test sets."""
    
    @staticmethod
    def temporal_split(X: np.ndarray, y_high: np.ndarray, y_low: np.ndarray,
                      train_ratio: float = 0.6, val_ratio: float = 0.2) -> dict:
        """
        Temporal split preserving time series integrity.
        
        Args:
            X: Features
            y_high: High targets
            y_low: Low targets
            train_ratio: Proportion for training
            val_ratio: Proportion for validation (rest goes to test)
        
        Returns:
            Dictionary with train/val/test splits
        """
        n_samples = len(X)
        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)
        
        train_indices = np.arange(0, train_size)
        val_indices = np.arange(train_size, train_size + val_size)
        test_indices = np.arange(train_size + val_size, n_samples)
        
        return {
            'train': {
                'X': X[train_indices],
                'y_high': y_high[train_indices],
                'y_low': y_low[train_indices],
                'indices': train_indices
            },
            'val': {
                'X': X[val_indices],
                'y_high': y_high[val_indices],
                'y_low': y_low[val_indices],
                'indices': val_indices
            },
            'test': {
                'X': X[test_indices],
                'y_high': y_high[test_indices],
                'y_low': y_low[test_indices],
                'indices': test_indices
            }
        }
    
    @staticmethod
    def walk_forward_window(X: np.ndarray, y_high: np.ndarray, y_low: np.ndarray,
                           train_start: int, test_start: int, test_end: int) -> Tuple:
        """
        Extract a walk-forward window.
        
        Args:
            X: Features
            y_high: High targets
            y_low: Low targets
            train_start: Start index for training
            test_start: Start index for testing
            test_end: End index for testing
        
        Returns:
            (X_train, y_high_train, y_low_train, X_test, y_high_test, y_low_test)
        """
        X_train = X[train_start:test_start]
        y_high_train = y_high[train_start:test_start]
        y_low_train = y_low[train_start:test_start]
        
        X_test = X[test_start:test_end]
        y_high_test = y_high[test_start:test_end]
        y_low_test = y_low[test_start:test_end]
        
        return X_train, y_high_train, y_low_train, X_test, y_high_test, y_low_test
