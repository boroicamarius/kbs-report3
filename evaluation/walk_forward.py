"""
Walk-Forward Validation (WFV) for time series model development and testing.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class WFVWindow:
    """Single walk-forward validation window."""
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    fold: int


class WalkForwardValidator:
    """
    Anchored Walk-Forward Validation.
    
    Training window grows, test window slides forward.
    """
    
    def __init__(self, data_length: int, initial_train_size: int,
                 test_size: int, step_size: int = None):
        """
        Args:
            data_length: Total data points available
            initial_train_size: Size of initial training window
            test_size: Size of each test window
            step_size: How far to slide forward (default: test_size)
        """
        self.data_length = data_length
        self.initial_train_size = initial_train_size
        self.test_size = test_size
        self.step_size = step_size if step_size is not None else test_size
    
    def get_windows(self) -> List[WFVWindow]:
        """
        Generate all walk-forward windows.
        
        Returns:
            List of WFVWindow objects
        """
        windows = []
        fold = 0
        train_start = 0
        train_end = self.initial_train_size
        
        while train_end + self.test_size <= self.data_length:
            test_start = train_end
            test_end = min(train_end + self.test_size, self.data_length)
            
            windows.append(WFVWindow(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                fold=fold
            ))
            
            fold += 1
            train_end = test_end  # Expand training window
        
        return windows
    
    def get_num_windows(self) -> int:
        """Return number of validation windows."""
        return len(self.get_windows())


class TimeSeriesSplit:
    """
    Scikit-learn compatible time series cross-validator.
    """
    
    def __init__(self, n_splits: int = 5, gap: int = 0):
        """
        Args:
            n_splits: Number of splits
            gap: Number of samples to exclude between train and test
        """
        self.n_splits = n_splits
        self.gap = gap
    
    def split(self, X: np.ndarray, y=None, groups=None):
        """
        Generate train/test indices.
        
        Args:
            X: Data array
            y: Labels (unused)
            groups: Group labels (unused)
        
        Yields:
            (train_indices, test_indices) tuples
        """
        n_samples = len(X)
        indices = np.arange(n_samples)
        
        test_size = n_samples // (self.n_splits + 1)
        train_size = n_samples - self.n_splits * test_size
        
        train_start = 0
        test_start = train_size
        
        for i in range(self.n_splits):
            train_end = test_start - self.gap
            test_end = test_start + test_size
            
            train_indices = indices[train_start:train_end]
            test_indices = indices[test_start:test_end]
            
            yield train_indices, test_indices
            
            test_start = test_end
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Return number of splits."""
        return self.n_splits


class ExpandingWindowValidator:
    """
    Expanding window validation where training set grows monotonically.
    """
    
    def __init__(self, min_train_size: int, test_size: int,
                 step_size: int = None):
        """
        Args:
            min_train_size: Minimum training set size
            test_size: Size of test window
            step_size: How far to slide test window forward
        """
        self.min_train_size = min_train_size
        self.test_size = test_size
        self.step_size = step_size if step_size else test_size
    
    def split(self, X: np.ndarray):
        """
        Generate expanding windows.
        
        Args:
            X: Data array
        
        Yields:
            (train_indices, test_indices)
        """
        n_samples = len(X)
        train_size = self.min_train_size
        
        while train_size + self.test_size <= n_samples:
            train_indices = np.arange(0, train_size)
            test_indices = np.arange(train_size, min(train_size + self.test_size, n_samples))
            
            yield train_indices, test_indices
            
            train_size += self.step_size


class SlidingWindowValidator:
    """
    Sliding window validation where both train and test windows move forward.
    """
    
    def __init__(self, train_size: int, test_size: int, step_size: int = None):
        """
        Args:
            train_size: Size of training window
            test_size: Size of test window
            step_size: How far to slide both windows forward
        """
        self.train_size = train_size
        self.test_size = test_size
        self.step_size = step_size if step_size else test_size
    
    def split(self, X: np.ndarray):
        """
        Generate sliding windows.
        
        Args:
            X: Data array
        
        Yields:
            (train_indices, test_indices)
        """
        n_samples = len(X)
        window_size = self.train_size + self.test_size
        start = 0
        
        while start + window_size <= n_samples:
            train_indices = np.arange(start, start + self.train_size)
            test_indices = np.arange(start + self.train_size, start + window_size)
            
            yield train_indices, test_indices
            
            start += self.step_size
