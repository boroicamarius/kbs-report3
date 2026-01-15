"""
Utility functions for the trading prediction system.
"""

import numpy as np
import torch
import random
import os


def set_seed(seed: int):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = 'cuda') -> torch.device:
    """
    Get appropriate device (CPU or GPU).
    
    Args:
        device_str: 'cuda' or 'cpu'
    
    Returns:
        torch.device object
    """
    if device_str == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def count_parameters(model) -> int:
    """Count total trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_results(results: dict, metric_keys: list = None) -> str:
    """
    Format results dictionary for printing.
    
    Args:
        results: Results dictionary
        metric_keys: Keys to display
    
    Returns:
        Formatted string
    """
    if metric_keys is None:
        metric_keys = list(results.keys())
    
    lines = []
    for key in metric_keys:
        if key in results:
            value = results[key]
            if isinstance(value, float):
                lines.append(f"{key:30s}: {value:12.6f}")
            else:
                lines.append(f"{key:30s}: {value}")
    
    return '\n'.join(lines)


def denormalize_array(data: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Denormalize array from [0, 1] to [min_val, max_val].
    
    Args:
        data: Normalized data
        min_val: Minimum value
        max_val: Maximum value
    
    Returns:
        Denormalized data
    """
    return data * (max_val - min_val) + min_val


def create_directories(paths: list):
    """Create directories if they don't exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)
