"""
Evaluation metrics for boundary prediction.
"""

import numpy as np
import pandas as pd
from typing import Tuple


class BoundaryMetrics:
    """
    Metrics for evaluating boundary prediction quality.
    """
    
    @staticmethod
    def boundary_coverage(pred_high: np.ndarray, pred_low: np.ndarray,
                         actual_high: np.ndarray, actual_low: np.ndarray) -> float:
        """
        Boundary Coverage (BC): Percentage of time steps where predictions contain actuals.
        
        BC = (# times where pred_low <= actual_low AND pred_high >= actual_high) / total
        
        Args:
            pred_high: Predicted high boundaries
            pred_low: Predicted low boundaries
            actual_high: Actual high values (ground truth)
            actual_low: Actual low values (ground truth)
        
        Returns:
            Coverage ratio [0, 1]
        """
        covered = (pred_low <= actual_low) & (pred_high >= actual_high)
        return np.mean(covered.astype(float))
    
    @staticmethod
    def width_efficiency(pred_high: np.ndarray, pred_low: np.ndarray,
                        actual_high: np.ndarray, actual_low: np.ndarray) -> float:
        """
        Width Efficiency (WE): Normalized average width of predicted boundaries.
        
        Wider boundaries are less efficient (waste capital).
        WE = width_baseline / width_predicted
        where baseline is ATR-based boundaries.
        
        Args:
            pred_high: Predicted high boundaries
            pred_low: Predicted low boundaries
            actual_high: Actual high values
            actual_low: Actual low values
        
        Returns:
            Efficiency ratio (normalized to baseline)
        """
        pred_width = pred_high - pred_low
        actual_width = actual_high - actual_low
        
        # Reference baseline: use ATR-like estimate
        baseline_width = np.mean(actual_width) * 2.0  # Rough 2x ATR equivalent
        
        avg_pred_width = np.mean(pred_width)
        
        # Normalize: 1.0 = equal to baseline, >1 = more efficient, <1 = less efficient
        we = baseline_width / np.maximum(avg_pred_width, 1e-8)
        
        return np.clip(we, 0.5, 2.0)  # Clip to reasonable range
    
    @staticmethod
    def winkler_score(pred_high: np.ndarray, pred_low: np.ndarray,
                     actual_high: np.ndarray, actual_low: np.ndarray,
                     alpha: float = 1.0, beta: float = 1.0) -> float:
        """
        Winkler Score: Combined metric rewarding narrow width but penalizing coverage violations.
        
        WS = width + alpha * (2 * actual_low - pred_low - pred_high)  if coverage violated
             width + beta * (2 * actual_low - pred_low - pred_high)  if coverage ok
        
        Negative penalties for violations, positive rewards for safe predictions.
        
        Args:
            pred_high: Predicted high boundaries
            pred_low: Predicted low boundaries
            actual_high: Actual high values
            actual_low: Actual low values
            alpha: Penalty multiplier for high violations
            beta: Penalty multiplier for low violations
        
        Returns:
            Average Winkler Score (higher is better)
        """
        width = pred_high - pred_low
        
        # Check for violations
        high_violation = pred_high < actual_high
        low_violation = pred_low > actual_low
        
        score = width.copy().astype(float)
        
        # Penalize high violations
        score = np.where(high_violation,
                        score + alpha * (2 * (pred_high - actual_high)),
                        score)
        
        # Penalize low violations
        score = np.where(low_violation,
                        score + beta * (2 * (actual_low - pred_low)),
                        score)
        
        return np.mean(score)
    
    @staticmethod
    def mean_absolute_error(pred: np.ndarray, actual: np.ndarray) -> float:
        """Mean Absolute Error."""
        return np.mean(np.abs(pred - actual))
    
    @staticmethod
    def root_mean_squared_error(pred: np.ndarray, actual: np.ndarray) -> float:
        """Root Mean Squared Error."""
        return np.sqrt(np.mean((pred - actual) ** 2))
    
    @staticmethod
    def compute_all_metrics(pred_high: np.ndarray, pred_low: np.ndarray,
                           actual_high: np.ndarray, actual_low: np.ndarray) -> dict:
        """
        Compute all evaluation metrics.
        
        Args:
            pred_high: Predicted high boundaries
            pred_low: Predicted low boundaries
            actual_high: Actual high values
            actual_low: Actual low values
        
        Returns:
            Dictionary with all metrics
        """
        return {
            'boundary_coverage': BoundaryMetrics.boundary_coverage(pred_high, pred_low, actual_high, actual_low),
            'width_efficiency': BoundaryMetrics.width_efficiency(pred_high, pred_low, actual_high, actual_low),
            'winkler_score': BoundaryMetrics.winkler_score(pred_high, pred_low, actual_high, actual_low),
            'mae_high': BoundaryMetrics.mean_absolute_error(pred_high, actual_high),
            'mae_low': BoundaryMetrics.mean_absolute_error(pred_low, actual_low),
            'rmse_high': BoundaryMetrics.root_mean_squared_error(pred_high, actual_high),
            'rmse_low': BoundaryMetrics.root_mean_squared_error(pred_low, actual_low)
        }
