"""
Custom loss functions: Unilateral Mean Squared Error (UMSE) and Pinball Loss.
"""

import torch
import torch.nn as nn


class UnilateralBoundaryLoss(nn.Module):
    """
    Unilateral Mean Squared Error (UMSE) Loss.
    
    Asymmetric loss that penalizes boundary breaches (underestimation of risk)
    more heavily than conservative predictions (overestimation).
    
    For High boundary: Penalizes predictions below actual (underestimation).
    For Low boundary: Penalizes predictions above actual (underestimation).
    """
    
    def __init__(self, penalty_weight: float = 4.0, safe_weight: float = 0.1):
        """
        Args:
            penalty_weight: Weight for dangerous errors (boundary breach)
            safe_weight: Weight for safe errors (conservative prediction)
        """
        super(UnilateralBoundaryLoss, self).__init__()
        self.penalty_weight = penalty_weight
        self.safe_weight = safe_weight
    
    def forward(self, pred_high: torch.Tensor, target_high: torch.Tensor,
                pred_low: torch.Tensor, target_low: torch.Tensor) -> torch.Tensor:
        """
        Compute UMSE loss for boundaries.
        
        Args:
            pred_high: Predicted high boundaries [batch, 1]
            target_high: Actual high boundaries [batch, 1]
            pred_low: Predicted low boundaries [batch, 1]
            target_low: Actual low boundaries [batch, 1]
        
        Returns:
            Weighted loss scalar
        """
        # High boundary: Dangerous when pred_high < target_high
        error_high = target_high - pred_high
        mse_high = error_high ** 2
        
        # Underestimation of High (error > 0)
        penalty_mask_high = (error_high > 0).float()
        weighted_loss_high = mse_high * (self.safe_weight + (self.penalty_weight - self.safe_weight) * penalty_mask_high)
        
        # Low boundary: Dangerous when pred_low > target_low
        error_low = target_low - pred_low
        mse_low = error_low ** 2
        
        # Underestimation of Low (error < 0, or equivalently pred_low > target_low)
        penalty_mask_low = (error_low < 0).float()
        weighted_loss_low = mse_low * (self.safe_weight + (self.penalty_weight - self.safe_weight) * penalty_mask_low)
        
        # Combine
        loss = torch.mean(weighted_loss_high) + torch.mean(weighted_loss_low)
        
        return loss


class PinballLoss(nn.Module):
    """
    Quantile (Pinball) Loss for probabilistic boundary estimation.
    
    Allows targeting specific percentiles of the distribution.
    For High: tau=0.90 (90th percentile)
    For Low: tau=0.10 (10th percentile)
    """
    
    def __init__(self, tau_high: float = 0.90, tau_low: float = 0.10):
        """
        Args:
            tau_high: Quantile for high boundary (e.g., 0.90 for 90th percentile)
            tau_low: Quantile for low boundary (e.g., 0.10 for 10th percentile)
        """
        super(PinballLoss, self).__init__()
        self.tau_high = tau_high
        self.tau_low = tau_low
    
    def forward(self, pred_high: torch.Tensor, target_high: torch.Tensor,
                pred_low: torch.Tensor, target_low: torch.Tensor) -> torch.Tensor:
        """
        Compute Pinball loss.
        
        Args:
            pred_high: Predicted high boundaries [batch, 1]
            target_high: Actual high boundaries [batch, 1]
            pred_low: Predicted low boundaries [batch, 1]
            target_low: Actual low boundaries [batch, 1]
        
        Returns:
            Combined pinball loss
        """
        # High boundary loss
        error_high = target_high - pred_high
        loss_high = torch.where(
            error_high >= 0,
            self.tau_high * error_high,
            (self.tau_high - 1.0) * error_high
        )
        
        # Low boundary loss
        error_low = target_low - pred_low
        loss_low = torch.where(
            error_low >= 0,
            self.tau_low * error_low,
            (self.tau_low - 1.0) * error_low
        )
        
        return torch.mean(loss_high) + torch.mean(loss_low)


class HybridBoundaryLoss(nn.Module):
    """
    Composite loss combining UMSE and Pinball Loss.
    
    Loss = gamma * UMSE + (1 - gamma) * Pinball
    """
    
    def __init__(self, gamma: float = 0.6, penalty_weight: float = 4.0,
                 tau_high: float = 0.90, tau_low: float = 0.10):
        """
        Args:
            gamma: Weight for UMSE vs Pinball (0 to 1)
            penalty_weight: UMSE penalty multiplier
            tau_high: High quantile for pinball
            tau_low: Low quantile for pinball
        """
        super(HybridBoundaryLoss, self).__init__()
        self.gamma = gamma
        self.umse_loss = UnilateralBoundaryLoss(penalty_weight=penalty_weight)
        self.pinball_loss = PinballLoss(tau_high=tau_high, tau_low=tau_low)
    
    def forward(self, pred_high: torch.Tensor, target_high: torch.Tensor,
                pred_low: torch.Tensor, target_low: torch.Tensor) -> torch.Tensor:
        """
        Compute hybrid loss.
        
        Args:
            pred_high: Predicted high boundaries [batch, 1]
            target_high: Actual high boundaries [batch, 1]
            pred_low: Predicted low boundaries [batch, 1]
            target_low: Actual low boundaries [batch, 1]
        
        Returns:
            Weighted combination of UMSE and Pinball loss
        """
        loss_umse = self.umse_loss(pred_high, target_high, pred_low, target_low)
        loss_pinball = self.pinball_loss(pred_high, target_high, pred_low, target_low)
        
        return self.gamma * loss_umse + (1.0 - self.gamma) * loss_pinball


class ScalarRegressionLoss(nn.Module):
    """
    Standard MSE loss for scalar price prediction (baseline).
    """
    
    def __init__(self):
        super(ScalarRegressionLoss, self).__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, pred_price: torch.Tensor, target_price: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_price: Predicted prices
            target_price: Actual prices
        
        Returns:
            MSE loss
        """
        return self.mse(pred_price, target_price)
