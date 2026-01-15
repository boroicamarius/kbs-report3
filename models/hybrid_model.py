"""
Re-export of DualHeadHybrid model for convenience.
"""

from models.layers import DualHeadHybrid, TemporalAttention, CNNFeatureExtractor, CausalConv1d

__all__ = ['DualHeadHybrid', 'TemporalAttention', 'CNNFeatureExtractor', 'CausalConv1d']
