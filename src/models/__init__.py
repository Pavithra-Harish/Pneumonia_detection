"""
Model architectures for pneumonia detection.
"""

from .resnet_model import PneumoniaResNet
from .densenet_model import PneumoniaDenseNet

__all__ = [
    'PneumoniaResNet',
    'PneumoniaDenseNet'
]
