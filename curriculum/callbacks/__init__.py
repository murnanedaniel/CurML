"""
Curriculum Learning Callbacks for PyTorch Lightning
"""
from .base_cl import BaseCLCallback
from .baby_step import BabyStepCallback
from .self_paced import SelfPacedCallback

__all__ = [
    'BaseCLCallback',
    'BabyStepCallback',
    'SelfPacedCallback',
]
