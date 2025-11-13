"""
BabyStep Curriculum Learning Algorithm

Gradually increases training set size over epochs, starting from a small subset
and growing at fixed intervals.
"""
import random
from torch.utils.data import DataLoader
from typing import Optional

from .base_cl import BaseCLCallback


class BabyStepCallback(BaseCLCallback):
    """BabyStep curriculum learning callback.

    This algorithm implements a simple predefined curriculum that gradually
    increases the training set size over epochs. It assumes data is ordered
    by difficulty (or can shuffle if not_sorted=True).

    The training set grows linearly:
    - Start with `start_rate` of the data
    - Every `grow_interval` epochs, add `grow_rate` more data
    - Continue until using 100% of data

    Sources:
        - Curriculum learning. https://dl.acm.org/doi/pdf/10.1145/1553374.1553380
        - Visualizing and understanding curriculum learning for long short-term memory networks.
          https://arxiv.org/pdf/1611.06204.pdf
        - From baby steps to leapfrog: How "less is more" in unsupervised dependency parsing.
          https://aclanthology.org/N10-1116.pdf

    Args:
        start_rate: Initial proportion of data to use (e.g., 0.0 = 0%, 0.2 = 20%)
        grow_rate: Growth rate per interval (e.g., 0.1 = add 10% each interval)
        grow_interval: Number of epochs between growth steps
        not_sorted: If True, shuffle data (assumes data is already sorted by difficulty)

    Example:
        >>> # Start with 20% of data, add 10% every 10 epochs
        >>> callback = BabyStepCallback(start_rate=0.2, grow_rate=0.1, grow_interval=10)
        >>>
        >>> # Epoch 1-10: 20% of data
        >>> # Epoch 11-20: 30% of data
        >>> # Epoch 21-30: 40% of data
        >>> # ... until 100%
    """

    def __init__(
        self,
        start_rate: float = 0.0,
        grow_rate: float = 0.1,
        grow_interval: int = 20,
        not_sorted: bool = False,
    ):
        super().__init__()
        self.name = 'baby_step'

        # Validate parameters
        assert 0.0 <= start_rate <= 1.0, "start_rate must be in [0, 1]"
        assert 0.0 < grow_rate <= 1.0, "grow_rate must be in (0, 1]"
        assert grow_interval > 0, "grow_interval must be positive"

        # Store hyperparameters
        self.start_rate = start_rate
        self.grow_rate = grow_rate
        self.grow_interval = grow_interval
        self.not_sorted = not_sorted

        # Data indices (set in _data_prepare)
        self.data_indices = None

    def _data_prepare(self, loader: DataLoader) -> None:
        """Setup data indices for curriculum."""
        super()._data_prepare(loader)

        # Create list of data indices
        self.data_indices = list(range(self.data_size))

        # If data is not sorted by difficulty, shuffle to simulate random difficulty
        if self.not_sorted:
            random.shuffle(self.data_indices)

        # Store original loader for properties
        self._original_loader = loader

    def _data_curriculum(self, loader: DataLoader) -> Optional[DataLoader]:
        """Schedule training data: gradually increase dataset size.

        Returns a new dataloader with a subset of data based on the current epoch.
        """
        # Calculate current data rate
        # epoch is 0-indexed, but we want curriculum to start at epoch 1
        epoch = self.current_epoch + 1

        # Calculate how much data to use
        # data_rate = start_rate + grow_rate * (number of growth periods)
        num_growth_periods = (epoch - 1) // self.grow_interval + 1
        data_rate = self.start_rate + self.grow_rate * num_growth_periods

        # Cap at 100%
        data_rate = min(1.0, data_rate)

        # Calculate actual number of samples
        data_size = int(self.data_size * data_rate)

        # If using all data, return None to use original loader
        if data_size >= self.data_size:
            return None

        # Select subset of indices (assumes indices are sorted by difficulty)
        selected_indices = self.data_indices[:data_size]

        # Create new dataloader with subset
        return self._create_subset_dataloader(
            selected_indices,
            shuffle=True,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
        )

    def state_dict(self) -> dict:
        """Save callback state for checkpointing."""
        state = super().state_dict()
        state.update({
            'start_rate': self.start_rate,
            'grow_rate': self.grow_rate,
            'grow_interval': self.grow_interval,
            'not_sorted': self.not_sorted,
            'data_indices': self.data_indices,
        })
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        """Load callback state from checkpoint."""
        super().load_state_dict(state_dict)
        self.data_indices = state_dict.get('data_indices')

    def __repr__(self) -> str:
        return (
            f"BabyStepCallback(start_rate={self.start_rate}, "
            f"grow_rate={self.grow_rate}, grow_interval={self.grow_interval}, "
            f"not_sorted={self.not_sorted})"
        )
