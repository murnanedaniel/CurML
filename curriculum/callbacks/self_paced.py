"""
Self-Paced Learning Curriculum Algorithm

Dynamically selects or reweights training samples based on their loss values,
starting with easy examples and gradually including harder ones.
"""
import math
import torch
from torch.utils.data import DataLoader
from typing import Optional, Literal

from .base_cl import BaseCLCallback


class SelfPacedCallback(BaseCLCallback):
    """Self-Paced Learning curriculum callback.

    This algorithm dynamically measures sample difficulty using loss values
    and either samples easy examples (hard selection) or reweights samples
    (soft selection) based on difficulty.

    The proportion of data grows according to a pacing/competence function:
    - Linear: grows linearly from start_rate to 1.0
    - Geometric: grows geometrically
    - Root-p: grows as p-th root function

    Sources:
        - Self-paced learning for latent variable models.
          https://proceedings.neurips.cc/paper/2010/file/e57c6b956a6521b28495f2886ca0977a-Paper.pdf

    Args:
        start_rate: Initial proportion of data to use (e.g., 0.1 = 10%)
        grow_epochs: Epoch when proportion reaches 1.0 (full dataset)
        grow_fn: Pacing function ('linear', 'geom', 'root-2', 'root-5', etc.)
        weight_fn: Weighting function:
            - 'hard': Hard selection (sample easy data only)
            - 'linear': Linear soft weighting
            - 'logarithmic': Logarithmic soft weighting
            - 'logistic': Logistic soft weighting
            - 'polynomial-t': Polynomial weighting with parameter t

    Example:
        >>> # Hard selection with linear growth
        >>> callback = SelfPacedCallback(
        ...     start_rate=0.1,
        ...     grow_epochs=50,
        ...     grow_fn='linear',
        ...     weight_fn='hard'
        ... )
        >>>
        >>> # Soft reweighting with geometric growth
        >>> callback = SelfPacedCallback(
        ...     start_rate=0.1,
        ...     grow_epochs=50,
        ...     grow_fn='geom',
        ...     weight_fn='linear'
        ... )
    """

    def __init__(
        self,
        start_rate: float = 0.1,
        grow_epochs: int = 50,
        grow_fn: str = 'linear',
        weight_fn: str = 'hard',
    ):
        super().__init__()
        self.name = 'self_paced'

        # Validate parameters
        assert 0.0 < start_rate <= 1.0, "start_rate must be in (0, 1]"
        assert grow_epochs > 0, "grow_epochs must be positive"

        # Store hyperparameters
        self.start_rate = start_rate
        self.grow_epochs = grow_epochs
        self.grow_fn = grow_fn
        self.weight_fn = weight_fn

        # Sample weights (for soft selection)
        self.weights = None

    def _data_curriculum(self, loader: DataLoader) -> Optional[DataLoader]:
        """Schedule training data based on loss-based difficulty measurement."""
        # Increment epoch (0-indexed in Lightning, so add 1 for curriculum)
        epoch = self.current_epoch + 1

        # Calculate current data rate
        data_rate = min(1.0, self._subset_grow(epoch))
        data_size = int(self.data_size * data_rate)

        # Measure difficulty using loss values
        data_loss = self._loss_measure()

        # Sort data by loss (easy to hard) and select easiest samples
        data_indices = torch.argsort(data_loss)[:data_size]
        data_threshold = data_loss[data_indices[-1]]  # Loss of hardest selected sample

        # Hard selection: only train on easy samples
        if self.weight_fn == 'hard':
            return self._create_subset_dataloader(
                data_indices.tolist(),
                shuffle=True,
                num_workers=loader.num_workers,
                pin_memory=loader.pin_memory,
            )
        else:
            # Soft selection: reweight all samples
            self.weights = self._data_weight(data_loss, data_threshold)
            return None  # Use full dataloader, reweight in loss_curriculum

    def reweight_loss(
        self,
        per_sample_losses: torch.Tensor,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Reweight per-sample losses for soft selection."""
        if self.weight_fn == 'hard':
            # Hard selection: no reweighting needed
            return per_sample_losses.mean()
        else:
            # Soft selection: apply sample weights
            if self.weights is None:
                # Weights not yet computed (first epoch)
                return per_sample_losses.mean()

            # Get weights for current batch
            batch_weights = self.weights[indices]

            # Weighted mean of losses
            return (per_sample_losses * batch_weights).mean()

    def _subset_grow(self, epoch: int) -> float:
        """Calculate current data rate using pacing function.

        Args:
            epoch: Current epoch (1-indexed)

        Returns:
            Data rate in [start_rate, 1.0]
        """
        if self.grow_fn == 'linear':
            # Linear growth
            return self.start_rate + (1.0 - self.start_rate) / self.grow_epochs * epoch

        elif self.grow_fn == 'geom':
            # Geometric growth
            log_start = math.log2(self.start_rate)
            log_end = math.log2(1.0)
            log_current = (log_end - log_start) / self.grow_epochs * epoch + log_start
            return 2.0 ** log_current

        elif self.grow_fn.startswith('root-') and self.grow_fn[5:].isnumeric():
            # Root-p growth
            p = int(self.grow_fn[5:])
            start_p = self.start_rate ** p
            return (start_p + (1.0 - start_p) / self.grow_epochs * epoch) ** (1.0 / p)

        else:
            raise NotImplementedError(f"Unknown grow_fn: {self.grow_fn}")

    def _loss_measure(self) -> torch.Tensor:
        """Measure difficulty of all samples using loss values.

        Returns:
            Tensor of per-sample losses [data_size]
        """
        self.model.eval()
        losses = []

        with torch.no_grad():
            # Create dataloader for full dataset (no shuffling for consistent ordering)
            eval_loader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,  # Single process for evaluation
            )

            for batch in eval_loader:
                # Unpack batch
                *data, indices = batch

                if len(data) == 1:
                    inputs = data[0]
                    targets = None
                elif len(data) == 2:
                    inputs, targets = data
                else:
                    inputs = data[:-1]
                    targets = data[-1]

                # Move to device
                inputs = inputs.to(self.device)
                if targets is not None:
                    targets = targets.to(self.device)

                # Forward pass
                outputs = self.model(inputs)

                # Compute per-sample losses
                if targets is not None:
                    per_sample_loss = self.criterion(outputs, targets)
                else:
                    per_sample_loss = self.criterion(outputs)

                # Handle different loss shapes
                if per_sample_loss.dim() == 0:
                    # Scalar loss - can't do per-sample for this criterion
                    raise ValueError(
                        "Criterion must return per-sample losses (use reduction='none')"
                    )

                losses.append(per_sample_loss.cpu())

        self.model.train()
        return torch.cat(losses)

    def _data_weight(self, loss: torch.Tensor, threshold: float) -> torch.Tensor:
        """Calculate sample weights for soft selection.

        Args:
            loss: Per-sample loss values [data_size]
            threshold: Loss threshold (samples with loss > threshold get low weight)

        Returns:
            Sample weights [data_size]
        """
        # Mask for samples with loss < threshold
        mask = (loss < threshold).float()

        if self.weight_fn == 'linear':
            # Linear weighting: w = (1 - loss/threshold)
            return mask * (1.0 - loss / threshold)

        elif self.weight_fn == 'logarithmic':
            # Logarithmic weighting
            return mask * (torch.log(loss + 1.0 - threshold) / torch.log(torch.tensor(1.0 - threshold)))

        elif self.weight_fn == 'logistic':
            # Logistic weighting
            return (1.0 + math.exp(-threshold)) / (1.0 + torch.exp(loss - threshold))

        elif self.weight_fn.startswith('polynomial-') and self.weight_fn[11:].isnumeric():
            # Polynomial weighting: w = (1 - loss/threshold)^(1/(t-1))
            t = int(self.weight_fn[11:])
            power = 1.0 / (t - 1.0)
            return mask * ((1.0 - loss / threshold) ** power)

        else:
            raise NotImplementedError(f"Unknown weight_fn: {self.weight_fn}")

    def state_dict(self) -> dict:
        """Save callback state for checkpointing."""
        state = super().state_dict()
        state.update({
            'start_rate': self.start_rate,
            'grow_epochs': self.grow_epochs,
            'grow_fn': self.grow_fn,
            'weight_fn': self.weight_fn,
            'weights': self.weights,
        })
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        """Load callback state from checkpoint."""
        super().load_state_dict(state_dict)
        self.weights = state_dict.get('weights')

    def __repr__(self) -> str:
        return (
            f"SelfPacedCallback(start_rate={self.start_rate}, "
            f"grow_epochs={self.grow_epochs}, grow_fn='{self.grow_fn}', "
            f"weight_fn='{self.weight_fn}')"
        )
