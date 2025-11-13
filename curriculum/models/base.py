"""
Base LightningModule for Curriculum Learning

This module provides a generic, task-agnostic base class for curriculum learning.
Users should subclass this and implement their specific model, loss, and metrics.
"""
import pytorch_lightning as pl
import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Callable


class BaseCLModule(pl.LightningModule):
    """Base LightningModule for curriculum learning tasks.

    This is a generic base class that can be used for any type of task
    (image classification, NLP, recommendation, etc.). Users should subclass
    this and provide their model, loss function, and metrics.

    The module is designed to work with CL callbacks that can modify:
    - Data sampling (via DataModule)
    - Loss reweighting (via training_step output)
    - Model architecture (via model attribute)

    Args:
        model: PyTorch model (nn.Module)
        criterion: Loss function (can use reduction='none' for per-sample losses)
        learning_rate: Learning rate for optimizer
        optimizer_class: Optimizer class (default: SGD)
        optimizer_kwargs: Additional optimizer arguments
        scheduler_class: LR scheduler class (default: CosineAnnealingLR)
        scheduler_kwargs: Additional scheduler arguments
        max_epochs: Maximum number of training epochs (for scheduler)
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        learning_rate: float = 0.1,
        optimizer_class: type = torch.optim.SGD,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        scheduler_class: Optional[type] = torch.optim.lr_scheduler.CosineAnnealingLR,
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
        max_epochs: int = 200,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['model', 'criterion'])

        # Model and loss
        self.model = model
        self.criterion = criterion

        # Store optimizer/scheduler config
        self.learning_rate = learning_rate
        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.scheduler_class = scheduler_class
        self.scheduler_kwargs = scheduler_kwargs or {}
        self.max_epochs = max_epochs

    def forward(self, x):
        """Forward pass through the model."""
        return self.model(x)

    def training_step(self, batch, batch_idx):
        """Training step - designed to work with CL callbacks.

        This method expects batch to be a tuple/list with:
        - inputs: Model inputs
        - targets: Ground truth labels/targets
        - indices: Data indices (added by CLDataset wrapper)

        Returns a dict with loss and additional info for CL callbacks:
        - loss: Scalar loss (for backward pass)
        - per_sample_losses: Per-sample losses (for reweighting)
        - outputs: Model outputs
        - targets: Ground truth targets
        - indices: Data indices
        """
        # Unpack batch (assuming last element is indices)
        *data, indices = batch

        if len(data) == 1:
            # Single input (e.g., images)
            inputs = data[0]
            targets = None
        elif len(data) == 2:
            # Input + target (most common)
            inputs, targets = data
        else:
            # Multiple inputs (handle as needed)
            inputs = data[:-1]
            targets = data[-1]

        # Forward pass
        outputs = self(inputs)

        # Compute loss
        if targets is not None:
            per_sample_losses = self.criterion(outputs, targets)

            # Handle different loss reductions
            if per_sample_losses.dim() == 0:
                # Already reduced to scalar
                loss = per_sample_losses
                per_sample_losses = None
            else:
                # Per-sample losses - take mean for backward pass
                loss = per_sample_losses.mean()
        else:
            # Loss is computed from outputs only (e.g., autoencoders)
            loss = self.criterion(outputs)
            per_sample_losses = None

        # Log training loss
        self.log('train/loss', loss, on_step=False, on_epoch=True, prog_bar=True)

        # Return dict with info for CL callbacks
        result = {
            'loss': loss,
            'outputs': outputs,
            'indices': indices,
        }

        if targets is not None:
            result['targets'] = targets

        if per_sample_losses is not None:
            result['per_sample_losses'] = per_sample_losses

        return result

    def validation_step(self, batch, batch_idx):
        """Validation step."""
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

        # Forward pass
        outputs = self(inputs)

        # Compute loss
        if targets is not None:
            per_sample_losses = self.criterion(outputs, targets)
            if per_sample_losses.dim() == 0:
                loss = per_sample_losses
            else:
                loss = per_sample_losses.mean()
        else:
            loss = self.criterion(outputs)

        # Log validation loss
        self.log('val/loss', loss, prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx):
        """Test step."""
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

        # Forward pass
        outputs = self(inputs)

        # Compute loss
        if targets is not None:
            per_sample_losses = self.criterion(outputs, targets)
            if per_sample_losses.dim() == 0:
                loss = per_sample_losses
            else:
                loss = per_sample_losses.mean()
        else:
            loss = self.criterion(outputs)

        # Log test loss
        self.log('test/loss', loss)

        return loss

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        # Create optimizer
        optimizer = self.optimizer_class(
            self.parameters(),
            lr=self.learning_rate,
            **self.optimizer_kwargs
        )

        # Create scheduler if specified
        if self.scheduler_class is not None:
            # Set default T_max for CosineAnnealingLR
            scheduler_kwargs = self.scheduler_kwargs.copy()
            if self.scheduler_class == torch.optim.lr_scheduler.CosineAnnealingLR:
                if 'T_max' not in scheduler_kwargs:
                    scheduler_kwargs['T_max'] = self.max_epochs
                if 'eta_min' not in scheduler_kwargs:
                    scheduler_kwargs['eta_min'] = 1e-6

            scheduler = self.scheduler_class(optimizer, **scheduler_kwargs)

            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                    'frequency': 1,
                }
            }
        else:
            return optimizer
