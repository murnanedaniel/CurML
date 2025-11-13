"""
Base Curriculum Learning Callback for PyTorch Lightning

This module provides the base class for curriculum learning algorithms,
mapping the 5 CL APIs to Lightning callback hooks.
"""
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from torch.utils.data import DataLoader, Dataset, Subset
import torch
from typing import Any, Optional


class BaseCLCallback(Callback):
    """Base class for Curriculum Learning callbacks.

    This class maps the 5 CL APIs to Lightning callback hooks:
    1. data_prepare → on_fit_start (setup data info)
    2. model_prepare → on_fit_start (setup model info)
    3. data_curriculum → on_train_epoch_start (modify dataloader)
    4. model_curriculum → on_train_epoch_start (modify model)
    5. loss_curriculum → on_before_optimizer_step (reweight gradients)

    Subclasses should override the protected methods:
    - _data_prepare(): Setup data information
    - _model_prepare(): Setup model information
    - _data_curriculum(): Return new dataloader or None
    - _model_curriculum(): Return modified model or None
    - _loss_curriculum(): Modify loss/gradients (advanced)

    Attributes:
        name: Name of the CL algorithm
        dataset: Training dataset with indices
        data_size: Number of training samples
        batch_size: Batch size
        n_batches: Number of batches per epoch
        current_epoch: Current training epoch
    """

    def __init__(self):
        super().__init__()
        self.name = 'base_cl'

        # Data attributes (set in _data_prepare)
        self.dataset = None
        self.data_size = 0
        self.batch_size = 32
        self.n_batches = 0

        # Model attributes (set in _model_prepare)
        self.model = None
        self.device = None
        self.max_epochs = 0
        self.criterion = None
        self.optimizer = None
        self.lr_scheduler = None

        # Training state
        self.current_epoch = 0

    # ====================
    # LIGHTNING HOOKS
    # ====================

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Called when fit begins.

        Maps to:
        - data_prepare() - setup data information
        - model_prepare() - setup model information
        """
        # Get training dataloader
        train_loader = trainer.train_dataloader

        # Setup data information
        self._data_prepare(train_loader)

        # Setup model information
        self._model_prepare(
            pl_module.model,
            pl_module.device,
            trainer.max_epochs,
            pl_module.criterion,
            trainer.optimizers[0] if trainer.optimizers else None,
            trainer.lr_scheduler_configs[0]['scheduler'] if trainer.lr_scheduler_configs else None,
        )

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Called at the start of each training epoch.

        Maps to:
        - data_curriculum() - modify training dataloader
        - model_curriculum() - modify model architecture
        """
        self.current_epoch = trainer.current_epoch

        # Get current training dataloader
        current_loader = trainer.train_dataloader

        # Apply data curriculum
        new_loader = self._data_curriculum(current_loader)
        if new_loader is not None:
            # Replace trainer's dataloader
            # Note: This is a bit of a hack, but it works with Lightning
            trainer.fit_loop._data_source._dataloader = new_loader
            trainer.fit_loop._combined_loader = None  # Force recreation

        # Apply model curriculum
        modified_model = self._model_curriculum(pl_module.model)
        if modified_model is not None:
            pl_module.model = modified_model

    def on_before_optimizer_step(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, optimizer: torch.optim.Optimizer
    ) -> None:
        """Called before optimizer step.

        Maps to:
        - loss_curriculum() - can be used for gradient reweighting (advanced)

        Note: For most CL algorithms, loss reweighting is better done in
        training_step by overriding reweight_loss() method.
        """
        pass

    # ====================
    # CL API METHODS (Override in subclasses)
    # ====================

    def _data_prepare(self, loader: DataLoader) -> None:
        """Setup data information from dataloader.

        This method extracts and stores information about the training data
        that will be used by the curriculum learning algorithm.

        Args:
            loader: Training dataloader
        """
        # Store dataset (should be wrapped with CLDataset)
        self.dataset = loader.dataset
        self.data_size = len(self.dataset)
        self.batch_size = loader.batch_size
        self.n_batches = (self.data_size - 1) // self.batch_size + 1

    def _model_prepare(
        self,
        model: torch.nn.Module,
        device: torch.device,
        max_epochs: int,
        criterion: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        lr_scheduler: Optional[Any],
    ) -> None:
        """Setup model information.

        This method stores references to model components that may be
        used by the curriculum learning algorithm.

        Args:
            model: Neural network model
            device: Device (cpu, cuda, etc.)
            max_epochs: Maximum number of training epochs
            criterion: Loss function
            optimizer: Optimizer
            lr_scheduler: Learning rate scheduler
        """
        self.model = model
        self.device = device
        self.max_epochs = max_epochs
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def _data_curriculum(self, loader: DataLoader) -> Optional[DataLoader]:
        """Apply data curriculum scheduling.

        This method is called at the start of each epoch and can return a new
        dataloader with modified data (e.g., subset, resampled, reordered).

        Args:
            loader: Current training dataloader

        Returns:
            New dataloader with curriculum applied, or None to keep current loader
        """
        return None

    def _model_curriculum(self, model: torch.nn.Module) -> Optional[torch.nn.Module]:
        """Apply model curriculum scheduling.

        This method is called at the start of each epoch and can return a
        modified model (e.g., different architecture, frozen layers).

        Args:
            model: Current model

        Returns:
            Modified model, or None to keep current model
        """
        return None

    def reweight_loss(
        self,
        per_sample_losses: torch.Tensor,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Reweight per-sample losses for curriculum learning.

        This method is called from the training_step to reweight losses
        based on curriculum strategy. Override this in subclasses to
        implement loss-based curriculum learning.

        Args:
            per_sample_losses: Per-sample loss values [batch_size]
            outputs: Model outputs [batch_size, ...]
            targets: Ground truth targets [batch_size]
            indices: Data indices [batch_size]

        Returns:
            Scalar loss (weighted mean of per-sample losses)
        """
        return per_sample_losses.mean()

    # ====================
    # UTILITY METHODS
    # ====================

    def _create_subset_dataloader(
        self,
        indices: list,
        shuffle: bool = True,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
    ) -> DataLoader:
        """Create a dataloader with a subset of data.

        Utility method for algorithms that sample a subset of training data.

        Args:
            indices: List of data indices to include
            shuffle: Whether to shuffle data
            num_workers: Number of workers (None = use same as original)
            pin_memory: Pin memory (None = use same as original)

        Returns:
            New dataloader with subset of data
        """
        # Get original loader properties
        original_loader = self._get_original_loader()
        if num_workers is None:
            num_workers = original_loader.num_workers
        if pin_memory is None:
            pin_memory = original_loader.pin_memory

        # Create subset
        subset = Subset(self.dataset, indices)

        # Create new dataloader
        return DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    def _get_original_loader(self) -> Optional[DataLoader]:
        """Get reference to original dataloader (for accessing properties)."""
        # This will be set by the first call to _data_prepare
        if not hasattr(self, '_original_loader'):
            return None
        return self._original_loader

    def state_dict(self) -> dict:
        """Save callback state for checkpointing.

        Override this to save algorithm-specific state.
        """
        return {
            'name': self.name,
            'current_epoch': self.current_epoch,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load callback state from checkpoint.

        Override this to load algorithm-specific state.
        """
        self.current_epoch = state_dict.get('current_epoch', 0)
