"""
Base LightningDataModule for Curriculum Learning

This module provides a generic, task-agnostic base class for data loading
with curriculum learning support.
"""
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Callable


class CLDataset(Dataset):
    """Wrapper dataset that attaches indices to each sample.

    This is required for curriculum learning algorithms that need to track
    individual data samples for difficulty scoring and reweighting.

    Args:
        dataset: Original PyTorch dataset
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        """Get item and append its index."""
        data = self.dataset[index]

        # Handle different data formats
        if isinstance(data, (tuple, list)):
            # Data is already a tuple/list, append index
            return list(data) + [index]
        else:
            # Data is a single item, return as tuple with index
            return (data, index)

    def __len__(self):
        return len(self.dataset)


class BaseCLDataModule(pl.LightningDataModule):
    """Base LightningDataModule for curriculum learning tasks.

    This is a generic base class that can be used for any type of task.
    It automatically wraps datasets with CLDataset to attach indices.

    Users should subclass this and implement:
    - prepare_data(): Download/prepare datasets (called once)
    - setup(): Create train/val/test datasets (called per process)

    Args:
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for dataloaders
        pin_memory: Whether to pin memory for faster GPU transfer
    """

    def __init__(
        self,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        # These will be set in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def prepare_data(self):
        """Download and prepare data (called once, on single GPU).

        Override this method to download datasets, etc.
        Do NOT set state here (e.g., self.x = y) as this is called on a single process.
        """
        pass

    def setup(self, stage: Optional[str] = None):
        """Setup datasets for train, validation, and test (called on every process).

        Override this method to create datasets.
        Set self.train_dataset, self.val_dataset, and self.test_dataset here.

        Args:
            stage: 'fit', 'validate', 'test', or None
        """
        raise NotImplementedError(
            "Subclasses must implement setup() to create train/val/test datasets"
        )

    def _wrap_dataset(self, dataset: Dataset) -> CLDataset:
        """Wrap dataset with CLDataset to attach indices.

        CL callbacks expect indices to be attached to each batch.
        """
        if not isinstance(dataset, CLDataset):
            return CLDataset(dataset)
        return dataset

    def train_dataloader(self) -> DataLoader:
        """Create training dataloader with CLDataset wrapper."""
        if self.train_dataset is None:
            raise ValueError("train_dataset is None. Did you call setup()?")

        dataset = self._wrap_dataset(self.train_dataset)

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader with CLDataset wrapper."""
        if self.val_dataset is None:
            raise ValueError("val_dataset is None. Did you call setup()?")

        dataset = self._wrap_dataset(self.val_dataset)

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        """Create test dataloader with CLDataset wrapper."""
        if self.test_dataset is None:
            raise ValueError("test_dataset is None. Did you call setup()?")

        dataset = self._wrap_dataset(self.test_dataset)

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
