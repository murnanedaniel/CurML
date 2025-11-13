"""Tests for BaseCLDataModule"""
import pytest
import torch
from torch.utils.data import TensorDataset

from curriculum.datamodules import BaseCLDataModule, CLDataset


class DummyDataModule(BaseCLDataModule):
    """Dummy datamodule for testing"""

    def setup(self, stage=None):
        # Create simple dummy datasets
        X_train = torch.randn(100, 10)
        y_train = torch.randint(0, 2, (100,))
        X_val = torch.randn(20, 10)
        y_val = torch.randint(0, 2, (20,))
        X_test = torch.randn(20, 10)
        y_test = torch.randint(0, 2, (20,))

        self.train_dataset = TensorDataset(X_train, y_train)
        self.val_dataset = TensorDataset(X_val, y_val)
        self.test_dataset = TensorDataset(X_test, y_test)


def test_cldataset_wraps_data_with_indices():
    """Test that CLDataset attaches indices to samples"""
    # Create simple dataset
    X = torch.randn(10, 5)
    y = torch.randint(0, 2, (10,))
    dataset = TensorDataset(X, y)

    # Wrap with CLDataset
    cl_dataset = CLDataset(dataset)

    # Check length
    assert len(cl_dataset) == 10

    # Check that indices are attached
    item = cl_dataset[0]
    assert len(item) == 3  # X, y, index
    assert item[2] == 0  # First item should have index 0

    item = cl_dataset[5]
    assert item[2] == 5  # Fifth item should have index 5


def test_datamodule_initialization():
    """Test DataModule initialization"""
    dm = DummyDataModule(batch_size=16, num_workers=2)

    assert dm.batch_size == 16
    assert dm.num_workers == 2
    assert dm.pin_memory is True


def test_datamodule_setup():
    """Test DataModule setup"""
    dm = DummyDataModule(batch_size=16)
    dm.setup()

    assert dm.train_dataset is not None
    assert dm.val_dataset is not None
    assert dm.test_dataset is not None

    assert len(dm.train_dataset) == 100
    assert len(dm.val_dataset) == 20
    assert len(dm.test_dataset) == 20


def test_datamodule_dataloaders():
    """Test DataModule dataloaders"""
    dm = DummyDataModule(batch_size=16)
    dm.setup()

    # Test train dataloader
    train_loader = dm.train_dataloader()
    assert train_loader.batch_size == 16
    assert train_loader.dataset.__class__.__name__ == 'CLDataset'

    # Get a batch and check structure
    batch = next(iter(train_loader))
    assert len(batch) == 3  # X, y, indices
    assert batch[0].shape[0] == 16  # batch size
    assert batch[1].shape[0] == 16  # batch size
    assert batch[2].shape[0] == 16  # batch size (indices)

    # Test val dataloader
    val_loader = dm.val_dataloader()
    assert val_loader.batch_size == 16

    # Test test dataloader
    test_loader = dm.test_dataloader()
    assert test_loader.batch_size == 16


def test_datamodule_raises_without_setup():
    """Test that dataloaders raise error if setup not called"""
    dm = DummyDataModule(batch_size=16)

    with pytest.raises(ValueError, match="train_dataset is None"):
        dm.train_dataloader()

    with pytest.raises(ValueError, match="val_dataset is None"):
        dm.val_dataloader()

    with pytest.raises(ValueError, match="test_dataset is None"):
        dm.test_dataloader()
