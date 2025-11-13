"""Tests for BabyStepCallback"""
import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader

from curriculum.callbacks import BabyStepCallback
from curriculum.datamodules import CLDataset


def test_baby_step_initialization():
    """Test BabyStep initialization"""
    callback = BabyStepCallback(
        start_rate=0.2,
        grow_rate=0.1,
        grow_interval=10,
        not_sorted=False,
    )

    assert callback.name == 'baby_step'
    assert callback.start_rate == 0.2
    assert callback.grow_rate == 0.1
    assert callback.grow_interval == 10
    assert callback.not_sorted is False


def test_baby_step_parameter_validation():
    """Test parameter validation"""
    # Invalid start_rate
    with pytest.raises(AssertionError):
        BabyStepCallback(start_rate=-0.1)

    with pytest.raises(AssertionError):
        BabyStepCallback(start_rate=1.5)

    # Invalid grow_rate
    with pytest.raises(AssertionError):
        BabyStepCallback(grow_rate=0.0)

    with pytest.raises(AssertionError):
        BabyStepCallback(grow_rate=1.5)

    # Invalid grow_interval
    with pytest.raises(AssertionError):
        BabyStepCallback(grow_interval=0)


def test_baby_step_data_prepare():
    """Test data preparation"""
    callback = BabyStepCallback(start_rate=0.2, grow_rate=0.1, grow_interval=10)

    # Create dummy dataset and dataloader
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    dataset = CLDataset(TensorDataset(X, y))
    loader = DataLoader(dataset, batch_size=16)

    # Call data_prepare
    callback._data_prepare(loader)

    # Check that data info is set
    assert callback.data_size == 100
    assert callback.batch_size == 16
    assert callback.n_batches == 7  # (100-1)//16 + 1
    assert callback.data_indices is not None
    assert len(callback.data_indices) == 100


def test_baby_step_data_curriculum():
    """Test data curriculum scheduling"""
    callback = BabyStepCallback(
        start_rate=0.2,
        grow_rate=0.1,
        grow_interval=10,
        not_sorted=False,
    )

    # Create dummy dataset
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    dataset = CLDataset(TensorDataset(X, y))
    loader = DataLoader(dataset, batch_size=16)

    # Prepare data
    callback._data_prepare(loader)

    # Test epoch 1: should use 20% + 10% * 1 = 30%
    callback.current_epoch = 0  # 0-indexed
    new_loader = callback._data_curriculum(loader)
    assert new_loader is not None
    assert len(new_loader.dataset) == 30  # 30% of 100

    # Test epoch 10: should use 20% + 10% * 1 = 30%
    callback.current_epoch = 9
    new_loader = callback._data_curriculum(loader)
    assert len(new_loader.dataset) == 30

    # Test epoch 11: should use 20% + 10% * 2 = 40%
    callback.current_epoch = 10
    new_loader = callback._data_curriculum(loader)
    assert len(new_loader.dataset) == 40

    # Test epoch 80: should use 100% (capped)
    callback.current_epoch = 79
    new_loader = callback._data_curriculum(loader)
    assert new_loader is None  # Using all data, return None


def test_baby_step_growth_schedule():
    """Test different growth schedules"""
    # Test 1: Start at 0%, grow by 10% every 20 epochs
    callback = BabyStepCallback(start_rate=0.0, grow_rate=0.1, grow_interval=20)

    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    dataset = CLDataset(TensorDataset(X, y))
    loader = DataLoader(dataset, batch_size=16)
    callback._data_prepare(loader)

    # Epoch 1: 0% + 10% * 1 = 10%
    callback.current_epoch = 0
    new_loader = callback._data_curriculum(loader)
    assert len(new_loader.dataset) == 10

    # Epoch 20: still 10% (growth happens at epoch 21)
    callback.current_epoch = 19
    new_loader = callback._data_curriculum(loader)
    assert len(new_loader.dataset) == 10

    # Epoch 21: 0% + 10% * 2 = 20%
    callback.current_epoch = 20
    new_loader = callback._data_curriculum(loader)
    assert len(new_loader.dataset) == 20


def test_baby_step_state_dict():
    """Test state dict save/load"""
    callback = BabyStepCallback(start_rate=0.2, grow_rate=0.1, grow_interval=10)

    # Setup
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    dataset = CLDataset(TensorDataset(X, y))
    loader = DataLoader(dataset, batch_size=16)
    callback._data_prepare(loader)
    callback.current_epoch = 5

    # Save state
    state = callback.state_dict()

    # Create new callback and load state
    new_callback = BabyStepCallback()
    new_callback.load_state_dict(state)

    # Check that state was restored
    assert new_callback.current_epoch == 5
    assert new_callback.start_rate == 0.2
    assert new_callback.grow_rate == 0.1
    assert new_callback.grow_interval == 10
    assert new_callback.data_indices == callback.data_indices


def test_baby_step_repr():
    """Test string representation"""
    callback = BabyStepCallback(start_rate=0.2, grow_rate=0.1, grow_interval=10)
    repr_str = repr(callback)

    assert 'BabyStepCallback' in repr_str
    assert 'start_rate=0.2' in repr_str
    assert 'grow_rate=0.1' in repr_str
    assert 'grow_interval=10' in repr_str
