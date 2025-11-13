"""Tests for BaseCLModule"""
import pytest
import torch
import torch.nn as nn

from curriculum.models import BaseCLModule


class DummyModel(nn.Module):
    """Simple model for testing"""

    def __init__(self, input_size=10, output_size=2):
        super().__init__()
        self.fc = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.fc(x)


def test_module_initialization():
    """Test module initialization"""
    model = DummyModel()
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(
        model=model,
        criterion=criterion,
        learning_rate=0.1,
        max_epochs=10,
    )

    assert pl_module.model is model
    assert pl_module.criterion is criterion
    assert pl_module.learning_rate == 0.1
    assert pl_module.max_epochs == 10


def test_module_forward():
    """Test forward pass"""
    model = DummyModel(input_size=10, output_size=2)
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(model=model, criterion=criterion)

    # Test forward
    x = torch.randn(4, 10)
    output = pl_module(x)

    assert output.shape == (4, 2)


def test_training_step():
    """Test training step"""
    model = DummyModel(input_size=10, output_size=2)
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(model=model, criterion=criterion)

    # Create batch (X, y, indices)
    batch = [
        torch.randn(4, 10),
        torch.randint(0, 2, (4,)),
        torch.tensor([0, 1, 2, 3]),
    ]

    # Run training step
    result = pl_module.training_step(batch, 0)

    # Check result structure
    assert 'loss' in result
    assert 'outputs' in result
    assert 'targets' in result
    assert 'indices' in result
    assert 'per_sample_losses' in result

    # Check shapes
    assert result['loss'].shape == ()  # scalar
    assert result['outputs'].shape == (4, 2)
    assert result['targets'].shape == (4,)
    assert result['indices'].shape == (4,)
    assert result['per_sample_losses'].shape == (4,)


def test_validation_step():
    """Test validation step"""
    model = DummyModel(input_size=10, output_size=2)
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(model=model, criterion=criterion)

    # Create batch
    batch = [
        torch.randn(4, 10),
        torch.randint(0, 2, (4,)),
        torch.tensor([0, 1, 2, 3]),
    ]

    # Run validation step
    loss = pl_module.validation_step(batch, 0)

    # Check that loss is scalar
    assert loss.shape == ()


def test_configure_optimizers():
    """Test optimizer configuration"""
    model = DummyModel()
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(
        model=model,
        criterion=criterion,
        learning_rate=0.05,
        max_epochs=100,
    )

    # Configure optimizers
    config = pl_module.configure_optimizers()

    # Check structure
    assert 'optimizer' in config
    assert 'lr_scheduler' in config

    # Check optimizer
    optimizer = config['optimizer']
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]['lr'] == 0.05

    # Check scheduler
    scheduler_config = config['lr_scheduler']
    assert 'scheduler' in scheduler_config
    assert isinstance(scheduler_config['scheduler'], torch.optim.lr_scheduler.CosineAnnealingLR)


def test_configure_optimizers_no_scheduler():
    """Test optimizer configuration without scheduler"""
    model = DummyModel()
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(
        model=model,
        criterion=criterion,
        scheduler_class=None,
    )

    # Configure optimizers
    optimizer = pl_module.configure_optimizers()

    # Should just return optimizer
    assert isinstance(optimizer, torch.optim.SGD)


def test_custom_optimizer():
    """Test with custom optimizer"""
    model = DummyModel()
    criterion = nn.CrossEntropyLoss(reduction='none')

    pl_module = BaseCLModule(
        model=model,
        criterion=criterion,
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs={'weight_decay': 1e-5},
        scheduler_class=None,
    )

    optimizer = pl_module.configure_optimizers()

    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]['weight_decay'] == 1e-5
