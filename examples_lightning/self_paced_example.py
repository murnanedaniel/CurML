"""
Example: Self-Paced Curriculum Learning

This example demonstrates the Self-Paced Learning algorithm, which dynamically
selects or reweights training samples based on their loss values.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import TensorDataset

from curriculum.models import BaseCLModule
from curriculum.datamodules import BaseCLDataModule
from curriculum.callbacks import SelfPacedCallback


class SimpleModel(nn.Module):
    """Simple neural network for demonstration."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(20, 100),
            nn.ReLU(),
            nn.Linear(100, 2),
        )

    def forward(self, x):
        return self.layers(x)


class DemoDataModule(BaseCLDataModule):
    """DataModule with synthetic data."""

    def setup(self, stage=None):
        # Generate synthetic data
        X_train = torch.randn(1000, 20)
        y_train = torch.randint(0, 2, (1000,))
        X_val = torch.randn(200, 20)
        y_val = torch.randint(0, 2, (200,))

        self.train_dataset = TensorDataset(X_train, y_train)
        self.val_dataset = TensorDataset(X_val, y_val)
        self.test_dataset = TensorDataset(X_val, y_val)  # Reuse val as test


def main():
    pl.seed_everything(42)

    # Create datamodule
    datamodule = DemoDataModule(batch_size=32)

    # Create model
    model = BaseCLModule(
        model=SimpleModel(),
        criterion=nn.CrossEntropyLoss(reduction='none'),
        learning_rate=0.01,
        max_epochs=50,
    )

    # Create Self-Paced curriculum callback
    # Try different configurations:

    # 1. Hard selection (sample easy data only)
    curriculum = SelfPacedCallback(
        start_rate=0.1,      # Start with 10% easiest data
        grow_epochs=50,      # Reach 100% by epoch 50
        grow_fn='linear',    # Linear growth
        weight_fn='hard',    # Hard selection
    )

    # 2. Soft reweighting (reweight all data)
    # curriculum = SelfPacedCallback(
    #     start_rate=0.1,
    #     grow_epochs=50,
    #     grow_fn='geom',      # Geometric growth
    #     weight_fn='linear',  # Linear soft weighting
    # )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=50,
        callbacks=[curriculum],
        log_every_n_steps=10,
    )

    print("\n" + "="*80)
    print("Training with Self-Paced Learning")
    print("="*80 + "\n")

    # Train
    trainer.fit(model, datamodule)

    # Test
    trainer.test(model, datamodule)


if __name__ == '__main__':
    main()
