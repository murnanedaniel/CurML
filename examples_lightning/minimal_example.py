"""
Minimal Example: Custom Model with Curriculum Learning

This example shows the minimal code needed to use CurML with PyTorch Lightning
for any custom model and dataset.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import TensorDataset

# CurML imports
from curriculum.models import BaseCLModule
from curriculum.datamodules import BaseCLDataModule
from curriculum.callbacks import BabyStepCallback


# Step 1: Create your PyTorch model
class SimpleModel(nn.Module):
    """A simple neural network."""

    def __init__(self, input_size=20, hidden_size=100, output_size=2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.layers(x)


# Step 2: Create a DataModule for your dataset
class CustomDataModule(BaseCLDataModule):
    """DataModule for custom dataset."""

    def setup(self, stage=None):
        """Create your train/val/test datasets."""
        # Create dummy datasets (replace with your real data)
        X_train = torch.randn(1000, 20)
        y_train = torch.randint(0, 2, (1000,))
        X_val = torch.randn(200, 20)
        y_val = torch.randint(0, 2, (200,))
        X_test = torch.randn(200, 20)
        y_test = torch.randint(0, 2, (200,))

        self.train_dataset = TensorDataset(X_train, y_train)
        self.val_dataset = TensorDataset(X_val, y_val)
        self.test_dataset = TensorDataset(X_test, y_test)


# Step 3: Train with curriculum learning
def main():
    # Set seed
    pl.seed_everything(42)

    # Create datamodule
    datamodule = CustomDataModule(batch_size=32, num_workers=0)

    # Create model wrapped in BaseCLModule
    model = BaseCLModule(
        model=SimpleModel(),
        criterion=nn.CrossEntropyLoss(reduction='none'),
        learning_rate=0.01,
        max_epochs=50,
    )

    # Create curriculum callback (optional - remove to train without CL)
    curriculum = BabyStepCallback(
        start_rate=0.2,
        grow_rate=0.1,
        grow_interval=5,
    )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=50,
        callbacks=[curriculum],
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # Train and test
    trainer.fit(model, datamodule)
    trainer.test(model, datamodule)


if __name__ == '__main__':
    main()
