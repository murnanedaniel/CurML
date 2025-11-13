"""
Example: CIFAR-10 Image Classification with BabyStep Curriculum Learning

This example demonstrates how to use CurML with PyTorch Lightning to train
a ResNet model on CIFAR-10 using the BabyStep curriculum learning algorithm.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import torchmetrics

# CurML imports
from curriculum.models import BaseCLModule
from curriculum.datamodules import BaseCLDataModule
from curriculum.callbacks import BabyStepCallback
from curriculum.backbones import get_net
from curriculum.datasets import get_dataset_with_noise


class CIFAR10DataModule(BaseCLDataModule):
    """DataModule for CIFAR-10 dataset."""

    def __init__(
        self,
        data_dir: str = './data',
        batch_size: int = 100,
        num_workers: int = 2,
    ):
        super().__init__(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )
        self.data_dir = data_dir

    def prepare_data(self):
        """Download CIFAR-10 dataset."""
        get_dataset_with_noise(self.data_dir, 'cifar10')

    def setup(self, stage=None):
        """Setup train/val/test datasets."""
        train_ds, val_ds, test_ds = get_dataset_with_noise(self.data_dir, 'cifar10')

        if stage == 'fit' or stage is None:
            self.train_dataset = train_ds
            self.val_dataset = val_ds

        if stage == 'test' or stage is None:
            self.test_dataset = test_ds


class CIFAR10Classifier(BaseCLModule):
    """LightningModule for CIFAR-10 classification with curriculum learning."""

    def __init__(
        self,
        net_name: str = 'resnet',
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        max_epochs: int = 200,
    ):
        # Create model
        model = get_net(net_name, 'cifar10')

        # Create criterion (reduction='none' for per-sample losses)
        criterion = nn.CrossEntropyLoss(reduction='none')

        # Initialize base module
        super().__init__(
            model=model,
            criterion=criterion,
            learning_rate=learning_rate,
            optimizer_class=torch.optim.SGD,
            optimizer_kwargs={'momentum': momentum, 'weight_decay': weight_decay},
            scheduler_class=torch.optim.lr_scheduler.CosineAnnealingLR,
            scheduler_kwargs={'eta_min': 1e-6},
            max_epochs=max_epochs,
        )

        # Add accuracy metrics
        self.train_acc = torchmetrics.Accuracy(task='multiclass', num_classes=10)
        self.val_acc = torchmetrics.Accuracy(task='multiclass', num_classes=10)
        self.test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=10)

    def training_step(self, batch, batch_idx):
        """Training step with accuracy logging."""
        # Call parent training_step
        result = super().training_step(batch, batch_idx)

        # Compute accuracy
        preds = torch.argmax(result['outputs'], dim=1)
        self.train_acc(preds, result['targets'])

        # Log accuracy
        self.log('train/acc', self.train_acc, on_step=False, on_epoch=True, prog_bar=True)

        return result

    def validation_step(self, batch, batch_idx):
        """Validation step with accuracy logging."""
        # Call parent validation_step
        loss = super().validation_step(batch, batch_idx)

        # Unpack batch for accuracy
        *data, indices = batch
        inputs, targets = data

        # Compute predictions and accuracy
        outputs = self(inputs)
        preds = torch.argmax(outputs, dim=1)
        self.val_acc(preds, targets)

        # Log accuracy
        self.log('val/acc', self.val_acc, prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx):
        """Test step with accuracy logging."""
        # Call parent test_step
        loss = super().test_step(batch, batch_idx)

        # Unpack batch for accuracy
        *data, indices = batch
        inputs, targets = data

        # Compute predictions and accuracy
        outputs = self(inputs)
        preds = torch.argmax(outputs, dim=1)
        self.test_acc(preds, targets)

        # Log accuracy
        self.log('test/acc', self.test_acc)

        return loss


def main():
    """Main training function."""
    # Set random seed for reproducibility
    pl.seed_everything(42)

    # Create datamodule
    datamodule = CIFAR10DataModule(
        data_dir='./data',
        batch_size=100,
        num_workers=2,
    )

    # Create model
    model = CIFAR10Classifier(
        net_name='resnet',
        learning_rate=0.1,
        momentum=0.9,
        weight_decay=5e-4,
        max_epochs=200,
    )

    # Create BabyStep curriculum callback
    baby_step = BabyStepCallback(
        start_rate=0.0,      # Start with 0% of data
        grow_rate=0.1,       # Add 10% of data each interval
        grow_interval=20,    # Grow every 20 epochs
        not_sorted=False,    # Assume data is sorted by difficulty
    )

    # Create checkpoint callback
    checkpoint = ModelCheckpoint(
        dirpath='./checkpoints',
        filename='cifar10-baby_step-{epoch:02d}-{val/acc:.4f}',
        monitor='val/acc',
        mode='max',
        save_top_k=3,
        save_last=True,
    )

    # Create logger
    logger = TensorBoardLogger(
        save_dir='./logs',
        name='cifar10_baby_step',
    )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=200,
        accelerator='auto',  # Automatically use GPU if available
        devices=1,
        callbacks=[baby_step, checkpoint],
        logger=logger,
        log_every_n_steps=50,
        enable_progress_bar=True,
    )

    # Train
    print("\n" + "="*80)
    print("Training CIFAR-10 with BabyStep Curriculum Learning")
    print("="*80 + "\n")
    trainer.fit(model, datamodule)

    # Test
    print("\n" + "="*80)
    print("Testing best model")
    print("="*80 + "\n")
    trainer.test(model, datamodule, ckpt_path='best')

    # Print results
    print("\n" + "="*80)
    print("Training complete!")
    print(f"Best validation accuracy: {checkpoint.best_model_score:.4f}")
    print(f"Best model saved at: {checkpoint.best_model_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
