# CurML → PyTorch Lightning Conversion Review

## Executive Summary

This document provides a comprehensive review of the CurML repository and outlines a conversion plan to make it natively compatible with PyTorch Lightning. The conversion will modernize the codebase while preserving the unique curriculum learning (CL) framework.

**Current State**: Custom training loop with manual data loading, model management, and CL hooks
**Target State**: PyTorch Lightning-based architecture with LightningModule, LightningDataModule, and Callbacks

---

## 1. Current Architecture Analysis

### 1.1 Strengths
- ✅ Clean separation between CL algorithms and model trainers
- ✅ Well-defined 5-API interface for curriculum learning
- ✅ Modular algorithm implementations (20 algorithms)
- ✅ Comprehensive backbone support (20+ models)
- ✅ Clear example scripts for each algorithm

### 1.2 Pain Points for Lightning Conversion
- ❌ **Monolithic Trainer**: `ImageClassifier` handles data loading, model training, validation, and logging
- ❌ **Manual Training Loop**: Explicit forward/backward passes, optimizer steps, scheduler steps
- ❌ **Hardcoded Hyperparameters**: Batch size, optimizer settings embedded in code
- ❌ **No Config Management**: All configuration via command-line arguments
- ❌ **Custom Checkpointing**: Manual model saving logic
- ❌ **Limited Logging**: Basic file-based logging without tensorboard/wandb support
- ❌ **Tight Coupling**: CL algorithms tightly coupled to trainer implementation
- ❌ **Device Management**: Manual device placement

---

## 2. PyTorch Lightning Benefits

### 2.1 What Lightning Provides
1. **Automated Training Loop**: Removes boilerplate for forward/backward/optimizer steps
2. **Multi-GPU/TPU Support**: Seamless distributed training
3. **Professional Logging**: TensorBoard, WandB, MLflow integration
4. **Callbacks System**: Modular hooks for custom behavior (perfect for CL!)
5. **Configuration**: Native support for configs (YAML, CLI, dataclasses)
6. **Checkpointing**: Automatic model saving with versioning
7. **Reproducibility**: Built-in seed management
8. **Best Practices**: Enforces separation of concerns

### 2.2 Perfect Match for CurML
- **Callbacks ↔ CL Algorithms**: Lightning's callback system is ideal for curriculum learning hooks
- **LightningModule**: Perfect for model + optimizer + training logic
- **LightningDataModule**: Encapsulates data loading with curriculum modifications
- **Trainer**: Handles device management, distributed training, logging automatically

---

## 3. Proposed Architecture

### 3.1 High-Level Design

```
Current:                          Lightning:
┌─────────────────────┐          ┌─────────────────────┐
│  Example Script     │          │  Example Script     │
│  (argparse)         │          │  (CLI/Config)       │
└──────────┬──────────┘          └──────────┬──────────┘
           │                                 │
           v                                 v
┌─────────────────────┐          ┌─────────────────────┐
│  CL Trainer         │          │  Lightning Trainer  │
│  (BaseTrainer)      │          │  (pl.Trainer)       │
└──────────┬──────────┘          └──────────┬──────────┘
           │                                 │
    ┌──────┴──────┐               ┌─────────┴─────────┐
    │             │               │                   │
    v             v               v                   v
┌───────┐   ┌─────────┐    ┌─────────┐      ┌────────────────┐
│  CL   │   │  Image  │    │Lightning│      │  CL Callback   │
│ Algo  │   │Classi-  │    │ Module  │      │  (per algo)    │
│       │   │ fier    │    │         │      │                │
└───────┘   └─────────┘    └────┬────┘      └────────────────┘
                                 │
                                 v
                           ┌─────────────┐
                           │  Lightning  │
                           │ DataModule  │
                           └─────────────┘
```

### 3.2 Component Mapping

| Current Component | Lightning Equivalent | Purpose |
|-------------------|---------------------|---------|
| `ImageClassifier` | `LightningModule` | Model + training/validation logic |
| `BaseTrainer` | `pl.Trainer` + Config | Training orchestration |
| `BaseCL` (5 APIs) | `pl.Callback` | Curriculum learning hooks |
| Manual data loading | `LightningDataModule` | Data preparation & loading |
| Manual logging | `pl.loggers` | TensorBoard, WandB, etc. |
| Manual checkpointing | `ModelCheckpoint` | Automatic checkpointing |
| Argparse | `LightningCLI` or config files | Configuration management |

---

## 4. Detailed Conversion Plan

### 4.1 LightningDataModule

**Purpose**: Encapsulate all data loading logic with curriculum learning support.

**Current Implementation** (curriculum/trainers/image_classifier.py:29-41):
```python
def _init_dataloader(self, data_name):
    train_dataset, valid_dataset, test_dataset = \
        get_dataset_with_noise('./data', data_name)

    self.train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=100, shuffle=True, num_workers=2, pin_memory=True)
    self.valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=100, shuffle=False, num_workers=2, pin_memory=True)
    self.test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=100, shuffle=False, num_workers=2, pin_memory=True)

    self.data_prepare(self.train_loader)
```

**Proposed Lightning Implementation**:
```python
# curriculum/datamodules/image_datamodule.py
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from ..datasets import get_dataset_with_noise

class ImageDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_name: str,
        data_dir: str = './data',
        batch_size: int = 100,
        num_workers: int = 2,
        valid_ratio: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.data_name = data_name
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def prepare_data(self):
        """Download datasets (called once, on single GPU)"""
        get_dataset_with_noise(self.data_dir, self.data_name)

    def setup(self, stage: str = None):
        """Setup datasets for training, validation, testing"""
        train_ds, valid_ds, test_ds = get_dataset_with_noise(
            self.data_dir, self.data_name
        )

        if stage == 'fit' or stage is None:
            self.train_dataset = train_ds
            self.valid_dataset = valid_ds

        if stage == 'test' or stage is None:
            self.test_dataset = test_ds

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
```

**Key Changes**:
- ✅ Hyperparameters configurable (batch_size, num_workers)
- ✅ `prepare_data()` for downloading (called once)
- ✅ `setup()` for dataset initialization (called per process)
- ✅ Separate methods for train/val/test dataloaders
- ✅ `save_hyperparameters()` for automatic config saving

---

### 4.2 LightningModule

**Purpose**: Encapsulate model, optimizer, loss, and training/validation logic.

**Current Implementation** (curriculum/trainers/image_classifier.py:75-134):
```python
def _train(self):
    for epoch in range(self.epochs):
        loader = self.data_curriculum(self.train_loader)    # CL hook
        net = self.model_curriculum(self.net)               # CL hook

        net.train()
        for step, data in enumerate(loader):
            inputs, labels, indices = data[0], data[1], data[2]
            inputs, labels, indices = inputs.to(device), labels.to(device), indices.to(device)

            self.optimizer.zero_grad()
            outputs = net(inputs)
            loss = self.loss_curriculum(criterion, outputs, labels, indices)  # CL hook
            loss.backward()
            self.optimizer.step()

        self.lr_scheduler.step()
        valid_acc = self._valid(self.valid_loader)
```

**Proposed Lightning Implementation**:
```python
# curriculum/models/image_classifier.py
import pytorch_lightning as pl
import torch
import torch.nn as nn
from ..backbones import get_net

class ImageClassifier(pl.LightningModule):
    def __init__(
        self,
        net_name: str,
        data_name: str,
        num_classes: int,
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        max_epochs: int = 200,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Model
        self.net = get_net(net_name, data_name)

        # Loss
        self.criterion = nn.CrossEntropyLoss(reduction='none')

        # Metrics
        self.train_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.valid_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        """Training step (called by Lightning automatically)"""
        inputs, labels, indices = batch

        # Forward pass
        outputs = self(inputs)

        # Compute loss (per-sample, for CL reweighting)
        losses = self.criterion(outputs, labels)

        # CL callbacks will modify 'losses' via hooks
        # For now, just take mean
        loss = losses.mean()

        # Compute accuracy
        preds = torch.argmax(outputs, dim=1)
        acc = self.train_acc(preds, labels)

        # Log metrics
        self.log('train/loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train/acc', acc, on_step=False, on_epoch=True, prog_bar=True)

        return {'loss': loss, 'outputs': outputs, 'labels': labels, 'indices': indices}

    def validation_step(self, batch, batch_idx):
        """Validation step"""
        inputs, labels, indices = batch

        outputs = self(inputs)
        loss = self.criterion(outputs, labels).mean()

        preds = torch.argmax(outputs, dim=1)
        acc = self.valid_acc(preds, labels)

        self.log('val/loss', loss, prog_bar=True)
        self.log('val/acc', acc, prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx):
        """Test step"""
        inputs, labels, indices = batch

        outputs = self(inputs)
        loss = self.criterion(outputs, labels).mean()

        preds = torch.argmax(outputs, dim=1)
        acc = self.test_acc(preds, labels)

        self.log('test/loss', loss)
        self.log('test/acc', acc)

        return loss

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler"""
        optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.hparams.learning_rate,
            momentum=self.hparams.momentum,
            weight_decay=self.hparams.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_epochs,
            eta_min=1e-6,
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1,
            }
        }
```

**Key Changes**:
- ✅ `training_step()` replaces manual training loop
- ✅ `validation_step()` replaces manual validation
- ✅ `configure_optimizers()` centralizes optimizer/scheduler setup
- ✅ Automatic logging with `self.log()`
- ✅ Automatic device placement (no more `.to(device)`)
- ✅ `save_hyperparameters()` for reproducibility
- ✅ TorchMetrics for professional metric tracking
- ✅ Returns `loss` dictionary for CL callback access

---

### 4.3 Curriculum Learning Callbacks

**Purpose**: Implement the 5 CL APIs as Lightning callbacks.

**Current CL API** (curriculum/algorithms/base.py:42-71):
```python
class BaseCL:
    def data_prepare(self, loader):
        """Pass training data information from Model Trainer to CL Algorithm."""

    def model_prepare(self, net, device, epochs, criterion, optimizer, lr_scheduler):
        """Pass model information from Model Trainer to CL Algorithm."""

    def data_curriculum(self, loader):
        """Measure data difficulty and schedule the training set."""
        return DataLoader(...)

    def model_curriculum(self, net):
        """Schedule the model changing."""
        return net

    def loss_curriculum(self, criterion, outputs, labels, indices):
        """Reweight loss."""
        return loss
```

**Proposed Lightning Callback Implementation**:
```python
# curriculum/callbacks/base_cl.py
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from torch.utils.data import DataLoader, Subset, Dataset

class CLDataset(Dataset):
    """Wrapper to attach indices to dataset items"""
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        data = self.dataset[index]
        return [part for part in data] + [index]

    def __len__(self):
        return len(self.dataset)


class BaseCLCallback(Callback):
    """Base class for Curriculum Learning callbacks

    Maps the 5 CL APIs to Lightning callback hooks:
    - data_prepare → on_fit_start
    - model_prepare → on_fit_start
    - data_curriculum → on_train_epoch_start (modifies dataloader)
    - model_curriculum → on_train_epoch_start (modifies model)
    - loss_curriculum → on_after_backward (reweights gradients)
    """

    def __init__(self):
        super().__init__()
        self.name = 'base_cl'
        self.current_epoch = 0

    # ====================
    # SETUP HOOKS
    # ====================

    def on_fit_start(self, trainer, pl_module):
        """Called when fit begins - replaces data_prepare + model_prepare"""
        # Setup data information
        train_loader = trainer.train_dataloader
        self._data_prepare(train_loader)

        # Setup model information
        self._model_prepare(
            pl_module.net,
            pl_module.device,
            trainer.max_epochs,
            pl_module.criterion,
            pl_module.optimizers(),
            pl_module.lr_schedulers(),
        )

    def _data_prepare(self, loader):
        """Setup data information (internal)"""
        # Wrap dataset with CLDataset to attach indices
        if not isinstance(loader.dataset, CLDataset):
            loader.dataset.dataset = CLDataset(loader.dataset.dataset)

        self.dataset = loader.dataset
        self.data_size = len(self.dataset)
        self.batch_size = loader.batch_size
        self.n_batches = (self.data_size - 1) // self.batch_size + 1

    def _model_prepare(self, net, device, epochs, criterion, optimizer, lr_scheduler):
        """Setup model information (internal)"""
        self.net = net
        self.device = device
        self.epochs = epochs
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    # ====================
    # DATA CURRICULUM HOOK
    # ====================

    def on_train_epoch_start(self, trainer, pl_module):
        """Called at the start of training epoch - replaces data_curriculum"""
        self.current_epoch = trainer.current_epoch

        # Create new dataloader with curriculum
        new_loader = self._data_curriculum(trainer.train_dataloader)
        if new_loader is not None:
            trainer.train_dataloader = new_loader

        # Modify model with curriculum
        modified_net = self._model_curriculum(pl_module.net)
        if modified_net is not None:
            pl_module.net = modified_net

    def _data_curriculum(self, loader):
        """Modify training dataloader (override in subclasses)"""
        return None  # Return None to keep original loader

    def _model_curriculum(self, net):
        """Modify model (override in subclasses)"""
        return None  # Return None to keep original model

    # ====================
    # LOSS CURRICULUM HOOK
    # ====================

    def on_after_backward(self, trainer, pl_module):
        """Called after backward pass - can be used for gradient reweighting"""
        # Note: Loss reweighting is better done in training_step
        # This hook is for gradient manipulation if needed
        pass

    def reweight_loss(self, outputs, labels, indices, losses):
        """Reweight per-sample losses (called from training_step)

        Args:
            outputs: Model outputs [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            indices: Data indices [batch_size]
            losses: Per-sample losses [batch_size]

        Returns:
            Scalar loss (weighted mean of losses)
        """
        return losses.mean()
```

**Example: BabyStep Callback**:
```python
# curriculum/callbacks/baby_step.py
import random
import torch
from torch.utils.data import Subset, DataLoader
from .base_cl import BaseCLCallback

class BabyStepCallback(BaseCLCallback):
    """BabyStep curriculum learning callback

    Gradually increases training set size over epochs.
    """

    def __init__(self, start_rate=0.0, grow_rate=0.1, grow_interval=20, not_sorted=False):
        super().__init__()
        self.name = 'baby_step'

        self.start_rate = start_rate
        self.grow_rate = grow_rate
        self.grow_interval = grow_interval
        self.not_sorted = not_sorted

    def _data_prepare(self, loader):
        """Setup data indices"""
        super()._data_prepare(loader)

        self.data_indices = list(range(self.data_size))
        if self.not_sorted:
            random.shuffle(self.data_indices)

    def _data_curriculum(self, loader):
        """Schedule training data: gradually increase dataset size"""
        epoch = self.current_epoch + 1

        # Calculate current data rate
        data_rate = min(1.0, self.start_rate +
                       self.grow_rate * ((epoch - 1) // self.grow_interval + 1))

        # Calculate current dataset size
        data_size = int(self.data_size * data_rate)
        data_indices = self.data_indices[:data_size]

        # Create subset dataset
        dataset = Subset(self.dataset, data_indices)

        # Return new dataloader
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
        )
```

**Key Changes**:
- ✅ CL algorithms become Lightning callbacks
- ✅ `on_fit_start` replaces `data_prepare` + `model_prepare`
- ✅ `on_train_epoch_start` replaces `data_curriculum` + `model_curriculum`
- ✅ `reweight_loss` method for loss curriculum (called from training_step)
- ✅ Clean separation from training loop
- ✅ Easy to compose multiple callbacks

---

### 4.4 Configuration Management

**Current**: Command-line arguments only (examples/baby_step.py:7-17)

**Proposed**: Multiple options with Lightning

**Option 1: LightningCLI (Recommended)**
```python
# examples/baby_step_lightning.py
from pytorch_lightning.cli import LightningCLI
from curriculum.models import ImageClassifier
from curriculum.datamodules import ImageDataModule
from curriculum.callbacks import BabyStepCallback

def cli_main():
    cli = LightningCLI(
        ImageClassifier,
        ImageDataModule,
        seed_everything_default=42,
        trainer_defaults={
            'max_epochs': 200,
            'accelerator': 'auto',
            'devices': 1,
            'callbacks': [BabyStepCallback()],
        }
    )

if __name__ == '__main__':
    cli_main()
```

**Run with CLI**:
```bash
python examples/baby_step_lightning.py fit \
  --model.net_name resnet \
  --model.learning_rate 0.1 \
  --data.data_name cifar10 \
  --data.batch_size 100 \
  --trainer.max_epochs 200
```

**Run with YAML config**:
```yaml
# configs/baby_step_cifar10.yaml
seed_everything: 42

model:
  net_name: resnet
  data_name: cifar10
  learning_rate: 0.1
  momentum: 0.9
  weight_decay: 5.0e-4
  max_epochs: 200

data:
  data_name: cifar10
  data_dir: ./data
  batch_size: 100
  num_workers: 2

trainer:
  max_epochs: 200
  accelerator: gpu
  devices: 1
  precision: 16-mixed  # Enable mixed precision
  callbacks:
    - class_path: curriculum.callbacks.BabyStepCallback
      init_args:
        start_rate: 0.0
        grow_rate: 0.1
        grow_interval: 20
  logger:
    - class_path: pytorch_lightning.loggers.TensorBoardLogger
      init_args:
        save_dir: ./runs
        name: baby_step
```

```bash
python examples/baby_step_lightning.py fit --config configs/baby_step_cifar10.yaml
```

**Option 2: Dataclasses (Type-safe)**
```python
# curriculum/configs/base_config.py
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ModelConfig:
    net_name: str = 'resnet'
    data_name: str = 'cifar10'
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    max_epochs: int = 200

@dataclass
class DataConfig:
    data_name: str = 'cifar10'
    data_dir: str = './data'
    batch_size: int = 100
    num_workers: int = 2
    valid_ratio: float = 0.1

@dataclass
class BabyStepConfig:
    start_rate: float = 0.0
    grow_rate: float = 0.1
    grow_interval: int = 20
    not_sorted: bool = False

@dataclass
class TrainingConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    baby_step: BabyStepConfig = field(default_factory=BabyStepConfig)
    seed: int = 42
    accelerator: str = 'auto'
    devices: int = 1
```

**Key Changes**:
- ✅ YAML configuration support
- ✅ Type-safe configs with dataclasses
- ✅ LightningCLI for automatic CLI generation
- ✅ Easy to version control configurations
- ✅ Clear hyperparameter documentation

---

### 4.5 Logging and Experiment Tracking

**Current**: Basic file logging (curriculum/utils/log.py)

**Proposed**: Lightning loggers

```python
# Multiple loggers simultaneously
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger, CSVLogger

trainer = pl.Trainer(
    logger=[
        TensorBoardLogger(save_dir='./runs', name='baby_step'),
        WandbLogger(project='curml', name='baby_step-cifar10'),
        CSVLogger(save_dir='./runs'),
    ]
)
```

**Automatic Logging**:
- ✅ Training/validation metrics (loss, accuracy)
- ✅ Learning rate
- ✅ Gradient norms
- ✅ Model architecture
- ✅ Hyperparameters
- ✅ System metrics (GPU usage, etc.)

**Custom Logging in Callbacks**:
```python
class BabyStepCallback(BaseCLCallback):
    def on_train_epoch_start(self, trainer, pl_module):
        # Log curriculum-specific metrics
        data_rate = self._calculate_data_rate()
        pl_module.log('curriculum/data_rate', data_rate)
        pl_module.log('curriculum/data_size', int(self.data_size * data_rate))
```

---

### 4.6 Checkpointing

**Current**: Manual checkpoint saving (curriculum/trainers/image_classifier.py:114)

**Proposed**: Lightning ModelCheckpoint callback

```python
from pytorch_lightning.callbacks import ModelCheckpoint

checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints',
    filename='baby_step-{epoch:02d}-{val_acc:.4f}',
    monitor='val/acc',
    mode='max',
    save_top_k=3,
    save_last=True,
    auto_insert_metric_name=False,
)

trainer = pl.Trainer(callbacks=[checkpoint_callback])
```

**Features**:
- ✅ Automatic saving based on metrics
- ✅ Keep top-k checkpoints
- ✅ Save last checkpoint
- ✅ Resume training from checkpoint
- ✅ Save full training state (optimizer, scheduler, epoch)

---

## 5. File Structure Proposal

```
CurML/
├── curriculum/
│   ├── algorithms/           # DEPRECATED (moved to callbacks)
│   │   └── ...
│   ├── callbacks/            # NEW: Lightning callbacks for CL
│   │   ├── __init__.py
│   │   ├── base_cl.py       # BaseCLCallback
│   │   ├── baby_step.py     # BabyStepCallback
│   │   ├── self_paced.py    # SelfPacedCallback
│   │   └── ...              # 20 CL algorithm callbacks
│   ├── models/               # NEW: LightningModules
│   │   ├── __init__.py
│   │   ├── image_classifier.py  # ImageClassifier (LightningModule)
│   │   └── base.py
│   ├── datamodules/          # NEW: LightningDataModules
│   │   ├── __init__.py
│   │   ├── image_datamodule.py  # ImageDataModule
│   │   └── base.py
│   ├── configs/              # NEW: Configuration dataclasses
│   │   ├── __init__.py
│   │   ├── base_config.py
│   │   └── algorithm_configs.py
│   ├── trainers/             # DEPRECATED (replaced by pl.Trainer)
│   │   └── image_classifier.py
│   ├── backbones/            # KEEP AS IS
│   │   └── ...
│   ├── datasets/             # KEEP AS IS (minor modifications)
│   │   └── ...
│   └── utils/                # KEEP AS IS
│       └── ...
├── configs/                  # NEW: YAML configs
│   ├── base.yaml
│   ├── baby_step_cifar10.yaml
│   ├── baby_step_cifar100.yaml
│   └── ...
├── examples/                 # UPDATE: Lightning examples
│   ├── base_lightning.py
│   ├── baby_step_lightning.py
│   └── ...
├── examples_legacy/          # OLD: Original examples (for reference)
│   └── ...
├── tests/
│   ├── test_callbacks/       # NEW: Test CL callbacks
│   ├── test_models/          # NEW: Test LightningModules
│   └── test_datamodules/     # NEW: Test DataModules
├── setup.py                  # UPDATE: Add lightning dependency
├── requirements.txt          # NEW: Explicit requirements
├── README.md                 # UPDATE: Lightning usage
└── LIGHTNING_CONVERSION_REVIEW.md  # THIS FILE
```

---

## 6. Migration Strategy

### Phase 1: Foundation (Week 1-2)
1. ✅ Add PyTorch Lightning dependency
2. ✅ Create `LightningDataModule` for image classification
3. ✅ Create base `LightningModule` (ImageClassifier)
4. ✅ Create `BaseCLCallback` with 5 API hooks
5. ✅ Write tests for core components

### Phase 2: Algorithm Migration (Week 3-4)
1. ✅ Convert 2-3 simple algorithms to callbacks (BabyStep, LambdaStep)
2. ✅ Test callback functionality
3. ✅ Convert remaining 17 algorithms progressively
4. ✅ Update example scripts

### Phase 3: Configuration & Logging (Week 5)
1. ✅ Implement configuration system (LightningCLI + YAML)
2. ✅ Setup loggers (TensorBoard, WandB)
3. ✅ Create configuration templates for each algorithm
4. ✅ Update documentation

### Phase 4: Advanced Features (Week 6)
1. ✅ Multi-GPU support testing
2. ✅ Mixed precision training
3. ✅ Advanced checkpointing strategies
4. ✅ Hyperparameter tuning integration

### Phase 5: Validation & Documentation (Week 7-8)
1. ✅ Reproduce paper results with Lightning version
2. ✅ Performance benchmarking (speed, memory)
3. ✅ Update README and documentation
4. ✅ Create migration guide for users

---

## 7. Backward Compatibility

To maintain backward compatibility during transition:

```python
# curriculum/__init__.py
from .algorithms import *  # Legacy API

# New Lightning API
from .models import ImageClassifier
from .datamodules import ImageDataModule
from .callbacks import (
    BaseCLCallback,
    BabyStepCallback,
    # ... all CL callbacks
)

__all__ = [
    # Legacy
    'BaseTrainer', 'BaseCL',
    # Lightning
    'ImageClassifier', 'ImageDataModule', 'BaseCLCallback',
]
```

---

## 8. Key Challenges & Solutions

### Challenge 1: Dynamic DataLoader Modification
**Problem**: CL algorithms modify dataloaders at each epoch
**Solution**: Override `train_dataloader` in callback's `on_train_epoch_start`

### Challenge 2: Per-Sample Loss Reweighting
**Problem**: Need access to per-sample losses for reweighting
**Solution**:
- Use `reduction='none'` in criterion
- Return loss components in `training_step` output
- Callbacks can access via `outputs['losses']`

### Challenge 3: Model Architecture Modification
**Problem**: Some CL algorithms modify model (e.g., progressive growing)
**Solution**:
- Use `on_train_epoch_start` to modify `pl_module.net`
- Lightning automatically handles parameter updates

### Challenge 4: Complex CL Algorithms
**Problem**: Some algorithms need state across epochs (e.g., MetaWeightNet)
**Solution**:
- Store state in callback attributes
- Use `state_dict()` / `load_state_dict()` for checkpointing

### Challenge 5: Performance Overhead
**Problem**: Callbacks add overhead
**Solution**:
- Profile performance
- Use conditional hooks (only when needed)
- Lightning's optimization makes up for minor overhead

---

## 9. Benefits Summary

### For Users
- 🚀 **Easier to Use**: YAML configs, automatic logging, less boilerplate
- 🔧 **More Flexible**: Easy to swap models, datasets, algorithms
- 📊 **Better Insights**: TensorBoard/WandB integration out-of-the-box
- 💾 **Reproducibility**: Automatic hyperparameter logging, checkpointing
- ⚡ **Performance**: Multi-GPU, mixed precision, optimized training

### For Developers
- 🏗️ **Better Structure**: Clear separation of concerns
- 🧪 **Easier Testing**: Modular components easy to unit test
- 📝 **Less Code**: Lightning handles boilerplate
- 🔄 **Maintainability**: Follow Lightning best practices
- 🌐 **Community**: Leverage Lightning ecosystem

### For Research
- 🔬 **Reproducibility**: Config files + seed management
- 📈 **Experiment Tracking**: WandB/MLflow integration
- 🔀 **Ablation Studies**: Easy to swap components
- 📊 **Benchmarking**: Consistent evaluation framework

---

## 10. Example: Before vs. After

### Before (Current)
```python
# examples/baby_step.py
import argparse
from curriculum.algorithms import BabyStepTrainer

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='cifar10')
parser.add_argument('--net', type=str, default='resnet')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--start_rate', type=float, default=0.0)
parser.add_argument('--grow_rate', type=float, default=0.1)
parser.add_argument('--grow_interval', type=int, default=20)
args = parser.parse_args()

trainer = BabyStepTrainer(
    data_name=args.data,
    net_name=args.net,
    device_name=args.device,
    num_epochs=args.epochs,
    random_seed=args.seed,
    start_rate=args.start_rate,
    grow_rate=args.grow_rate,
    grow_interval=args.grow_interval,
)
trainer.fit()
trainer.evaluate()
```

**Pain Points**:
- 🔴 Manual argument parsing
- 🔴 No config file support
- 🔴 Hardcoded device management
- 🔴 Basic logging only
- 🔴 Manual checkpoint loading for evaluation
- 🔴 No multi-GPU support

### After (Lightning)
```python
# examples/baby_step_lightning.py
from pytorch_lightning.cli import LightningCLI
from curriculum.models import ImageClassifier
from curriculum.datamodules import ImageDataModule

if __name__ == '__main__':
    cli = LightningCLI(
        ImageClassifier,
        ImageDataModule,
        seed_everything_default=42,
    )
```

**Usage**:
```bash
# With config file
python examples/baby_step_lightning.py fit --config configs/baby_step_cifar10.yaml

# Override specific parameters
python examples/baby_step_lightning.py fit \
  --config configs/baby_step_cifar10.yaml \
  --trainer.max_epochs 300 \
  --data.batch_size 128 \
  --model.learning_rate 0.05

# Multi-GPU training (just change config!)
python examples/baby_step_lightning.py fit \
  --config configs/baby_step_cifar10.yaml \
  --trainer.devices 4 \
  --trainer.strategy ddp

# Evaluation
python examples/baby_step_lightning.py test \
  --config configs/baby_step_cifar10.yaml \
  --ckpt_path ./checkpoints/best.ckpt

# Hyperparameter tuning (with optuna)
python examples/baby_step_lightning.py tune \
  --config configs/baby_step_cifar10.yaml
```

**Config File** (configs/baby_step_cifar10.yaml):
```yaml
seed_everything: 42

model:
  net_name: resnet
  data_name: cifar10
  learning_rate: 0.1
  momentum: 0.9
  weight_decay: 5.0e-4
  max_epochs: 200

data:
  data_name: cifar10
  batch_size: 100
  num_workers: 4

trainer:
  max_epochs: 200
  accelerator: gpu
  devices: 1
  precision: 16-mixed
  callbacks:
    - class_path: curriculum.callbacks.BabyStepCallback
      init_args:
        start_rate: 0.0
        grow_rate: 0.1
        grow_interval: 20
    - class_path: pytorch_lightning.callbacks.ModelCheckpoint
      init_args:
        monitor: val/acc
        mode: max
        save_top_k: 3
  logger:
    - class_path: pytorch_lightning.loggers.TensorBoardLogger
      init_args:
        save_dir: ./runs
    - class_path: pytorch_lightning.loggers.WandbLogger
      init_args:
        project: curml
        name: baby_step-cifar10
```

**Benefits**:
- ✅ Minimal code (4 lines!)
- ✅ YAML config support
- ✅ Automatic device management
- ✅ TensorBoard + WandB logging
- ✅ Automatic checkpointing
- ✅ Easy multi-GPU (just change config)
- ✅ Mixed precision (16-bit) support
- ✅ Professional CLI with autocomplete

---

## 11. Recommended Next Steps

### Immediate Actions
1. **Add PyTorch Lightning to dependencies**
   ```bash
   pip install pytorch-lightning>=2.0.0
   ```

2. **Create proof-of-concept branch**
   ```bash
   git checkout -b lightning-conversion
   ```

3. **Start with simplest algorithm (BabyStep)**
   - Implement `ImageDataModule`
   - Implement `ImageClassifier` (LightningModule)
   - Implement `BabyStepCallback`
   - Create example script
   - Verify results match original

4. **Document conversion process**
   - Create CONVERSION_GUIDE.md
   - Document API changes
   - Provide migration examples

### Long-term Goals
1. **Full algorithm migration** (20 algorithms → 20 callbacks)
2. **Expand to other tasks** (NLP, recommendation systems)
3. **Add Lightning Flash integration** (high-level API)
4. **Create Lightning App** (web UI for training)
5. **Contribute to Lightning ecosystem** (publish CurML as Lightning extension)

---

## 12. Conclusion

Converting CurML to PyTorch Lightning will:
- ✅ **Modernize the codebase** with industry-standard practices
- ✅ **Improve usability** with configs, logging, and CLI
- ✅ **Enable advanced features** like multi-GPU, TPU, mixed precision
- ✅ **Maintain flexibility** of the 5-API CL framework
- ✅ **Attract more users** familiar with Lightning
- ✅ **Ease maintenance** with cleaner abstractions

The **callback system is a perfect match** for curriculum learning algorithms, making this conversion highly beneficial with minimal downsides.

**Estimated Effort**: 6-8 weeks for full conversion
**Recommended Approach**: Incremental migration with backward compatibility
**Risk Level**: Low (Lightning is stable, mature, well-documented)

---

## 13. References

- [PyTorch Lightning Documentation](https://lightning.ai/docs/pytorch/stable/)
- [Lightning Callbacks](https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html)
- [LightningCLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html)
- [Lightning DataModule](https://lightning.ai/docs/pytorch/stable/data/datamodule.html)
- [Lightning Best Practices](https://lightning.ai/docs/pytorch/stable/guides/speed.html)
- [CurML Paper](https://dl.acm.org/doi/pdf/10.1145/3503161.3548549)

---

**Document Version**: 1.0
**Date**: 2025-11-13
**Author**: Claude (Anthropic)
**Status**: Ready for Review
