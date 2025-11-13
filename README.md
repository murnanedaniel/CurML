# CurML: Curriculum Machine Learning Library

[![Tests](https://github.com/THUMNLab/CurML/workflows/Tests/badge.svg)](https://github.com/THUMNLab/CurML/actions)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**CurML** is a flexible, PyTorch Lightning-based library for Curriculum Learning (CL). It provides a clean, modular framework for applying curriculum learning strategies to any machine learning task.

> **🔬 ACM MM 2022 Open Source Software**
>
> Paper: [CurML: A Curriculum Machine Learning Library](https://github.com/THUMNLab/CurML/raw/master/docs/CurML.pdf)

## ✨ Key Features

- **🎯 Task-Agnostic**: Works with any PyTorch model and dataset (vision, NLP, RL, etc.)
- **⚡ PyTorch Lightning**: Modern, scalable training with automatic multi-GPU support
- **🔧 Modular Design**: Easy to use, extend, and compose curriculum strategies
- **📊 20+ Algorithms**: Comprehensive collection of curriculum learning methods
- **🧪 Well-Tested**: Comprehensive test suite with CI/CD
- **📖 Simple API**: Get started in 3 lines of code

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/THUMNLab/CurML
cd CurML

# Install CurML
pip install -e .

# Install with development tools
pip install -e ".[dev]"
```

### Minimal Example (3 Lines!)

```python
import pytorch_lightning as pl
from curriculum.models import BaseCLModule
from curriculum.datamodules import BaseCLDataModule
from curriculum.callbacks import BabyStepCallback

# 1. Wrap your model
model = BaseCLModule(model=your_model, criterion=your_criterion)

# 2. Wrap your data
datamodule = BaseCLDataModule(...)  # Implement setup() with your data

# 3. Add curriculum callback
trainer = pl.Trainer(callbacks=[BabyStepCallback()])
trainer.fit(model, datamodule)
```

## 📚 Usage

### Basic Workflow

**Step 1: Create your PyTorch model** (as usual)

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(10, 100),
            nn.ReLU(),
            nn.Linear(100, 2),
        )

    def forward(self, x):
        return self.layers(x)
```

**Step 2: Create a DataModule**

```python
from curriculum.datamodules import BaseCLDataModule
from torch.utils.data import TensorDataset

class MyDataModule(BaseCLDataModule):
    def setup(self, stage=None):
        # Load your data here
        self.train_dataset = TensorDataset(X_train, y_train)
        self.val_dataset = TensorDataset(X_val, y_val)
        self.test_dataset = TensorDataset(X_test, y_test)

datamodule = MyDataModule(batch_size=32, num_workers=4)
```

**Step 3: Wrap model with BaseCLModule**

```python
from curriculum.models import BaseCLModule
import torch.nn as nn

model = BaseCLModule(
    model=MyModel(),
    criterion=nn.CrossEntropyLoss(reduction='none'),  # Must use reduction='none' for CL!
    learning_rate=0.01,
    max_epochs=50,
)
```

**Step 4: Choose a curriculum strategy**

```python
from curriculum.callbacks import BabyStepCallback, SelfPacedCallback

# Option 1: BabyStep - gradually increase dataset size
curriculum = BabyStepCallback(
    start_rate=0.2,      # Start with 20% of data
    grow_rate=0.1,       # Add 10% every interval
    grow_interval=10,    # Grow every 10 epochs
)

# Option 2: SelfPaced - dynamically select easy samples
curriculum = SelfPacedCallback(
    start_rate=0.1,      # Start with 10% easiest samples
    grow_epochs=50,      # Full dataset by epoch 50
    grow_fn='linear',    # Growth function
    weight_fn='hard',    # Hard selection or soft reweighting
)
```

**Step 5: Train with PyTorch Lightning**

```python
import pytorch_lightning as pl

trainer = pl.Trainer(
    max_epochs=50,
    accelerator='auto',        # Automatically use GPU if available
    devices=1,                 # Number of GPUs
    callbacks=[curriculum],    # Add curriculum callback
)

trainer.fit(model, datamodule)
trainer.test(model, datamodule)
```

## 🎓 Curriculum Learning Algorithms

CurML provides implementations of 20+ curriculum learning algorithms:

### Predefined Curriculum

- **BabyStep**: Gradually increase dataset size [[Paper]](https://dl.acm.org/doi/pdf/10.1145/1553374.1553380)
- **LambdaStep**: Step-wise dataset growth
- **CoarseToFine**: From coarse to fine-grained features
- **LocalToGlobal**: From local to global patterns

### Self-Paced Learning

- **SelfPaced**: Loss-based easy-to-hard scheduling [[Paper]](https://proceedings.neurips.cc/paper/2010/file/e57c6b956a6521b28495f2886ca0977a-Paper.pdf)
- **SelfPacedAdaptive**: Adaptive pacing

### Loss-Based Methods

- **Superloss**: Dynamic loss reweighting
- **DIHCL**: Difficulty-aware curriculum
- **CBS**: Consistency-based sampling
- **MetaReweight**: Meta-learning sample weights

### Advanced Methods

- **MetaWeightNet**: Neural network for sample weighting
- **ScreenerNet**: Automated sample filtering
- **DDS**: Dynamic difficulty scoring
- **RLTeacher**: Reinforcement learning-based curriculum

## 🔧 Advanced Usage

### Custom Curriculum Learning Algorithm

Create your own curriculum by subclassing `BaseCLCallback`:

```python
from curriculum.callbacks import BaseCLCallback
from torch.utils.data import DataLoader

class MyCustomCurriculum(BaseCLCallback):
    def __init__(self, **kwargs):
        super().__init__()
        self.name = 'my_curriculum'
        # Your hyperparameters

    def _data_curriculum(self, loader: DataLoader):
        """Modify training data at each epoch"""
        # Implement your curriculum logic
        # Return new DataLoader or None to keep original
        return modified_loader

    def reweight_loss(self, per_sample_losses, outputs, targets, indices):
        """Reweight per-sample losses"""
        # Implement loss reweighting
        weights = ...  # Compute sample weights
        return (per_sample_losses * weights).mean()
```

### Multi-GPU Training

```python
trainer = pl.Trainer(
    accelerator='gpu',
    devices=4,              # Use 4 GPUs
    strategy='ddp',         # Distributed Data Parallel
    callbacks=[curriculum],
)
```

### Mixed Precision Training

```python
trainer = pl.Trainer(
    precision='16-mixed',   # 16-bit mixed precision
    callbacks=[curriculum],
)
```

### Logging with WandB

```python
from pytorch_lightning.loggers import WandbLogger

logger = WandbLogger(project='curml', name='my_experiment')

trainer = pl.Trainer(
    logger=logger,
    callbacks=[curriculum],
)
```

### Checkpointing

```python
from pytorch_lightning.callbacks import ModelCheckpoint

checkpoint = ModelCheckpoint(
    dirpath='./checkpoints',
    filename='best-{epoch:02d}-{val_acc:.4f}',
    monitor='val/acc',
    mode='max',
    save_top_k=3,
)

trainer = pl.Trainer(
    callbacks=[curriculum, checkpoint],
)
```

## 📖 Examples

See the [`examples_lightning/`](examples_lightning/) directory for complete examples:

- **[minimal_example.py](examples_lightning/minimal_example.py)**: Bare minimum code
- **[cifar10_baby_step.py](examples_lightning/cifar10_baby_step.py)**: CIFAR-10 with BabyStep
- **[self_paced_example.py](examples_lightning/self_paced_example.py)**: Self-Paced Learning

Run an example:

```bash
python examples_lightning/minimal_example.py
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=curriculum --cov-report=term

# Run specific test
pytest tests/test_callbacks/test_baby_step.py -v
```

## 🏗️ Architecture

CurML's architecture is built on three core components:

### 1. **BaseCLModule** (LightningModule)
Wraps your PyTorch model and handles training/validation logic.

### 2. **BaseCLDataModule** (LightningDataModule)
Wraps your datasets and automatically attaches indices for curriculum tracking.

### 3. **BaseCLCallback** (Callback)
Implements curriculum learning through 5 key APIs:
- `data_prepare`: Initialize data information
- `model_prepare`: Initialize model information
- `data_curriculum`: Modify training data per epoch
- `model_curriculum`: Modify model per epoch
- `reweight_loss`: Reweight per-sample losses

```
┌─────────────────────────────────────┐
│     PyTorch Lightning Trainer       │
└─────────────┬───────────────────────┘
              │
    ┌─────────┴─────────┐
    │                   │
    ▼                   ▼
┌──────────┐    ┌───────────────┐
│   Model  │    │  DataModule   │
│(CL-aware)│    │ (with indices)│
└──────────┘    └───────────────┘
    │                   │
    └─────────┬─────────┘
              │
              ▼
      ┌──────────────┐
      │ CL Callback  │
      │ (curriculum) │
      └──────────────┘
```

## 📊 Design Principles

### 1. **Task-Agnostic**
No assumptions about task type (vision, NLP, etc.). Bring your own model and data.

### 2. **Minimal API**
Three simple steps: wrap model, wrap data, add callback.

### 3. **Composable**
Mix and match curriculum strategies, combine multiple callbacks.

### 4. **Extensible**
Easy to implement custom curriculum algorithms.

### 5. **Production-Ready**
Built on PyTorch Lightning for reliability and scalability.

## 🔄 Migration from Legacy CurML

If you're using the old CurML API:

### Old API
```python
from curriculum.algorithms import BabyStepTrainer

trainer = BabyStepTrainer(
    data_name='cifar10',
    net_name='resnet',
    device_name='cuda',
    num_epochs=200,
    random_seed=42,
    start_rate=0.0,
    grow_rate=0.1,
    grow_interval=20,
)
trainer.fit()
```

### New API
```python
import pytorch_lightning as pl
from curriculum.models import BaseCLModule
from curriculum.datamodules import BaseCLDataModule
from curriculum.callbacks import BabyStepCallback

# More flexibility, cleaner code
model = BaseCLModule(model=your_model, criterion=your_criterion)
datamodule = YourDataModule()
curriculum = BabyStepCallback(start_rate=0.0, grow_rate=0.1, grow_interval=20)

trainer = pl.Trainer(max_epochs=200, callbacks=[curriculum])
trainer.fit(model, datamodule)
```

**Benefits of new API:**
- ✅ Works with any model/dataset
- ✅ Multi-GPU support out of the box
- ✅ Better logging and checkpointing
- ✅ Easier to extend and customize
- ✅ More maintainable code

## 📄 Citation

If you use CurML in your research, please cite:

```bibtex
@inproceedings{zhou2022curml,
  title={CurML: A Curriculum Machine Learning Library},
  author={Zhou, Yuwei and Chen, Hong and Pan, Zirui and Yan, Chuanhao and Lin, Fanqi and Wang, Xin and Zhu, Wenwu},
  booktitle={Proceedings of the 30th ACM International Conference on Multimedia},
  pages={7359--7363},
  year={2022}
}
```

Survey paper on Curriculum Learning:
```bibtex
@article{wang2021survey,
  title={A survey on curriculum learning},
  author={Wang, Xin and Chen, Yudong and Zhu, Wenwu},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2021},
  publisher={IEEE}
}
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Write tests for new functionality
4. Ensure all tests pass (`pytest`)
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## 📜 License

This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Original CurML paper and codebase by THUMNLab
- Built with [PyTorch Lightning](https://lightning.ai/)
- Inspired by decades of curriculum learning research

## 📮 Contact

For questions, issues, or suggestions:

- 📧 Email: zhouyw-21@mails.tsinghua.edu.cn
- 🐛 Issues: [GitHub Issues](https://github.com/THUMNLab/CurML/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/THUMNLab/CurML/discussions)

---

**⭐ If you find CurML useful, please star the repository!**
