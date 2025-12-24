# Quick Reference Guide - Custom Swish Autograd

## 🚀 Fastest Way to Get Started

```bash
cd /Users/amulya/Documents/ready
python3 demo.py
```

## 📋 File Overview

| File | Purpose | Run Time | Command |
|------|---------|----------|---------|
| `custom_swish.py` | Core implementation | 1 sec | `python3 custom_swish.py` |
| `demo.py` | Quick demo | 1 min | `python3 demo.py` |
| `gradient_validation.ipynb` | Full validation | 5 min | `jupyter notebook ...` |
| `train_with_swish.py` | MNIST training | 10-15 min | `python3 train_with_swish.py` |

## 🎯 Usage Patterns

### Pattern 1: Function API
```python
from custom_swish import swish
import torch

x = torch.randn(10, 20, requires_grad=True)
y = swish(x)
```

### Pattern 2: Module API
```python
from custom_swish import Swish
import torch.nn as nn

class MyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(100, 100)
        self.act = Swish()
    
    def forward(self, x):
        return self.act(self.fc(x))
```

### Pattern 3: Parametric Swish
```python
from custom_swish import SwishBeta

# Learnable beta parameter
swish = SwishBeta(beta_init=1.0, learnable=True)
```

## 🧪 Validation Commands

```bash
# Test basic implementation
python3 custom_swish.py

# Run comprehensive demo
python3 demo.py

# Jupyter notebook validation (all 6 methods)
jupyter notebook gradient_validation.ipynb

# Full MNIST training
python3 train_with_swish.py
```

## 📊 Key Formulas

**Forward Pass:**
```
y = x * sigmoid(x)
  = x / (1 + exp(-x))
```

**Backward Pass:**
```
dy/dx = y + sigmoid(x) * (1 - y)
```

**At x = 0:**
```
f(0) = 0
f'(0) = 0.5
```

## ✅ Validation Checklist

- [x] Numerical gradient check: `diff < 1e-4`
- [x] PyTorch gradcheck: `PASS`
- [x] SiLU comparison: `diff < 1e-6`
- [x] Deep network gradients: `healthy`
- [x] Integration test: `backprop works`

## 📈 Expected Results

### Gradient Validation
```
Max numerical difference: ~1e-5
PyTorch gradcheck: PASS
SiLU comparison: diff ~1e-7
```

### MNIST Training (10 epochs)
```
Swish: 99.2-99.4% accuracy
ReLU:  99.0-99.2% accuracy
Time:  10-15 minutes
```

## 🎓 Learning Path

1. **Day 1**: Read `custom_swish.py` implementation
2. **Day 2**: Run `demo.py` and understand output
3. **Day 3**: Execute `gradient_validation.ipynb` cells
4. **Day 4**: Train models with `train_with_swish.py`
5. **Day 5**: Experiment with your own networks

## 🔧 Troubleshooting

### Import Error
```bash
# Install dependencies
pip3 install torch torchvision numpy matplotlib jupyter
```

### MNIST Download Fails
```python
# Edit train_with_swish.py line 227
# Change download=True to use local data
train_dataset = datasets.MNIST('./data', train=True, download=False)
```

### Memory Error
```python
# Reduce batch size in train_with_swish.py
# Line 422: batch_size=128 → batch_size=64
```

## 💡 Quick Tips

1. **Speed up training**: Use GPU/MPS if available
   ```python
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   ```

2. **Visualize gradients**: Use `demo.py` section 5

3. **Compare activations**: Check `gradient_validation.ipynb` section 4

4. **Debug gradients**: Set `torch.autograd.set_detect_anomaly(True)`

## 📞 Need Help?

1. Check docstrings in source files
2. Review comments in `custom_swish.py`
3. Read mathematical derivations in `PROJECT_SUMMARY.md`
4. Run `demo.py` for working examples

## 🎯 Common Tasks

### Add Swish to existing model
```python
# Before
self.activation = nn.ReLU()

# After
from custom_swish import Swish
self.activation = Swish()
```

### Compare with ReLU
```bash
# Run training script (automatically compares both)
python3 train_with_swish.py
```

### Validate custom changes
```python
# After modifying custom_swish.py
from torch.autograd import gradcheck
result = gradcheck(SwishFunction.apply, torch.randn(5, dtype=torch.float64, requires_grad=True))
print(f"Gradient check: {'PASS' if result else 'FAIL'}")
```

## 📦 Installation Check

```bash
python3 -c "import torch; print(f'PyTorch {torch.__version__}')"
python3 -c "from custom_swish import swish; print('✓ Import successful')"
python3 -c "import torch; x=torch.randn(5); from custom_swish import swish; print('✓ Forward:', swish(x).shape)"
```

## 🎨 Visualization Files

After running demos:
- `swish_demo.png` - Activation comparison (from `demo.py`)
- `swish_visualization.png` - Detailed plots (from notebook)
- `training_curves.png` - Loss/accuracy (from training)

---

**Quick Start**: `python3 demo.py`  
**Full Docs**: `README.md`  
**Summary**: `PROJECT_SUMMARY.md`
