# Custom Autograd Engine in PyTorch

A complete implementation of a custom differentiable operation (Swish activation) using PyTorch's autograd Function API, with gradient validation and neural network integration.

## 📋 Project Overview

This project implements:
- **Custom Swish activation function** with manual forward and backward passes
- **Parametric Swish-β** with learnable scaling parameter
- **Comprehensive gradient validation** using multiple methods
- **Integration into neural networks** for MNIST classification
- **Comparison with ReLU baseline** to demonstrate effectiveness

## 🎯 Key Features

### 1. Custom Autograd Implementation (`custom_swish.py`)
- **SwishFunction**: Custom autograd function with manual gradient computation
- **Swish Module**: nn.Module wrapper for easy integration
- **SwishBeta**: Parametric version with learnable β parameter
- Full mathematical documentation and derivations

### 2. Gradient Validation (`gradient_validation.ipynb`)
Six comprehensive validation methods:
1. **Manual numerical gradient checking** - Finite difference approximation
2. **PyTorch's gradcheck** - Official gradient verification
3. **Comparison with PyTorch SiLU** - Cross-validation
4. **Visualization** - Activation and gradient curves
5. **Gradient flow analysis** - Deep network testing
6. **Performance benchmarking** - Speed comparison

### 3. Training Integration (`train_with_swish.py`)
- CNN architecture with custom Swish activations
- ReLU baseline for comparison
- MNIST dataset training
- Comprehensive metrics and visualization
- Checkpoint saving and loading

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to project directory
cd /Users/amulya/Documents/ready

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### 1. Test Custom Swish Implementation
```bash
python custom_swish.py
```

Expected output:
```
Testing Custom Swish Implementation
Input shape: torch.Size([3, 4])
Output (Swish): <tensor values>
Gradients: <gradient values>
✓ All basic tests passed!
```

#### 2. Run Gradient Validation
```bash
jupyter notebook gradient_validation.ipynb
```

Or convert to script and run:
```bash
jupyter nbconvert --to script gradient_validation.ipynb
python gradient_validation.py
```

#### 3. Train Model with Custom Swish
```bash
python train_with_swish.py
```

This will:
- Train a CNN with Swish activation (10 epochs)
- Train a baseline CNN with ReLU (10 epochs)
- Save checkpoints, training curves, and results
- Compare final performance

## 📊 Expected Results

### Gradient Validation Results
- ✅ Numerical gradient check: Max difference < 1e-4
- ✅ PyTorch gradcheck: All tests passed
- ✅ SiLU comparison: Perfect match (difference < 1e-6)
- ✅ Gradient flow: Healthy gradients in deep networks

### Training Results (MNIST)
Typical performance after 10 epochs:
- **Swish Model**: ~99.2-99.4% test accuracy
- **ReLU Baseline**: ~99.0-99.2% test accuracy
- **Improvement**: +0.1-0.3% (varies by run)

## 📁 Project Structure

```
/Users/amulya/Documents/ready/
├── custom_swish.py              # Custom Swish implementation
├── gradient_validation.ipynb    # Gradient checking notebook
├── train_with_swish.py         # Training script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/                       # MNIST dataset (auto-downloaded)
└── checkpoints/                # Training outputs
    ├── swish_<timestamp>/
    │   ├── best_model.pth
    │   ├── history.json
    │   ├── training_curves.png
    │   └── test_results.npz
    └── relu_<timestamp>/
        └── ...
```

## 🔬 Mathematical Background

### Swish Activation
$$f(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

### Derivative
$$f'(x) = f(x) + \sigma(x) \cdot (1 - f(x))$$

where $\sigma(x)$ is the sigmoid function.

### Key Properties
- **Smooth**: Infinitely differentiable
- **Non-monotonic**: Has negative values for negative inputs
- **Self-gated**: Input modulates its own activation
- **Unbounded above**: Approaches $f(x) \approx x$ as $x \to \infty$
- **Bounded below**: Approaches 0 as $x \to -\infty$

## 🧪 Gradient Validation Methods

### 1. Numerical Gradient Check
Computes finite difference approximation:
$$\frac{\partial f}{\partial x} \approx \frac{f(x + \epsilon) - f(x - \epsilon)}{2\epsilon}$$

### 2. PyTorch gradcheck
Uses PyTorch's official gradient checker with double precision.

### 3. Comparison with SiLU
Validates against PyTorch's built-in $\text{SiLU}$ (which is identical to Swish).

### 4. Visualization
Plots activation curve and derivative to inspect behavior.

### 5. Gradient Flow
Tests gradient propagation through 10-layer deep network.

### 6. Performance Benchmark
Measures execution speed vs optimized PyTorch implementation.

## 🎨 Visualizations

The project generates several visualizations:

1. **Swish Activation Curve** - Shows smooth, non-monotonic behavior
2. **Derivative Plot** - Illustrates gradient characteristics
3. **Comparison with Other Activations** - ReLU, Sigmoid, Tanh
4. **Training Curves** - Loss and accuracy over epochs
5. **Learning Rate Schedule** - Cosine annealing visualization

## 🔧 Advanced Usage

### Using Custom Swish in Your Model

```python
from custom_swish import Swish, swish

# As a module
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 10)
        self.activation = Swish()
    
    def forward(self, x):
        x = self.fc(x)
        x = self.activation(x)
        return x

# As a function
def forward(self, x):
    x = self.fc(x)
    x = swish(x)  # Functional API
    return x
```

### Using Parametric Swish-β

```python
from custom_swish import SwishBeta

# Learnable beta
activation = SwishBeta(beta_init=1.0, learnable=True)

# Fixed beta
activation = SwishBeta(beta_init=1.5, learnable=False)
```

## 📈 Performance Notes

- **Forward pass**: ~1.2-2x slower than PyTorch SiLU (expected for custom implementation)
- **Backward pass**: Similar overhead
- **Memory**: Same as built-in activations
- **Optimization**: Can be JIT compiled or moved to C++ for production

## 🎓 Educational Value

This project demonstrates:
1. How to implement custom autograd functions in PyTorch
2. Proper gradient computation and mathematical derivation
3. Comprehensive gradient validation techniques
4. Integration of custom operations into neural networks
5. Comparison methodologies for evaluating activations

## 📝 References

1. **Swish Paper**: Ramachandran et al., "Searching for Activation Functions" (2017)
2. **PyTorch Autograd**: Official PyTorch documentation on extending autograd
3. **Numerical Gradients**: Finite difference methods for gradient checking

## ✅ Deliverables Checklist

- [x] Python code defining custom Function (`custom_swish.py`)
- [x] Gradient check notebook (`gradient_validation.ipynb`)
- [x] Example training script using the new op (`train_with_swish.py`)
- [x] Validation via numerical check (6 methods in notebook)
- [x] Integration into neural network (CNN for MNIST)
- [x] Comprehensive documentation and comments
- [x] Visualization and comparison tools

## 🤝 Contributing

This is an educational project demonstrating PyTorch autograd. Feel free to:
- Extend with other custom activations (GELU, Mish, etc.)
- Add more validation methods
- Optimize performance with C++/CUDA
- Test on different datasets and architectures

## 📜 License

Educational project - free to use and modify.

## 🙋 Support

For questions about:
- **Implementation**: Check inline comments in `custom_swish.py`
- **Gradient validation**: See detailed explanations in `gradient_validation.ipynb`
- **Training**: Review architecture and hyperparameters in `train_with_swish.py`

---

**Author**: Custom Autograd Implementation Project  
**Date**: 2025  
**PyTorch Version**: 2.0+  
**Python Version**: 3.8+
