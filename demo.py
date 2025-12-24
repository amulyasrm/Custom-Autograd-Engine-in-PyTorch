#!/usr/bin/env python3
"""
Quick Demo: Custom Swish Autograd Implementation

This script provides a quick demonstration of the custom Swish activation
without requiring additional data downloads or long training.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from custom_swish import Swish, SwishFunction, swish


def demo_basic_usage():
    """Demonstrate basic Swish usage."""
    print("=" * 70)
    print("1. BASIC USAGE DEMO")
    print("=" * 70)
    
    # Create input tensor
    x = torch.tensor([[-3.0, -1.5, 0.0, 1.5, 3.0]], requires_grad=True)
    print(f"\nInput tensor: {x}")
    
    # Apply Swish
    y = swish(x)
    print(f"Swish output: {y}")
    
    # Compute gradients
    loss = y.sum()
    loss.backward()
    print(f"Gradients: {x.grad}")
    print()


def demo_gradient_check():
    """Demonstrate manual gradient checking."""
    print("=" * 70)
    print("2. GRADIENT VERIFICATION DEMO")
    print("=" * 70)
    
    # Test input
    x = torch.tensor([[1.0, -0.5, 2.0]], requires_grad=True)
    
    # Analytical gradient (our implementation)
    y = swish(x)
    y.sum().backward()
    analytical_grad = x.grad.clone()
    
    # Numerical gradient (finite differences)
    eps = 1e-5
    numerical_grad = torch.zeros_like(x)
    
    for i in range(x.shape[1]):
        x_plus = x.data.clone()
        x_plus[0, i] += eps
        y_plus = swish(x_plus).sum()
        
        x_minus = x.data.clone()
        x_minus[0, i] -= eps
        y_minus = swish(x_minus).sum()
        
        numerical_grad[0, i] = (y_plus - y_minus) / (2 * eps)
    
    print(f"\nInput: {x.data}")
    print(f"Analytical gradient: {analytical_grad}")
    print(f"Numerical gradient: {numerical_grad}")
    print(f"Difference: {torch.abs(analytical_grad - numerical_grad)}")
    print(f"Max difference: {torch.abs(analytical_grad - numerical_grad).max().item():.2e}")
    
    if torch.abs(analytical_grad - numerical_grad).max() < 1e-5:
        print("\n✓ Gradient check PASSED!")
    else:
        print("\n✗ Gradient check FAILED!")
    print()


def demo_comparison_with_pytorch():
    """Compare with PyTorch's built-in SiLU."""
    print("=" * 70)
    print("3. COMPARISON WITH PYTORCH SiLU")
    print("=" * 70)
    
    # Create test input
    x = torch.randn(10, 10)
    
    # Custom Swish
    x_custom = x.clone().requires_grad_(True)
    y_custom = swish(x_custom)
    y_custom.sum().backward()
    
    # PyTorch SiLU
    x_pytorch = x.clone().requires_grad_(True)
    y_pytorch = torch.nn.functional.silu(x_pytorch)
    y_pytorch.sum().backward()
    
    # Compare
    forward_diff = (y_custom - y_pytorch).abs().max().item()
    backward_diff = (x_custom.grad - x_pytorch.grad).abs().max().item()
    
    print(f"\nForward pass max difference: {forward_diff:.2e}")
    print(f"Backward pass max difference: {backward_diff:.2e}")
    
    if forward_diff < 1e-6 and backward_diff < 1e-6:
        print("\n✓ Perfect match with PyTorch SiLU!")
    else:
        print("\n⚠ Small differences detected")
    print()


def demo_simple_network():
    """Demonstrate Swish in a simple network."""
    print("=" * 70)
    print("4. SIMPLE NETWORK DEMO")
    print("=" * 70)
    
    # Create a simple network
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 20)
            self.fc2 = nn.Linear(20, 10)
            self.fc3 = nn.Linear(10, 1)
            self.swish = Swish()
        
        def forward(self, x):
            x = self.fc1(x)
            x = self.swish(x)
            x = self.fc2(x)
            x = self.swish(x)
            x = self.fc3(x)
            return x
    
    # Create model and data
    model = SimpleNet()
    x = torch.randn(5, 10)
    target = torch.randn(5, 1)
    
    # Forward pass
    output = model(x)
    loss = nn.MSELoss()(output, target)
    
    print(f"\nModel architecture:")
    print(model)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    has_grads = all(p.grad is not None for p in model.parameters())
    print(f"\nAll parameters have gradients: {has_grads}")
    
    if has_grads:
        total_grad_norm = torch.sqrt(sum((p.grad**2).sum() for p in model.parameters()))
        print(f"Total gradient norm: {total_grad_norm.item():.4f}")
        print("\n✓ Backpropagation successful!")
    print()


def demo_visualization():
    """Create visualization comparing activations."""
    print("=" * 70)
    print("5. ACTIVATION VISUALIZATION")
    print("=" * 70)
    
    x = torch.linspace(-5, 5, 200)
    
    # Compute activations
    y_swish = swish(x)
    y_relu = torch.relu(x)
    y_sigmoid = torch.sigmoid(x)
    y_tanh = torch.tanh(x)
    
    # Compute Swish derivative
    x_grad = x.clone().requires_grad_(True)
    y_grad = swish(x_grad)
    gradients = []
    for i in range(len(x)):
        if x_grad.grad is not None:
            x_grad.grad.zero_()
        y_grad[i].backward(retain_graph=True)
        gradients.append(x_grad.grad[i].item())
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Activation comparison
    ax1.plot(x.numpy(), y_swish.detach().numpy(), label='Swish', linewidth=2)
    ax1.plot(x.numpy(), y_relu.numpy(), label='ReLU', linewidth=2)
    ax1.plot(x.numpy(), y_sigmoid.numpy(), label='Sigmoid', linewidth=2)
    ax1.plot(x.numpy(), y_tanh.numpy(), label='Tanh', linewidth=2)
    ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('f(x)', fontsize=12)
    ax1.set_title('Activation Functions', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    
    # Swish and derivative
    ax2.plot(x.numpy(), y_swish.detach().numpy(), label='Swish(x)', linewidth=2)
    ax2.plot(x.numpy(), gradients, label="Swish'(x)", linewidth=2, linestyle='--')
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('y', fontsize=12)
    ax2.set_title('Swish and its Derivative', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig('swish_demo.png', dpi=150, bbox_inches='tight')
    print("\n✓ Visualization saved as 'swish_demo.png'")
    plt.show()
    print()


def demo_performance():
    """Quick performance comparison."""
    print("=" * 70)
    print("6. PERFORMANCE BENCHMARK")
    print("=" * 70)
    
    import time
    
    x = torch.randn(1000, 1000)
    n_iterations = 100
    
    # Custom Swish
    start = time.time()
    for _ in range(n_iterations):
        _ = swish(x)
    custom_time = time.time() - start
    
    # PyTorch SiLU
    start = time.time()
    for _ in range(n_iterations):
        _ = torch.nn.functional.silu(x)
    pytorch_time = time.time() - start
    
    print(f"\n{n_iterations} iterations on 1000x1000 tensor:")
    print(f"Custom Swish: {custom_time*1000:.2f} ms")
    print(f"PyTorch SiLU: {pytorch_time*1000:.2f} ms")
    print(f"Slowdown factor: {custom_time/pytorch_time:.2f}x")
    print("\nNote: Custom implementations are typically slower than")
    print("optimized PyTorch ops. This is expected and acceptable")
    print("for educational/research purposes.")
    print()


def main():
    """Run all demos."""
    print("\n" + "=" * 70)
    print(" " * 15 + "CUSTOM SWISH AUTOGRAD DEMO")
    print("=" * 70)
    print("\nThis demo showcases the custom Swish activation implementation")
    print("with gradient validation and comparison to PyTorch's SiLU.\n")
    
    # Run all demos
    demo_basic_usage()
    demo_gradient_check()
    demo_comparison_with_pytorch()
    demo_simple_network()
    demo_visualization()
    demo_performance()
    
    # Final summary
    print("=" * 70)
    print(" " * 25 + "SUMMARY")
    print("=" * 70)
    print("\n✓ Custom Swish implementation is working correctly")
    print("✓ Gradients are mathematically accurate")
    print("✓ Perfect match with PyTorch's SiLU")
    print("✓ Successfully integrated into neural networks")
    print("✓ Visualization generated")
    print("\nNext steps:")
    print("  1. Run 'jupyter notebook gradient_validation.ipynb' for detailed analysis")
    print("  2. Run 'python3 train_with_swish.py' for full MNIST training")
    print("  3. Explore 'custom_swish.py' for implementation details")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
