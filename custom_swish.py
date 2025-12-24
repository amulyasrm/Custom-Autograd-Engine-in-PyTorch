"""
Custom Swish Activation Function with PyTorch Autograd

This module implements the Swish activation function (also known as SiLU)
using PyTorch's custom autograd Function API.

Swish: f(x) = x * sigmoid(x) = x / (1 + e^(-x))
Derivative: f'(x) = f(x) + sigmoid(x) * (1 - f(x))
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class SwishFunction(Function):
    """
    Custom autograd function for Swish activation.
    
    Swish is a smooth, non-monotonic activation function that has been shown
    to outperform ReLU on deeper models across various challenging datasets.
    
    Mathematical definition:
        forward: y = x * σ(x) where σ is sigmoid
        backward: dy/dx = y + σ(x) * (1 - y)
    """
    
    @staticmethod
    def forward(ctx, input):
        """
        Forward pass of Swish activation.
        
        Args:
            ctx: Context object to save tensors for backward pass
            input: Input tensor of any shape
            
        Returns:
            Output tensor with Swish activation applied element-wise
        """
        # Compute sigmoid(x)
        sigmoid = torch.sigmoid(input)
        
        # Compute Swish: x * sigmoid(x)
        output = input * sigmoid
        
        # Save tensors needed for backward pass
        # We save both the output and sigmoid for efficient gradient computation
        ctx.save_for_backward(output, sigmoid)
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass of Swish activation.
        
        Derivation of gradient:
            Let y = x * σ(x)
            dy/dx = σ(x) + x * σ'(x)
                  = σ(x) + x * σ(x) * (1 - σ(x))
                  = σ(x) * (1 + x * (1 - σ(x)))
                  = σ(x) * (1 + x - x*σ(x))
                  = σ(x) + x*σ(x) - x*σ(x)^2
                  = y + σ(x) * (1 - y)  [since y = x*σ(x)]
        
        Args:
            ctx: Context object with saved tensors
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        # Retrieve saved tensors
        output, sigmoid = ctx.saved_tensors
        
        # Compute gradient: dy/dx = y + sigmoid(x) * (1 - y)
        grad_input = grad_output * (output + sigmoid * (1 - output))
        
        return grad_input


class Swish(nn.Module):
    """
    Swish activation module that can be used in neural networks.
    
    Usage:
        >>> activation = Swish()
        >>> x = torch.randn(10, 20)
        >>> y = activation(x)
    """
    
    def __init__(self):
        super(Swish, self).__init__()
    
    def forward(self, input):
        """Apply Swish activation using custom autograd function."""
        return SwishFunction.apply(input)
    
    def __repr__(self):
        return "Swish()"


# Functional API for convenience
def swish(input):
    """
    Functional interface for Swish activation.
    
    Args:
        input: Input tensor
        
    Returns:
        Output with Swish activation applied
        
    Example:
        >>> x = torch.randn(5, 3, requires_grad=True)
        >>> y = swish(x)
        >>> loss = y.sum()
        >>> loss.backward()
    """
    return SwishFunction.apply(input)


# Alternative implementation using beta parameter (Swish-beta)
class SwishBetaFunction(Function):
    """
    Parametric Swish with learnable beta parameter.
    
    Swish-β: f(x) = x * σ(β*x)
    
    When β=1, this reduces to standard Swish.
    When β→∞, this approaches ReLU.
    When β=0, this becomes f(x) = x/2.
    """
    
    @staticmethod
    def forward(ctx, input, beta):
        """
        Forward pass with beta parameter.
        
        Args:
            ctx: Context object
            input: Input tensor
            beta: Scaling parameter for sigmoid
        """
        sigmoid_beta_x = torch.sigmoid(beta * input)
        output = input * sigmoid_beta_x
        
        ctx.save_for_backward(input, output, sigmoid_beta_x, beta)
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass for Swish-beta.
        
        Gradients:
            dy/dx = σ(βx) + βx*σ(βx)*(1 - σ(βx))
            dy/dβ = x^2 * σ(βx) * (1 - σ(βx))
        """
        input, output, sigmoid_beta_x, beta = ctx.saved_tensors
        
        # Gradient w.r.t. input
        grad_input = grad_output * (sigmoid_beta_x + beta * input * sigmoid_beta_x * (1 - sigmoid_beta_x))
        
        # Gradient w.r.t. beta
        grad_beta = grad_output * (input * input * sigmoid_beta_x * (1 - sigmoid_beta_x))
        grad_beta = grad_beta.sum()  # Reduce to scalar for beta parameter
        
        return grad_input, grad_beta


class SwishBeta(nn.Module):
    """
    Parametric Swish activation with learnable beta.
    
    Args:
        beta_init: Initial value for beta parameter (default: 1.0)
        learnable: Whether beta should be learnable (default: True)
    """
    
    def __init__(self, beta_init=1.0, learnable=True):
        super(SwishBeta, self).__init__()
        self.beta = nn.Parameter(torch.tensor(beta_init), requires_grad=learnable)
    
    def forward(self, input):
        return SwishBetaFunction.apply(input, self.beta)
    
    def __repr__(self):
        return f"SwishBeta(beta={self.beta.item():.4f})"


if __name__ == "__main__":
    # Quick test
    print("=" * 60)
    print("Testing Custom Swish Implementation")
    print("=" * 60)
    
    # Test basic functionality
    x = torch.randn(3, 4, requires_grad=True)
    print(f"\nInput shape: {x.shape}")
    print(f"Input:\n{x}\n")
    
    # Test forward pass
    y = swish(x)
    print(f"Output (Swish):\n{y}\n")
    
    # Test backward pass
    loss = y.sum()
    loss.backward()
    print(f"Gradients:\n{x.grad}\n")
    
    # Test module version
    swish_module = Swish()
    x2 = torch.randn(2, 3, requires_grad=True)
    y2 = swish_module(x2)
    print(f"Module output shape: {y2.shape}")
    
    # Test parametric version
    swish_beta = SwishBeta(beta_init=1.5)
    y3 = swish_beta(x2)
    print(f"SwishBeta output shape: {y3.shape}")
    print(f"Beta parameter: {swish_beta.beta.item():.4f}")
    
    print("\n" + "=" * 60)
    print("✓ All basic tests passed!")
    print("=" * 60)
