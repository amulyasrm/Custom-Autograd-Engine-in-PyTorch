"""
Training Script with Custom Swish Activation

This script demonstrates integrating the custom Swish activation function
into a neural network for MNIST digit classification.

Features:
- Custom Swish activation integrated into CNN
- Training with proper logging and checkpointing
- Validation and testing with metrics
- Visualization of training progress
- Comparison with ReLU baseline
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime

# Import custom Swish
from custom_swish import Swish, swish


# ============================================================================
# Model Definitions
# ============================================================================

class SwishCNN(nn.Module):
    """
    Convolutional Neural Network using custom Swish activation.
    
    Architecture:
        - Conv2d(1, 32, 3) -> Swish -> MaxPool2d
        - Conv2d(32, 64, 3) -> Swish -> MaxPool2d
        - Conv2d(64, 128, 3) -> Swish -> AdaptiveAvgPool2d
        - Linear(128, 256) -> Swish -> Dropout
        - Linear(256, 10)
    """
    
    def __init__(self, dropout_rate=0.5):
        super(SwishCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)
        
        # Activation and regularization
        self.swish = Swish()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        # Conv block 1
        x = self.conv1(x)
        x = self.swish(x)
        x = self.pool(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = self.swish(x)
        x = self.pool(x)
        
        # Conv block 3
        x = self.conv3(x)
        x = self.swish(x)
        x = self.adaptive_pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC block
        x = self.fc1(x)
        x = self.swish(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class ReLUCNN(nn.Module):
    """
    Baseline CNN using ReLU activation for comparison.
    Same architecture as SwishCNN but with ReLU instead of Swish.
    """
    
    def __init__(self, dropout_rate=0.5):
        super(ReLUCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        
        x = self.relu(self.conv3(x))
        x = self.adaptive_pool(x)
        
        x = x.view(x.size(0), -1)
        
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


# ============================================================================
# Training and Evaluation Functions
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/len(pbar):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(val_loader, desc='Validation'):
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    val_loss = running_loss / len(val_loader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc


def test_model(model, test_loader, device):
    """Test the model and return detailed metrics."""
    model.eval()
    
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = 100. * np.mean(all_preds == all_targets)
    
    # Per-class accuracy
    per_class_acc = {}
    for i in range(10):
        mask = all_targets == i
        if mask.sum() > 0:
            per_class_acc[i] = 100. * np.mean(all_preds[mask] == all_targets[mask])
    
    return {
        'accuracy': accuracy,
        'per_class_accuracy': per_class_acc,
        'predictions': all_preds,
        'targets': all_targets,
        'probabilities': all_probs
    }


# ============================================================================
# Training Pipeline
# ============================================================================

def train_model(model_type='swish', epochs=10, batch_size=128, lr=0.001, save_dir='checkpoints'):
    """
    Complete training pipeline.
    
    Args:
        model_type: 'swish' or 'relu'
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        save_dir: Directory to save checkpoints and logs
    """
    # Setup
    device = torch.device('mps' if torch.backends.mps.is_available() else 
                         'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_save_path = os.path.join(save_dir, f'{model_type}_{timestamp}')
    os.makedirs(model_save_path, exist_ok=True)
    
    # Data loading
    print("\nLoading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Split train into train and validation
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_dataset)}")
    
    # Model
    print(f"\nInitializing {model_type.upper()} model...")
    if model_type == 'swish':
        model = SwishCNN().to(device)
    else:
        model = ReLUCNN().to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    best_val_acc = 0.0
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting training for {epochs} epochs")
    print(f"{'='*70}\n")
    
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"  LR: {current_lr:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss
            }, os.path.join(model_save_path, 'best_model.pth'))
            print(f"  ✓ Best model saved (Val Acc: {val_acc:.2f}%)")
        
        print()
    
    # Test final model
    print(f"\n{'='*70}")
    print("Testing final model...")
    print(f"{'='*70}\n")
    
    test_results = test_model(model, test_loader, device)
    print(f"Test Accuracy: {test_results['accuracy']:.2f}%")
    print(f"\nPer-class accuracy:")
    for digit, acc in test_results['per_class_accuracy'].items():
        print(f"  Digit {digit}: {acc:.2f}%")
    
    # Load and test best model
    print(f"\n{'='*70}")
    print("Testing best model...")
    print(f"{'='*70}\n")
    
    checkpoint = torch.load(os.path.join(model_save_path, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    best_test_results = test_model(model, test_loader, device)
    print(f"Best Model Test Accuracy: {best_test_results['accuracy']:.2f}%")
    print(f"(from epoch {checkpoint['epoch']} with val acc {checkpoint['val_acc']:.2f}%)")
    
    # Save training history
    with open(os.path.join(model_save_path, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training curves
    plot_training_curves(history, model_save_path, model_type)
    
    # Save test results
    np.savez(os.path.join(model_save_path, 'test_results.npz'),
             predictions=best_test_results['predictions'],
             targets=best_test_results['targets'],
             probabilities=best_test_results['probabilities'])
    
    print(f"\n✓ All results saved to: {model_save_path}")
    
    return model, history, best_test_results


def plot_training_curves(history, save_dir, model_name):
    """Plot and save training curves."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{model_name.upper()} - Loss Curves', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title(f'{model_name.upper()} - Accuracy Curves', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[2].plot(epochs, history['lr'], 'g-', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Learning Rate', fontsize=12)
    axes[2].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Custom Swish Activation - MNIST Training Demo")
    print("=" * 70)
    
    # Train Swish model
    print("\n[1/2] Training model with custom Swish activation...")
    swish_model, swish_history, swish_results = train_model(
        model_type='swish',
        epochs=10,
        batch_size=128,
        lr=0.001
    )
    
    # Train ReLU baseline
    print("\n[2/2] Training baseline model with ReLU activation...")
    relu_model, relu_history, relu_results = train_model(
        model_type='relu',
        epochs=10,
        batch_size=128,
        lr=0.001
    )
    
    # Compare results
    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    print(f"\nSwish Model:")
    print(f"  Test Accuracy: {swish_results['accuracy']:.2f}%")
    print(f"  Best Val Acc: {max(swish_history['val_acc']):.2f}%")
    
    print(f"\nReLU Model:")
    print(f"  Test Accuracy: {relu_results['accuracy']:.2f}%")
    print(f"  Best Val Acc: {max(relu_history['val_acc']):.2f}%")
    
    improvement = swish_results['accuracy'] - relu_results['accuracy']
    print(f"\nSwish vs ReLU: {improvement:+.2f}% difference")
    
    if improvement > 0:
        print("✓ Swish activation performed better!")
    elif improvement < 0:
        print("⚠ ReLU performed better in this run")
    else:
        print("= Both activations performed equally")
    
    print("\n" + "=" * 70)
    print("✓ Training complete! Check the 'checkpoints' directory for results.")
    print("=" * 70)
