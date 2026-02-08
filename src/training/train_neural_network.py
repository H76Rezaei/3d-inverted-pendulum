#!/usr/bin/env python3
"""
Neural network controller training for 3D inverted pendulum.
Learns control policy from iLQR expert demonstrations using sin/cos angle encoding.

Input: 10D [x_c, x_c_dot, y_c, y_c_dot, sin(θ), cos(θ), θ_dot, sin(φ), cos(φ), φ_dot]
Output: 2D [Fx, Fy]

Usage:
    python train_nn_sincos.py --dataset training_data_80k_uniform_sincos.pkl --architecture 64 128 256 256 128 64
"""

import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import argparse


class NNController(nn.Module):
    """
    Neural network controller with sin/cos angle encoding.
    Architecture: LayerNorm + ReLU + adaptive dropout for regularization.
    """

    def __init__(self, input_dim=10, output_dim=2, hidden_layers=[8, 32, 64, 64, 32, 16], dropout=0.1):
        """
        Initialize neural network controller.

        Args:
            input_dim: Input dimension (10 for sin/cos encoded state)
            output_dim: Output dimension (2 for Fx, Fy)
            hidden_layers: List of hidden layer sizes
            dropout: Dropout probability
        """
        super(NNController, self).__init__()

        self.hidden_layers = hidden_layers
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())

            if i >= len(hidden_layers) // 2 and i < len(hidden_layers) - len(hidden_layers) // 4:
                layers.append(nn.Dropout(dropout * 1.5))
            else:
                layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier uniform initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input state tensor

        Returns:
            Predicted control outputs
        """
        return self.network(x)


def load_data(path):
    """
    Load training data from pickle file.

    Args:
        path: Path to pickle file containing training data

    Returns:
        Tuple of (X, Y) input and output numpy arrays
    """
    print(f"Loading: {path}")
    with open(path, 'rb') as f:
        data = pickle.load(f)

    X = np.array(data['nn_inputs'], dtype=np.float32)
    Y = np.array(data['controls'], dtype=np.float32)

    print(f"+ Loaded {len(X):,} samples")
    print(f"  Input shape: {X.shape} (10D sin/cos)")
    print(f"  Output shape: {Y.shape}")

    return X, Y


def prepare_data(X, Y, train_ratio=0.9, seed=42):
    """
    Shuffle, split, and normalize data.

    Args:
        X: Input data
        Y: Output data
        train_ratio: Fraction of data for training
        seed: Random seed for reproducibility

    Returns:
        Tuple of (X_train_norm, Y_train_norm, X_val_norm, Y_val_norm,
                 state_mean, state_std, control_mean, control_std)
    """
    np.random.seed(seed)
    indices = np.random.permutation(len(X))
    X, Y = X[indices], Y[indices]

    n_train = int(train_ratio * len(X))
    X_train, X_val = X[:n_train], X[n_train:]
    Y_train, Y_val = Y[:n_train], Y[n_train:]

    print(f"\nData split (seed={seed}):")
    print(f"  Train: {len(X_train):,}")
    print(f"  Val:   {len(X_val):,}")

    state_mean = X_train.mean(axis=0, keepdims=True)
    state_std = X_train.std(axis=0, keepdims=True)
    state_std[state_std < 1e-6] = 1.0

    X_train_norm = (X_train - state_mean) / state_std
    X_val_norm = (X_val - state_mean) / state_std

    control_mean = Y_train.mean(axis=0, keepdims=True)
    control_std = Y_train.std(axis=0, keepdims=True)
    control_std[control_std < 1e-6] = 1.0

    Y_train_norm = (Y_train - control_mean) / control_std
    Y_val_norm = (Y_val - control_mean) / control_std

    return (X_train_norm, Y_train_norm, X_val_norm, Y_val_norm,
            state_mean, state_std, control_mean, control_std)


def train_epoch(model, train_loader, optimizer, criterion, device):
    """
    Train model for one epoch.

    Args:
        model: Neural network model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on

    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0
    n_samples = 0

    for X_batch, Y_batch in train_loader:
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        Y_pred = model(X_batch)
        loss = criterion(Y_pred, Y_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * len(X_batch)
        n_samples += len(X_batch)

    return total_loss / n_samples


def validate(model, val_loader, criterion, device):
    """
    Validate model on validation set.

    Args:
        model: Neural network model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to validate on

    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0
    n_samples = 0

    with torch.no_grad():
        for X_batch, Y_batch in val_loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            Y_pred = model(X_batch)
            loss = criterion(Y_pred, Y_batch)

            total_loss += loss.item() * len(X_batch)
            n_samples += len(X_batch)

    return total_loss / n_samples


def r2_epoch(model, loader, device):
    """
    Compute R² score for multi-output regression.

    Args:
        model: Neural network model
        loader: Data loader
        device: Device to compute on

    Returns:
        R² score (coefficient of determination)
    """
    model.eval()
    ss_res = 0.0
    ss_tot = 0.0
    n_samples = 0
    y_sum = None

    with torch.no_grad():
        for _, Y_batch in loader:
            Y_batch = Y_batch.to(device)
            if y_sum is None:
                y_sum = torch.zeros_like(Y_batch[0])
            y_sum += Y_batch.sum(dim=0)
            n_samples += Y_batch.size(0)
        y_mean = y_sum / n_samples

        for X_batch, Y_batch in loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)
            Y_pred = model(X_batch)
            ss_res += ((Y_batch - Y_pred) ** 2).sum().item()
            ss_tot += ((Y_batch - y_mean) ** 2).sum().item()

    if ss_tot == 0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def train(model, train_loader, val_loader, device, epochs=100, lr=4e-4):
    """
    Train neural network controller.

    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to train on
        epochs: Maximum number of epochs
        lr: Initial learning rate

    Returns:
        Tuple of (model, train_losses, val_losses, best_val_loss, best_epoch,
                 learning_rates, train_r2s, val_r2s)
    """
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=25, verbose=True
    )
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    best_state = None
    best_epoch = 0
    patience = 25
    patience_counter = 0

    train_losses = []
    val_losses = []
    learning_rates = []
    train_r2s = []
    val_r2s = []

    print(f"\n{'='*80}")
    print("Training (sin/cos encoding)")
    print(f"{'='*80}")
    print(f"Architecture: 10->{'-'.join(map(str, model.hidden_layers))}->2")
    print(f"Optimizer: AdamW (lr={lr}, weight_decay=1e-5)")
    print(f"{'='*80}\n")

    print(f"{'Epoch':>6} | {'Train Loss':>12} | {'Val Loss':>12} | {'Time':>8} | {'Best':>6}")
    print("-" * 80)

    import time

    for epoch in range(1, epochs + 1):
        start = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)

        # Compute R² metrics
        train_r2 = r2_epoch(model, train_loader, device)
        val_r2 = r2_epoch(model, val_loader, device)

        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_r2s.append(train_r2)
        val_r2s.append(val_r2)
        current_lr = optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)

        elapsed = time.time() - start

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_state = model.state_dict()
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        print(f"{epoch:6d} | {train_loss:12.6f} | {val_loss:12.6f} | R2 {train_r2:6.3f}/{val_r2:6.3f} | {elapsed:6.2f}s | {'*' if is_best else '':>6}")

        if patience_counter >= patience:
            print(f"\n+ Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"\n{'='*80}")
    print(f"Best validation loss: {best_val_loss:.6f} (epoch {best_epoch})")
    print(f"{'='*80}\n")

    return model, train_losses, val_losses, best_val_loss, best_epoch, learning_rates, train_r2s, val_r2s


def print_training_statistics(train_losses, val_losses, learning_rates, best_epoch,
                            best_val_loss, n_params, args, n_train, n_val, train_r2s, val_r2s):
    """
    Print comprehensive training statistics.

    Args:
        train_losses: Training loss history
        val_losses: Validation loss history
        learning_rates: Learning rate history
        best_epoch: Epoch with best validation loss
        best_val_loss: Best validation loss achieved
        n_params: Total number of model parameters
        args: Command-line arguments
        n_train: Number of training samples
        n_val: Number of validation samples
        train_r2s: Training R² history
        val_r2s: Validation R² history
    """
    print(f"\n{'='*80}")
    print("TRAINING STATISTICS SUMMARY")
    print(f"{'='*80}\n")

    print("MODEL CONFIGURATION:")
    print(f"  Architecture: 10 -> {' -> '.join(map(str, args.architecture))} -> 2")
    print(f"  Total Parameters: {n_params:,}")
    print(f"  Dropout Rate: {args.dropout}")
    print(f"  Input Encoding: sin/cos (10D)")
    print(f"  Output: Control forces [Fx, Fy]\n")

    print("TRAINING CONFIGURATION:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Training Samples: {n_train:,}")
    print(f"  Validation Samples: {n_val:,}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Initial Learning Rate: {args.lr}")
    print(f"  Optimizer: AdamW (weight_decay=1e-5)")
    print(f"  Scheduler: ReduceLROnPlateau (factor=0.5, patience=25)")
    print(f"  Random Seed: {args.seed}\n")

    print("TRAINING RESULTS:")
    print(f"  Total Epochs: {len(train_losses)}")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Best Validation Loss: {best_val_loss:.6f}")
    print(f"  Final Training Loss: {train_losses[-1]:.6f}")
    print(f"  Final Validation Loss: {val_losses[-1]:.6f}")
    print(f"  Final Learning Rate: {learning_rates[-1]:.2e}")
    print(f"  Final R^2 Train/Val: {train_r2s[-1]:.3f} / {val_r2s[-1]:.3f}")

    initial_train_loss = train_losses[0]
    initial_val_loss = val_losses[0]
    train_improvement = ((initial_train_loss - train_losses[-1]) / initial_train_loss) * 100
    val_improvement = ((initial_val_loss - best_val_loss) / initial_val_loss) * 100

    print(f"  Training Loss Improvement: {train_improvement:.1f}%")
    print(f"  Validation Loss Improvement: {val_improvement:.1f}%\n")

    train_val_gap = val_losses[-1] - train_losses[-1]
    gap_percentage = (train_val_gap / train_losses[-1]) * 100
    print(f"GENERALIZATION:")
    print(f"  Train-Val Gap: {train_val_gap:.6f} ({gap_percentage:.1f}%)")
    if gap_percentage < 10:
        print(f"  Assessment: Excellent")
    elif gap_percentage < 20:
        print(f"  Assessment: Good")
    elif gap_percentage < 40:
        print(f"  Assessment: Moderate")
    else:
        print(f"  Assessment: Possible overfitting\n")

    print(f"\n{'='*80}\n")


def plot_training_curves(train_losses, val_losses, learning_rates, best_epoch, output_path, train_r2s, val_r2s):
    """
    Plot and save training curves (loss, learning rate, R²).

    Args:
        train_losses: Training loss history
        val_losses: Validation loss history
        learning_rates: Learning rate history
        best_epoch: Epoch with best validation loss
        output_path: Path to save plot
        train_r2s: Training R² history
        val_r2s: Validation R² history
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 14))

    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.axvline(x=best_epoch, color='g', linestyle='--', linewidth=1.5,
                label=f'Best Epoch ({best_epoch})')
    ax1.scatter([best_epoch], [val_losses[best_epoch-1]], color='g', s=100, zorder=5)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    textstr = f'Final Train Loss: {train_losses[-1]:.6f}\n'
    textstr += f'Best Val Loss: {val_losses[best_epoch-1]:.6f}\n'
    textstr += f'Total Epochs: {len(train_losses)}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.98, 0.97, textstr, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right', bbox=props)

    ax2.plot(epochs, learning_rates, 'g-', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Learning Rate', fontsize=12)
    ax2.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    for i in range(1, len(learning_rates)):
        if learning_rates[i] != learning_rates[i-1]:
            ax2.axvline(x=i+1, color='orange', linestyle=':', alpha=0.5)

    ax3.plot(epochs, train_r2s, 'b-', label='Train R^2', linewidth=2)
    ax3.plot(epochs, val_r2s, 'r-', label='Validation R^2', linewidth=2)
    ax3.axvline(x=best_epoch, color='g', linestyle='--', linewidth=1.5, label=f'Best Epoch ({best_epoch})')
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('R^2', fontsize=12)
    ax3.set_title('R^2 (Train vs Validation)', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Plotted: Training curves with {len(train_losses)} epochs (incl. R^2)")
    plt.close()


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train neural network controller for 3D inverted pendulum')
    parser.add_argument('--dataset', default='training_data_80k_uniform_sincos.pkl',
                       help='Path to training data pickle file')
    parser.add_argument('--epochs', type=int, default=150,
                       help='Maximum number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Initial learning rate')
    parser.add_argument('--architecture', nargs='+', type=int, default=[8, 32, 64, 64, 32, 16],
                        help='Hidden layer sizes, e.g., --architecture 64 128 256 256 128 64')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout probability')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for data split')
    parser.add_argument('--output', default='best_nn_controller.pth',
                       help='Output path for trained model')
    parser.add_argument('--activation', default='relu', choices=['relu', 'tanh', 'leaky_relu'],
                       help='Activation function (currently only relu is implemented)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to train on (cuda/cpu)')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"\nDevice: {device}\n")

    X, Y = load_data(args.dataset)

    (X_train, Y_train, X_val, Y_val,
     state_mean, state_std, control_mean, control_std) = prepare_data(X, Y, seed=args.seed)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(Y_train)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(Y_val)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                             shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                           shuffle=False, num_workers=2, pin_memory=True)

    model = NNController(input_dim=10, output_dim=2,
                        hidden_layers=args.architecture, dropout=args.dropout).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters\n")

    model, train_losses, val_losses, best_val_loss, best_epoch, learning_rates, train_r2s, val_r2s = train(
        model, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr
    )

    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': args.architecture,
        'dropout': args.dropout,
        'state_mean': state_mean,
        'state_std': state_std,
        'control_mean': control_mean,
        'control_std': control_std,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'learning_rates': learning_rates,
        'input_dim': 10,
        'encoding': 'sin_cos'
    }, args.output)

    print(f"+ Saved: {args.output}\n")

    print_training_statistics(train_losses, val_losses, learning_rates, best_epoch,
                            best_val_loss, n_params, args, len(X_train), len(X_val), train_r2s, val_r2s)

    plot_output = args.output.replace('.pth', '_training_curve.png')
    plot_training_curves(train_losses, val_losses, learning_rates, best_epoch, plot_output, train_r2s, val_r2s)
    print(f"+ Saved training curve: {plot_output}\n")


if __name__ == "__main__":
    main()
