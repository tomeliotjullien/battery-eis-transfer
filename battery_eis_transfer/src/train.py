"""
Training and evaluation utilities for battery EIS transfer learning.

This module provides training loops, evaluation functions, and utilities for:
- Source task: pretraining SourceCapacityModel on capacity prediction
- Target task: fine-tuning EVFineTuneModel on PCA coefficient prediction

Does not include dataset building; assumes PyTorch DataLoaders are provided.
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from battery_eis_transfer.src.models import SourceCapacityModel, EVFineTuneModel


# ============================================================================
# Reproducibility Utilities
# ============================================================================

def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across Python, NumPy, and PyTorch.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """
    Get device for computation (CUDA if available, else CPU).
    
    Returns:
        torch.device: Device to use for training
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def adjust_model_input_dimension(model: SourceCapacityModel, input_dim: int) -> None:
    """
    Adjust the first layer of a model to accept a different input dimension.
    
    Useful when using feature selection to reduce the number of input features
    from the default 38 to a subset.
    
    Args:
        model: SourceCapacityModel instance
        input_dim: New input dimension (e.g., 20 if selecting 20 features)
    
    Example:
        model = SourceCapacityModel()
        adjust_model_input_dimension(model, 20)  # Model now expects 20 features instead of 38
    """
    # Get the first linear layer in the encoder
    first_layer = model.encoder.encoder[0]
    
    if not isinstance(first_layer, nn.Linear):
        raise RuntimeError("First layer of encoder is not Linear. Cannot adjust input dimension.")
    
    if first_layer.in_features == input_dim:
        print(f"Model input dimension already {input_dim}. No adjustment needed.")
        return
    
    # Create new layer with correct input dimension
    old_weight = first_layer.weight.data
    old_bias = first_layer.bias.data
    
    new_layer = nn.Linear(input_dim, first_layer.out_features)
    
    # Initialize new layer
    nn.init.xavier_uniform_(new_layer.weight)
    with torch.no_grad():
        new_layer.bias.copy_(old_bias)
    
    # Replace layer
    model.encoder.encoder[0] = new_layer
    
    print(f"Adjusted model input dimension: {first_layer.in_features} -> {input_dim}")


# ============================================================================
# Metric Helpers
# ============================================================================

def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute common regression metrics: RMSE, MAE, R².
    
    Args:
        y_true: Ground truth values of shape (n_samples,)
        y_pred: Predicted values of shape (n_samples,)
    
    Returns:
        Dictionary with keys: 'rmse', 'mae', 'r2'
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2)
    }


# ============================================================================
# Checkpoint Helpers
# ============================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    checkpoint_path: str
) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model to save
        optimizer: Optimizer state to save
        epoch: Current epoch number
        best_val_loss: Best validation loss achieved
        checkpoint_path: Path to save checkpoint
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
    }
    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    checkpoint_path: str
) -> Tuple[int, float]:
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model to load state into
        optimizer: Optimizer to load state into
        checkpoint_path: Path to checkpoint file
    
    Returns:
        Tuple of (epoch, best_val_loss)
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint.get("epoch", 0)
    best_val_loss = checkpoint.get("best_val_loss", float("inf"))
    return epoch, best_val_loss


# ============================================================================
# Early Stopping
# ============================================================================

class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Tracks validation loss and stops training if no improvement for
    `patience` consecutive epochs (beyond `min_delta` threshold).
    """
    
    def __init__(self, patience: int = 20, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs with no improvement before stopping
            min_delta: Minimum change to qualify as an improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False
    
    def update(self, val_loss: float) -> bool:
        """
        Update early stopping status.
        
        Args:
            val_loss: Current validation loss
        
        Returns:
            True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
                return True
            return False


# ============================================================================
# Freeze/Unfreeze Helpers
# ============================================================================

def freeze_module(module: nn.Module) -> None:
    """
    Freeze all parameters in a module (disable gradient updates).
    
    Args:
        module: PyTorch module to freeze
    """
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_module(module: nn.Module) -> None:
    """
    Unfreeze all parameters in a module (enable gradient updates).
    
    Args:
        module: PyTorch module to unfreeze
    """
    for param in module.parameters():
        param.requires_grad = True


def print_model_trainable_params(model: nn.Module) -> None:
    """
    Print summary of trainable vs frozen parameters in the model.
    
    Args:
        model: PyTorch model to analyze
    """
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    
    print("\n" + "="*70)
    print("MODEL PARAMETER STATUS")
    print("="*70)
    
    for name, param in model.named_parameters():
        total = param.numel()
        total_params += total
        
        if param.requires_grad:
            trainable_params += total
            status = "✓ TRAINABLE"
        else:
            frozen_params += total
            status = "✗ FROZEN"
        
        print(f"{status:15} {name:40} {total:10,} params")
    
    print("-"*70)
    print(f"Total parameters:     {total_params:12,}")
    print(f"Trainable parameters: {trainable_params:12,} ({100*trainable_params/total_params:.1f}%)")
    print(f"Frozen parameters:    {frozen_params:12,} ({100*frozen_params/total_params:.1f}%)")
    print("="*70 + "\n")


def freeze_specific_layers(model: nn.Module, layer_patterns: list) -> None:
    """
    Freeze specific layers by name pattern.
    
    Args:
        model: PyTorch model
        layer_patterns: List of layer name patterns to freeze
                       Can include partial names or indices
    
    Examples:
        # Freeze entire encoder
        freeze_specific_layers(model, ["encoder.encoder"])
        
        # Freeze first linear layer (38 -> 256)
        freeze_specific_layers(model, ["encoder.encoder.0"])
        
        # Freeze first two linear layers
        freeze_specific_layers(model, ["encoder.encoder.0", "encoder.encoder.4"])
        
        # Freeze capacity head
        freeze_specific_layers(model, ["capacity_head"])
        
        # Freeze encoder but train first layer
        freeze_specific_layers(model, ["encoder.encoder.4", "encoder.encoder.8", "encoder.encoder.12"])
    """
    if not layer_patterns:
        return
    
    print(f"\nFreezing layer patterns: {layer_patterns}")
    for name, param in model.named_parameters():
        for pattern in layer_patterns:
            if pattern in name:
                param.requires_grad = False
                break


def list_model_layers(model: nn.Module) -> None:
    """
    Print all layers in the model with their parameter counts.
    
    Useful for deciding which layers to freeze.
    
    Args:
        model: PyTorch model
    """
    print("\n" + "="*70)
    print("AVAILABLE LAYERS IN MODEL")
    print("="*70)
    
    current_module = ""
    for name, param in model.named_parameters():
        module = ".".join(name.split(".")[:-1])
        if module != current_module:
            print(f"\n{module}:")
            current_module = module
        
        print(f"  {name:50} {param.numel():10,} params")
    
    print("\n" + "="*70)
    print("GUIDE TO FREEZING LAYERS:")
    print("="*70)
    print("Encoder structure (sequential indices):")
    print("  encoder.encoder.0   = Linear(38 -> 256)    - First layer")
    print("  encoder.encoder.4   = Linear(256 -> 128)   - Second layer")
    print("  encoder.encoder.8   = Linear(128 -> 64)    - Third layer")
    print("  encoder.encoder.12  = Linear(64 -> 32)     - Fourth layer (bottleneck)")
    print("\nCapacity head structure:")
    print("  capacity_head.head.0 = Linear(32 -> 16)")
    print("  capacity_head.head.2 = Linear(16 -> 1)")
    print("\nExample configurations:")
    print("  FREEZE_LAYERS = ['encoder.encoder']        # Freeze entire encoder")
    print("  FREEZE_LAYERS = ['encoder.encoder.0']      # Freeze only first layer")
    print("  FREEZE_LAYERS = ['encoder.encoder.0', 'encoder.encoder.4']  # Freeze first 2 layers")
    print("  FREEZE_LAYERS = ['capacity_head']          # Freeze head, train encoder")
    print("  FREEZE_LAYERS = []                         # Train all layers")
    print("="*70 + "\n")


def unfreeze_all_layers(model: nn.Module) -> None:
    """
    Unfreeze all parameters in the model.
    
    Args:
        model: PyTorch model
    """
    for param in model.parameters():
        param.requires_grad = True
    print("All layers unfrozen")


# ============================================================================
# Source Training Functions
# ============================================================================

def train_one_epoch_source(
    model: SourceCapacityModel,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """
    Train the source capacity model for one epoch.
    
    Args:
        model: SourceCapacityModel instance
        train_loader: PyTorch DataLoader for training
        optimizer: Optimizer to use
        device: Device to train on
    
    Returns:
        Tuple of (average loss, metrics dict with 'rmse', 'mae', 'r2')
    """
    model.train()
    criterion = nn.MSELoss()
    
    total_loss = 0.0
    all_y_true = []
    all_y_pred = []
    
    for batch_idx, batch in enumerate(train_loader):
        x, y = batch
        x = x.to(device)
        y = y.to(device).float()
        
        # Handle y shape: could be (batch_size,) or (batch_size, 1)
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        optimizer.zero_grad()
        
        # Forward pass
        y_pred = model(x)
        loss = criterion(y_pred, y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        all_y_true.append(y.detach().cpu().numpy())
        all_y_pred.append(y_pred.detach().cpu().numpy())
    
    avg_loss = total_loss / len(train_loader)
    
    # Compute metrics
    y_true_all = np.concatenate(all_y_true, axis=0).flatten()
    y_pred_all = np.concatenate(all_y_pred, axis=0).flatten()
    metrics = compute_regression_metrics(y_true_all, y_pred_all)
    
    return avg_loss, metrics


def evaluate_source(
    model: SourceCapacityModel,
    val_loader: DataLoader,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate the source capacity model on validation set.
    
    Args:
        model: SourceCapacityModel instance
        val_loader: PyTorch DataLoader for validation
        device: Device to evaluate on
    
    Returns:
        Tuple of (average loss, metrics dict with 'rmse', 'mae', 'r2')
    """
    model.eval()
    criterion = nn.MSELoss()
    
    total_loss = 0.0
    all_y_true = []
    all_y_pred = []
    
    with torch.no_grad():
        for batch in val_loader:
            x, y = batch
            x = x.to(device)
            y = y.to(device).float()
            
            # Handle y shape
            if y.dim() == 1:
                y = y.unsqueeze(1)
            
            # Forward pass
            y_pred = model(x)
            loss = criterion(y_pred, y)
            
            total_loss += loss.item()
            all_y_true.append(y.cpu().numpy())
            all_y_pred.append(y_pred.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    
    # Compute metrics
    y_true_all = np.concatenate(all_y_true, axis=0).flatten()
    y_pred_all = np.concatenate(all_y_pred, axis=0).flatten()
    metrics = compute_regression_metrics(y_true_all, y_pred_all)
    
    return avg_loss, metrics


def fit_source_model(
    model: SourceCapacityModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    checkpoint_dir: str = "checkpoints/source",
    patience: int = 20,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Full training loop for source capacity model.
    
    Args:
        model: SourceCapacityModel instance
        train_loader: PyTorch DataLoader for training
        val_loader: PyTorch DataLoader for validation
        num_epochs: Number of epochs to train
        lr: Learning rate
        weight_decay: L2 regularization coefficient
        checkpoint_dir: Directory to save checkpoints
        patience: Early stopping patience
        device: Device to train on (defaults to CUDA if available)
    
    Returns:
        Dictionary with training history and metadata
    """
    if device is None:
        device = get_device()
    
    model.to(device)
    
    # Create checkpoint directory
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Initialize early stopping
    early_stop = EarlyStopping(patience=patience, min_delta=1e-5)
    
    # History tracking
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_rmse": [],
        "val_rmse": [],
        "train_mae": [],
        "val_mae": [],
        "train_r2": [],
        "val_r2": [],
    }
    
    best_val_loss = float("inf")
    best_epoch = -1
    best_checkpoint = os.path.join(checkpoint_dir, "best_model.pt")
    last_checkpoint = os.path.join(checkpoint_dir, "last_model.pt")
    
    for epoch in range(num_epochs):
        # Train
        train_loss, train_metrics = train_one_epoch_source(
            model, train_loader, optimizer, device
        )
        
        # Validate
        val_loss, val_metrics = evaluate_source(model, val_loader, device)
        
        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_rmse"].append(train_metrics["rmse"])
        history["val_rmse"].append(val_metrics["rmse"])
        history["train_mae"].append(train_metrics["mae"])
        history["val_mae"].append(val_metrics["mae"])
        history["train_r2"].append(train_metrics["r2"])
        history["val_r2"].append(val_metrics["r2"])
        
        # Save last checkpoint
        save_checkpoint(model, optimizer, epoch, best_val_loss, last_checkpoint)
        
        # Early stopping check and best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(model, optimizer, epoch, best_val_loss, best_checkpoint)
        
        if early_stop.update(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f} | "
                f"Val RMSE: {val_metrics['rmse']:.4f}, Val R²: {val_metrics['r2']:.4f}"
            )
    
    # Load best model
    load_checkpoint(model, optimizer, best_checkpoint)
    
    history["best_val_loss"] = best_val_loss
    history["best_epoch"] = best_epoch
    history["checkpoint_dir"] = checkpoint_dir
    
    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})")
    
    return history


# ============================================================================
# EV Fine-tuning Functions
# ============================================================================

def train_one_epoch_ev(
    model: EVFineTuneModel,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_pca: float = 1.0,
    lambda_capacity: float = 0.2,
) -> Tuple[float, Dict[str, float]]:
    """
    Train the EV fine-tuning model for one epoch.
    
    Supports both PCA-only and multi-task (PCA + auxiliary capacity) modes.
    
    Args:
        model: EVFineTuneModel instance
        train_loader: PyTorch DataLoader for training
        optimizer: Optimizer to use
        device: Device to train on
        lambda_pca: Loss weight for PCA coefficients
        lambda_capacity: Loss weight for auxiliary capacity (if used)
    
    Returns:
        Tuple of (total loss, loss dict with PCA loss and optional capacity loss)
    """
    model.train()
    criterion = nn.MSELoss()
    
    total_loss = 0.0
    total_pca_loss = 0.0
    total_cap_loss = 0.0
    num_batches = 0
    
    for batch in train_loader:
        # Unpack batch
        if len(batch) == 2:
            # PCA-only mode
            x, y_pca = batch
            y_cap = None
        else:
            # Multi-task mode
            x, y_pca, y_cap = batch
        
        x = x.to(device)
        y_pca = y_pca.to(device).float()
        if y_cap is not None:
            y_cap = y_cap.to(device).float()
            if y_cap.dim() == 1:
                y_cap = y_cap.unsqueeze(1)
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(x)
        
        # Compute loss
        if model.use_aux_capacity_head:
            # Multi-task mode
            y_pred_pca = output["pca_coeffs"]
            y_pred_cap = output["capacity"]
            
            loss_pca = criterion(y_pred_pca, y_pca)
            loss_cap = criterion(y_pred_cap, y_cap)
            loss = lambda_pca * loss_pca + lambda_capacity * loss_cap
            
            total_pca_loss += loss_pca.item()
            total_cap_loss += loss_cap.item()
        else:
            # PCA-only mode
            y_pred_pca = output
            loss = criterion(y_pred_pca, y_pca)
            total_pca_loss += loss.item()
        
        total_loss += loss.item()
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_pca_loss = total_pca_loss / num_batches
    
    loss_dict = {"total_loss": avg_loss, "pca_loss": avg_pca_loss}
    
    if model.use_aux_capacity_head:
        avg_cap_loss = total_cap_loss / num_batches
        loss_dict["capacity_loss"] = avg_cap_loss
    
    return avg_loss, loss_dict


def evaluate_ev(
    model: EVFineTuneModel,
    val_loader: DataLoader,
    device: torch.device,
    lambda_pca: float = 1.0,
    lambda_capacity: float = 0.2,
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate the EV fine-tuning model on validation set.
    
    Supports both PCA-only and multi-task (PCA + auxiliary capacity) modes.
    
    Args:
        model: EVFineTuneModel instance
        val_loader: PyTorch DataLoader for validation
        device: Device to evaluate on
        lambda_pca: Loss weight for PCA coefficients
        lambda_capacity: Loss weight for auxiliary capacity (if used)
    
    Returns:
        Tuple of (total loss, metrics dict)
    """
    model.eval()
    criterion = nn.MSELoss()
    
    total_loss = 0.0
    total_pca_loss = 0.0
    total_cap_loss = 0.0
    num_batches = 0
    
    all_y_pca_true = []
    all_y_pca_pred = []
    all_y_cap_true = []
    all_y_cap_pred = []
    
    with torch.no_grad():
        for batch in val_loader:
            # Unpack batch
            if len(batch) == 2:
                x, y_pca = batch
                y_cap = None
            else:
                x, y_pca, y_cap = batch
            
            x = x.to(device)
            y_pca = y_pca.to(device).float()
            if y_cap is not None:
                y_cap = y_cap.to(device).float()
                if y_cap.dim() == 1:
                    y_cap = y_cap.unsqueeze(1)
            
            # Forward pass
            output = model(x)
            
            # Compute loss
            if model.use_aux_capacity_head:
                y_pred_pca = output["pca_coeffs"]
                y_pred_cap = output["capacity"]
                
                loss_pca = criterion(y_pred_pca, y_pca)
                loss_cap = criterion(y_pred_cap, y_cap)
                loss = lambda_pca * loss_pca + lambda_capacity * loss_cap
                
                total_pca_loss += loss_pca.item()
                total_cap_loss += loss_cap.item()
                
                all_y_cap_true.append(y_cap.cpu().numpy())
                all_y_cap_pred.append(y_pred_cap.cpu().numpy())
            else:
                y_pred_pca = output
                loss = criterion(y_pred_pca, y_pca)
                total_pca_loss += loss.item()
            
            total_loss += loss.item()
            all_y_pca_true.append(y_pca.cpu().numpy())
            all_y_pca_pred.append(y_pred_pca.cpu().numpy())
            
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    
    # Compute PCA metrics
    y_pca_true = np.concatenate(all_y_pca_true, axis=0)
    y_pca_pred = np.concatenate(all_y_pca_pred, axis=0)
    
    # Compute metrics for each PCA component and overall
    num_components = y_pca_true.shape[1]
    pca_rmse_per_component = []
    pca_mae_per_component = []
    
    for i in range(num_components):
        metrics = compute_regression_metrics(y_pca_true[:, i], y_pca_pred[:, i])
        pca_rmse_per_component.append(metrics["rmse"])
        pca_mae_per_component.append(metrics["mae"])
    
    # Overall PCA metrics (mean across components)
    metrics_dict = {
        "total_loss": avg_loss,
        "pca_loss": total_pca_loss / num_batches,
        "pca_rmse_mean": float(np.mean(pca_rmse_per_component)),
        "pca_mae_mean": float(np.mean(pca_mae_per_component)),
    }
    
    # Capacity metrics if present
    if model.use_aux_capacity_head:
        y_cap_true = np.concatenate(all_y_cap_true, axis=0).flatten()
        y_cap_pred = np.concatenate(all_y_cap_pred, axis=0).flatten()
        cap_metrics = compute_regression_metrics(y_cap_true, y_cap_pred)
        
        metrics_dict["capacity_loss"] = total_cap_loss / num_batches
        metrics_dict["capacity_rmse"] = cap_metrics["rmse"]
        metrics_dict["capacity_mae"] = cap_metrics["mae"]
        metrics_dict["capacity_r2"] = cap_metrics["r2"]
    
    return avg_loss, metrics_dict


def fit_ev_model(
    model: EVFineTuneModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_pca: float = 1.0,
    lambda_capacity: float = 0.2,
    checkpoint_dir: str = "checkpoints/ev",
    patience: int = 20,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Full training loop for EV fine-tuning model.
    
    Supports both PCA-only and multi-task (PCA + auxiliary capacity) modes.
    
    Args:
        model: EVFineTuneModel instance
        train_loader: PyTorch DataLoader for training
        val_loader: PyTorch DataLoader for validation
        num_epochs: Number of epochs to train
        lr: Learning rate
        weight_decay: L2 regularization coefficient
        lambda_pca: Loss weight for PCA coefficients
        lambda_capacity: Loss weight for auxiliary capacity
        checkpoint_dir: Directory to save checkpoints
        patience: Early stopping patience
        device: Device to train on (defaults to CUDA if available)
    
    Returns:
        Dictionary with training history and metadata
    """
    if device is None:
        device = get_device()
    
    model.to(device)
    
    # Create checkpoint directory
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Initialize early stopping
    early_stop = EarlyStopping(patience=patience, min_delta=1e-5)
    
    # History tracking
    history = {
        "train_total_loss": [],
        "val_total_loss": [],
        "train_pca_loss": [],
        "val_pca_loss": [],
    }
    
    if model.use_aux_capacity_head:
        history["train_capacity_loss"] = []
        history["val_capacity_loss"] = []
    
    best_val_loss = float("inf")
    best_checkpoint = os.path.join(checkpoint_dir, "best_model.pt")
    last_checkpoint = os.path.join(checkpoint_dir, "last_model.pt")
    
    for epoch in range(num_epochs):
        # Train
        train_loss, train_loss_dict = train_one_epoch_ev(
            model,
            train_loader,
            optimizer,
            device,
            lambda_pca=lambda_pca,
            lambda_capacity=lambda_capacity,
        )
        
        # Validate
        val_loss, val_metrics = evaluate_ev(
            model,
            val_loader,
            device,
            lambda_pca=lambda_pca,
            lambda_capacity=lambda_capacity,
        )
        
        # Record history
        history["train_total_loss"].append(train_loss_dict["total_loss"])
        history["val_total_loss"].append(val_metrics["total_loss"])
        history["train_pca_loss"].append(train_loss_dict["pca_loss"])
        history["val_pca_loss"].append(val_metrics["pca_loss"])
        
        if model.use_aux_capacity_head:
            history["train_capacity_loss"].append(train_loss_dict["capacity_loss"])
            history["val_capacity_loss"].append(val_metrics["capacity_loss"])
        
        # Save last checkpoint
        save_checkpoint(model, optimizer, epoch, best_val_loss, last_checkpoint)
        
        # Early stopping check and best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, best_val_loss, best_checkpoint)
        
        if early_stop.update(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f} | "
                f"Val PCA RMSE: {val_metrics['pca_rmse_mean']:.4f}"
            )
    
    # Load best model
    load_checkpoint(model, optimizer, best_checkpoint)
    
    history["best_val_loss"] = best_val_loss
    history["checkpoint_dir"] = checkpoint_dir
    
    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")
    
    return history


# ============================================================================
# EV SOH Scalar Fine-tuning Functions
# ============================================================================

def train_one_epoch_ev_soh(
    model: SourceCapacityModel,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """
    Train the EV SOH scalar fine-tuning model for one epoch.
    
    Args:
        model: SourceCapacityModel instance (reused for EV SOH task)
        train_loader: PyTorch DataLoader for training
        optimizer: Optimizer to use
        device: Device to train on
    
    Returns:
        Tuple of (average loss, metrics dict with 'rmse', 'mae', 'r2')
    """
    model.train()
    criterion = nn.MSELoss()
    
    total_loss = 0.0
    all_y_true = []
    all_y_pred = []
    
    for batch_idx, batch in enumerate(train_loader):
        x, y = batch
        x = x.to(device)
        y = y.to(device).float()
        
        # Handle y shape: could be (batch_size,) or (batch_size, 1)
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        optimizer.zero_grad()
        
        # Forward pass
        y_pred = model(x)
        loss = criterion(y_pred, y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        all_y_true.append(y.detach().cpu().numpy())
        all_y_pred.append(y_pred.detach().cpu().numpy())
    
    avg_loss = total_loss / len(train_loader)
    
    # Compute metrics
    y_true_all = np.concatenate(all_y_true, axis=0).flatten()
    y_pred_all = np.concatenate(all_y_pred, axis=0).flatten()
    metrics = compute_regression_metrics(y_true_all, y_pred_all)
    
    return avg_loss, metrics


def evaluate_ev_soh(
    model: SourceCapacityModel,
    val_loader: DataLoader,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate the EV SOH scalar fine-tuning model on validation set.
    
    Args:
        model: SourceCapacityModel instance (reused for EV SOH task)
        val_loader: PyTorch DataLoader for validation
        device: Device to evaluate on
    
    Returns:
        Tuple of (average loss, metrics dict with 'rmse', 'mae', 'r2')
    """
    model.eval()
    criterion = nn.MSELoss()
    
    total_loss = 0.0
    all_y_true = []
    all_y_pred = []
    
    with torch.no_grad():
        for batch in val_loader:
            x, y = batch
            x = x.to(device)
            y = y.to(device).float()
            
            # Handle y shape
            if y.dim() == 1:
                y = y.unsqueeze(1)
            
            # Forward pass
            y_pred = model(x)
            loss = criterion(y_pred, y)
            
            total_loss += loss.item()
            all_y_true.append(y.cpu().numpy())
            all_y_pred.append(y_pred.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    
    # Compute metrics
    y_true_all = np.concatenate(all_y_true, axis=0).flatten()
    y_pred_all = np.concatenate(all_y_pred, axis=0).flatten()
    metrics = compute_regression_metrics(y_true_all, y_pred_all)
    
    return avg_loss, metrics


def fit_ev_soh_model(
    model: SourceCapacityModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    checkpoint_dir: str = "checkpoints/ev_soh",
    patience: int = 15,
    freeze_encoder: bool = True,
    unfreeze_epoch: Optional[int] = None,
    unfreeze_lr: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Full training loop for EV SOH scalar fine-tuning.
    
    Supports optional encoder freezing at the start, with optional unfreezing
    at a later epoch with a different learning rate.
    
    Args:
        model: SourceCapacityModel instance
        train_loader: PyTorch DataLoader for training
        val_loader: PyTorch DataLoader for validation
        num_epochs: Number of epochs to train
        lr: Learning rate
        weight_decay: L2 regularization coefficient
        checkpoint_dir: Directory to save checkpoints
        patience: Early stopping patience
        freeze_encoder: Whether to freeze encoder initially (default: True)
        unfreeze_epoch: Epoch at which to unfreeze encoder (optional)
        unfreeze_lr: Learning rate after unfreezing (optional)
        device: Device to train on (defaults to CUDA if available)
    
    Returns:
        Dictionary with training history and metadata
    """
    if device is None:
        device = get_device()
    
    model.to(device)
    
    # Freeze encoder if requested
    if freeze_encoder and hasattr(model, "encoder"):
        freeze_module(model.encoder)
        print("Encoder frozen during initial fine-tuning")
    
    # Create checkpoint directory
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Initialize early stopping
    early_stop = EarlyStopping(patience=patience, min_delta=1e-5)
    
    # History tracking
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_rmse": [],
        "val_rmse": [],
        "train_mae": [],
        "val_mae": [],
        "train_r2": [],
        "val_r2": [],
    }
    
    best_val_loss = float("inf")
    best_epoch = -1
    best_checkpoint = os.path.join(checkpoint_dir, "best_model.pt")
    last_checkpoint = os.path.join(checkpoint_dir, "last_model.pt")
    
    for epoch in range(num_epochs):
        # Unfreeze encoder at specified epoch
        if (
            unfreeze_epoch is not None
            and epoch == unfreeze_epoch
            and freeze_encoder
        ):
            unfreeze_module(model.encoder)
            print(f"\nEncoder unfrozen at epoch {epoch}")
            
            # Update learning rate if specified
            if unfreeze_lr is not None:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = unfreeze_lr
                print(f"Learning rate changed to {unfreeze_lr}")
        
        # Train
        train_loss, train_metrics = train_one_epoch_ev_soh(
            model, train_loader, optimizer, device
        )
        
        # Validate
        val_loss, val_metrics = evaluate_ev_soh(model, val_loader, device)
        
        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_rmse"].append(train_metrics["rmse"])
        history["val_rmse"].append(val_metrics["rmse"])
        history["train_mae"].append(train_metrics["mae"])
        history["val_mae"].append(val_metrics["mae"])
        history["train_r2"].append(train_metrics["r2"])
        history["val_r2"].append(val_metrics["r2"])
        
        # Save last checkpoint
        save_checkpoint(model, optimizer, epoch, best_val_loss, last_checkpoint)
        
        # Early stopping check and best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(model, optimizer, epoch, best_val_loss, best_checkpoint)
        
        if early_stop.update(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f} | "
                f"Val RMSE: {val_metrics['rmse']:.4f}, Val R²: {val_metrics['r2']:.4f}"
            )
    
    # Load best model
    load_checkpoint(model, optimizer, best_checkpoint)
    
    history["best_val_loss"] = best_val_loss
    history["best_epoch"] = best_epoch
    history["checkpoint_dir"] = checkpoint_dir
    
    print(f"\nFine-tuning complete. Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})")
    
    return history


def test_ev_soh_model(
    model: SourceCapacityModel,
    test_loader: DataLoader,
    target_scaler: Optional[any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Test the EV SOH fine-tuned model and return predictions.
    
    Args:
        model: Trained SourceCapacityModel instance
        test_loader: PyTorch DataLoader for test set
        target_scaler: Optional fitted target scaler for inverse transform
        device: Device to evaluate on
    
    Returns:
        Dictionary with metrics and predictions
    """
    if device is None:
        device = get_device()
    
    model.eval()
    model.to(device)
    
    all_y_true = []
    all_y_pred = []
    
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x = x.to(device)
            y = y.to(device).float()
            
            # Handle y shape
            if y.dim() == 1:
                y = y.unsqueeze(1)
            
            # Forward pass
            y_pred = model(x)
            
            all_y_true.append(y.cpu().numpy())
            all_y_pred.append(y_pred.cpu().numpy())
    
    # Flatten predictions
    y_true = np.concatenate(all_y_true, axis=0).flatten()
    y_pred = np.concatenate(all_y_pred, axis=0).flatten()
    
    # Inverse transform if scaler provided
    if target_scaler is not None:
        y_true = target_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
        y_pred = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
    
    # Compute metrics
    metrics = compute_regression_metrics(y_true, y_pred)
    
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": metrics,
    }


# ============================================================================
# Plotting Helpers
# ============================================================================

def plot_training_history(
    history: Dict[str, Any],
    title: str = "Training History",
    save_path: Optional[str] = None
) -> None:
    """
    Plot training and validation curves.
    
    Args:
        history: Dictionary returned from fit_source_model or fit_ev_model
        title: Title for the plot
        save_path: Optional path to save the figure
    """
    num_plots = 1
    if "val_pca_loss" in history:
        # EV model
        num_plots = 2 if "val_capacity_loss" not in history else 3
    elif "val_rmse" in history:
        # Source model (has loss, rmse, r2)
        num_plots = 3
    
    fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 4))
    if num_plots == 1:
        axes = [axes]
    
    # Plot total loss
    if "train_loss" in history:
        # Source model
        axes[0].plot(history["train_loss"], label="Train Loss", marker="o", markersize=3)
        axes[0].plot(history["val_loss"], label="Val Loss", marker="s", markersize=3)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss (MSE)")
        axes[0].set_title("Total Loss")
        axes[0].set_yscale("log")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    else:
        # EV model
        axes[0].plot(history["train_total_loss"], label="Train Loss", marker="o", markersize=3)
        axes[0].plot(history["val_total_loss"], label="Val Loss", marker="s", markersize=3)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Total Loss")
        axes[0].set_yscale("log")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    # Plot RMSE or PCA loss if EV model
    if "val_rmse" in history:
        # Source model
        axes[1].plot(history["train_rmse"], label="Train RMSE", marker="o", markersize=3)
        axes[1].plot(history["val_rmse"], label="Val RMSE", marker="s", markersize=3)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("RMSE")
        axes[1].set_title("RMSE")
        axes[1].set_yscale("log")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    elif "val_pca_loss" in history:
        # EV model - PCA loss
        axes[1].plot(history["train_pca_loss"], label="Train PCA Loss", marker="o", markersize=3)
        axes[1].plot(history["val_pca_loss"], label="Val PCA Loss", marker="s", markersize=3)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("PCA Loss")
        axes[1].set_title("PCA Loss")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    # Plot R² or capacity loss if present
    if "val_r2" in history:
        # Source model
        axes[2].plot(history["train_r2"], label="Train R²", marker="o", markersize=3)
        axes[2].plot(history["val_r2"], label="Val R²", marker="s", markersize=3)
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("R²")
        axes[2].set_title("R² Score")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    elif "val_capacity_loss" in history:
        # EV model with auxiliary head
        axes[2].plot(
            history["train_capacity_loss"], label="Train Capacity Loss", marker="o", markersize=3
        )
        axes[2].plot(
            history["val_capacity_loss"], label="Val Capacity Loss", marker="s", markersize=3
        )
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Capacity Loss")
        axes[2].set_title("Auxiliary Capacity Loss")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Parity Plot",
    save_path: Optional[str] = None,
    metrics: Optional[Dict[str, float]] = None
) -> None:
    """
    Plot predicted vs true values for regression task.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        title: Plot title
        save_path: Optional path to save figure
        metrics: Optional dict with 'rmse', 'mae', 'r2' to display on plot
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, s=50, edgecolors="k", linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    margin = (max_val - min_val) * 0.1
    lims = [min_val - margin, max_val + margin]
    ax.plot(lims, lims, "r--", lw=2, label="Perfect Prediction")
    
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True Values", fontsize=12)
    ax.set_ylabel("Predicted Values", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Add metrics to plot if provided
    if metrics is not None:
        text_str = (
            f"RMSE: {metrics['rmse']:.4f}\n"
            f"MAE: {metrics['mae']:.4f}\n"
            f"R²: {metrics['r2']:.4f}"
        )
        ax.text(
            0.05, 0.95, text_str,
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8)
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Parity plot saved to {save_path}")
    
    plt.show()
