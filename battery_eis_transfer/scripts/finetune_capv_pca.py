"""
Capacity(V) PCA Coefficients fine-tuning script.

Transfer learning workflow:
1. Load PCA coefficients dataset (pre-split into train/val/test)
2. Use split column to separate train/val/test splits
3. Create dataloaders with EIS features as input, first 5 PCs as targets
4. Initialize model from pretrained source checkpoint
5. Adapt output head from 1 to 5 dimensions (5 PCs)
6. Optionally freeze encoder for initial fine-tuning
7. Train multi-output regression head on Capacity(V) PCA coefficients
8. Optionally unfreeze encoder and continue training
9. Evaluate on test set and save results
"""

import json
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.colors import LinearSegmentedColormap


# ============================================================================
# STANFORD COLOR PALETTE
# ============================================================================

STANFORD_COLORS = {
    # Primary Colors
    "cardinal_red": "#8C1515",
    "cardinal_red_light": "#B83A4B",
    "cardinal_red_dark": "#820000",
    
    "black": "#2E2D29",
    "cool_grey": "#53565A",
    
    # Secondary Colors
    "palo_alto": "#175E54",
    "palo_alto_light": "#2D716F",
    "palo_alto_dark": "#014240",
    
    "palo_verde": "#279989",
    "palo_verde_light": "#59B3A9",
    "palo_verde_dark": "#017E7C",
    
    "sky": "#4298B5",
    "sky_light": "#67AFD2",
    "sky_dark": "#016895",
    
    "lagunita": "#007C92",
    "lagunita_light": "#009AB4",
    "lagunita_dark": "#006B81",
    
    "poppy": "#E98300",
    "poppy_light": "#F9A44A",
    "poppy_dark": "#D1660F",
    
    "spirited": "#E04F39",
    "spirited_light": "#F4795B",
    "spirited_dark": "#C74632",
    
    "illuminating": "#FEDD5C",
    "illuminating_light": "#FFE781",
    "illuminating_dark": "#FEC51D",
}

# Configure matplotlib defaults
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = STANFORD_COLORS['cool_grey']
plt.rcParams['axes.labelcolor'] = STANFORD_COLORS['black']
plt.rcParams['text.color'] = STANFORD_COLORS['black']
plt.rcParams['xtick.color'] = STANFORD_COLORS['black']
plt.rcParams['ytick.color'] = STANFORD_COLORS['black']

from battery_eis_transfer.src.data_utils import (
    load_table,
    get_unique_cell_ids,
    summarize_dataframe,
)
from battery_eis_transfer.src.models import EISEncoder, PCACoefficientHead
from battery_eis_transfer.src.train import (
    set_seed,
    get_device,
    print_model_trainable_params,
    freeze_specific_layers,
    list_model_layers,
)


# ============================================================================
# Configuration
# ============================================================================

# Data paths
PROCESSED_PCA_COEFFS = Path(__file__).parent.parent / "data" / "processed" / "ev_capv_pca_coeffs.csv"
SPLIT_MAPPING = Path(__file__).parent.parent / "data" / "processed" / "capv_split_mapping.json"

# Output directory for PCA fine-tuning results
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "capv_pca_finetune"

# Pretrained source checkpoint path
SOURCE_OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "source_pretrain"
SOURCE_CHECKPOINT_DIR = SOURCE_OUTPUT_DIR / "checkpoints"
PRETRAINED_CHECKPOINT = SOURCE_CHECKPOINT_DIR / "best_model.pt"

# PCA configuration
NUM_PC_TARGETS = 3  # Predict first 5 PCs
PC_COLUMNS = [f"pc_{i+1}" for i in range(NUM_PC_TARGETS)]  # ['pc_1', 'pc_2', 'pc_3', 'pc_4', 'pc_5']

# Training config
NUM_EPOCHS = 5000
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 5e-7
WEIGHT_DECAY = 1e-8
USE_EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 15

# Transfer learning strategy
# FREEZE_LAYERS: List of layer name patterns to freeze
#
# Available layers (see list_model_layers output):
#   encoder.encoder.0   = Linear layer 1 (38 -> 256)
#   encoder.encoder.4   = Linear layer 2 (256 -> 128)
#   encoder.encoder.8   = Linear layer 3 (128 -> 64)
#   encoder.encoder.12  = Linear layer 4 (64 -> 32) - bottleneck
#   capacity_head.head.0 = Linear (32 -> 16)
#   capacity_head.head.2 = Linear (16 -> 1)
#
# Examples:
#   [] = Train all layers
#   ["encoder.encoder"] = Freeze entire encoder
#   ["encoder.encoder.0"] = Freeze only first layer
FREEZE_LAYERS = []  # Freeze encoder, train PCA head

# Feature selection
# FEATURE_INDICES: Optional list of feature indices to use (0-37)
# By default (None), uses all 38 EIS features
FEATURE_INDICES = None

# Reproducibility
RANDOM_SEED = 42

# Feature scaling
SCALE_FEATURES = True
SCALE_TARGET = False  # Scale PC targets for better learning


# ============================================================================
# Custom Dataset and DataLoader
# ============================================================================

class PCACoefficientsDataset(torch.utils.data.Dataset):
    """Dataset for PCA coefficient prediction."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        target_columns: List[str],
        feature_scaler=None,
        target_scaler=None,
    ):
        """
        Args:
            df: DataFrame with features and targets
            feature_columns: Column names for input features
            target_columns: Column names for output targets
            feature_scaler: Optional scaler for features
            target_scaler: Optional scaler for targets
        """
        self.X = df[feature_columns].values.astype(np.float32)
        self.y = df[target_columns].values.astype(np.float32)
        
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        
        # Scale if scalers provided
        if feature_scaler is not None:
            self.X = feature_scaler.transform(self.X)
        if target_scaler is not None:
            self.y = target_scaler.transform(self.y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


def create_pca_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    target_columns: List[str],
    batch_size: int = 32,
    num_workers: int = 0,
    scale_features: bool = True,
    scale_target: bool = True,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, dict]:
    """Create dataloaders with optional feature/target scaling."""
    
    from sklearn.preprocessing import StandardScaler
    
    # Create scalers
    feature_scaler = None
    target_scaler = None
    
    if scale_features:
        feature_scaler = StandardScaler()
        feature_scaler.fit(train_df[feature_columns].values)
    
    if scale_target:
        target_scaler = StandardScaler()
        target_scaler.fit(train_df[target_columns].values)
    
    # Create datasets
    train_dataset = PCACoefficientsDataset(
        train_df, feature_columns, target_columns,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    val_dataset = PCACoefficientsDataset(
        val_df, feature_columns, target_columns,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    test_dataset = PCACoefficientsDataset(
        test_df, feature_columns, target_columns,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    scalers = {
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler
    }
    
    return train_loader, val_loader, test_loader, scalers


# ============================================================================
# Custom Model for Multi-Output PCA Prediction
# ============================================================================

class PCAPredictionModel(nn.Module):
    """Model for predicting multiple PCA coefficients using EIS encoder."""
    
    def __init__(self, num_features: int = 38, num_pc_outputs: int = 5):
        """
        Args:
            num_features: Number of input EIS features
            num_pc_outputs: Number of PC coefficients to predict
        """
        super().__init__()
        
        # Use proper EISEncoder from models.py
        self.encoder = EISEncoder(
            input_dim=num_features,
            hidden_dim1=256,
            hidden_dim2=128,
            hidden_dim3=64,
            latent_dim=32,
            dropout=0.1
        )
        
        # Use PCACoefficientHead from models.py
        self.pca_head = PCACoefficientHead(
            num_pca_components=num_pc_outputs,
            latent_dim=32,
            hidden_dim=16
        )
    
    def forward(self, x):
        """Forward pass."""
        encoded = self.encoder(x)
        pca_coeffs = self.pca_head(encoded)
        return pca_coeffs
    
    def load_encoder_from_checkpoint(self, checkpoint_path: str):
        """Load encoder weights from pretrained source model."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        # Load encoder weights from source SourceCapacityModel
        if "model_state_dict" in checkpoint:
            source_state = checkpoint["model_state_dict"]
            
            # Extract encoder weights (source model has encoder.encoder.*)
            encoder_weights = {}
            for k, v in source_state.items():
                if k.startswith("encoder.encoder."):
                    new_k = k.replace("encoder.encoder.", "")
                    encoder_weights[new_k] = v
            
            if encoder_weights:
                self.encoder.encoder.load_state_dict(encoder_weights)
                print(f"  ✓ Loaded {len(encoder_weights)} encoder weights from checkpoint")
            else:
                print(f"  ⚠ No encoder weights found in checkpoint")


# ============================================================================
# Training and Evaluation Functions
# ============================================================================

def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        # Forward pass
        y_pred = model(batch_x)
        
        # Compute loss (MSE)
        loss = nn.MSELoss()(y_pred, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)


def validate(model, val_loader, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            y_pred = model(batch_x)
            loss = nn.MSELoss()(y_pred, batch_y)
            
            total_loss += loss.item()
    
    return total_loss / len(val_loader)


def test_model(model, test_loader, target_scaler, device):
    """Test the model and compute metrics."""
    model.eval()
    y_true_list = []
    y_pred_list = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.cpu().numpy()
            
            y_pred = model(batch_x).cpu().numpy()
            
            y_true_list.append(batch_y)
            y_pred_list.append(y_pred)
    
    y_true = np.vstack(y_true_list)
    y_pred = np.vstack(y_pred_list)
    
    # Inverse scale if scaler provided
    if target_scaler is not None:
        y_true = target_scaler.inverse_transform(y_true)
        y_pred = target_scaler.inverse_transform(y_pred)
    
    # Compute metrics
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # Compute R² for each PC
    r2_scores = []
    for i in range(y_true.shape[1]):
        ss_res = np.sum((y_true[:, i] - y_pred[:, i]) ** 2)
        ss_tot = np.sum((y_true[:, i] - np.mean(y_true[:, i])) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        r2_scores.append(r2)
    
    metrics = {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2_mean": float(np.mean(r2_scores)),
        "r2_per_pc": [float(r2) for r2 in r2_scores],
    }
    
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": metrics
    }


# ============================================================================
# Main Workflow
# ============================================================================

def main():
    """Main fine-tuning workflow."""
    
    print("\n" + "="*70)
    print("Capacity(V) PCA Coefficients Fine-tuning")
    print("="*70)
    
    # Set reproducibility
    set_seed(RANDOM_SEED)
    device = get_device()
    print(f"\nDevice: {device}")
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # ========================================================================
    # Step 1: Load and explore data
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 1: Load PCA Coefficients Dataset")
    print(f"{'='*70}")
    
    print(f"\nLoading from: {PROCESSED_PCA_COEFFS}")
    df = load_table(PROCESSED_PCA_COEFFS)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Check that required columns exist
    required_cols = ["split"] + PC_COLUMNS
    eis_cols = [col for col in df.columns if col.startswith("z_re_") or col.startswith("z_im_")]
    print(f"\nDataset structure:")
    print(f"  EIS feature columns: {len(eis_cols)} (z_re_*, z_im_*)")
    print(f"  PCA target columns: {len(PC_COLUMNS)} ({', '.join(PC_COLUMNS)})")
    print(f"  Split column: {df['split'].value_counts().to_dict()}")
    
    # ========================================================================
    # Step 2: Split by split column
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 2: Separate Train/Val/Test Splits")
    print(f"{'='*70}")
    
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    
    print(f"\nSplit summary:")
    print(f"  Train: {len(train_df):4d} rows")
    print(f"  Val:   {len(val_df):4d} rows")
    print(f"  Test:  {len(test_df):4d} rows")
    
    # ========================================================================
    # Step 3: Create dataloaders
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 3: Create DataLoaders")
    print(f"{'='*70}")
    
    if FEATURE_INDICES is not None:
        eis_cols_to_use = [eis_cols[i] for i in FEATURE_INDICES]
    else:
        eis_cols_to_use = eis_cols
    
    train_loader, val_loader, test_loader, scalers = create_pca_dataloaders(
        train_df, val_df, test_df,
        feature_columns=eis_cols_to_use,
        target_columns=PC_COLUMNS,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        scale_features=SCALE_FEATURES,
        scale_target=SCALE_TARGET,
    )
    
    print(f"\nDataLoader summary:")
    print(f"  Train batches: {len(train_loader)} (size={BATCH_SIZE})")
    print(f"  Val batches:   {len(val_loader)} (size={BATCH_SIZE})")
    print(f"  Test batches:  {len(test_loader)} (size={BATCH_SIZE})")
    print(f"  Feature scaling: {SCALE_FEATURES}")
    print(f"  Target (PC) scaling: {SCALE_TARGET}")
    
    # Save scalers for later use
    scalers_path = output_dir / "scalers.pkl"
    joblib.dump(scalers, scalers_path)
    print(f"  Scalers saved to: {scalers_path}")
    
    # ========================================================================
    # Step 4: Initialize model from pretrained checkpoint
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 4: Initialize Model from Pretrained Checkpoint")
    print(f"{'='*70}")
    
    num_input_features = len(eis_cols_to_use)
    model = PCAPredictionModel(
        num_features=num_input_features,
        num_pc_outputs=NUM_PC_TARGETS
    )
    
    # Load pretrained encoder weights
    if Path(PRETRAINED_CHECKPOINT).exists():
        print(f"\nLoading pretrained encoder from: {PRETRAINED_CHECKPOINT}")
        model.load_encoder_from_checkpoint(str(PRETRAINED_CHECKPOINT))
    else:
        print(f"\nWarning: Pretrained checkpoint not found at {PRETRAINED_CHECKPOINT}")
        print("  Training from scratch")
    
    # Print model architecture
    print(f"\nModel architecture: PCAPredictionModel")
    print(f"  Input: {num_input_features} EIS features")
    print(f"  Output: {NUM_PC_TARGETS} PCA coefficients (pc_1 to pc_{NUM_PC_TARGETS})")
    
    # Show all available layers
    list_model_layers(model)
    
    # Apply layer freezing configuration
    freeze_specific_layers(model, FREEZE_LAYERS)
    
    # Show which layers will be trained
    print_model_trainable_params(model)
    
    # ========================================================================
    # Step 5: Fine-tune on PCA coefficients
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Fine-tune on Capacity(V) PCA Coefficients")
    print(f"{'='*70}")
    
    print(f"\nTraining config:")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Weight decay: {WEIGHT_DECAY}")
    print(f"  Frozen layers: {FREEZE_LAYERS if FREEZE_LAYERS else 'None (train all layers)'}")
    print(f"  Early stopping: {'Enabled' if USE_EARLY_STOPPING else 'Disabled'}")
    if USE_EARLY_STOPPING:
        print(f"  Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    model.to(device)
    
    # Training loop
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
    }
    
    print(f"\nTraining...")
    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d}/{NUM_EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            checkpoint_path = output_dir / "checkpoints"
            checkpoint_path.mkdir(parents=True, exist_ok=True)
            best_model_path = checkpoint_path / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
            }, best_model_path)
        else:
            patience_counter += 1
        
        # Early stopping
        if USE_EARLY_STOPPING and patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1} (patience exceeded)")
            break
    
    history["best_val_loss"] = float(best_val_loss)
    history["best_epoch"] = best_epoch
    
    print(f"\n  ✓ Training complete")
    print(f"    Best validation loss: {best_val_loss:.6f} (epoch {best_epoch+1})")
    
    # ========================================================================
    # Step 6: Evaluate on test set
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 6: Evaluate on Test Set")
    print(f"{'='*70}")
    
    # Load best model
    best_checkpoint_path = output_dir / "checkpoints" / "best_model.pt"
    if best_checkpoint_path.exists():
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    test_result = test_model(
        model,
        test_loader,
        target_scaler=scalers.get("target_scaler"),
        device=device
    )
    
    y_true = test_result["y_true"]
    y_pred = test_result["y_pred"]
    metrics = test_result["metrics"]
    
    print(f"\nTest metrics:")
    print(f"  Overall RMSE: {metrics['rmse']:.6f}")
    print(f"  Overall MAE:  {metrics['mae']:.6f}")
    print(f"  Mean R²:      {metrics['r2_mean']:.4f}")
    print(f"\n  Per-PC Performance:")
    for i, (r2, pc_col) in enumerate(zip(metrics["r2_per_pc"], PC_COLUMNS)):
        print(f"    {pc_col}: R² = {r2:.4f}")
    
    # ========================================================================
    # Step 7: Save results
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 7: Save Results")
    print(f"{'='*70}")
    
    # Copy best model to main output
    final_model_path = output_dir / "best_model.pt"
    if best_checkpoint_path.exists():
        import shutil
        shutil.copy(best_checkpoint_path, final_model_path)
        print(f"  Model saved to: {final_model_path}")
    
    # Save test predictions
    predictions_data = {
        f"pc_{i+1}_true": y_true[:, i]
        for i in range(NUM_PC_TARGETS)
    }
    predictions_data.update({
        f"pc_{i+1}_pred": y_pred[:, i]
        for i in range(NUM_PC_TARGETS)
    })
    predictions_data.update({
        f"pc_{i+1}_residual": y_true[:, i] - y_pred[:, i]
        for i in range(NUM_PC_TARGETS)
    })
    
    predictions_df = pd.DataFrame(predictions_data)
    predictions_path = output_dir / "test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"  Test predictions saved to: {predictions_path}")
    
    # Save metrics
    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Test metrics saved to: {metrics_path}")
    
    # Save training history
    history_path = output_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Training history saved to: {history_path}")
    
    # ========================================================================
    # Step 8: Create plots
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 8: Create Plots")
    print(f"{'='*70}")
    
    # Training history plot
    history_plot_path = output_dir / "training_history.png"
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor('white')
    
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], "o-", label="Train Loss", markersize=4,
           linewidth=2.5, color=STANFORD_COLORS['palo_verde'],
           markerfacecolor=STANFORD_COLORS['palo_verde_light'],
           markeredgecolor=STANFORD_COLORS['palo_verde_dark'], markeredgewidth=1.5)
    ax.plot(epochs, history["val_loss"], "s-", label="Val Loss", markersize=4,
           linewidth=2.5, color=STANFORD_COLORS['cardinal_red'],
           markerfacecolor=STANFORD_COLORS['cardinal_red_light'],
           markeredgecolor=STANFORD_COLORS['cardinal_red_dark'], markeredgewidth=1.5)
    
    # Add early stopping line if early stopping was used
    if len(history["train_loss"]) > (best_epoch + 1):
        ax.axvline(x=best_epoch + 1, color=STANFORD_COLORS['spirited'], linestyle='--',
                  linewidth=2.5, alpha=0.7, label='Best epoch')
        ax.plot(best_epoch + 1, history["val_loss"][best_epoch], 'D', markersize=10,
               color=STANFORD_COLORS['spirited'], markeredgecolor=STANFORD_COLORS['black'],
               markeredgewidth=2, zorder=5)
    
    ax.set_xlabel("Epoch", fontsize=13, fontweight='bold')
    ax.set_ylabel("Loss (MSE)", fontsize=13, fontweight='bold')
    ax.set_title("Training History: PCA Coefficient Prediction (Capacity(V))", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    ax.legend(fontsize=12, loc='upper right', framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])
    
    plt.tight_layout()
    plt.savefig(history_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training history plot saved to: {history_plot_path}")
    
    # Parity plots for each PC
    parity_plot_path = output_dir / "parity_plots.png"
    fig, axes = plt.subplots(1, NUM_PC_TARGETS, figsize=(6*NUM_PC_TARGETS, 5))
    fig.patch.set_facecolor('white')
    
    if NUM_PC_TARGETS == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.7, s=60, edgecolors=STANFORD_COLORS['black'],
                  linewidth=1.5, color=STANFORD_COLORS['spirited'])
        
        # Diagonal line (perfect prediction)
        min_val = min(y_true[:, i].min(), y_pred[:, i].min())
        max_val = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], color=STANFORD_COLORS['cardinal_red_dark'],
               linestyle='--', linewidth=2.5, label='Perfect prediction')
        
        ax.set_xlabel(f"True {PC_COLUMNS[i]}", fontsize=12, fontweight='bold')
        ax.set_ylabel(f"Predicted {PC_COLUMNS[i]}", fontsize=12, fontweight='bold')
        ax.set_title(f"{PC_COLUMNS[i]}\nR² = {metrics['r2_per_pc'][i]:.4f}", fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.set_facecolor('#FAFAFA')
        ax.legend(fontsize=11, framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])
    
    plt.tight_layout()
    plt.savefig(parity_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Parity plots saved to: {parity_plot_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}")
    print("Fine-tuning Complete")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"\nFinal test metrics:")
    print(f"  Overall RMSE: {metrics['rmse']:.6f}")
    print(f"  Overall MAE:  {metrics['mae']:.6f}")
    print(f"  Mean R²:      {metrics['r2_mean']:.4f}")
    print(f"\nBest validation loss: {history['best_val_loss']:.6f} (epoch {history['best_epoch']+1})")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
