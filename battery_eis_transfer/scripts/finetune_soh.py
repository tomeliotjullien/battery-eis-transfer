"""
EV SOH scalar fine-tuning script.

Transfer learning workflow:
1. Load processed EV SOH dataset
2. Split by cell_id into train/val/test (deterministic)
3. Create dataloaders with feature scaling
4. Initialize model from pretrained source checkpoint
5. Optionally freeze encoder for initial fine-tuning
6. Train scalar regression head on EV SOH
7. Optionally unfreeze encoder and continue training
8. Evaluate on test set and save results
"""

import json
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.optim as optim

from battery_eis_transfer.src.data_utils import (
    load_table,
    make_ev_soh_dataloaders,
    split_by_cell_ids,
    get_unique_cell_ids,
    summarize_dataframe,
)
from battery_eis_transfer.src.models import SourceCapacityModel
from battery_eis_transfer.src.train import (
    set_seed,
    get_device,
    fit_ev_soh_model,
    test_ev_soh_model,
    plot_training_history,
    load_checkpoint,
    print_model_trainable_params,
    freeze_specific_layers,
    list_model_layers,
    adjust_model_input_dimension,
)


# ============================================================================
# Configuration
# ============================================================================

# Data
PROCESSED_EV_DATA = Path(__file__).parent.parent / "data" / "finetune_data_soh_clean.csv"

# Output directory for EV SOH fine-tuning results
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "ev_soh_finetune"

# Pretrained source checkpoint path
SOURCE_OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "source_pretrain"
SOURCE_CHECKPOINT_DIR = SOURCE_OUTPUT_DIR / "checkpoints"
PRETRAINED_CHECKPOINT = SOURCE_CHECKPOINT_DIR / "best_model.pt"

# Training config
NUM_EPOCHS = 500
BATCH_SIZE = 32
NUM_WORKERS = 0
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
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
#   ["encoder.encoder.0", "encoder.encoder.4"] = Freeze first 2 layers
#   ["capacity_head"] = Freeze head, train encoder
FREEZE_LAYERS = ["encoder.encoder"]  # Change this to experiment with different configs

# Feature selection
# FEATURE_INDICES: Optional list of feature indices to use (0-37)
# By default (None), uses all 38 EIS features
# Use select_eis_features.py script to identify good feature subsets
# Examples:
#   None = Use all 38 features
#   [0, 1, 2, 3, 4] = Use only first 5 features (z_re_01 to z_re_05)
#   See selected_features.json from feature selection analysis for recommended indices
FEATURE_INDICES = None  # Set to a list to use only selected features

# Data split
TRAIN_CELLS = None  # Will be set automatically below
VAL_CELLS = None
TEST_CELLS = None
SPLIT_RATIO = (0.6, 0.2, 0.2)  # train, val, test fraction of cells

# Reproducibility
RANDOM_SEED = 42

# Feature scaling
SCALE_FEATURES = True
SCALE_TARGET = False  # Keep target unscaled for interpretability


# ============================================================================
# Helper Functions
# ============================================================================

def split_cells_deterministic(
    cell_ids: List[str],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """
    Deterministically split cell IDs into train/val/test.
    
    Args:
        cell_ids: List of unique cell IDs
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_cells, val_cells, test_cells)
    """
    rng = np.random.RandomState(seed)
    cell_ids_shuffled = cell_ids.copy()
    rng.shuffle(cell_ids_shuffled)
    
    n_cells = len(cell_ids)
    n_train = int(n_cells * train_ratio)
    n_val = int(n_cells * val_ratio)
    
    train_cells = cell_ids_shuffled[:n_train]
    val_cells = cell_ids_shuffled[n_train:n_train + n_val]
    test_cells = cell_ids_shuffled[n_train + n_val:]
    
    print(f"\nCell ID split (seed={seed}):")
    print(f"  Train cells ({len(train_cells)}): {sorted(train_cells)}")
    print(f"  Val cells ({len(val_cells)}): {sorted(val_cells)}")
    print(f"  Test cells ({len(test_cells)}): {sorted(test_cells)}")
    
    return train_cells, val_cells, test_cells


# ============================================================================
# Main Workflow
# ============================================================================

def main():
    """Main fine-tuning workflow."""
    
    print("\n" + "="*70)
    print("EV SOH Scalar Fine-tuning")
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
    print("Step 1: Load EV SOH Dataset")
    print(f"{'='*70}")
    
    print(f"\nLoading from: {PROCESSED_EV_DATA}")
    df = load_table(PROCESSED_EV_DATA)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    summarize_dataframe(df, "Full EV SOH Dataset")
    
    # ========================================================================
    # Step 2: Split by cell ID
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 2: Split by Cell ID")
    print(f"{'='*70}")
    
    unique_cells = get_unique_cell_ids(df)
    train_cells, val_cells, test_cells = split_cells_deterministic(
        unique_cells,
        train_ratio=SPLIT_RATIO[0],
        val_ratio=SPLIT_RATIO[1],
        seed=RANDOM_SEED
    )
    
    train_df, val_df, test_df = split_by_cell_ids(
        df, train_cells, val_cells, test_cells
    )
    
    print(f"\nSplit summary:")
    print(f"  Train: {len(train_df):4d} rows from {len(train_cells)} cells")
    print(f"  Val:   {len(val_df):4d} rows from {len(val_cells)} cells")
    print(f"  Test:  {len(test_df):4d} rows from {len(test_cells)} cells")
    
    # ========================================================================
    # Step 3: Create dataloaders
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 3: Create DataLoaders")
    print(f"{'='*70}")
    
    train_loader, val_loader, test_loader, scalers = make_ev_soh_dataloaders(
        train_df, val_df, test_df,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        scale_features=SCALE_FEATURES,
        scale_target=SCALE_TARGET,
        feature_indices=FEATURE_INDICES
    )
    
    print(f"\nDataLoader summary:")
    print(f"  Train batches: {len(train_loader)} (size={BATCH_SIZE})")
    print(f"  Val batches:   {len(val_loader)} (size={BATCH_SIZE})")
    print(f"  Test batches:  {len(test_loader)} (size={BATCH_SIZE})")
    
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
    
    model = SourceCapacityModel()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    
    if Path(PRETRAINED_CHECKPOINT).exists():
        print(f"\nLoading pretrained checkpoint from: {PRETRAINED_CHECKPOINT}")
        epoch, best_val_loss = load_checkpoint(model, optimizer, PRETRAINED_CHECKPOINT)
        print(f"  Loaded checkpoint from epoch {epoch} (best_val_loss={best_val_loss:.4f})")
    else:
        print(f"\nWarning: Pretrained checkpoint not found at {PRETRAINED_CHECKPOINT}")
        print("  Training from scratch")
    
    # Print model architecture
    print(f"\nModel architecture: SourceCapacityModel")
    if FEATURE_INDICES is None:
        print(f"  Input: 38 EIS features")
    else:
        print(f"  Input: {len(FEATURE_INDICES)} EIS features (selected from 38)")
    print(f"  Output: scalar SOH target")
    
    # Adjust model input dimension if feature selection is used
    if FEATURE_INDICES is not None:
        adjust_model_input_dimension(model, len(FEATURE_INDICES))
    
    # Show all available layers
    list_model_layers(model)
    
    # Apply layer freezing configuration
    freeze_specific_layers(model, FREEZE_LAYERS)
    
    # Show which layers will be trained
    print_model_trainable_params(model)
    
    # ========================================================================
    # Step 5: Fine-tune on EV SOH
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Fine-tune on EV SOH")
    print(f"{'='*70}")
    
    print(f"\nTraining config:")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Weight decay: {WEIGHT_DECAY}")
    print(f"  Frozen layers: {FREEZE_LAYERS if FREEZE_LAYERS else 'None (train all layers)'}")
    print(f"  Early stopping: {'Enabled' if USE_EARLY_STOPPING else 'Disabled'}")
    if USE_EARLY_STOPPING:
        print(f"  Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    
    checkpoint_dir = str(output_dir / "checkpoints")
    # Set patience: if early stopping disabled, use very high number to train all epochs
    patience = EARLY_STOPPING_PATIENCE if USE_EARLY_STOPPING else NUM_EPOCHS + 100
    
    history = fit_ev_soh_model(
        model,
        train_loader,
        val_loader,
        num_epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        checkpoint_dir=checkpoint_dir,
        patience=patience,
        freeze_encoder=False,  # We already froze specific layers above
        unfreeze_epoch=None,  # No automatic unfreezing
        unfreeze_lr=None,
        device=device
    )
    
    # Save training history
    history_path = output_dir / "training_history.json"
    history_to_save = {
        k: v for k, v in history.items()
        if isinstance(v, (int, float, str))
    }
    with open(history_path, "w") as f:
        json.dump(history_to_save, f, indent=2)
    print(f"\nTraining history saved to: {history_path}")
    
    # ========================================================================
    # Step 6: Evaluate on test set
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 6: Evaluate on Test Set")
    print(f"{'='*70}")
    
    test_result = test_ev_soh_model(
        model,
        test_loader,
        target_scaler=scalers.get("target_scaler"),
        device=device
    )
    
    y_true = test_result["y_true"]
    y_pred = test_result["y_pred"]
    metrics = test_result["metrics"]
    
    print(f"\nTest metrics:")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAE:  {metrics['mae']:.4f}")
    print(f"  R²:   {metrics['r2']:.4f}")
    
    # ========================================================================
    # Step 7: Save results
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 7: Save Results")
    print(f"{'='*70}")
    
    # Save best model
    best_checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
    final_model_path = output_dir / "best_model.pt"
    if best_checkpoint_path.exists():
        import shutil
        shutil.copy(best_checkpoint_path, final_model_path)
        print(f"  Model saved to: {final_model_path}")
    
    # Save test predictions
    predictions_df = pd.DataFrame({
        "soh_true": y_true,
        "soh_pred": y_pred,
        "residual": y_true - y_pred,
    })
    predictions_path = output_dir / "test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"  Test predictions saved to: {predictions_path}")
    
    # Save metrics
    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Test metrics saved to: {metrics_path}")
    
    # ========================================================================
    # Step 8: Create plots
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 8: Create Plots")
    print(f"{'='*70}")
    
    # Training history plot
    history_plot_path = output_dir / "training_history.png"
    plot_training_history(
        history,
        title="EV SOH Fine-tuning Training History",
        save_path=str(history_plot_path)
    )
    
    # Parity plot with percentage error
    print(f"\n  Creating parity plot with percentage error...")
    parity_plot_path = output_dir / "parity_plot.png"
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ---- LEFT: Parity Plot ----
    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.6, s=20, edgecolors='k', linewidth=0.5)
    
    # Diagonal line (perfect prediction)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    
    # Labels and formatting
    ax.set_xlabel("True SOH", fontsize=12)
    ax.set_ylabel("Predicted SOH", fontsize=12)
    ax.set_title("Parity Plot: Predicted vs True SOH", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    
    # Add metrics text
    metrics_text = f"RMSE: {metrics['rmse']:.4f}\nMAE: {metrics['mae']:.4f}\nR²: {metrics['r2']:.4f}"
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # ---- RIGHT: Percentage Error ----
    ax = axes[1]
    percentage_error = 100 * np.abs(y_true - y_pred) / np.abs(y_true)
    ax.scatter(y_true, percentage_error, alpha=0.6, s=20, edgecolors='k', linewidth=0.5)
    
    # Add average error line
    mean_percent_error = np.mean(percentage_error)
    ax.axhline(y=mean_percent_error, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_percent_error:.2f}%')
    
    # Labels and formatting
    ax.set_xlabel("True SOH", fontsize=12)
    ax.set_ylabel("Absolute Percentage Error (%)", fontsize=12)
    ax.set_title("Prediction Error (%) vs True SOH", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Add error stats text
    error_text = f"Mean Error: {mean_percent_error:.2f}%\nMedian Error: {np.median(percentage_error):.2f}%\nStd Dev: {np.std(percentage_error):.2f}%"
    ax.text(0.05, 0.95, error_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(parity_plot_path, dpi=150, bbox_inches='tight')
    print(f"  Parity plot saved to: {parity_plot_path}")
    plt.close()
    
    print(f"\n  Training history plot saved to: {history_plot_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}")
    print("Fine-tuning Complete")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"\nFinal test metrics:")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAE:  {metrics['mae']:.4f}")
    print(f"  R²:   {metrics['r2']:.4f}")
    print(f"\nBest validation loss: {history['best_val_loss']:.4f} (epoch {history['best_epoch']})")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
