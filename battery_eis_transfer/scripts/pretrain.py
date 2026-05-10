"""
Source pretraining script for battery EIS transfer learning.

Trains a SourceCapacityModel to predict battery State of Health (SOH) from EIS data.
This is the first stage of the transfer learning pipeline.

Workflow:
1. Load processed source data table
2. Split by row into train/val/test (random split)
3. Create dataloaders with feature scaling
4. Initialize and train SourceCapacityModel
5. Evaluate on test set
6. Save metrics, predictions, and plots
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.optim as optim

try:
    import optuna
    from optuna.trial import Trial
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from battery_eis_transfer.src.data_utils import (
    load_table,
    make_source_dataloaders,
    summarize_dataframe,
)
from battery_eis_transfer.src.models import SourceCapacityModel
from battery_eis_transfer.src.train import (
    set_seed,
    get_device,
    fit_source_model,
    evaluate_source,
    plot_training_history,
    load_checkpoint,
    adjust_model_input_dimension,
)


# ============================================================================
# Configuration
# ============================================================================

# Data
DATA_PATH = Path(__file__).parent.parent / "data" / "source_pretrain_clean.csv"

# Output directories
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "source_pretrain"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "test_metrics.json"
HISTORY_PATH = OUTPUT_DIR / "training_history.json"
SCALERS_PATH = OUTPUT_DIR / "scalers.pkl"
PLOT_HISTORY_PATH = OUTPUT_DIR / "training_history.png"
PLOT_PARITY_PATH = OUTPUT_DIR / "parity_plot.png"

# Training hyperparameters
BATCH_SIZE = 32
NUM_WORKERS = 0
NUM_EPOCHS = 500
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
# Early stopping
USE_EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 20
SEED = 42

# Feature selection
# FEATURE_INDICES: Optional list of feature indices to use (0-37)
# By default (None), uses all 38 EIS features
# Use select_eis_features.py script to identify good feature subsets
FEATURE_INDICES = None  # Set to a list to use only selected features

# Optuna hyperparameter tuning
USE_OPTUNA = False  # Set to True to enable hyperparameter tuning
OPTUNA_TRIALS = 20  # Number of trials to run
OPTUNA_EPOCHS = 300  # Epochs per trial (use fewer for faster tuning)

# Data processing
SCALE_FEATURES = True
SCALE_TARGET = False  # Whether to scale SOH target

# Data split strategy (random row-based split, rows from any cell can appear in any set)
TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10
TEST_FRACTION = 0.10


# ============================================================================
# Helper Functions
# ============================================================================

def split_dataframe_random(
    df: pd.DataFrame,
    train_fraction: float = 0.80,
    val_fraction: float = 0.10,
    test_fraction: float = 0.10
) -> tuple:
    """
    Randomly split dataframe into train, val, test by rows.
    Rows from any cell can appear in any set.
    
    Args:
        df: Input dataframe
        train_fraction: Fraction for training (default: 0.80)
        val_fraction: Fraction for validation (default: 0.10)
        test_fraction: Fraction for testing (default: 0.10)
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # Randomly permute indices
    indices = np.random.permutation(len(df))
    
    n_total = len(df)
    n_train = max(1, int(n_total * train_fraction))
    n_val = max(1, int(n_total * val_fraction))
    n_test = n_total - n_train - n_val
    
    # Adjust if test would be 0
    if n_test <= 0:
        n_test = max(1, int(n_total * test_fraction))
        n_train = n_total - n_val - n_test
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    train_df = df.iloc[train_indices].reset_index(drop=True)
    val_df = df.iloc[val_indices].reset_index(drop=True)
    test_df = df.iloc[test_indices].reset_index(drop=True)
    
    return train_df, val_df, test_df


# ============================================================================
# Optuna Hyperparameter Tuning
# ============================================================================

def tune_hyperparameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    num_trials: int = OPTUNA_TRIALS,
    num_epochs: int = OPTUNA_EPOCHS
) -> dict:
    """
    Use Optuna to find optimal hyperparameters.
    
    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        device: Device for training
        num_trials: Number of Optuna trials
        num_epochs: Epochs per trial
    
    Returns:
        Dictionary with best hyperparameters
    """
    
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is not installed. Install with: pip install optuna")
    
    print("\n" + "=" * 70)
    print("OPTUNA HYPERPARAMETER TUNING")
    print("=" * 70)
    
    def objective(trial: Trial) -> float:
        """Objective function for Optuna."""
        
        # Suggest hyperparameters
        lr = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        hidden_dim1 = trial.suggest_int('hidden_dim1', 128, 512, step=64)
        hidden_dim2 = trial.suggest_int('hidden_dim2', 64, 256, step=32)
        hidden_dim3 = trial.suggest_int('hidden_dim3', 32, 64, step=16)
        dropout = trial.suggest_float('dropout', 0.0, 0.3, step=0.05)
        
        try:
            # Create dataloaders with suggested batch size
            train_loader, val_loader, _, _ = make_source_dataloaders(
                train_df,
                val_df,
                val_df,  # Use val_df as test for tuning
                batch_size=batch_size,
                num_workers=NUM_WORKERS,
                scale_features=SCALE_FEATURES,
                scale_target=SCALE_TARGET
            )
            
            # Create model with suggested hyperparameters
            model = SourceCapacityModel(
                hidden_dim1=hidden_dim1,
                hidden_dim2=hidden_dim2,
                hidden_dim3=hidden_dim3,
                dropout=dropout
            )
            
            # Train model
            history = fit_source_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                num_epochs=num_epochs,
                lr=lr,
                weight_decay=weight_decay,
                checkpoint_dir=str(OUTPUT_DIR / "optuna_checkpoints" / f"trial_{trial.number}"),
                patience=50,
                device=device,
            )
            
            # Return best validation loss
            best_loss = history['best_val_loss']
            
            print(f"\n  Trial {trial.number}: Loss={best_loss:.6f}, LR={lr:.2e}, "
                  f"Hidden=[{hidden_dim1}, {hidden_dim2}, {hidden_dim3}], "
                  f"Dropout={dropout:.2f}, BS={batch_size}")
            
            return best_loss
            
        except Exception as e:
            print(f"\n  Trial {trial.number} failed: {str(e)}")
            return float('inf')
    
    # Run optimization
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    
    print(f"\nStarting optimization with {num_trials} trials...")
    print(f"Epochs per trial: {num_epochs}\n")
    
    study.optimize(objective, n_trials=num_trials, show_progress_bar=True)
    
    # Get best trial
    best_trial = study.best_trial
    
    print("\n" + "=" * 70)
    print("OPTUNA TUNING COMPLETE")
    print("=" * 70)
    print(f"\nBest Trial: {best_trial.number}")
    print(f"Best Validation Loss: {best_trial.value:.6f}")
    print(f"\nBest Hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"  - {key}: {value}")
    
    return best_trial.params


# ============================================================================
# Main Script
# ============================================================================

def main():
    """Run the source pretraining pipeline.
    
    If USE_OPTUNA=True, hyperparameters are tuned using Optuna before training.
    Tuned parameters include: learning rate, weight decay, batch size, and 
    architecture dimensions (hidden layer sizes and dropout).
    """
    
    print("=" * 70)
    print("SOURCE PRETRAINING: Battery Capacity Prediction from EIS")
    print("=" * 70)
    
    # ========================================================================
    # Step A: Set seed and device
    # ========================================================================
    print("\n[Step A] Setting random seed and device...")
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    
    # ========================================================================
    # Step B: Load processed source data
    # ========================================================================
    print(f"\n[Step B] Loading source data from {DATA_PATH}...")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    
    df = load_table(DATA_PATH)
    print(f"Loaded DataFrame with shape: {df.shape}")
    
    # ========================================================================
    # Step C: Print summary of full dataframe
    # ========================================================================
    print(f"\n[Step C] Summary of full dataset:")
    summarize_dataframe(df, name="Source Dataset (Full)")
    
    # ========================================================================
    # Step D: Split dataframe into train/val/test
    # ========================================================================
    print(f"\n[Step D] Splitting data into train/val/test (random row-based)...")
    train_df, val_df, test_df = split_dataframe_random(
        df,
        train_fraction=TRAIN_FRACTION,
        val_fraction=VAL_FRACTION,
        test_fraction=TEST_FRACTION
    )
    print(f"Train set size: {len(train_df)} rows ({TRAIN_FRACTION*100:.0f}%)")
    print(f"Val set size: {len(val_df)} rows ({VAL_FRACTION*100:.0f}%)")
    print(f"Test set size: {len(test_df)} rows ({TEST_FRACTION*100:.0f}%)")
    
    print(f"\nRows can come from any cell (no cell-based splitting):")
    print(f"  Train cells: {sorted(train_df['cell_id'].unique())}")
    print(f"  Val cells: {sorted(val_df['cell_id'].unique())}")
    print(f"  Test cells: {sorted(test_df['cell_id'].unique())}")
    
    # ========================================================================
    # Step E: Print summaries
    # ========================================================================
    print(f"\n[Step E] Summaries of train/val/test splits:")
    summarize_dataframe(train_df, name="Training Set")
    summarize_dataframe(val_df, name="Validation Set")
    summarize_dataframe(test_df, name="Test Set")
    
    # ========================================================================
    # Step F: Create dataloaders
    # ========================================================================
    print(f"\n[Step F] Creating dataloaders...")
    train_loader, val_loader, test_loader, scalers = make_source_dataloaders(
        train_df,
        val_df,
        test_df,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        scale_features=SCALE_FEATURES,
        scale_target=SCALE_TARGET,
        feature_indices=FEATURE_INDICES
    )
    print(f"Train loader: {len(train_loader)} batches")
    print(f"Val loader: {len(val_loader)} batches")
    print(f"Test loader: {len(test_loader)} batches")
    
    # ========================================================================
    # Step G: Optuna hyperparameter tuning (optional)
    # ========================================================================
    if USE_OPTUNA:
        best_params = tune_hyperparameters(train_df, val_df, device)
        
        # Update hyperparameters with best values
        print(f"\n[Step G] Applying best hyperparameters from Optuna...")
        print(f"Updating hyperparameters:")
        print(f"  - Learning rate: {LEARNING_RATE} → {best_params['learning_rate']:.2e}")
        print(f"  - Weight decay: {WEIGHT_DECAY} → {best_params['weight_decay']:.2e}")
        print(f"  - Batch size: {BATCH_SIZE} → {best_params['batch_size']}")
        
        # Use best hyperparameters for final training
        learning_rate = best_params['learning_rate']
        weight_decay = best_params['weight_decay']
        batch_size = best_params['batch_size']
        
        # Recreate dataloaders with best batch size
        train_loader, val_loader, test_loader, scalers = make_source_dataloaders(
            train_df,
            val_df,
            test_df,
            batch_size=batch_size,
            num_workers=NUM_WORKERS,
            scale_features=SCALE_FEATURES,
            scale_target=SCALE_TARGET
        )
        
        model_init_kwargs = {
            "hidden_dim1": best_params['hidden_dim1'],
            "hidden_dim2": best_params['hidden_dim2'],
            "hidden_dim3": best_params['hidden_dim3'],
            "dropout": best_params['dropout'],
        }
        
        print(f"  - Hidden dimensions: [256, 128, 64] → [{best_params['hidden_dim1']}, "
              f"{best_params['hidden_dim2']}, {best_params['hidden_dim3']}]")
        print(f"  - Dropout: 0.1 → {best_params['dropout']:.2f}")
        
    else:
        print(f"\n[Step G] Optuna tuning disabled")
        learning_rate = LEARNING_RATE
        weight_decay = WEIGHT_DECAY
        model_init_kwargs = {}
    
    # ========================================================================
    # Step H: Initialize model
    # ========================================================================
    print(f"\n[Step H] Initializing SourceCapacityModel...")
    model = SourceCapacityModel(**model_init_kwargs)
    print(f"Model initialized:")
    print(model)
    
    # Adjust model input dimension if using feature selection
    if FEATURE_INDICES is not None:
        print(f"\nAdjusting model for feature selection: {len(FEATURE_INDICES)} features")
        adjust_model_input_dimension(model, len(FEATURE_INDICES))
        print(f"Model adapted:")
        print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")
    
    # ========================================================================
    # Step I: Train model
    # ========================================================================
    print(f"\n[Step I] Starting training...")
    print(f"Hyperparameters:")
    print(f"  - Epochs: {NUM_EPOCHS}")
    print(f"  - Learning rate: {learning_rate}")
    print(f"  - Weight decay: {weight_decay}")
    if USE_EARLY_STOPPING:
        print(f"  - Early stopping: ON (patience={EARLY_STOPPING_PATIENCE})")
    else:
        print(f"  - Early stopping: OFF")
    print()
    
    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Train
    patience = EARLY_STOPPING_PATIENCE if USE_EARLY_STOPPING else float('inf')
    history = fit_source_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=NUM_EPOCHS,
        lr=learning_rate,
        weight_decay=weight_decay,
        checkpoint_dir=str(CHECKPOINT_DIR),
        patience=patience,
        device=device,
    )
    
    # ========================================================================
    # Step J: Load best checkpoint
    # ========================================================================
    print(f"\n[Step J] Loading best model checkpoint...")
    best_checkpoint_path = CHECKPOINT_DIR / "best_model.pt"
    optimizer = optim.Adam(model.parameters())
    load_checkpoint(model, optimizer, str(best_checkpoint_path))
    print(f"Best model loaded from {best_checkpoint_path}")
    
    # ========================================================================
    # Step K: Evaluate on test set
    # ========================================================================
    print(f"\n[Step K] Evaluating on test set...")
    test_loss, test_metrics = evaluate_source(model, test_loader, device)
    print(f"Test Loss (MSE): {test_loss:.6f}")
    print(f"Test RMSE: {test_metrics['rmse']:.6f}")
    print(f"Test MAE: {test_metrics['mae']:.6f}")
    print(f"Test R²: {test_metrics['r2']:.6f}")
    
    # ========================================================================
    # Step L: Generate predictions on test set
    # ========================================================================
    print(f"\n[Step L] Generating predictions on test set...")
    model.eval()
    all_y_true = []
    all_y_pred = []
    
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x = x.to(device)
            y_pred = model(x).cpu().numpy()
            y = y.cpu().numpy()
            
            all_y_true.append(y)
            all_y_pred.append(y_pred)
    
    y_true_all = np.concatenate(all_y_true, axis=0).flatten()
    y_pred_all = np.concatenate(all_y_pred, axis=0).flatten()
    
    print(f"Generated predictions for {len(y_true_all)} test samples")
    
    # ========================================================================
    # Save Metrics
    # ========================================================================
    print(f"\n[Step L.1] Saving test metrics to {METRICS_PATH}...")
    metrics_to_save = {
        "test_loss": float(test_loss),
        "test_rmse": float(test_metrics["rmse"]),
        "test_mae": float(test_metrics["mae"]),
        "test_r2": float(test_metrics["r2"]),
        "num_test_samples": int(len(y_true_all)),
        "best_val_loss": float(history["best_val_loss"]),
    }
    
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"Metrics saved to {METRICS_PATH}")
    
    # ========================================================================
    # Save Predictions
    # ========================================================================
    print(f"\n[Step L.2] Saving test predictions to {PREDICTIONS_PATH}...")
    predictions_df = pd.DataFrame({
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "residual": y_true_all - y_pred_all
    })
    
    # Try to recover cell_id and cycle_number if available
    if len(test_df) == len(y_true_all):
        test_df_reset = test_df.reset_index(drop=True)
        if "cell_id" in test_df.columns:
            predictions_df["cell_id"] = test_df_reset["cell_id"].values
        if "cycle_number" in test_df.columns:
            predictions_df["cycle_number"] = test_df_reset["cycle_number"].values
    
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Predictions saved to {PREDICTIONS_PATH}")
    
    # ========================================================================
    # Save Training History
    # ========================================================================
    print(f"\n[Step L.3] Saving training history to {HISTORY_PATH}...")
    history_to_save = {
        k: [float(v) if isinstance(v, (np.floating, np.integer)) else v for v in history[k]]
        if isinstance(history[k], list)
        else float(history[k]) if isinstance(history[k], (np.floating, np.integer)) else history[k]
        for k in history
        if k not in ["checkpoint_dir"]
    }
    
    with open(HISTORY_PATH, "w") as f:
        json.dump(history_to_save, f, indent=2)
    print(f"Training history saved to {HISTORY_PATH}")
    
    # ========================================================================
    # Save Scalers
    # ========================================================================
    print(f"\n[Step L.4] Saving fitted scalers to {SCALERS_PATH}...")
    joblib.dump(scalers, SCALERS_PATH)
    print(f"Scalers saved to {SCALERS_PATH}")
    
    # ========================================================================
    # Plot 1: Training History
    # ========================================================================
    print(f"\n[Step L.5] Creating training history plot...")
    plot_training_history(
        history,
        title="Source Pretraining: Training History",
        save_path=str(PLOT_HISTORY_PATH)
    )
    print(f"Training history plot saved to {PLOT_HISTORY_PATH}")
    
    # ========================================================================
    # Plot 2: Parity Plot + Percentage Error
    # ========================================================================
    print(f"\n[Step L.6] Creating parity plot with percentage error...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ---- LEFT: Parity Plot ----
    ax = axes[0]
    ax.scatter(y_true_all, y_pred_all, alpha=0.6, s=20, edgecolors='k', linewidth=0.5)
    
    # Diagonal line (perfect prediction)
    min_val = min(y_true_all.min(), y_pred_all.min())
    max_val = max(y_true_all.max(), y_pred_all.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    
    # Labels and formatting
    ax.set_xlabel("True Capacity", fontsize=12)
    ax.set_ylabel("Predicted Capacity", fontsize=12)
    ax.set_title("Parity Plot: Predicted vs True Capacity", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    
    # Add metrics text
    metrics_text = f"RMSE: {test_metrics['rmse']:.4f}\nMAE: {test_metrics['mae']:.4f}\nR²: {test_metrics['r2']:.4f}"
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # ---- RIGHT: Percentage Error ----
    ax = axes[1]
    percentage_error = 100 * np.abs(y_true_all - y_pred_all) / np.abs(y_true_all)
    ax.scatter(y_true_all, percentage_error, alpha=0.6, s=20, edgecolors='k', linewidth=0.5)
    
    # Add average error line
    mean_percent_error = np.mean(percentage_error)
    ax.axhline(y=mean_percent_error, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_percent_error:.2f}%')
    
    # Labels and formatting
    ax.set_xlabel("True Capacity", fontsize=12)
    ax.set_ylabel("Absolute Percentage Error (%)", fontsize=12)
    ax.set_title("Prediction Error (%) vs True Capacity", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Add error stats text
    error_text = f"Mean Error: {mean_percent_error:.2f}%\nMedian Error: {np.median(percentage_error):.2f}%\nStd Dev: {np.std(percentage_error):.2f}%"
    ax.text(0.05, 0.95, error_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(PLOT_PARITY_PATH, dpi=150, bbox_inches='tight')
    print(f"Parity plot saved to {PLOT_PARITY_PATH}")
    plt.close()
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("PRETRAINING COMPLETE")
    print("=" * 70)
    
    if USE_OPTUNA:
        print("\n[Optuna Tuning] ✓ Hyperparameters were optimized using Optuna")
    
    print(f"\nTraining Summary:")
    print(f"  - Best epoch: {history['best_epoch']}")
    print(f"  - Best validation loss: {history['best_val_loss']:.6f}")
    
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print(f"  - Metrics: {METRICS_PATH}")
    print(f"  - Predictions: {PREDICTIONS_PATH}")
    print(f"  - Training history: {PLOT_HISTORY_PATH}")
    print(f"  - Parity plot: {PLOT_PARITY_PATH}")
    print(f"  - Checkpoints: {CHECKPOINT_DIR}")
    print(f"  - Scalers: {SCALERS_PATH}")
    
    print(f"\nTest Set Performance:")
    print(f"  - RMSE: {test_metrics['rmse']:.6f}")
    print(f"  - MAE: {test_metrics['mae']:.6f}")
    print(f"  - R²: {test_metrics['r2']:.6f}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
