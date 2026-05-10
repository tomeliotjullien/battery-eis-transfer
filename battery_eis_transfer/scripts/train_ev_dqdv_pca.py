"""
Train transfer-learning model to predict dQ/dV PCA coefficients for EV dataset.

This script:
1. Loads pre-trained source model (trained on source impedance data)
2. Loads EV dQ/dV dataset with associated EIS features
3. Adapts the model's output head to predict specified number of PCA components
4. Fine-tunes on EV data
5. Evaluates on test set and saves best model

Workflow:
- Step 1: Data loading (EIS features → dQ/dV PCA coefficients)
- Step 2: Dataset creation with proper train/val/test splits
- Step 3: Model adaptation (output head: 1 → 6 components)
- Step 4: Training loop with checkpointing
- Step 5: Evaluation on test set
- Step 6: Save results (model, predictions, metrics)
- Step 7: Visualizations (training history, parity plots)
"""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import ExponentialLR
from torch.optim.lr_scheduler import StepLR

warnings.filterwarnings('ignore')


# ============================================================================
# Configuration
# ============================================================================

# Model and training config
NUM_PC_TARGETS = 5  # Predicting first 6 PCs
NUM_EPOCHS = 10000
BATCH_SIZE = 2
LEARNING_RATE = 1e-6
WEIGHT_DECAY = 1e-8

# Paths
DATA_FILE = Path(__file__).parent.parent / "data" / "processed" / "ev_dqdv_pca_coeffs.csv"
SPLIT_MAPPING_FILE = Path(__file__).parent.parent / "data" / "processed" / "ev_dqdv_split_mapping.json"
SOURCE_MODEL_PATH = Path(__file__).parent.parent / "outputs" / "alpha_dqdv_pca_finetune" / "checkpoints" / "best_model.pt"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "ev_dqdv_pca_finetune"

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# Dataset Class
# ============================================================================

class EVPCADataset(Dataset):
    """Dataset for EV dQ/dV PCA coefficient prediction from EIS features."""
    
    def __init__(self, eis_features, pca_coefficients, scale=True):
        """
        Args:
            eis_features: (n_samples, 38) - EIS impedance features (z_re, z_im)
            pca_coefficients: (n_samples, num_pc) - PCA coefficients
            scale: whether to scale features via z-score normalization
        """
        self.eis = torch.from_numpy(eis_features).float()
        self.pca = torch.from_numpy(pca_coefficients).float()
        
        if scale:
            # Z-score normalize EIS features
            eis_mean = self.eis.mean(dim=0)
            eis_std = self.eis.std(dim=0)
            eis_std[eis_std == 0] = 1.0  # Avoid division by zero
            self.eis = (self.eis - eis_mean) / eis_std
    
    def __len__(self):
        return len(self.eis)
    
    def __getitem__(self, idx):
        return self.eis[idx], self.pca[idx]


# ============================================================================
# Model Architecture (from source pretraining)
# ============================================================================

class SourceEncoder(nn.Module):
    """Encoder trained on source impedance data."""
    
    def __init__(self, input_size=38, latent_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, latent_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class PCAPredictor(nn.Module):
    """Full model: Encoder + PCA prediction head."""
    
    def __init__(self, input_size=38, latent_dim=32, num_pcs=1):
        super().__init__()
        self.encoder = SourceEncoder(input_size=input_size, latent_dim=latent_dim)
        self.fc_pca = nn.Linear(latent_dim, num_pcs)
    
    def forward(self, x):
        latent = self.encoder(x)
        pca_pred = self.fc_pca(latent)
        return pca_pred


# ============================================================================
# Training Workflow
# ============================================================================

def main():
    """Main training workflow."""
    
    print("\n" + "="*70)
    print("EV dQ/dV PCA Coefficient Prediction - Transfer Learning")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Predicting: {NUM_PC_TARGETS} PCs")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}, Weight decay: {WEIGHT_DECAY}")
    
    # ========================================================================
    # Step 1: Load data
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 1: Load EV dQ/dV Dataset")
    print(f"{'='*70}")
    
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    
    df_data = pd.read_csv(DATA_FILE)
    print(f"  ✓ Loaded {len(df_data)} samples from {DATA_FILE.name}")
    
    # Load split mapping
    if not SPLIT_MAPPING_FILE.exists():
        print(f"  ⚠ Split mapping not found: {SPLIT_MAPPING_FILE}")
        print(f"    Using default 70/15/15 split by unique cell IDs")
        unique_cells = df_data['cell_id'].unique()
        np.random.seed(42)
        np.random.shuffle(unique_cells)
        n_train = int(0.7 * len(unique_cells))
        n_val = int(0.15 * len(unique_cells))
        train_cells = unique_cells[:n_train]
        val_cells = unique_cells[n_train:n_train+n_val]
        test_cells = unique_cells[n_train+n_val:]
        
        train_idx = df_data[df_data['cell_id'].isin(train_cells)].index.tolist()
        val_idx = df_data[df_data['cell_id'].isin(val_cells)].index.tolist()
        test_idx = df_data[df_data['cell_id'].isin(test_cells)].index.tolist()
    else:
        with open(SPLIT_MAPPING_FILE, 'r') as f:
            split_mapping = json.load(f)
        train_idx = split_mapping.get('train_indices', [])
        val_idx = split_mapping.get('val_indices', [])
        test_idx = split_mapping.get('test_indices', [])
    
    print(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    
    # Extract EIS features (38 dimensional)
    eis_cols = [f"z_re_{i+1:02d}" for i in range(19)] + [f"z_im_{i+1:02d}" for i in range(19)]
    
    # Extract PCA coefficients (up to 400 for dQ/dV)
    pc_cols = [f"pc_{i+1}" for i in range(400)]
    available_pc_cols = [col for col in pc_cols if col in df_data.columns]
    
    print(f"  EIS features: {len(eis_cols)} dimensions")
    print(f"  Available PCA components: {len(available_pc_cols)}")
    
    # Create datasets
    train_eis = df_data.loc[train_idx, eis_cols].values
    train_pca = df_data.loc[train_idx, available_pc_cols[:NUM_PC_TARGETS]].values
    
    val_eis = df_data.loc[val_idx, eis_cols].values
    val_pca = df_data.loc[val_idx, available_pc_cols[:NUM_PC_TARGETS]].values
    
    test_eis = df_data.loc[test_idx, eis_cols].values
    test_pca = df_data.loc[test_idx, available_pc_cols[:NUM_PC_TARGETS]].values
    
    print(f"  ✓ Train: {train_eis.shape}, Val: {val_eis.shape}, Test: {test_eis.shape}")
    
    # ========================================================================
    # Step 2: Create datasets and dataloaders
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 2: Create PyTorch Datasets and DataLoaders")
    print(f"{'='*70}")
    
    train_dataset = EVPCADataset(train_eis, train_pca, scale=True)
    val_dataset = EVPCADataset(val_eis, val_pca, scale=True)
    test_dataset = EVPCADataset(test_eis, test_pca, scale=True)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"  ✓ DataLoaders created with batch size {BATCH_SIZE}")
    print(f"    Train batches: {len(train_loader)}")
    print(f"    Val batches: {len(val_loader)}")
    print(f"    Test batches: {len(test_loader)}")
    
    # ========================================================================
    # Step 3: Initialize or load model
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 3: Initialize Model")
    print(f"{'='*70}")
    
    model = PCAPredictor(input_size=38, latent_dim=32, num_pcs=NUM_PC_TARGETS)
    
    # Try to load source pretrained weights
    if SOURCE_MODEL_PATH.exists():
        print(f"  Loading source model from {SOURCE_MODEL_PATH.name}...")
        try:
            source_state = torch.load(SOURCE_MODEL_PATH, map_location=DEVICE)
            
            # If it's a dict with model_state_dict key
            if isinstance(source_state, dict) and 'model_state_dict' in source_state:
                source_state = source_state['model_state_dict']
            
            # Try to load the full model (will fail for output dim mismatch)
            try:
                model.load_state_dict(source_state)
                print(f"  ✓ Full model weights loaded")
            except RuntimeError as e:
                # Output dimension mismatch, load encoder only
                print(f"  ⚠ Output dimension mismatch (expected, using encoder only)")
                encoder_state = {k.replace('encoder.', ''): v for k, v in source_state.items() if 'encoder' in k}
                if encoder_state:
                    model.encoder.load_state_dict(encoder_state)
                    print(f"  ✓ Encoder weights loaded (output head newly initialized)")
                else:
                    print(f"  ⚠ Could not extract encoder weights")
        except Exception as e:
            print(f"  ⚠ Error loading source model: {e}")
            print(f"    Training from scratch")
    else:
        print(f"  ⚠ Source model not found: {SOURCE_MODEL_PATH}")
        print(f"    Training from scratch with random initialization")
    
    model = model.to(DEVICE)
    print(f"  ✓ Model initialized and moved to {DEVICE}")
    print(f"    Output dimension: {NUM_PC_TARGETS} PCs")
    
    # ========================================================================
    # Step 4: Training setup
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 4: Training Setup")
    print(f"{'='*70}")
    
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    #scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)
    #scheduler = ExponentialLR(optimizer, gamma=0.995)
    scheduler = StepLR(optimizer, step_size=25, gamma=0.99)
    
    print(f"  Loss function: MSELoss")
    print(f"  Optimizer: Adam (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Tracking
    best_val_loss = float('inf')
    best_epoch = 0
    train_losses = []
    val_losses = []
    
    # ========================================================================
    # Step 5: Training loop
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Training Loop")
    print(f"{'='*70}\n")
    
    for epoch in range(NUM_EPOCHS):
        # Training
        model.train()
        train_batch_losses = []
        
        for batch_eis, batch_pca in train_loader:
            batch_eis = batch_eis.to(DEVICE)
            batch_pca = batch_pca.to(DEVICE)
            
            optimizer.zero_grad()
            pred_pca = model(batch_eis)
            loss = criterion(pred_pca, batch_pca)
            loss.backward()
            optimizer.step()
            
            train_batch_losses.append(loss.item())
        
        train_loss = np.mean(train_batch_losses)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_batch_losses = []
            for batch_eis, batch_pca in val_loader:
                batch_eis = batch_eis.to(DEVICE)
                batch_pca = batch_pca.to(DEVICE)
                
                pred_pca = model(batch_eis)
                loss = criterion(pred_pca, batch_pca)
                val_batch_losses.append(loss.item())
            
            val_loss = np.mean(val_batch_losses)
            val_losses.append(val_loss)
        

        #scheduler.step(val_loss)
        # Learning rate scheduling (exponential decay)
        scheduler.step()
        
        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            checkpoint_path = checkpoint_dir / "best_model.pt"
            torch.save(model.state_dict(), checkpoint_path)
        
        # Progress output
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d}/{NUM_EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    
    print(f"\n✓ Training complete!")
    print(f"  Best epoch: {best_epoch} (Val Loss: {best_val_loss:.6f})")
    
    # ========================================================================
    # Step 6: Load best model and evaluate
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 6: Load Best Model and Evaluate")
    print(f"{'='*70}")
    
    best_checkpoint_path = checkpoint_dir / "best_model.pt"
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=DEVICE))
    
    model.eval()
    all_pred = []
    all_target = []
    
    with torch.no_grad():
        for batch_eis, batch_pca in test_loader:
            batch_eis = batch_eis.to(DEVICE)
            pred_pca = model(batch_eis)
            all_pred.append(pred_pca.cpu().numpy())
            all_target.append(batch_pca.cpu().numpy())
    
    predictions = np.vstack(all_pred)
    targets = np.vstack(all_target)
    
    print(f"  Test predictions shape: {predictions.shape}")
    print(f"  Test targets shape: {targets.shape}")
    
    # Compute metrics
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions - targets))
    
    # Per-PC R² score
    ss_res = np.sum((targets - predictions) ** 2, axis=0)
    ss_tot = np.sum((targets - targets.mean(axis=0)) ** 2, axis=0)
    r2_per_pc = 1 - (ss_res / ss_tot)
    
    # Overall R²
    ss_res_all = np.sum((targets - predictions) ** 2)
    ss_tot_all = np.sum((targets - targets.mean()) ** 2)
    r2_overall = 1 - (ss_res_all / ss_tot_all)
    
    print(f"\n[Step 7] Computing test metrics...")
    print(f"  MSE:  {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  MAE:  {mae:.6f}")
    print(f"  R²:   {r2_overall:.6f}")
    print(f"\n  Per-PC metrics:")
    for pc_idx in range(NUM_PC_TARGETS):
        print(f"    PC{pc_idx+1}: MSE={np.mean((predictions[:, pc_idx] - targets[:, pc_idx])**2):.6f}, R²={r2_per_pc[pc_idx]:.6f}")
    
    # ========================================================================
    # Step 7: Save results
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 7: Save Results")
    print(f"{'='*70}")
    
    # Save predictions
    pred_df = pd.DataFrame(predictions, columns=[f"pred_pc_{i+1}" for i in range(NUM_PC_TARGETS)])
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)
    print(f"  ✓ Test predictions saved to: test_predictions.csv")
    
    # Save targets for reference
    target_df = pd.DataFrame(targets, columns=[f"target_pc_{i+1}" for i in range(NUM_PC_TARGETS)])
    target_df.to_csv(output_dir / "test_targets.csv", index=False)
    
    # Save metrics
    metrics = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2_overall": float(r2_overall),
        "r2_per_pc": {f"pc_{i+1}": float(r2_per_pc[i]) for i in range(NUM_PC_TARGETS)},
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "num_test_samples": int(len(predictions)),
    }
    
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved to: test_metrics.json")
    
    # Save training history
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": int(best_epoch),
    }
    
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"  ✓ Training history saved to: training_history.json")
    
    # ========================================================================
    # Step 8: Visualizations
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 8: Create Visualizations")
    print(f"{'='*70}")
    
    # Training history plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_losses, label='Train Loss', linewidth=2, alpha=0.7)
    ax.plot(val_losses, label='Val Loss', linewidth=2, alpha=0.7)
    ax.axvline(best_epoch, color='r', linestyle='--', linewidth=2, alpha=0.7, label=f'Best Epoch: {best_epoch}')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title('EV dQ/dV PCA Prediction - Training History', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Training history plot saved")
    
    # Parity plots (predicted vs target for each PC)
    n_cols = 3
    n_rows = (NUM_PC_TARGETS + n_cols - 1) // n_cols  # Ceiling division
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    axes = axes.flatten() if NUM_PC_TARGETS > 1 else [axes]
    
    for pc_idx in range(NUM_PC_TARGETS):
        ax = axes[pc_idx]
        
        pred_vals = predictions[:, pc_idx]
        target_vals = targets[:, pc_idx]
        
        # Scatter plot
        ax.scatter(target_vals, pred_vals, alpha=0.5, s=30, edgecolors='none')
        
        # Diagonal line
        min_val = min(target_vals.min(), pred_vals.min())
        max_val = max(target_vals.max(), pred_vals.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.7)
        
        ax.set_xlabel('Target PC', fontsize=10)
        ax.set_ylabel('Predicted PC', fontsize=10)
        ax.set_title(f'PC{pc_idx+1} (R²={r2_per_pc[pc_idx]:.4f})', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(NUM_PC_TARGETS, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / "parity_plot.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Parity plot saved ({NUM_PC_TARGETS} PCs)")
    
    print(f"\n{'='*70}")
    print("Training Complete!")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"Best Model: Epoch={best_epoch}, Val Loss={best_val_loss:.6f}")
    print(f"Test RMSE: {rmse:.6f}, Test R²: {r2_overall:.6f}")
    print(f"Predicting {NUM_PC_TARGETS} components\n")


if __name__ == "__main__":
    main()
