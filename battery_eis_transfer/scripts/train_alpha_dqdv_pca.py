"""
Alpha dQ/dV PCA Coefficients Training Script.

Transfer learning workflow:
1. Load PCA coefficients dataset (pre-split into train/val/test)
2. Use split mapping to separate train/val/test splits
3. Create dataloaders with EIS features as input, first k PCs as targets
4. Initialize model from pretrained source checkpoint
5. Adapt output head from source dimensions to k PC dimensions
6. Train multi-output regression head on dQ/dV PCA coefficients
7. Evaluate on test set and save results

Input: alpha_dqdv_pca_coeffs.csv
  - Metadata: sample_id, cell_id, temperature_c, state_id, capacity_target, SoH
  - Features: z_im_01 to z_im_19, z_re_01 to z_re_19 (38 EIS features)
  - Targets: pc_1 to pc_400 (400 principal components)

Output: alpha_dqdv_pca_finetune/
  - best_model.pt: Best model checkpoint
  - training_history.json: Train/val loss curves
  - test_predictions.csv: Test set predictions and targets
  - test_metrics.json: Test set performance metrics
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

from battery_eis_transfer.src.data_utils import load_table
from battery_eis_transfer.src.models import EISEncoder, PCACoefficientHead, SourceCapacityModel
from battery_eis_transfer.src.train import set_seed, get_device


# ============================================================================
# Configuration
# ============================================================================

# Data paths
ALPHA_PCA_COEFFS = Path(__file__).parent.parent / "data" / "processed" / "alpha_dqdv_pca_coeffs.csv"
ALPHA_SPLIT_MAPPING = Path(__file__).parent.parent / "data" / "processed" / "alpha_dqdv_split_mapping.json"

# Output directory for alpha PCA fine-tuning results
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "alpha_dqdv_pca_finetune"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

# Pretrained source checkpoint path
SOURCE_OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "source_pretrain"
SOURCE_CHECKPOINT_DIR = SOURCE_OUTPUT_DIR / "checkpoints"
PRETRAINED_CHECKPOINT = SOURCE_CHECKPOINT_DIR / "best_model.pt"

# PCA configuration
NUM_PC_TARGETS = 3  # Predict first 3 PCs
PC_COLUMNS = [f"pc_{i+1}" for i in range(NUM_PC_TARGETS)]

# Training config
NUM_EPOCHS = 5000
BATCH_SIZE = 32
NUM_WORKERS = 0
LEARNING_RATE = 8e-6
WEIGHT_DECAY = 1e-6
USE_EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 50

# Transfer learning strategy
FREEZE_ENCODER = False  # Set to True to freeze encoder, only train PCA head
FREEZE_LAYERS = []  # Empty = train all layers

# Feature selection
FEATURE_INDICES = None  # None = use all 38 EIS features

# Data scaling
SCALE_FEATURES = True
SCALE_TARGET = False

# Reproducibility
RANDOM_SEED = 42

# EIS feature column names
EIS_FEATURES = (
    [f"z_im_{i:02d}" for i in range(1, 20)] +  # z_im_01 to z_im_19
    [f"z_re_{i:02d}" for i in range(1, 20)]    # z_re_01 to z_re_19
)


# ============================================================================
# Dataset Class
# ============================================================================

class AlphaPCADataset(torch.utils.data.Dataset):
    """Dataset for alpha PCA coefficient prediction."""
    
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
            target_columns: Column names for output targets (PCs)
            feature_scaler: Optional sklearn scaler for features
            target_scaler: Optional sklearn scaler for targets
        """
        self.X = df[feature_columns].values.astype(np.float32)
        self.y = df[target_columns].values.astype(np.float32)
        
        # Scale if scalers provided
        if feature_scaler is not None:
            self.X = feature_scaler.transform(self.X)
        if target_scaler is not None:
            self.y = target_scaler.transform(self.y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx]), torch.tensor(self.y[idx]))


# ============================================================================
# Step 1: Create output directories
# ============================================================================

print("=" * 80)
print("ALPHA dQ/dV PCA COEFFICIENTS TRAINING")
print("=" * 80)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
print(f"\n[Step 1] Output directories created")
print(f"  Output: {OUTPUT_DIR}")


# ============================================================================
# Step 2: Set seed for reproducibility
# ============================================================================

set_seed(RANDOM_SEED)
device = get_device()
print(f"\n[Step 2] Seed set to {RANDOM_SEED}, device: {device}")


# ============================================================================
# Step 3: Load alpha PCA coefficients dataset
# ============================================================================

print(f"\n[Step 3] Loading alpha dQ/dV PCA coefficients from {ALPHA_PCA_COEFFS}...")
df_alpha = load_table(ALPHA_PCA_COEFFS)
print(f"  Loaded: {df_alpha.shape[0]} samples × {df_alpha.shape[1]} columns")
print(f"  Columns: {list(df_alpha.columns[:10])} ... (showing first 10)")


# ============================================================================
# Step 4: Load split mapping and separate train/val/test
# ============================================================================

print(f"\n[Step 4] Loading split mapping from {ALPHA_SPLIT_MAPPING}...")
with open(ALPHA_SPLIT_MAPPING, 'r') as f:
    split_mapping = json.load(f)

print(f"  Split mapping keys: {list(split_mapping.keys())}")

# Get train/val/test indices
train_indices = split_mapping.get('train_indices', [])
val_indices = split_mapping.get('val_indices', [])
test_indices = split_mapping.get('test_indices', [])

df_train = df_alpha.iloc[train_indices].reset_index(drop=True)
df_val = df_alpha.iloc[val_indices].reset_index(drop=True)
df_test = df_alpha.iloc[test_indices].reset_index(drop=True)

print(f"\n  Train: {df_train.shape[0]} samples")
print(f"  Val:   {df_val.shape[0]} samples")
print(f"  Test:  {df_test.shape[0]} samples")
print(f"  Total: {df_train.shape[0] + df_val.shape[0] + df_test.shape[0]} samples")


# ============================================================================
# Step 5: Create feature scalers
# ============================================================================

print(f"\n[Step 5] Creating feature and target scalers...")

if SCALE_FEATURES:
    from sklearn.preprocessing import StandardScaler
    feature_scaler = StandardScaler()
    feature_scaler.fit(df_train[EIS_FEATURES].values)
    print(f"  Feature scaler fitted on train set")
else:
    feature_scaler = None
    print(f"  No feature scaling")

if SCALE_TARGET:
    from sklearn.preprocessing import StandardScaler
    target_scaler = StandardScaler()
    target_scaler.fit(df_train[PC_COLUMNS].values)
    print(f"  Target scaler fitted on train set")
else:
    target_scaler = None
    print(f"  No target scaling")


# ============================================================================
# Step 6: Create datasets and dataloaders
# ============================================================================

print(f"\n[Step 6] Creating PyTorch datasets and dataloaders...")

train_dataset = AlphaPCADataset(
    df_train, EIS_FEATURES, PC_COLUMNS,
    feature_scaler=feature_scaler, target_scaler=target_scaler
)
val_dataset = AlphaPCADataset(
    df_val, EIS_FEATURES, PC_COLUMNS,
    feature_scaler=feature_scaler, target_scaler=target_scaler
)
test_dataset = AlphaPCADataset(
    df_test, EIS_FEATURES, PC_COLUMNS,
    feature_scaler=feature_scaler, target_scaler=target_scaler
)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
)
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
)
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
)

print(f"  Train batches: {len(train_loader)} (batch size: {BATCH_SIZE})")
print(f"  Val batches:   {len(val_loader)}")
print(f"  Test batches:  {len(test_loader)}")


# ============================================================================
# Step 7: Load pretrained model and adapt for alpha PCA targets
# ============================================================================

print(f"\n[Step 7] Loading pretrained model from {PRETRAINED_CHECKPOINT}...")

if PRETRAINED_CHECKPOINT.exists():
    print(f"  ✓ Pretrained checkpoint found")
    
    # Create base model from source task
    base_model = SourceCapacityModel(input_dim=38, hidden_dim1=256, hidden_dim2=128, hidden_dim3=64, latent_dim=32)
    
    # Load pretrained weights
    checkpoint = torch.load(PRETRAINED_CHECKPOINT, map_location=device)
    if isinstance(checkpoint, dict):
        # Handle checkpoint with metadata
        if 'model_state_dict' in checkpoint:
            base_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            base_model.load_state_dict(checkpoint)
    else:
        # Checkpoint is the model itself
        base_model = checkpoint
    
    base_model = base_model.to(device)
    print(f"  ✓ Pretrained weights loaded")
    
    # Adapt output head: replace capacity head with PCA coefficient head
    model = nn.Sequential()
    model.encoder = base_model.encoder
    model.capacity_head = PCACoefficientHead(
        num_pca_components=NUM_PC_TARGETS,
        latent_dim=32  # Bottleneck dim from encoder
    )
    model = model.to(device)
    print(f"  ✓ Output head adapted: 1 → {NUM_PC_TARGETS} dimensions")
else:
    print(f"  ⚠ Warning: Pretrained checkpoint not found at {PRETRAINED_CHECKPOINT}")
    print(f"  Creating new model with random initialization...")
    encoder = EISEncoder(input_dim=38, hidden_dim1=256, hidden_dim2=128, hidden_dim3=64, latent_dim=32)
    pca_head = PCACoefficientHead(num_pca_components=NUM_PC_TARGETS, latent_dim=32)
    
    # Create model as a container
    model = nn.Sequential()
    model.encoder = encoder
    model.capacity_head = pca_head
    model = model.to(device)


# ============================================================================
# Step 8: Setup optimizer and loss function
# ============================================================================

print(f"\n[Step 8] Setting up optimizer and loss function...")

# Create a simple wrapper for forward pass
class ModelWrapper(nn.Module):
    """Wrapper to combine encoder and PCA head."""
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head
    
    def forward(self, x):
        latent = self.encoder(x)
        return self.head(latent)

model = ModelWrapper(model.encoder, model.capacity_head).to(device)

# Freeze layers if specified
if FREEZE_ENCODER:
    for param in model.encoder.parameters():
        param.requires_grad = False
    print(f"  Encoder frozen (PCA head trainable)")
else:
    print(f"  All layers trainable")

optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)
criterion = nn.MSELoss()

print(f"  Optimizer: Adam (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
print(f"  Loss: MSELoss")


# ============================================================================
# Step 9: Training loop
# ============================================================================

print(f"\n[Step 9] Starting training for {NUM_EPOCHS} epochs...")

history = {'train_loss': [], 'val_loss': []}
best_val_loss = float('inf')
best_epoch = 0
patience_counter = 0

try:
    for epoch in range(1, NUM_EPOCHS + 1):
        # Training phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_dataset)
        history['train_loss'].append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_dataset)
        history['val_loss'].append(val_loss)
        
        # Early stopping check
        if USE_EARLY_STOPPING:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                # Save best model state dict
                torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pt")
            else:
                patience_counter += 1
        else:
            # Save every improvement
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pt")
        
        # Print progress
        if epoch % 25 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if USE_EARLY_STOPPING and patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping at epoch {epoch} (patience exceeded)")
            break

except KeyboardInterrupt:
    print(f"\n  Training interrupted by user")


# ============================================================================
# Step 10: Load best model and evaluate on test set
# ============================================================================

print(f"\n[Step 10] Loading best model and evaluating on test set...")

# Reconstruct model and load state dict
best_model = ModelWrapper(
    EISEncoder(input_dim=38, hidden_dim1=256, hidden_dim2=128, hidden_dim3=64, latent_dim=32),
    PCACoefficientHead(num_pca_components=NUM_PC_TARGETS, latent_dim=32)
).to(device)
best_model.load_state_dict(torch.load(CHECKPOINT_DIR / "best_model.pt", map_location=device))
best_model.eval()

test_predictions = []
test_targets = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        y_pred = best_model(X_batch)
        
        test_predictions.append(y_pred.cpu().numpy())
        test_targets.append(y_batch.cpu().numpy())

test_predictions = np.vstack(test_predictions)
test_targets = np.vstack(test_targets)

print(f"  Test predictions shape: {test_predictions.shape}")
print(f"  Test targets shape: {test_targets.shape}")


# ============================================================================
# Step 11: Compute test metrics
# ============================================================================

print(f"\n[Step 11] Computing test metrics...")

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse = mean_squared_error(test_targets, test_predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(test_targets, test_predictions)
r2 = r2_score(test_targets, test_predictions)

print(f"  MSE:  {mse:.6f}")
print(f"  RMSE: {rmse:.6f}")
print(f"  MAE:  {mae:.6f}")
print(f"  R²:   {r2:.6f}")

# Per-PC metrics
print(f"\n  Per-PC metrics:")
for i in range(NUM_PC_TARGETS):
    mse_i = mean_squared_error(test_targets[:, i], test_predictions[:, i])
    r2_i = r2_score(test_targets[:, i], test_predictions[:, i])
    print(f"    PC{i+1}: MSE={mse_i:.6f}, R²={r2_i:.6f}")


# ============================================================================
# Step 12: Save results
# ============================================================================

print(f"\n[Step 12] Saving results...")

# Save training history
history_file = OUTPUT_DIR / "training_history.json"
with open(history_file, 'w') as f:
    json.dump(history, f, indent=2)
print(f"  ✓ Training history: {history_file}")

# Save test metrics
metrics = {
    'mse': float(mse),
    'rmse': float(rmse),
    'mae': float(mae),
    'r2': float(r2),
    'num_samples': len(test_targets),
    'num_pc_targets': NUM_PC_TARGETS,
    'best_epoch': best_epoch,
    'best_val_loss': float(best_val_loss),
    'per_pc': {}
}

for i in range(NUM_PC_TARGETS):
    mse_i = mean_squared_error(test_targets[:, i], test_predictions[:, i])
    r2_i = r2_score(test_targets[:, i], test_predictions[:, i])
    metrics['per_pc'][f'pc_{i+1}'] = {
        'mse': float(mse_i),
        'r2': float(r2_i)
    }

metrics_file = OUTPUT_DIR / "test_metrics.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"  ✓ Test metrics: {metrics_file}")

# Save test predictions
pred_columns = [f"pred_pc_{i+1}" for i in range(NUM_PC_TARGETS)]
target_columns = [f"target_pc_{i+1}" for i in range(NUM_PC_TARGETS)]

results_df = pd.DataFrame(test_predictions, columns=pred_columns)
for i, col in enumerate(target_columns):
    results_df[col] = test_targets[:, i]

# Add sample info
results_df = pd.concat([
    df_test[['sample_id', 'cell_id']].reset_index(drop=True),
    results_df
], axis=1)

results_file = OUTPUT_DIR / "test_predictions.csv"
results_df.to_csv(results_file, index=False)
print(f"  ✓ Test predictions: {results_file}")


# ============================================================================
# Step 13: Plot training history
# ============================================================================

print(f"\n[Step 13] Creating visualizations...")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(history['train_loss'], label='Train Loss', linewidth=2)
ax.plot(history['val_loss'], label='Val Loss', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (MSE)')
ax.set_title(f'Alpha dQ/dV PCA Training History ({NUM_PC_TARGETS} PCs)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_history.png", dpi=150, bbox_inches='tight')
print(f"  ✓ Training history plot: {OUTPUT_DIR / 'training_history.png'}")

# Parity plot: Predicted vs Target
fig, axes = plt.subplots(1, NUM_PC_TARGETS, figsize=(6*NUM_PC_TARGETS, 5))
if NUM_PC_TARGETS == 1:
    axes = [axes]

for i, ax in enumerate(axes):
    ax.scatter(test_targets[:, i], test_predictions[:, i], alpha=0.6, s=30)
    
    # Perfect prediction line
    min_val = min(test_targets[:, i].min(), test_predictions[:, i].min())
    max_val = max(test_targets[:, i].max(), test_predictions[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    # Metrics
    mse_i = mean_squared_error(test_targets[:, i], test_predictions[:, i])
    r2_i = r2_score(test_targets[:, i], test_predictions[:, i])
    
    ax.set_xlabel(f'Target PC{i+1}')
    ax.set_ylabel(f'Predicted PC{i+1}')
    ax.set_title(f'PC{i+1}: R²={r2_i:.4f}, MSE={mse_i:.6f}')
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "parity_plot.png", dpi=150, bbox_inches='tight')
print(f"  ✓ Parity plot: {OUTPUT_DIR / 'parity_plot.png'}")


# ============================================================================
# Summary
# ============================================================================

print(f"\n" + "=" * 80)
print(f"TRAINING COMPLETE")
print(f"=" * 80)
print(f"\nSummary:")
print(f"  Dataset:         Alpha dQ/dV PCA")
print(f"  Train samples:   {len(train_dataset)}")
print(f"  Val samples:     {len(val_dataset)}")
print(f"  Test samples:    {len(test_dataset)}")
print(f"  Input features:  {len(EIS_FEATURES)} EIS features")
print(f"  Output targets:  {NUM_PC_TARGETS} principal components")
print(f"  Epochs trained:  {len(history['train_loss'])}")
print(f"  Best epoch:      {best_epoch}")
print(f"  Best val loss:   {min(history['val_loss']):.6f}")
print(f"  Test RMSE:       {rmse:.6f}")
print(f"  Test R²:         {r2:.6f}")
print(f"\nOutputs:")
print(f"  Model:           {CHECKPOINT_DIR / 'best_model.pt'}")
print(f"  Predictions:     {results_file}")
print(f"  Metrics:         {metrics_file}")
print(f"\nBest Model:")
print(f"  Epoch:           {best_epoch}")
print(f"  Val Loss:        {best_val_loss:.6f}")
print(f"=" * 80)
