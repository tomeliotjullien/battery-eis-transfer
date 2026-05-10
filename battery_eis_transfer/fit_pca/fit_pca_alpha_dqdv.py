"""
PCA Analysis of Alpha dQ/dV Battery Curves
with Train/Val/Test Split (no data leakage)

This script performs dimensionality reduction on Alpha differential Q-V curves
using Principal Component Analysis (PCA), with proper train/val/test splitting
by cell_id to prevent data leakage.

Curves have 400 voltage points (dqdv_V_1 to dqdv_V_400)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.utils import shuffle
import joblib


# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_FILE = "battery_eis_transfer/data/alpha_finetune_data_curve_dQ_clean.csv"
OUTPUT_DIR_PCA = "battery_eis_transfer/outputs/pca"
OUTPUT_DIR_FIGURES = "battery_eis_transfer/outputs/figures"
DATA_PROCESSED_DIR = "battery_eis_transfer/data/processed"

# Train/Val/Test split - specify cell IDs explicitly
TRAIN_CELL_IDS = ["25C03", "25C04", "25C07", "25C08"]
VAL_CELL_IDS = ["25C06"]
TEST_CELL_IDS = ["25C02"]

# Number of curve points for dQ/dV
N_CURVE_POINTS = 400

# Reconstruction error analysis
RECONSTRUCTION_K_VALUES = [2, 3, 5, 8, 10]


# ============================================================================
# STEP 1: Create output directories
# ============================================================================

print("=" * 79)
print("PCA ANALYSIS OF ALPHA dQ/dV BATTERY CURVES")
print("with Train/Val/Test Split (no data leakage)")
print("=" * 79)

print("\n[Step 1] Creating output directories...")
os.makedirs(OUTPUT_DIR_PCA, exist_ok=True)
os.makedirs(OUTPUT_DIR_FIGURES, exist_ok=True)
os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
print("  ✓ Output directories ready")


# ============================================================================
# STEP 2: Load data
# ============================================================================

print(f"\n[Step 2] Loading data from {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
print(f"  ✓ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")


# ============================================================================
# STEP 2b: Load cycle_number from Alpha Cap-V data via merge
# ============================================================================

print(f"\n[Step 2b] Loading cycle_number from Alpha Cap-V source data...")

# Load Alpha Cap-V source to get cycle_number
capv_source_file = "battery_eis_transfer/data/alpha_finetune_data_curve_Q_clean.csv"
if os.path.exists(capv_source_file):
    df_capv = pd.read_csv(capv_source_file)
    
    # Create merge key: cell_id, temperature_c, state_id, capacity_target
    # These should uniquely identify matching samples across measurements
    capv_merge = df_capv[['cell_id', 'temperature_c', 'state_id', 'capacity_target', 'cycle_number']].copy()
    capv_merge = capv_merge.drop_duplicates()
    
    # Merge on matching characteristics
    df = df.merge(
        capv_merge, 
        on=['cell_id', 'temperature_c', 'state_id', 'capacity_target'],
        how='left'
    )
    
    samples_with_cycle = df['cycle_number'].notna().sum()
    print(f"  ✓ Loaded cycle_number from Alpha Cap-V data")
    print(f"    Samples with cycle_number: {samples_with_cycle} / {len(df)}")
    if samples_with_cycle > 0:
        print(f"    Cycle number range: {df['cycle_number'].min():.0f} - {df['cycle_number'].max():.0f}")
else:
    print(f"  ⚠ Alpha Cap-V source file not found at {capv_source_file}")
    # Fallback: use diagnostic as cycle_number
    df['cycle_number'] = df['diagnostic']
    print(f"  ℹ Using diagnostic column as cycle_number instead")


# ============================================================================
# STEP 3: Split data by cell_id into train/val/test
# ============================================================================

print("\n[Step 3] Splitting data by cell_id...")
print("\n" + "=" * 60)
print("Data Split by Cell ID (no leakage)")
print("=" * 60)

# Use specified cell IDs
train_cells = TRAIN_CELL_IDS
val_cells = VAL_CELL_IDS
test_cells = TEST_CELL_IDS

n_train_cells = len(train_cells)
n_val_cells = len(val_cells)
n_test_cells = len(test_cells)

print(f"Total cells: {n_train_cells + n_val_cells + n_test_cells}")

# Create boolean masks
train_mask = df['cell_id'].isin(train_cells)
val_mask = df['cell_id'].isin(val_cells)
test_mask = df['cell_id'].isin(test_cells)

df_train = df[train_mask].reset_index(drop=True)
df_val = df[val_mask].reset_index(drop=True)
df_test = df[test_mask].reset_index(drop=True)

print(f"\nTrain cells ({n_train_cells}): {sorted(train_cells)}")
print(f"  Shape: {df_train.shape[0]} samples")
print(f"\nVal cells ({n_val_cells}): {sorted(val_cells)}")
print(f"  Shape: {df_val.shape[0]} samples")
print(f"\nTest cells ({n_test_cells}): {sorted(test_cells)}")
print(f"  Shape: {df_test.shape[0]} samples")
print(f"\nTotal samples: {df_train.shape[0] + df_val.shape[0] + df_test.shape[0]}")


# ============================================================================
# STEP 4: Identify dQ/dV curve columns
# ============================================================================

print("\n[Step 4] Identifying dQ/dV curve columns...")

# Get all columns that start with "dqdv_V_"
dqdv_cols = sorted(
    [col for col in df.columns if col.startswith("dqdv_V_")],
    key=lambda x: int(x.split('_')[-1])
)

if len(dqdv_cols) != N_CURVE_POINTS:
    print(f"  ⚠ Warning: Expected {N_CURVE_POINTS} dQ/dV columns, found {len(dqdv_cols)}")
else:
    print(f"  ✓ Found {len(dqdv_cols)} curve columns")
    print(f"    First: {dqdv_cols[0]}")
    print(f"    Last:  {dqdv_cols[-1]}")


# ============================================================================
# STEP 5: Build curve matrices from train/val/test data
# ============================================================================

print("\n[Step 5] Building curve matrix from TRAIN data...")

# Extract curve data (shape: n_samples × n_points)
S_train = df_train[dqdv_cols].values
S_val = df_val[dqdv_cols].values
S_test = df_test[dqdv_cols].values

print(f"  ✓ Train curve matrix shape: {S_train.shape}")
print(f"  ✓ Val curve matrix shape: {S_val.shape}")
print(f"  ✓ Test curve matrix shape: {S_test.shape}")

# Center curves using TRAIN mean only (prevents information leakage)
mean_curve = S_train.mean(axis=0)
S_train_centered = S_train - mean_curve
S_val_centered = S_val - mean_curve
S_test_centered = S_test - mean_curve

print(f"  ✓ Curves centered using TRAIN mean")
print(f"    Mean curve min: {mean_curve.min():.6f}")
print(f"    Mean curve max: {mean_curve.max():.6f}")


# ============================================================================
# STEP 6: Fit PCA on TRAIN data
# ============================================================================

print("\n[Step 6] Fitting PCA on TRAIN data...")

# Fit PCA on centered training data (keep all components)
pca = PCA(n_components=None)
pca.fit(S_train_centered)

n_components = pca.n_components_
print(f"  ✓ PCA fitted on {S_train.shape[0]} training samples")
print(f"    Number of components: {n_components}")
print(f"    Explained variance (first 5): {pca.explained_variance_ratio_[:5]}")


# ============================================================================
# STEP 7: Transform all splits to PCA space
# ============================================================================

print("\n[Step 7] Transforming all splits to PCA space...")

coeffs_train = pca.transform(S_train_centered)
print(f"  ✓ Train coefficients shape: {coeffs_train.shape}")

coeffs_val = pca.transform(S_val_centered)
print(f"  ✓ Val coefficients shape: {coeffs_val.shape}")

# Only transform test if it's not empty
if S_test.shape[0] > 0:
    coeffs_test = pca.transform(S_test_centered)
    print(f"  ✓ Test coefficients shape: {coeffs_test.shape}")
else:
    coeffs_test = np.array([]).reshape(0, n_components)
    print(f"  ⚠ Test set is empty, skipping transform")


# ============================================================================
# STEP 8: Compute cumulative explained variance and reconstruction error
# ============================================================================

print("\n[Step 8] Computing explained variance and reconstruction metrics...")

cumsum_var = np.cumsum(pca.explained_variance_ratio_)
print(f"  ✓ Cumulative explained variance computed")
print(f"    Variance explained (5 PCs): {cumsum_var[4]:.4f}")
print(f"    Variance explained (10 PCs): {cumsum_var[min(9, len(cumsum_var)-1)]:.4f}")

# Reconstruction error analysis for different k values
print(f"\n  Reconstruction Error Analysis (TEST set):")

if S_test.shape[0] > 0:
    print(f"  {'k':<5} | {'MSE':<15} | {'RMSE':<15}")
    print(f"  {'-'*35}")
    
    for k in RECONSTRUCTION_K_VALUES:
        if k <= n_components:
            # Use only first k components
            coeffs_k = coeffs_test[:, :k]
            
            # Reconstruct using inverse transform
            S_reconstructed = pca.inverse_transform(
                np.hstack([coeffs_k, np.zeros((coeffs_k.shape[0], n_components - k))])
            )
            
            # Compute reconstruction error
            mse = np.mean((S_test_centered - S_reconstructed) ** 2)
            rmse = np.sqrt(mse)
            
            print(f"  {k:<5} | {mse:<15.6f} | {rmse:<15.6f}")
else:
    print(f"  ⚠ Test set is empty, skipping reconstruction error analysis")


# ============================================================================
# STEP 9: Plot cumulative explained variance
# ============================================================================

print("\n[Step 9] Plotting cumulative explained variance...")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(range(1, min(51, len(cumsum_var) + 1)), cumsum_var[:50], marker='o', linestyle='-', linewidth=2)
ax.set_xlabel('Number of Components', fontsize=12)
ax.set_ylabel('Cumulative Explained Variance Ratio', fontsize=12)
ax.set_title('Alpha dQ/dV: Cumulative Explained Variance by PCA', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 1.05])

output_file = os.path.join(OUTPUT_DIR_FIGURES, "pca_cumulative_explained_variance_alpha_dqdv.png")
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  ✓ Saved to {output_file}")
plt.close()


# ============================================================================
# STEP 10: Plot reconstruction examples
# ============================================================================

print("\n[Step 10] Plotting reconstruction examples from TRAIN data...")

# Select 3 random samples from train set
np.random.seed(42)
sample_indices = np.random.choice(S_train.shape[0], size=3, replace=False)

for idx, sample_idx in enumerate(sample_indices):
    fig, axes = plt.subplots(len(RECONSTRUCTION_K_VALUES) + 1, 1, figsize=(12, 10))
    
    original = S_train[sample_idx]
    
    # Plot original
    axes[0].plot(original, linewidth=2, color='black', label='Original')
    axes[0].set_ylabel('dQ/dV', fontsize=10)
    axes[0].set_title(f'Sample {sample_idx}: Original Curve', fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Plot reconstructions for each k
    for k_idx, k in enumerate(RECONSTRUCTION_K_VALUES):
        if k <= n_components:
            coeffs_k = coeffs_train[sample_idx, :k]
            coeffs_full = np.hstack([coeffs_k, np.zeros(n_components - k)])
            reconstructed = mean_curve + pca.inverse_transform(coeffs_full.reshape(1, -1))[0]
            
            axes[k_idx + 1].plot(original, linewidth=2, color='gray', label='Original', alpha=0.7)
            axes[k_idx + 1].plot(reconstructed, linewidth=2, color='red', label=f'Reconstructed (k={k})', linestyle='--')
            axes[k_idx + 1].set_ylabel('dQ/dV', fontsize=10)
            axes[k_idx + 1].set_title(f'Reconstruction with k={k} components', fontsize=10)
            axes[k_idx + 1].grid(True, alpha=0.3)
            axes[k_idx + 1].legend()
    
    axes[-1].set_xlabel('Voltage Point Index', fontsize=10)
    
    output_file = os.path.join(OUTPUT_DIR_FIGURES, f"pca_reconstruction_example_alpha_dqdv_{idx+1}.png")
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved example {idx+1} to {output_file}")
    plt.close()


# ============================================================================
# STEP 11: Save PCA artifacts
# ============================================================================

print("\n[Step 11] Saving PCA artifacts...")

# Save PCA object
pca_file = os.path.join(OUTPUT_DIR_PCA, "alpha_dqdv_pca.joblib")
joblib.dump(pca, pca_file)
print(f"  ✓ PCA object: {pca_file}")

# Save mean curve
mean_file = os.path.join(OUTPUT_DIR_PCA, "alpha_dqdv_mean_curve.npy")
np.save(mean_file, mean_curve)
print(f"  ✓ Mean curve: {mean_file}")

# Save explained variance ratio
evr_file = os.path.join(OUTPUT_DIR_PCA, "alpha_dqdv_explained_variance_ratio.npy")
np.save(evr_file, pca.explained_variance_ratio_)
print(f"  ✓ Explained variance ratio: {evr_file}")

# Save cumulative explained variance
cumvar_file = os.path.join(OUTPUT_DIR_PCA, "alpha_dqdv_cumulative_explained_variance.npy")
np.save(cumvar_file, cumsum_var)
print(f"  ✓ Cumulative explained variance: {cumvar_file}")


# ============================================================================
# STEP 12: Save PCA coefficients for all splits
# ============================================================================

print("\n[Step 12] Saving PCA coefficients for all splits...")

# Get metadata columns
metadata_cols = ['sample_id', 'cell_id', 'cycle_number', 'diagnostic', 'temperature_c', 'state_id', 'capacity_target', 'SoH']
eis_cols = [col for col in df.columns if col.startswith('z_re_') or col.startswith('z_im_')]

# Build result dataframes for each split
def build_coeff_df(df_split, coeffs_split, split_name):
    """Build dataframe with metadata, EIS, and PCA coefficients."""
    result_df = df_split[metadata_cols + eis_cols].copy()
    result_df['split'] = split_name
    
    # Add PCA coefficients
    for i in range(coeffs_split.shape[1]):
        result_df[f"pc_{i+1}"] = coeffs_split[:, i]
    
    return result_df

df_train_coeff = build_coeff_df(df_train, coeffs_train, 'train')
df_val_coeff = build_coeff_df(df_val, coeffs_val, 'val')
df_test_coeff = build_coeff_df(df_test, coeffs_test, 'test')

# Combine all splits
result_df = pd.concat([df_train_coeff, df_val_coeff, df_test_coeff], axis=0, ignore_index=True)

# Save to CSV
coeff_file = os.path.join(DATA_PROCESSED_DIR, "alpha_dqdv_pca_coeffs.csv")
result_df.to_csv(coeff_file, index=False)
print(f"  ✓ PCA coefficients saved: {coeff_file}")
print(f"    Total shape: ({result_df.shape[0]}, {result_df.shape[1]})")
print(f"    Train: {df_train_coeff.shape[0]} samples")
print(f"    Val:   {df_val_coeff.shape[0]} samples")
print(f"    Test:  {df_test_coeff.shape[0]} samples")
print(f"    Metadata columns: {len(metadata_cols)}")
print(f"    EIS columns: {len(eis_cols)}")
print(f"    PCA coefficient columns: {coeffs_train.shape[1]}")


# ============================================================================
# STEP 13: Save split mapping
# ============================================================================

print("\n[Step 13] Saving split mapping...")

split_mapping = {
    'train_indices': df_train.index.tolist(),
    'val_indices': df_val.index.tolist(),
    'test_indices': df_test.index.tolist(),
    'train_cells': sorted(train_cells) if isinstance(train_cells, list) else sorted(train_cells.tolist()),
    'val_cells': sorted(val_cells) if isinstance(val_cells, list) else sorted(val_cells.tolist()),
    'test_cells': sorted(test_cells) if isinstance(test_cells, list) else sorted(test_cells.tolist()),
}

split_file = os.path.join(DATA_PROCESSED_DIR, "alpha_dqdv_split_mapping.json")
with open(split_file, 'w') as f:
    json.dump(split_mapping, f, indent=2)
print(f"  ✓ Split mapping saved: {split_file}")


# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 79)
print("PCA ANALYSIS COMPLETE")
print("=" * 79)

print("\nData Split Summary:")
print(f"  Train: {df_train.shape[0]} samples from {len(train_cells)} cells")
print(f"  Val:   {df_val.shape[0]} samples from {len(val_cells)} cells")
print(f"  Test:  {df_test.shape[0]} samples from {len(test_cells)} cells")

print("\nPCA Summary:")
print(f"  Curve points: {N_CURVE_POINTS}")
print(f"  PCA components: {n_components}")
print(f"  Variance explained (2 PCs): {cumsum_var[1]:.2%}")
print(f"  Variance explained (3 PCs): {cumsum_var[min(2, len(cumsum_var)-1)]:.2%}")
print(f"  Variance explained (4 PCs): {cumsum_var[min(3, len(cumsum_var)-1)]:.2%}")
print(f"  Variance explained (5 PCs): {cumsum_var[min(4, len(cumsum_var)-1)]:.2%}")
print(f"  Variance explained (6 PCs): {cumsum_var[min(5, len(cumsum_var)-1)]:.2%}")
print(f"  Variance explained (7 PCs): {cumsum_var[min(6, len(cumsum_var)-1)]:.2%}")

print("\nOutputs:")
print(f"  PCA artifacts: {OUTPUT_DIR_PCA}/")
print(f"  Figures: {OUTPUT_DIR_FIGURES}/")
print(f"  Coefficients (all splits): {coeff_file}")
print(f"  Split mapping: {split_file}")

print("\n" + "=" * 79)
