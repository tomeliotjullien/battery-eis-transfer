"""
PCA Analysis of EV dQ/dV Battery Curves
with Train/Val/Test Split using EV Cap-V split mapping (no data leakage)

This script performs dimensionality reduction on EV differential Q-V curves
using Principal Component Analysis (PCA). Importantly, it uses the SAME
train/val/test split as the EV Cap-V analysis to maintain consistency
across measurement types within the same dataset.

Curves have 400 voltage points (dqdv_V_1 to dqdv_V_400)

Split mapping is loaded from: data/processed/ev_capv_split_mapping.json
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import joblib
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

# Color mapping for reconstruction k values
k_colors = {
    1: STANFORD_COLORS['cardinal_red_dark'],
    2: STANFORD_COLORS['spirited'],
    5: STANFORD_COLORS['sky'],
    10: STANFORD_COLORS['palo_verde']
}


# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_FILE = "battery_eis_transfer/data/finetune_data_curve_dQ_clean.csv"
SPLIT_MAPPING_FILE = "battery_eis_transfer/data/processed/capv_split_mapping.json"

OUTPUT_DIR_PCA = "battery_eis_transfer/outputs/pca"
OUTPUT_DIR_FIGURES = "battery_eis_transfer/outputs/figures"
DATA_PROCESSED_DIR = "battery_eis_transfer/data/processed"

# Train/Val/Test split ratios (applied from loaded split mapping)
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Number of curve points for dQ/dV
N_CURVE_POINTS = 400

# Reconstruction error analysis
RECONSTRUCTION_K_VALUES = [1, 2, 5, 10]


# ============================================================================
# STEP 1: Create output directories
# ============================================================================

print("=" * 79)
print("PCA ANALYSIS OF EV dQ/dV BATTERY CURVES")
print("with Train/Val/Test Split from EV Cap-V (no data leakage)")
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
# STEP 2b: Load cycle_number from Cap-V data via merge
# ============================================================================

print(f"\n[Step 2b] Loading cycle_number from Cap-V source data...")

# Load Cap-V source to get cycle_number
capv_source_file = "battery_eis_transfer/data/finetune_data_curve_clean.csv"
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
    print(f"  ✓ Loaded cycle_number from Cap-V data")
    print(f"    Samples with cycle_number: {samples_with_cycle} / {len(df)}")
    if samples_with_cycle > 0:
        print(f"    Cycle number range: {df['cycle_number'].min():.0f} - {df['cycle_number'].max():.0f}")
else:
    print(f"  ⚠ Cap-V source file not found at {capv_source_file}")
    # Fallback: use diagnostic as cycle_number
    df['cycle_number'] = df['diagnostic']
    print(f"  ℹ Using diagnostic column as cycle_number instead")


# ============================================================================
# STEP 3: Load split mapping from EV Cap-V analysis
# ============================================================================

print(f"\n[Step 3] Loading split mapping from EV Cap-V analysis...")

if not os.path.exists(SPLIT_MAPPING_FILE):
    print(f"  ⚠ Warning: Split mapping file not found at {SPLIT_MAPPING_FILE}")
    print(f"  ⚠ This file should be generated by fit_pca_capv.py")
    print(f"  ⚠ Proceeding with default 70/15/15 split by cell_id...")
    
    # Fallback: use default split
    unique_cells = df['cell_id'].unique().tolist()
    n_cells = len(unique_cells)
    
    # Ensure at least 1 cell per split if possible
    if n_cells >= 3:
        train_count = max(1, int(n_cells * TRAIN_FRACTION))
        val_count = max(1, int(n_cells * VAL_FRACTION))
        test_count = n_cells - train_count - val_count
        # If test_count is 0 but we have room, give test 1 cell
        if test_count == 0 and n_cells >= 3:
            train_count = n_cells - 2
            val_count = 1
            test_count = 1
    else:
        # For very small datasets
        train_count = max(1, n_cells - 1)
        val_count = 1 if n_cells >= 2 else 0
        test_count = 0
    
    train_cells = unique_cells[:train_count]
    val_cells = unique_cells[train_count:train_count + val_count]
    test_cells = unique_cells[train_count + val_count:]
else:
    with open(SPLIT_MAPPING_FILE, 'r') as f:
        split_mapping = json.load(f)
    
    train_cells = split_mapping['train_cell_ids']
    val_cells = split_mapping['val_cell_ids']
    test_cells = split_mapping['test_cell_ids']
    
    print(f"  ✓ Loaded split mapping from EV Cap-V analysis")
    print(f"    Train cells: {train_cells}")
    print(f"    Val cells: {val_cells}")
    print(f"    Test cells: {test_cells}")


# ============================================================================
# STEP 4: Apply split to dQ/dV data
# ============================================================================

print("\n[Step 4] Applying split to EV dQ/dV data...")
print("\n" + "=" * 60)
print("Data Split from EV Cap-V (no leakage)")
print("=" * 60)

train_mask = df['cell_id'].isin(train_cells)
val_mask = df['cell_id'].isin(val_cells)
test_mask = df['cell_id'].isin(test_cells)

df_train = df[train_mask].reset_index(drop=True)
df_val = df[val_mask].reset_index(drop=True)
df_test = df[test_mask].reset_index(drop=True)

print(f"\nTrain cells: {sorted(train_cells)}")
print(f"  Shape: {df_train.shape[0]} samples")
print(f"\nVal cells: {sorted(val_cells)}")
print(f"  Shape: {df_val.shape[0]} samples")
print(f"\nTest cells: {sorted(test_cells)}")
print(f"  Shape: {df_test.shape[0]} samples")
print(f"\nTotal samples: {df_train.shape[0] + df_val.shape[0] + df_test.shape[0]}")


# ============================================================================
# STEP 5: Identify dQ/dV curve columns
# ============================================================================

print("\n[Step 5] Identifying dQ/dV curve columns...")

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
# STEP 6: Build curve matrices from train/val/test data
# ============================================================================

print("\n[Step 6] Building curve matrix from TRAIN data...")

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
# STEP 7: Fit PCA on TRAIN data
# ============================================================================

print("\n[Step 7] Fitting PCA on TRAIN data...")

# Fit PCA on centered training data (keep all components)
pca = PCA(n_components=None)
pca.fit(S_train_centered)

n_components = pca.n_components_
print(f"  ✓ PCA fitted on {S_train.shape[0]} training samples")
print(f"    Number of components: {n_components}")
print(f"    Explained variance (first 5): {pca.explained_variance_ratio_[:5]}")


# ============================================================================
# STEP 8: Transform all splits to PCA space
# ============================================================================

print("\n[Step 8] Transforming all splits to PCA space...")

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
# STEP 9: Compute cumulative explained variance and reconstruction error
# ============================================================================

print("\n[Step 9] Computing explained variance and reconstruction metrics...")

cumsum_var = np.cumsum(pca.explained_variance_ratio_)
print(f"  ✓ Cumulative explained variance computed")
print(f"    Variance explained (5 PCs): {cumsum_var[4]:.4f}")
print(f"    Variance explained (10 PCs): {cumsum_var[min(9, len(cumsum_var)-1)]:.4f}")

# Reconstruction error analysis for different k values
print(f"\n  Reconstruction Error Analysis (TRAIN set):")

if S_train.shape[0] > 0:
    print(f"  {'k':<5} | {'MSE':<15} | {'RMSE':<15}")
    print(f"  {'-'*35}")
    
    for k in RECONSTRUCTION_K_VALUES:
        if k <= n_components:
            # Use only first k components
            coeffs_k = coeffs_train[:, :k]
            
            # Reconstruct using inverse transform
            S_reconstructed = pca.inverse_transform(
                np.hstack([coeffs_k, np.zeros((coeffs_k.shape[0], n_components - k))])
            )
            
            # Compute reconstruction error
            mse = np.mean((S_train_centered - S_reconstructed) ** 2)
            rmse = np.sqrt(mse)
            
            print(f"  {k:<5} | {mse:<15.6f} | {rmse:<15.6f}")
else:
    print(f"  ⚠ Train set is empty, skipping reconstruction error analysis")


# ============================================================================
# STEP 10: Plot cumulative explained variance
# ============================================================================

print("\n[Step 10] Plotting cumulative explained variance...")

fig, ax = plt.subplots(figsize=(12, 7))
fig.patch.set_facecolor('white')

ax.plot(range(1, min(51, len(cumsum_var) + 1)), cumsum_var[:50], marker='o', linestyle='-', 
       linewidth=2.5, markersize=7, color=STANFORD_COLORS['palo_verde'], 
       markerfacecolor=STANFORD_COLORS['palo_verde_light'], 
       markeredgecolor=STANFORD_COLORS['palo_verde_dark'], markeredgewidth=1.5, label='Full PCA Model')

# Highlight the k values we use for reconstruction
highlight_k = [1, 2, 5, 10]
for k in highlight_k:
    if k <= len(cumsum_var):
        ax.plot(k, cumsum_var[k-1], 'o', markersize=12, color=k_colors[k], 
               markeredgecolor=STANFORD_COLORS['black'], markeredgewidth=2, zorder=5)
        ax.text(k, cumsum_var[k-1] + 0.03, f'{cumsum_var[k-1]:.1%}', 
               ha='center', fontsize=10, fontweight='bold')

# Add highlighted region for 10 PCs
ax.axvline(x=10, color=STANFORD_COLORS['cardinal_red'], linestyle='--', linewidth=2, alpha=0.6)
ax.fill_between([0, 10], 0, 1, alpha=0.1, color=STANFORD_COLORS['cardinal_red'])

ax.set_xlabel('Number of Components', fontsize=13, fontweight='bold')
ax.set_ylabel('Cumulative Explained Variance Ratio', fontsize=13, fontweight='bold')
ax.set_title('EV dQ/dV: Cumulative Explained Variance by PCA', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
ax.set_ylim([0, 1.05])
ax.set_facecolor('#FAFAFA')
ax.legend(fontsize=11, loc='lower right', framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])

output_file = os.path.join(OUTPUT_DIR_FIGURES, "pca_cumulative_explained_variance_ev_dqdv.png")
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  ✓ Saved to {output_file}")
plt.close()


# ============================================================================
# STEP 11: Plot reconstruction examples
# ============================================================================

print("\n[Step 11] Plotting reconstruction examples from TRAIN data...")

# Select 3 random samples from train set
np.random.seed(42)
sample_indices = np.random.choice(S_train.shape[0], size=3, replace=False)

# Voltage range for x-axis (2.5V to 4.18V with 400 points)
voltage_values = np.linspace(2.5, 4.18, N_CURVE_POINTS)

for idx, sample_idx in enumerate(sample_indices):
    fig = plt.figure(figsize=(14, 12))
    fig.patch.set_facecolor('white')
    
    # Create grid: 4 rows, 1 column for subplots
    gs = fig.add_gridspec(4, 1, hspace=0.4)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    
    original = S_train[sample_idx]
    
    # Plot each reconstruction with RMSE
    rmse_values = {}
    for k_idx, k in enumerate(RECONSTRUCTION_K_VALUES):
        ax = axes[k_idx]
        
        if k <= n_components:
            coeffs_k = coeffs_train[sample_idx, :k]
            coeffs_full = np.hstack([coeffs_k, np.zeros(n_components - k)])
            reconstructed = mean_curve + pca.inverse_transform(coeffs_full.reshape(1, -1))[0]
            
            # Calculate RMSE
            rmse = np.sqrt(np.mean((original - reconstructed) ** 2))
            rmse_values[k] = rmse
            
            # Plot original - consistent color across all subplots
            ax.plot(voltage_values, original, linewidth=2.5, color=STANFORD_COLORS['palo_alto'], 
                   label='Ground Truth', alpha=0.85, zorder=2)
            
            # Plot reconstruction - consistent color across all subplots
            ax.plot(voltage_values, reconstructed, linewidth=2.5, color=STANFORD_COLORS['cardinal_red'], 
                   label=f'Reconstructed ({k} PC)', linestyle='--', alpha=0.85, zorder=2)
            
            # Styling
            ax.set_ylabel('dQ/dV', fontsize=12, fontweight='bold')
            ax.set_xlabel('Voltage (V)', fontsize=12, fontweight='bold')
            ax.set_title(f'{k} Principal Component(s) - RMSE: {rmse:.6f}', 
                        fontsize=13, fontweight='bold', color=STANFORD_COLORS['black'])
            
            ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
            ax.set_facecolor('#FAFAFA')
            ax.legend(fontsize=11, loc='upper right', framealpha=0.95, 
                     edgecolor=STANFORD_COLORS['cool_grey'])
            
            # Set x-axis limits to voltage range
            ax.set_xlim([2.5, 4.18])
    
    # Add overall title with sample info
    fig.suptitle(f'EV dQ/dV Curve Reconstruction - Sample {sample_idx} (Cell ID: {df_train.iloc[sample_idx]["cell_id"]})', 
                fontsize=15, fontweight='bold', y=0.995)
    
    output_file = os.path.join(OUTPUT_DIR_FIGURES, f"pca_reconstruction_example_ev_dqdv_{idx+1}.png")
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved example {idx+1} to {output_file}")
    print(f"    Sample {sample_idx}: RMSE values - 1PC: {rmse_values[1]:.6f}, "
          f"2PC: {rmse_values[2]:.6f}, 5PC: {rmse_values[5]:.6f}, 10PC: {rmse_values[10]:.6f}")
    plt.close()


# ============================================================================
# STEP 12: Save PCA artifacts
# ============================================================================

print("\n[Step 12] Saving PCA artifacts...")

# Save PCA object
pca_file = os.path.join(OUTPUT_DIR_PCA, "ev_dqdv_pca.joblib")
joblib.dump(pca, pca_file)
print(f"  ✓ PCA object: {pca_file}")

# Save mean curve
mean_file = os.path.join(OUTPUT_DIR_PCA, "ev_dqdv_mean_curve.npy")
np.save(mean_file, mean_curve)
print(f"  ✓ Mean curve: {mean_file}")

# Save explained variance ratio
evr_file = os.path.join(OUTPUT_DIR_PCA, "ev_dqdv_explained_variance_ratio.npy")
np.save(evr_file, pca.explained_variance_ratio_)
print(f"  ✓ Explained variance ratio: {evr_file}")

# Save cumulative explained variance
cumvar_file = os.path.join(OUTPUT_DIR_PCA, "ev_dqdv_cumulative_explained_variance.npy")
np.save(cumvar_file, cumsum_var)
print(f"  ✓ Cumulative explained variance: {cumvar_file}")


# ============================================================================
# STEP 13: Save PCA coefficients for all splits
# ============================================================================

print("\n[Step 13] Saving PCA coefficients for all splits...")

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
coeff_file = os.path.join(DATA_PROCESSED_DIR, "ev_dqdv_pca_coeffs.csv")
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
# STEP 14: Save split mapping
# ============================================================================

print("\n[Step 14] Saving split mapping...")

split_mapping = {
    'train_indices': df_train.index.tolist(),
    'val_indices': df_val.index.tolist(),
    'test_indices': df_test.index.tolist(),
    'train_cells': sorted(train_cells) if isinstance(train_cells, list) else sorted(train_cells),
    'val_cells': sorted(val_cells) if isinstance(val_cells, list) else sorted(val_cells),
    'test_cells': sorted(test_cells) if isinstance(test_cells, list) else sorted(test_cells),
}

split_file = os.path.join(DATA_PROCESSED_DIR, "ev_dqdv_split_mapping.json")
with open(split_file, 'w') as f:
    json.dump(split_mapping, f, indent=2)
print(f"  ✓ Split mapping saved: {split_file}")


# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 79)
print("PCA ANALYSIS COMPLETE")
print("=" * 79)

print("\nData Split Summary (from EV Cap-V analysis):")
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
print(f"  Variance explained (8 PCs): {cumsum_var[min(7, len(cumsum_var)-1)]:.2%}")

print("\nOutputs:")
print(f"  PCA artifacts: {OUTPUT_DIR_PCA}/")
print(f"  Figures: {OUTPUT_DIR_FIGURES}/")
print(f"  Coefficients (all splits): {coeff_file}")
print(f"  Split mapping: {split_file}")

print("\n" + "=" * 79)
