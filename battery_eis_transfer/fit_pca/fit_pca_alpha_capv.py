"""
PCA analysis of Alpha Capacity(V) battery curves.

This script performs Principal Component Analysis on Alpha Capacity(V) curves to:
- Fit PCA to compress curve data
- Analyze explained variance
- Compute reconstruction errors
- Save PCA artifacts and coefficients
- Generate diagnostic plots

The script assumes curves are centered but NOT standardized before PCA.

Input:  data/alpha_finetune_data_curve_Q_clean.csv (or .parquet)
Output: outputs/pca/ (artifacts)
        outputs/figures/ (plots)
        data/processed/alpha_capv_pca_coeffs.csv (coefficients)
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import joblib
from typing import Tuple, List, Optional
import re


# ============================================================================
# Configuration
# ============================================================================

# Input data path (CSV or parquet)
INPUT_PATH = Path(__file__).parent.parent / "data" / "alpha_finetune_data_curve_Q_clean.csv"

# Output directories
OUTPUT_DIR_PCA = Path(__file__).parent.parent / "outputs" / "pca"
OUTPUT_DIR_FIGURES = Path(__file__).parent.parent / "outputs" / "figures"
OUTPUT_DIR_PROCESSED = Path(__file__).parent.parent / "data" / "processed"

# PCA settings
N_COMPONENTS = None  # None = keep all components, can also set to integer

# Train/Val/Test split (fractions)
TRAIN_FRACTION = 0.8
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1

# Candidate numbers of components for reconstruction analysis
RECONSTRUCTION_K_LIST = [1, 2, 3, 4, 10]

# Number of example curves to plot
N_EXAMPLES = 3


# ============================================================================
# Helper Functions: Data Loading
# ============================================================================

def split_by_cell_id(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    random_state: int = 42,
) -> dict:
    """
    Split data by cell_id to avoid data leakage.
    
    Groups all samples from the same cell_id together, then randomly assigns
    each cell_id group to train/val/test splits.
    
    Args:
        df: DataFrame with 'cell_id' column
        train_frac: Fraction of cell_id groups for training
        val_frac: Fraction of cell_id groups for validation
        test_frac: Fraction of cell_id groups for testing
        random_state: Random seed for reproducibility
    
    Returns:
        Dict with keys 'train', 'val', 'test' containing split DataFrames
    """
    np.random.seed(random_state)
    
    # Get unique cell_ids
    unique_cells = df['cell_id'].unique()
    n_cells = len(unique_cells)
    
    # Randomly shuffle cell_ids
    shuffled_cells = np.random.permutation(unique_cells)
    
    # Calculate split points (using floor to be conservative)
    train_count = max(1, int(n_cells * train_frac))
    val_count = max(1, int(n_cells * val_frac)) if n_cells > train_count else 0
    test_count = n_cells - train_count - val_count
    
    train_cells = shuffled_cells[:train_count]
    val_start = train_count
    val_end = train_count + val_count
    val_cells = shuffled_cells[val_start:val_end]
    test_cells = shuffled_cells[val_end:]
    
    # Create split DataFrames
    split_dict = {
        'train': df[df['cell_id'].isin(train_cells)].reset_index(drop=True),
        'val': df[df['cell_id'].isin(val_cells)].reset_index(drop=True) if len(val_cells) > 0 else pd.DataFrame(),
        'test': df[df['cell_id'].isin(test_cells)].reset_index(drop=True) if len(test_cells) > 0 else pd.DataFrame(),
    }
    
    # Print split info
    print(f"\n{'='*60}")
    print(f"Data Split by Cell ID (no leakage)")
    print(f"{'='*60}")
    print(f"Total cells: {n_cells}")
    print(f"  Train cells: {len(train_cells)} -> {len(split_dict['train'])} samples")
    print(f"  Val cells:   {len(val_cells)} -> {len(split_dict['val'])} samples")
    print(f"  Test cells:  {len(test_cells)} -> {len(split_dict['test'])} samples")
    print(f"Total samples: {len(df)}")
    
    return split_dict


def load_table(path: str | Path) -> pd.DataFrame:
    """
    Load a CSV or parquet file into a pandas DataFrame.
    
    Args:
        path: Path to CSV or parquet file
    
    Returns:
        pandas DataFrame with loaded data
    
    Raises:
        ValueError: If file format is not supported
        FileNotFoundError: If file does not exist
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    elif path.suffix.lower() in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}. Use .csv or .parquet")


# ============================================================================
# Helper Functions: Curve Column Detection
# ============================================================================

def get_capv_columns(df: pd.DataFrame) -> List[str]:
    """
    Identify and sort Capacity(V) curve columns.
    
    Finds columns matching pattern "cap_V_*" and sorts them
    numerically by the integer suffix.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Sorted list of Capacity(V) column names
    
    Raises:
        ValueError: If no cap_V columns found
    """
    # Find columns starting with "cap_V_"
    capv_cols = [col for col in df.columns if col.startswith("cap_V_")]
    
    if not capv_cols:
        raise ValueError(
            f"No columns starting with 'cap_V_' found. "
            f"Available columns: {df.columns.tolist()}"
        )
    
    # Extract numeric suffix and sort numerically
    def get_numeric_suffix(col_name: str) -> int:
        """Extract numeric suffix from cap_V_N format."""
        match = re.match(r"cap_V_(\d+)", col_name)
        if match:
            return int(match.group(1))
        else:
            raise ValueError(f"Cannot parse numeric suffix from: {col_name}")
    
    capv_cols_sorted = sorted(capv_cols, key=get_numeric_suffix)
    
    return capv_cols_sorted


# ============================================================================
# Helper Functions: Metrics
# ============================================================================

def compute_rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Compute Root Mean Squared Error.
    
    Args:
        original: Original curves, shape (n_samples, n_points)
        reconstructed: Reconstructed curves, same shape
    
    Returns:
        RMSE value (mean over all points and samples)
    """
    mse = np.mean((original - reconstructed) ** 2)
    rmse = np.sqrt(mse)
    return rmse


def compute_mae(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Compute Mean Absolute Error.
    
    Args:
        original: Original curves, shape (n_samples, n_points)
        reconstructed: Reconstructed curves, same shape
    
    Returns:
        MAE value (mean over all points and samples)
    """
    mae = np.mean(np.abs(original - reconstructed))
    return mae


# ============================================================================
# Helper Functions: PCA Operations
# ============================================================================

def reconstruct_from_pca(
    pca: PCA,
    coeffs: np.ndarray,
    n_components: int,
    mean_curve: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Reconstruct curves from PCA coefficients using first n_components.
    
    Args:
        pca: Fitted PCA object
        coeffs: PCA coefficients, shape (n_samples, n_components_full)
        n_components: Number of components to use for reconstruction
        mean_curve: Mean curve for centering (if None, uses pca.mean_)
    
    Returns:
        Reconstructed curves, shape (n_samples, n_features)
    """
    # Use only the first n_components
    coeffs_trunc = coeffs[:, :n_components]
    
    # Reconstruct: coeffs @ components.T + mean
    reconstructed = coeffs_trunc @ pca.components_[:n_components, :]
    
    # Add mean back
    if mean_curve is not None:
        reconstructed = reconstructed + mean_curve
    else:
        reconstructed = reconstructed + pca.mean_
    
    return reconstructed


# ============================================================================
# Main Function
# ============================================================================

def main():
    """
    Main pipeline for PCA analysis of Alpha Capacity(V) battery curves with train/val/test split.
    
    Pipeline:
    1. Create output directories
    2. Load data
    3. Split by cell_id (avoid data leakage)
    4. Identify curve columns
    5. Extract curves and center (on TRAIN data only)
    6. Fit PCA (on TRAIN data only)
    7. Compute explained variance (from TRAIN fit)
    8. Plot cumulative explained variance
    9. Transform all splits using fitted PCA
    10. Analyze reconstruction (on TRAIN data)
    11. Plot reconstruction examples (from TRAIN data)
    12. Save PCA artifacts
    13. Save PCA coefficients for all splits
    14. Save split mapping
    """
    
    print("\n" + "=" * 70)
    print("PCA ANALYSIS OF ALPHA CAPACITY(V) BATTERY CURVES")
    print("with Train/Val/Test Split (no data leakage)")
    print("=" * 70)
    
    # ========================================================================
    # Step 1: Create output directories
    # ========================================================================
    print(f"\n[Step 1] Creating output directories...")
    
    OUTPUT_DIR_PCA.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR_FIGURES.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR_PROCESSED.mkdir(parents=True, exist_ok=True)
    
    print(f"  ✓ Output directories ready")
    
    # ========================================================================
    # Step 2: Load data
    # ========================================================================
    print(f"\n[Step 2] Loading data from {INPUT_PATH}...")
    
    df = load_table(INPUT_PATH)
    print(f"  ✓ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    
    # ========================================================================
    # Step 3: Split by cell_id (no data leakage)
    # ========================================================================
    print(f"\n[Step 3] Splitting data by cell_id...")
    
    split_dict = split_by_cell_id(
        df,
        train_frac=TRAIN_FRACTION,
        val_frac=VAL_FRACTION,
        test_frac=TEST_FRACTION,
        random_state=41,
    )
    
    df_train = split_dict['train']
    df_val = split_dict['val']
    df_test = split_dict['test']
    
    # ========================================================================
    # Step 4: Identify curve columns
    # ========================================================================
    print(f"\n[Step 4] Identifying Capacity(V) curve columns...")
    
    capv_cols = get_capv_columns(df_train)
    n_points = len(capv_cols)
    
    print(f"  ✓ Found {n_points} curve columns")
    print(f"    First: {capv_cols[0]}")
    print(f"    Last:  {capv_cols[-1]}")
    
    # ========================================================================
    # Step 5: Build and center curve matrix (on TRAIN only)
    # ========================================================================
    print(f"\n[Step 5] Building curve matrix from TRAIN data...")
    
    S_train = df_train[capv_cols].values.astype(np.float64)
    S_val = df_val[capv_cols].values.astype(np.float64)
    S_test = df_test[capv_cols].values.astype(np.float64)
    
    print(f"  ✓ Train curve matrix shape: {S_train.shape}")
    print(f"  ✓ Val curve matrix shape: {S_val.shape}")
    print(f"  ✓ Test curve matrix shape: {S_test.shape}")
    
    # Center using TRAIN mean only (prevent val/test data leakage)
    mean_curve = S_train.mean(axis=0)
    S_train_centered = S_train - mean_curve
    S_val_centered = S_val - mean_curve
    S_test_centered = S_test - mean_curve
    
    print(f"  ✓ Curves centered using TRAIN mean")
    print(f"    Mean curve min: {mean_curve.min():.4f}")
    print(f"    Mean curve max: {mean_curve.max():.4f}")
    print(f"    Mean curve range: {mean_curve.max() - mean_curve.min():.4f}")
    
    # ========================================================================
    # Step 6: Fit PCA (on TRAIN data only)
    # ========================================================================
    print(f"\n[Step 6] Fitting PCA on TRAIN data...")
    
    pca = PCA(n_components=N_COMPONENTS)
    pca.fit(S_train_centered)
    
    print(f"  ✓ PCA fitted on {len(df_train)} training samples")
    print(f"    Number of components: {pca.n_components_}")
    print(f"    Explained variance (first 5): {pca.explained_variance_ratio_[:5]}")
    
    # ========================================================================
    # Step 7: Compute explained variance
    # ========================================================================
    print(f"\n[Step 7] Computing explained variance metrics...")
    
    evr = pca.explained_variance_ratio_
    cumsum_evr = np.cumsum(evr)
    
    print(f"  ✓ Explained variance ratio computed")
    print(f"\n  Cumulative explained variance by number of components:")
    print(f"  {'Components':>12} | {'Cum. Var. (%)':>15}")
    print(f"  {'-' * 12}-+-{'-' * 15}")
    
    for k in [1, 2, 3, 5, 8, 10, 15, 20, pca.n_components_]:
        if k <= pca.n_components_:
            cum_var_pct = cumsum_evr[k - 1] * 100
            print(f"  {k:>12} | {cum_var_pct:>14.2f}%")
    
    # ========================================================================
    # Step 8: Plot cumulative explained variance
    # ========================================================================
    print(f"\n[Step 8] Plotting cumulative explained variance...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    n_comps = np.arange(1, pca.n_components_ + 1)
    ax.plot(n_comps, cumsum_evr * 100, "b-", linewidth=2, label="Cumulative")
    ax.axhline(y=95, color="r", linestyle="--", label="95% threshold")
    ax.axhline(y=90, color="orange", linestyle="--", label="90% threshold")
    
    ax.set_xlabel("Number of Principal Components", fontsize=12)
    ax.set_ylabel("Cumulative Explained Variance (%)", fontsize=12)
    ax.set_title("PCA: Cumulative Explained Variance for Alpha Capacity(V) Curves (fitted on TRAIN)", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    
    fig_path = OUTPUT_DIR_FIGURES / "pca_cumulative_explained_variance_alpha_capv.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Saved to {fig_path}")
    
    # ========================================================================
    # Step 9: Transform all splits using fitted PCA
    # ========================================================================
    print(f"\n[Step 9] Transforming all splits to PCA coefficients...")
    
    coeffs_train = pca.transform(S_train_centered)
    coeffs_val = pca.transform(S_val_centered) if len(df_val) > 0 else np.array([]).reshape(0, pca.n_components_)
    coeffs_test = pca.transform(S_test_centered) if len(df_test) > 0 else np.array([]).reshape(0, pca.n_components_)
    
    print(f"  ✓ Transform complete")
    print(f"    Train coefficients shape: {coeffs_train.shape}")
    print(f"    Val coefficients shape: {coeffs_val.shape}")
    print(f"    Test coefficients shape: {coeffs_test.shape}")
    
    # ========================================================================
    # Step 10: Reconstruction analysis (on TRAIN data only)
    # ========================================================================
    print(f"\n[Step 10] Analyzing reconstruction errors on TRAIN data...")
    print(f"\n  Reconstruction Error Analysis (TRAIN SET):")
    print(f"  {'K':>5} | {'RMSE':>12} | {'MAE':>12}")
    print(f"  {'-' * 5}-+-{'-' * 12}-+-{'-' * 12}")
    
    reconstruction_metrics = {}
    
    for k in RECONSTRUCTION_K_LIST:
        if k > pca.n_components_:
            continue
        
        S_recon = reconstruct_from_pca(pca, coeffs_train, k, mean_curve)
        
        rmse = compute_rmse(S_train, S_recon)
        mae = compute_mae(S_train, S_recon)
        
        reconstruction_metrics[k] = {"rmse": rmse, "mae": mae}
        
        print(f"  {k:>5} | {rmse:>12.6f} | {mae:>12.6f}")
    
    # ========================================================================
    # Step 11: Plot reconstruction examples (from TRAIN data)
    # ========================================================================
    print(f"\n[Step 11] Plotting reconstruction examples from TRAIN data...")
    
    n_examples_to_plot = min(N_EXAMPLES, S_train.shape[0])
    voltage_points = np.arange(n_points)
    
    for ex_idx in range(n_examples_to_plot):
        fig, axes = plt.subplots(
            1, len(RECONSTRUCTION_K_LIST),
            figsize=(4 * len(RECONSTRUCTION_K_LIST), 4)
        )
        
        if len(RECONSTRUCTION_K_LIST) == 1:
            axes = [axes]
        
        original_curve = S_train[ex_idx, :]
        
        for ax_idx, k in enumerate(RECONSTRUCTION_K_LIST):
            if k > pca.n_components_:
                continue
            
            ax = axes[ax_idx]
            
            # Reconstruct this curve
            S_recon = reconstruct_from_pca(pca, coeffs_train[ex_idx:ex_idx+1], k, mean_curve)
            recon_curve = S_recon[0, :]
            
            # Plot
            ax.plot(voltage_points, original_curve, "b-", linewidth=2, label="Original")
            ax.plot(voltage_points, recon_curve, "r--", linewidth=2, label=f"Reconstructed (k={k})")
            
            rmse_k = compute_rmse(original_curve[np.newaxis, :], recon_curve[np.newaxis, :])
            
            ax.set_xlabel("Voltage point", fontsize=10)
            ax.set_ylabel("Capacity (Ah)", fontsize=10)
            ax.set_title(f"k={k}\nRMSE={rmse_k:.4f}", fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        fig_path = OUTPUT_DIR_FIGURES / f"pca_reconstruction_example_alpha_capv_{ex_idx+1}.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        
        print(f"  ✓ Saved example {ex_idx+1} to {fig_path}")
    
    # ========================================================================
    # Step 12: Save PCA artifacts
    # ========================================================================
    print(f"\n[Step 12] Saving PCA artifacts...")
    
    # Save PCA object
    pca_path = OUTPUT_DIR_PCA / "alpha_capv_pca.joblib"
    joblib.dump(pca, pca_path)
    print(f"  ✓ PCA object: {pca_path}")
    
    # Save mean curve (fitted on TRAIN)
    mean_path = OUTPUT_DIR_PCA / "alpha_capv_mean_curve.npy"
    np.save(mean_path, mean_curve)
    print(f"  ✓ Mean curve: {mean_path}")
    
    # Save explained variance ratio
    evr_path = OUTPUT_DIR_PCA / "alpha_capv_explained_variance_ratio.npy"
    np.save(evr_path, evr)
    print(f"  ✓ Explained variance ratio: {evr_path}")
    
    # Save cumulative explained variance
    cumsum_path = OUTPUT_DIR_PCA / "alpha_capv_cumulative_explained_variance.npy"
    np.save(cumsum_path, cumsum_evr)
    print(f"  ✓ Cumulative explained variance: {cumsum_path}")
    
    # ========================================================================
    # Step 13: Save PCA coefficients for all splits
    # ========================================================================
    print(f"\n[Step 13] Saving PCA coefficients for all splits...")
    
    metadata_cols = [
        "sample_id", "cell_id", "cycle_number", "temperature_c", 
        "state_id", "capacity_target"
    ]
    
    # Identify EIS columns (z_re_* and z_im_*)
    eis_cols = [col for col in df.columns if col.startswith('z_re_') or col.startswith('z_im_')]
    eis_cols = sorted(eis_cols)  # Sort for consistent ordering
    
    # Keep only metadata columns that exist
    metadata_cols_present = [col for col in metadata_cols if col in df.columns]
    
    # Create result dataframes with metadata, EIS features, and coefficients
    def create_coeffs_df(df_split, coeffs_split, split_name):
        result_df = df_split[metadata_cols_present].copy()
        
        # Add split label
        result_df['split'] = split_name
        
        # Add EIS features
        for col in eis_cols:
            result_df[col] = df_split[col].values
        
        # Add PCA coefficients
        for i in range(coeffs_split.shape[1]):
            result_df[f"pc_{i+1}"] = coeffs_split[:, i]
        
        return result_df
    
    df_train_coeffs = create_coeffs_df(df_train, coeffs_train, 'train')
    df_val_coeffs = create_coeffs_df(df_val, coeffs_val, 'val')
    df_test_coeffs = create_coeffs_df(df_test, coeffs_test, 'test')
    
    # Concatenate all splits
    result_df = pd.concat([df_train_coeffs, df_val_coeffs, df_test_coeffs], 
                          ignore_index=True)
    
    output_coeffs_path = OUTPUT_DIR_PROCESSED / "alpha_capv_pca_coeffs.csv"
    result_df.to_csv(output_coeffs_path, index=False)
    
    print(f"  ✓ PCA coefficients saved: {output_coeffs_path}")
    print(f"    Total shape: {result_df.shape}")
    print(f"    Train: {len(df_train_coeffs)} samples")
    print(f"    Val:   {len(df_val_coeffs)} samples")
    print(f"    Test:  {len(df_test_coeffs)} samples")
    print(f"    Metadata columns: {len(metadata_cols_present)}")
    print(f"    EIS columns: {len(eis_cols)}")
    print(f"    PCA coefficient columns: {coeffs_train.shape[1]}")
    
    # ========================================================================
    # Step 14: Save split mapping
    # ========================================================================
    print(f"\n[Step 14] Saving split mapping...")
    
    split_info = {
        'train_indices': df_train.index.tolist(),
        'val_indices': df_val.index.tolist() if len(df_val) > 0 else [],
        'test_indices': df_test.index.tolist() if len(df_test) > 0 else [],
        'train_sample_ids': df_train['sample_id'].tolist(),
        'val_sample_ids': df_val['sample_id'].tolist() if len(df_val) > 0 else [],
        'test_sample_ids': df_test['sample_id'].tolist() if len(df_test) > 0 else [],
        'train_cell_ids': df_train['cell_id'].unique().tolist(),
        'val_cell_ids': df_val['cell_id'].unique().tolist() if len(df_val) > 0 else [],
        'test_cell_ids': df_test['cell_id'].unique().tolist() if len(df_test) > 0 else [],
    }
    
    split_json_path = OUTPUT_DIR_PROCESSED / "alpha_capv_split_mapping.json"
    import json
    with open(split_json_path, 'w') as f:
        json.dump(split_info, f, indent=2, default=str)
    
    print(f"  ✓ Split mapping saved: {split_json_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("PCA ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nData Split Summary:")
    print(f"  Train: {len(df_train)} samples from {len(split_info['train_cell_ids'])} cells")
    print(f"  Val:   {len(df_val)} samples from {len(split_info['val_cell_ids'])} cells")
    print(f"  Test:  {len(df_test)} samples from {len(split_info['test_cell_ids'])} cells")
    print(f"\nPCA Summary:")
    print(f"  Curve points: {n_points}")
    print(f"  PCA components: {pca.n_components_}")
    print(f"  Variance explained (2 PCs): {cumsum_evr[min(1, len(cumsum_evr)-1)]*100:.2f}%")
    print(f"  Variance explained (3 PCs): {cumsum_evr[min(2, len(cumsum_evr)-1)]*100:.2f}%")
    print(f"\nOutputs:")
    print(f"  PCA artifacts: {OUTPUT_DIR_PCA}/")
    print(f"  Figures: {OUTPUT_DIR_FIGURES}/")
    print(f"  Coefficients (all splits): {output_coeffs_path}")
    print(f"  Split mapping: {split_json_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
