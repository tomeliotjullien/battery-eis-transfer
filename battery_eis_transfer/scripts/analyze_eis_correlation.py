"""
Analyze EIS feature correlations in source and fine-tuning datasets.

This script computes and visualizes correlation matrices for EIS impedance features
in both the source pretraining dataset and the EV fine-tuning dataset.

Outputs:
- correlation_matrix_source.csv: Correlation matrix for source data
- correlation_matrix_finetune.csv: Correlation matrix for fine-tuning data
- correlation_heatmap_source.png: Heatmap visualization for source data
- correlation_heatmap_finetune.png: Heatmap visualization for fine-tuning data
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# Configuration
# ============================================================================

# Data paths
SOURCE_DATA = Path(__file__).parent.parent / "data" / "source_pretrain_clean.csv"
FINETUNE_DATA = Path(__file__).parent.parent / "data" / "finetune_data_soh_clean.csv"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "eis_correlation_analysis"

# EIS feature columns
EIS_RE_COLUMNS = [f"z_re_{i:02d}" for i in range(1, 20)]  # z_re_01 to z_re_19
EIS_IM_COLUMNS = [f"z_im_{i:02d}" for i in range(1, 20)]  # z_im_01 to z_im_19
EIS_COLUMNS = EIS_RE_COLUMNS + EIS_IM_COLUMNS


# ============================================================================
# Helper Functions
# ============================================================================

def load_and_extract_eis(csv_path: Path, name: str) -> pd.DataFrame:
    """
    Load dataset and extract EIS features.
    
    Args:
        csv_path: Path to CSV file
        name: Dataset name for logging
    
    Returns:
        DataFrame with only EIS columns
    """
    print(f"\n[{name}] Loading from: {csv_path}")
    
    if not csv_path.exists():
        raise FileNotFoundError(f"File not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows × {len(df.columns)} columns")
    
    # Extract EIS columns
    missing_cols = [col for col in EIS_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing EIS columns: {missing_cols}")
    
    eis_df = df[EIS_COLUMNS].copy()
    print(f"  Extracted {len(eis_df.columns)} EIS features")
    
    return eis_df


def compute_correlation_matrix(eis_df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix for EIS features.
    
    Args:
        eis_df: DataFrame with EIS features
        name: Dataset name for logging
    
    Returns:
        Correlation matrix (DataFrame)
    """
    print(f"\n[{name}] Computing correlation matrix...")
    
    corr_matrix = eis_df.corr(method='pearson')
    
    print(f"  Correlation matrix shape: {corr_matrix.shape}")
    print(f"  Min correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].min():.4f}")
    print(f"  Max correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].max():.4f}")
    print(f"  Mean correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean():.4f}")
    
    return corr_matrix


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, name: str, save_path: Path) -> None:
    """
    Create and save correlation heatmap.
    
    Args:
        corr_matrix: Correlation matrix (DataFrame)
        name: Dataset name for title
        save_path: Path to save the figure
    """
    print(f"\n[{name}] Creating heatmap...")
    
    fig, ax = plt.subplots(figsize=(16, 14))
    
    # Create heatmap
    sns.heatmap(
        corr_matrix,
        cmap='coolwarm',
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
        annot=False,  # Don't annotate values (too many)
    )
    
    ax.set_title(f"EIS Features Correlation Matrix ({name})", fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("EIS Features", fontsize=12)
    ax.set_ylabel("EIS Features", fontsize=12)
    
    # Rotate labels for readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Heatmap saved to: {save_path}")
    plt.close()


def analyze_correlations(corr_matrix: pd.DataFrame, name: str) -> None:
    """
    Print analysis of correlation patterns.
    
    Args:
        corr_matrix: Correlation matrix (DataFrame)
        name: Dataset name
    """
    print(f"\n[{name}] Correlation Analysis:")
    
    # Get upper triangle (excluding diagonal)
    upper_triangle = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
    
    # Strong correlations (|r| > 0.8)
    strong_corr = upper_triangle[np.abs(upper_triangle) > 0.8]
    print(f"  Strong correlations (|r| > 0.8): {len(strong_corr)} ({100*len(strong_corr)/len(upper_triangle):.1f}%)")
    
    # Moderate correlations (0.5 < |r| <= 0.8)
    moderate_corr = upper_triangle[(np.abs(upper_triangle) > 0.5) & (np.abs(upper_triangle) <= 0.8)]
    print(f"  Moderate correlations (0.5 < |r| <= 0.8): {len(moderate_corr)} ({100*len(moderate_corr)/len(upper_triangle):.1f}%)")
    
    # Weak correlations (|r| <= 0.5)
    weak_corr = upper_triangle[np.abs(upper_triangle) <= 0.5]
    print(f"  Weak correlations (|r| <= 0.5): {len(weak_corr)} ({100*len(weak_corr)/len(upper_triangle):.1f}%)")
    
    # Real vs Imaginary correlations
    re_cols = [i for i in range(19)]  # First 19 columns are z_re
    im_cols = [i for i in range(19, 38)]  # Last 19 columns are z_im
    
    re_im_corr = []
    for i in re_cols:
        for j in im_cols:
            re_im_corr.append(corr_matrix.iloc[i, j])
    
    print(f"  Real vs Imaginary mean correlation: {np.mean(np.abs(re_im_corr)):.4f}")


# ============================================================================
# Main Analysis
# ============================================================================

def main():
    """Main analysis workflow."""
    
    print("\n" + "="*70)
    print("EIS CORRELATION ANALYSIS")
    print("="*70)
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    # ========================================================================
    # Load data
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 1: Load Data")
    print(f"{'='*70}")
    
    source_eis = load_and_extract_eis(SOURCE_DATA, "Source Data")
    finetune_eis = load_and_extract_eis(FINETUNE_DATA, "Fine-tuning Data")
    
    # ========================================================================
    # Compute correlations
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 2: Compute Correlation Matrices")
    print(f"{'='*70}")
    
    source_corr = compute_correlation_matrix(source_eis, "Source Data")
    finetune_corr = compute_correlation_matrix(finetune_eis, "Fine-tuning Data")
    
    # ========================================================================
    # Save correlation matrices
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 3: Save Correlation Matrices")
    print(f"{'='*70}")
    
    source_corr_path = output_dir / "correlation_matrix_source.csv"
    finetune_corr_path = output_dir / "correlation_matrix_finetune.csv"
    
    source_corr.to_csv(source_corr_path)
    finetune_corr.to_csv(finetune_corr_path)
    
    print(f"\n  Source correlation matrix: {source_corr_path}")
    print(f"  Fine-tuning correlation matrix: {finetune_corr_path}")
    
    # ========================================================================
    # Create heatmaps
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 4: Create Visualizations")
    print(f"{'='*70}")
    
    source_heatmap_path = output_dir / "correlation_heatmap_source.png"
    finetune_heatmap_path = output_dir / "correlation_heatmap_finetune.png"
    
    plot_correlation_heatmap(source_corr, "Source Data", source_heatmap_path)
    plot_correlation_heatmap(finetune_corr, "Fine-tuning Data", finetune_heatmap_path)
    
    # ========================================================================
    # Analyze patterns
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Correlation Pattern Analysis")
    print(f"{'='*70}")
    
    analyze_correlations(source_corr, "Source Data")
    analyze_correlations(finetune_corr, "Fine-tuning Data")
    
    # ========================================================================
    # Compare datasets
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 6: Compare Source vs Fine-tuning")
    print(f"{'='*70}")
    
    # Compute correlation of correlation matrices
    source_upper = source_corr.values[np.triu_indices_from(source_corr.values, k=1)]
    finetune_upper = finetune_corr.values[np.triu_indices_from(finetune_corr.values, k=1)]
    
    comparison_corr = np.corrcoef(source_upper, finetune_upper)[0, 1]
    print(f"  Correlation between correlation matrices: {comparison_corr:.4f}")
    
    # Compute differences
    corr_diff = np.abs(source_upper - finetune_upper)
    print(f"  Mean absolute difference in correlations: {np.mean(corr_diff):.4f}")
    print(f"  Max absolute difference in correlations: {np.max(corr_diff):.4f}")
    print(f"  Std dev of differences: {np.std(corr_diff):.4f}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}")
    print("Analysis Complete")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
