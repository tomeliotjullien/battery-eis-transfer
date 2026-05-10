"""
Select EIS features based on correlation analysis to reduce redundancy.

This script identifies highly correlated EIS features and recommends which ones to keep.
Outputs a list of selected feature indices that can be used in the training pipeline.

Methods:
1. Correlation-based: Remove features that are highly correlated (|r| > threshold)
2. Variance-based: Keep features with highest variance
3. PCA-based: Keep features that explain most variance

Outputs:
- selected_features.json: List of selected feature indices
- feature_selection_report.txt: Detailed report with analysis
- correlation_analysis.png: Visualization comparing methods
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA


# ============================================================================
# Configuration
# ============================================================================

# Data path (use source data for feature selection, as it's larger)
SOURCE_DATA = Path(__file__).parent.parent / "data" / "source_pretrain_clean.csv"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "feature_selection"

# Feature selection parameters
CORRELATION_THRESHOLD = 0.95  # Remove features correlated > this (0-1)
VARIANCE_THRESHOLD = 0.95     # Keep features explaining > this % of variance (0-1)
MIN_FEATURES = 10             # Minimum features to keep


# ============================================================================
# EIS Features
# ============================================================================

EIS_RE_COLUMNS = [f"z_re_{i:02d}" for i in range(1, 20)]  # z_re_01 to z_re_19
EIS_IM_COLUMNS = [f"z_im_{i:02d}" for i in range(1, 20)]  # z_im_01 to z_im_19
EIS_COLUMNS = EIS_RE_COLUMNS + EIS_IM_COLUMNS  # All 38 features


# ============================================================================
# Feature Selection Methods
# ============================================================================

def correlation_based_selection(eis_df: pd.DataFrame, threshold: float = 0.95) -> list:
    """
    Select features by removing highly correlated pairs.
    
    Iteratively removes features that are highly correlated with others,
    keeping the one with higher variance.
    
    Args:
        eis_df: DataFrame with EIS features
        threshold: Correlation threshold (0-1)
    
    Returns:
        List of selected feature indices
    """
    print(f"\n[Correlation-based Selection]")
    print(f"  Threshold: {threshold}")
    
    corr_matrix = eis_df.corr().abs()
    
    # Upper triangle
    upper_triangle = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    
    # Find features to drop
    to_drop = set()
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            if upper_triangle[i, j]:
                if corr_matrix.iloc[i, j] > threshold:
                    # Keep feature with higher variance
                    if eis_df.iloc[:, i].var() > eis_df.iloc[:, j].var():
                        to_drop.add(j)
                    else:
                        to_drop.add(i)
    
    selected_indices = [i for i in range(len(eis_df.columns)) if i not in to_drop]
    
    print(f"  Removed {len(to_drop)} features due to high correlation")
    print(f"  Selected {len(selected_indices)} features")
    
    return selected_indices


def variance_based_selection(eis_df: pd.DataFrame, threshold: float = 0.95) -> list:
    """
    Select features based on variance.
    
    Ranks features by variance and keeps the top ones that explain
    > threshold of total variance.
    
    Args:
        eis_df: DataFrame with EIS features
        threshold: Variance threshold (0-1)
    
    Returns:
        List of selected feature indices (sorted by variance, descending)
    """
    print(f"\n[Variance-based Selection]")
    print(f"  Threshold: {threshold:.0%} of variance")
    
    variances = eis_df.var()
    cumvar = np.cumsum(variances.values) / variances.sum()
    
    # Find minimum number of features needed
    nfeatures_needed = np.argmax(cumvar >= threshold) + 1
    
    # Get top features by variance
    top_indices = np.argsort(variances.values)[::-1][:nfeatures_needed]
    selected_indices = sorted(top_indices)
    
    print(f"  Top {nfeatures_needed} features explain {cumvar[nfeatures_needed-1]:.1%} of variance")
    print(f"  Selected {len(selected_indices)} features")
    
    return selected_indices


def pca_based_selection(eis_df: pd.DataFrame, threshold: float = 0.95) -> list:
    """
    Use PCA to select features.
    
    Performs PCA and returns the features with highest loadings in the
    principal components that explain > threshold of variance.
    
    Args:
        eis_df: DataFrame with EIS features
        threshold: Variance threshold (0-1)
    
    Returns:
        List of selected feature indices (sorted)
    """
    print(f"\n[PCA-based Selection]")
    print(f"  Threshold: {threshold:.0%} of variance")
    
    # Fit PCA
    pca = PCA()
    pca.fit(eis_df)
    
    # Find number of components needed
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.argmax(cumvar >= threshold) + 1
    
    print(f"  {n_components} principal components explain {cumvar[n_components-1]:.1%} of variance")
    
    # Get features with highest loadings
    loadings = np.abs(pca.components_[:n_components, :])  # (n_components, n_features)
    feature_importance = np.max(loadings, axis=0)  # Max loading for each feature
    
    # Select top features by importance
    selected_indices = np.argsort(feature_importance)[::-1][:max(MIN_FEATURES, n_components)]
    selected_indices = sorted(selected_indices)
    
    print(f"  Selected {len(selected_indices)} features based on PCA loadings")
    
    return selected_indices


def analyze_selection(eis_df: pd.DataFrame, indices: list, name: str) -> dict:
    """
    Analyze selected features.
    
    Args:
        eis_df: Original DataFrame with all features
        indices: Selected feature indices
        name: Method name
    
    Returns:
        Dictionary with analysis results
    """
    selected_df = eis_df.iloc[:, indices]
    
    return {
        "method": name,
        "n_features": len(indices),
        "n_features_removed": len(eis_df.columns) - len(indices),
        "variance_explained": selected_df.var().sum() / eis_df.var().sum(),
        "mean_variance": selected_df.var().mean(),
        "feature_names": [eis_df.columns[i] for i in indices],
        "feature_indices": indices,
    }


# ============================================================================
# Main Analysis
# ============================================================================

def main():
    """Main feature selection workflow."""
    
    print("\n" + "="*70)
    print("EIS FEATURE SELECTION")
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
    
    print(f"Loading from: {SOURCE_DATA}")
    if not SOURCE_DATA.exists():
        raise FileNotFoundError(f"Data file not found: {SOURCE_DATA}")
    
    df = pd.read_csv(SOURCE_DATA)
    eis_df = df[EIS_COLUMNS].copy()
    
    print(f"Loaded {len(eis_df)} samples × {len(eis_df.columns)} features")
    print(f"  Total variance: {eis_df.var().sum():.2f}")
    
    # ========================================================================
    # Feature selection
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 2: Feature Selection")
    print(f"{'='*70}")
    
    # Method 1: Correlation-based
    corr_indices = correlation_based_selection(eis_df, CORRELATION_THRESHOLD)
    corr_analysis = analyze_selection(eis_df, corr_indices, "Correlation-based")
    
    # Method 2: Variance-based
    var_indices = variance_based_selection(eis_df, VARIANCE_THRESHOLD)
    var_analysis = analyze_selection(eis_df, var_indices, "Variance-based")
    
    # Method 3: PCA-based
    pca_indices = pca_based_selection(eis_df, VARIANCE_THRESHOLD)
    pca_analysis = analyze_selection(eis_df, pca_indices, "PCA-based")
    
    # ========================================================================
    # Compare methods
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 3: Comparison")
    print(f"{'='*70}")
    
    results = [corr_analysis, var_analysis, pca_analysis]
    
    for result in results:
        print(f"\n{result['method']}:")
        print(f"  Features selected: {result['n_features']} (removed {result['n_features_removed']})")
        print(f"  Variance explained: {result['variance_explained']:.1%}")
        print(f"  Mean feature variance: {result['mean_variance']:.4f}")
    
    # ========================================================================
    # Save results
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 4: Save Results")
    print(f"{'='*70}")
    
    # Save selected features for each method
    # Convert numpy int64 to Python int for JSON serialization
    output_json = {
        "correlation_based": {
            "n_features": int(corr_analysis["n_features"]),
            "feature_indices": [int(i) for i in corr_analysis["feature_indices"]],
            "feature_names": corr_analysis["feature_names"],
        },
        "variance_based": {
            "n_features": int(var_analysis["n_features"]),
            "feature_indices": [int(i) for i in var_analysis["feature_indices"]],
            "feature_names": var_analysis["feature_names"],
        },
        "pca_based": {
            "n_features": int(pca_analysis["n_features"]),
            "feature_indices": [int(i) for i in pca_analysis["feature_indices"]],
            "feature_names": pca_analysis["feature_names"],
        },
    }
    
    output_file = output_dir / "selected_features.json"
    with open(output_file, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSelected features saved to: {output_file}")
    
    # Save report
    report_file = output_dir / "feature_selection_report.txt"
    with open(report_file, "w") as f:
        f.write("="*70 + "\n")
        f.write("EIS FEATURE SELECTION REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Source data: {SOURCE_DATA}\n")
        f.write(f"Total samples: {len(eis_df)}\n")
        f.write(f"Total features: {len(eis_df.columns)}\n\n")
        
        f.write("="*70 + "\n")
        f.write("CORRELATION-BASED SELECTION\n")
        f.write("="*70 + "\n")
        f.write(f"Threshold: {CORRELATION_THRESHOLD}\n")
        f.write(f"Selected features: {corr_analysis['n_features']}\n")
        f.write(f"Features removed: {corr_analysis['n_features_removed']}\n")
        f.write(f"Variance explained: {corr_analysis['variance_explained']:.1%}\n")
        f.write(f"Features: {', '.join(corr_analysis['feature_names'])}\n\n")
        
        f.write("="*70 + "\n")
        f.write("VARIANCE-BASED SELECTION\n")
        f.write("="*70 + "\n")
        f.write(f"Threshold: {VARIANCE_THRESHOLD:.0%}\n")
        f.write(f"Selected features: {var_analysis['n_features']}\n")
        f.write(f"Features removed: {var_analysis['n_features_removed']}\n")
        f.write(f"Variance explained: {var_analysis['variance_explained']:.1%}\n")
        f.write(f"Features: {', '.join(var_analysis['feature_names'])}\n\n")
        
        f.write("="*70 + "\n")
        f.write("PCA-BASED SELECTION\n")
        f.write("="*70 + "\n")
        f.write(f"Threshold: {VARIANCE_THRESHOLD:.0%}\n")
        f.write(f"Selected features: {pca_analysis['n_features']}\n")
        f.write(f"Features removed: {pca_analysis['n_features_removed']}\n")
        f.write(f"Variance explained: {pca_analysis['variance_explained']:.1%}\n")
        f.write(f"Features: {', '.join(pca_analysis['feature_names'])}\n")
    
    print(f"Report saved to: {report_file}")
    
    # ========================================================================
    # Create comparison visualization
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Visualization")
    print(f"{'='*70}")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    methods = ["Correlation-based", "Variance-based", "PCA-based"]
    indices_list = [corr_indices, var_indices, pca_indices]
    
    for ax, method, indices in zip(axes, methods, indices_list):
        # Create mask for selected features
        mask = np.zeros(38, dtype=bool)
        mask[indices] = True
        
        # Plot
        ax.bar(range(38), mask.astype(int), color=['green' if m else 'red' for m in mask])
        ax.set_xlabel("Feature Index", fontsize=11)
        ax.set_ylabel("Selected (1) / Removed (0)", fontsize=11)
        ax.set_title(f"{method}\n({len(indices)} features selected)", fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.set_xticks(range(0, 38, 5))
        
        # Add background colors for RE vs IM
        ax.axvspan(-0.5, 18.5, alpha=0.1, color='blue', label='Real components')
        ax.axvspan(18.5, 37.5, alpha=0.1, color='orange', label='Imaginary components')
    
    plt.tight_layout()
    fig.savefig(output_dir / "feature_selection_comparison.png", dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {output_dir / 'feature_selection_comparison.png'}")
    plt.close()
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}")
    print("Analysis Complete")
    print(f"{'='*70}")
    print(f"\nRecommendation:")
    print(f"  Use 'correlation_based' for most robust feature reduction")
    print(f"  Use 'variance_based' for keep high-variance features")
    print(f"  Use 'pca_based' for PCA reconstruction")
    print(f"\nTo use selected features:")
    print(f"  1. Open {output_file}")
    print(f"  2. Copy the 'feature_indices' from your preferred method")
    print(f"  3. Use in training: FEATURE_INDICES = [list of indices]")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
