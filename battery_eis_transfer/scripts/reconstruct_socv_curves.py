"""
Reconstruct SOC(V) curves from predicted PCA coefficients.

This script takes the 5 predicted PCA coefficients from the fine-tuned model
and reconstructs the full 200-point SOC(V) curves.

Workflow:
1. Load fitted PCA model and mean curve from training
2. Load predicted PCA coefficients (pc_1 to pc_5) from test predictions
3. Load original test curves for comparison
4. Reconstruct curves by:
   - Padding predicted 5 PCs with zeros for remaining 31 PCs
   - Applying inverse PCA transform
   - Adding back mean curve
5. Compute reconstruction errors (RMSE, MAE per curve)
6. Generate visualizations (reconstructed vs original)
7. Save reconstructed curves to CSV
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import warnings

warnings.filterwarnings('ignore')


# ============================================================================
# Configuration
# ============================================================================

# Paths
PCA_MODEL_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "socv_pca.joblib"
MEAN_CURVE_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "socv_mean_curve.npy"
EXPLAINED_VAR_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "socv_explained_variance_ratio.npy"

# Data paths
PCA_COEFFS_DATA = Path(__file__).parent.parent / "data" / "processed" / "ev_socv_pca_coeffs.csv"
TEST_PREDICTIONS = Path(__file__).parent.parent / "outputs" / "socv_pca_finetune" / "test_predictions.csv"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "socv_reconstructed"

# Configuration
NUM_PREDICTED_PCS = 5  # We only predict first 5 PCs
NUM_TOTAL_PCS = 36    # Full PCA model has 36 components


# ============================================================================
# Helper Functions
# ============================================================================

def load_pca_artifacts():
    """Load PCA model, mean curve, and variance ratios."""
    print(f"Loading PCA artifacts...")
    
    if not PCA_MODEL_PATH.exists():
        raise FileNotFoundError(f"PCA model not found at {PCA_MODEL_PATH}")
    if not MEAN_CURVE_PATH.exists():
        raise FileNotFoundError(f"Mean curve not found at {MEAN_CURVE_PATH}")
    
    pca_model = joblib.load(PCA_MODEL_PATH)
    mean_curve = np.load(MEAN_CURVE_PATH)
    
    if EXPLAINED_VAR_PATH.exists():
        explained_var = np.load(EXPLAINED_VAR_PATH)
    else:
        explained_var = None
    
    print(f"  ✓ PCA model: {pca_model.n_components_} components")
    print(f"  ✓ Mean curve shape: {mean_curve.shape}")
    if explained_var is not None:
        cumsum_var = np.cumsum(explained_var)
        print(f"  ✓ Explained variance (first 5 PCs): {cumsum_var[4]:.2%}")
    
    return pca_model, mean_curve, explained_var


def reconstruct_from_predicted_pcs(pca_model, mean_curve, predicted_pcs):
    """
    Reconstruct full 200-point curves from PCA coefficients.
    
    Args:
        pca_model: Fitted PCA model
        mean_curve: Mean curve from training (200,)
        predicted_pcs: PCA coefficients (n_samples, n_components)
                      If n_components < 36, will pad with zeros
                      If n_components == 36, will use as-is
    
    Returns:
        Reconstructed curves (n_samples, 200)
    """
    n_samples = predicted_pcs.shape[0]
    n_components_input = predicted_pcs.shape[1]
    
    # Create full coefficient matrix
    if n_components_input < NUM_TOTAL_PCS:
        # Pad with zeros for missing PCs
        full_coeffs = np.zeros((n_samples, NUM_TOTAL_PCS))
        full_coeffs[:, :n_components_input] = predicted_pcs
    else:
        # Use all components as-is
        full_coeffs = predicted_pcs
    
    # Inverse transform: coeffs @ components.T -> centered curves
    reconstructed_centered = full_coeffs @ pca_model.components_
    
    # Add back mean curve
    reconstructed = reconstructed_centered + mean_curve
    
    return reconstructed


def load_test_data():
    """Load test split data and predictions."""
    print(f"\nLoading test data...")
    
    # Load full coefficients data
    df_coeffs = pd.read_csv(PCA_COEFFS_DATA)
    test_df = df_coeffs[df_coeffs["split"] == "test"].reset_index(drop=True)
    print(f"  ✓ Loaded {len(test_df)} test samples from {PCA_COEFFS_DATA.name}")
    
    # Load predictions
    df_pred = pd.read_csv(TEST_PREDICTIONS)
    print(f"  ✓ Loaded {len(df_pred)} predictions from {TEST_PREDICTIONS.name}")
    
    if len(test_df) != len(df_pred):
        print(f"  ⚠ Warning: sample count mismatch ({len(test_df)} vs {len(df_pred)})")
    
    return test_df, df_pred


def extract_true_pca_coefficients(df_test):
    """Extract all 36 true PCA coefficients from test data for reference."""
    pc_cols = [f"pc_{i+1}" for i in range(36)]
    available_pc_cols = [col for col in pc_cols if col in df_test.columns]
    
    print(f"\n  Found {len(available_pc_cols)} true PCA coefficients")
    
    true_pcs = df_test[available_pc_cols].values
    return true_pcs, available_pc_cols


def extract_predicted_pcs(df_pred):
    """Extract predicted PC coefficients."""
    pc_cols = [f"pc_{i+1}_pred" for i in range(NUM_PREDICTED_PCS)]
    if not all(col in df_pred.columns for col in pc_cols):
        available_cols = [col for col in df_pred.columns if "pred" in col]
        raise ValueError(f"Expected {pc_cols}, found {available_cols}")
    
    predicted_pcs = df_pred[pc_cols].values
    return predicted_pcs


def compute_reconstruction_errors(original, reconstructed):
    """Compute per-curve and per-point reconstruction errors."""
    # Per-curve RMSE
    rmse_curves = np.sqrt(np.mean((original - reconstructed) ** 2, axis=1))
    
    # Per-curve MAE
    mae_curves = np.mean(np.abs(original - reconstructed), axis=1)
    
    # Overall metrics
    rmse_overall = np.sqrt(np.mean((original - reconstructed) ** 2))
    mae_overall = np.mean(np.abs(original - reconstructed))
    
    return {
        "rmse_curves": rmse_curves,
        "mae_curves": mae_curves,
        "rmse_overall": rmse_overall,
        "mae_overall": mae_overall,
    }


# ============================================================================
# Main Workflow
# ============================================================================

def main():
    """Main reconstruction workflow."""
    
    print("\n" + "="*70)
    print("SOC(V) Curve Reconstruction from Predicted PCA Coefficients")
    print("="*70)
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    # ========================================================================
    # Step 1: Load PCA artifacts
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 1: Load PCA Artifacts")
    print(f"{'='*70}")
    
    pca_model, mean_curve, explained_var = load_pca_artifacts()
    
    # ========================================================================
    # Step 2: Load test data
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 2: Load Test Data and Predictions")
    print(f"{'='*70}")
    
    df_test, df_pred = load_test_data()
    
    # ========================================================================
    # Step 3: Extract curves and predictions
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 3: Extract PCA Coefficients and Predictions")
    print(f"{'='*70}")
    
    true_pcs, pc_cols = extract_true_pca_coefficients(df_test)
    print(f"  ✓ True PCs shape: {true_pcs.shape}")
    
    predicted_pcs = extract_predicted_pcs(df_pred)
    print(f"  ✓ Predicted PCs shape: {predicted_pcs.shape}")
    
    # ========================================================================
    # Step 4: Reconstruct curves
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 4: Reconstruct SOC(V) Curves")
    print(f"{'='*70}")
    
    # Reference: use all 36 true PCs
    reference_curves = reconstruct_from_predicted_pcs(
        pca_model, mean_curve, true_pcs
    )
    print(f"  ✓ Reference curves (all 36 PCs) shape: {reference_curves.shape}")
    
    # Predicted: use only 5 predicted PCs (padded with zeros)
    reconstructed_curves = reconstruct_from_predicted_pcs(
        pca_model, mean_curve, predicted_pcs
    )
    print(f"  ✓ Reconstructed curves (5 predicted PCs + 31 zeros) shape: {reconstructed_curves.shape}")
    print(f"  ✓ Method: Predicted 5 PCs + zero-padding for 31 PCs + inverse PCA + mean restoration")
    
    # ========================================================================
    # Step 5: Compute reconstruction errors
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Compute Reconstruction Errors")
    print(f"{'='*70}")
    
    errors = compute_reconstruction_errors(reference_curves, reconstructed_curves)
    
    print(f"\nOverall Reconstruction Error:")
    print(f"  RMSE (overall): {errors['rmse_overall']:.6f}")
    print(f"  MAE (overall):  {errors['mae_overall']:.6f}")
    
    print(f"\nPer-Curve Errors:")
    print(f"  RMSE: min={errors['rmse_curves'].min():.6f}, max={errors['rmse_curves'].max():.6f}, mean={errors['rmse_curves'].mean():.6f}")
    print(f"  MAE:  min={errors['mae_curves'].min():.6f}, max={errors['mae_curves'].max():.6f}, mean={errors['mae_curves'].mean():.6f}")
    
    # ========================================================================
    # Step 6: Save reconstructed curves
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 6: Save Reconstructed Curves")
    print(f"{'='*70}")
    
    # Create output dataframe with metadata
    output_df = df_test[["sample_id", "cell_id", "cycle_number", "temperature_c"]].copy()
    
    # Add reconstructed curves (from 5 predicted PCs)
    for i in range(reconstructed_curves.shape[1]):
        output_df[f"soc_V_{i+1}_pred_5pc"] = reconstructed_curves[:, i]
    
    # Add reference curves (from all 36 true PCs)
    for i in range(reference_curves.shape[1]):
        output_df[f"soc_V_{i+1}_true_36pc"] = reference_curves[:, i]
    
    # Add errors per curve
    output_df["rmse_reconstruction"] = errors["rmse_curves"]
    output_df["mae_reconstruction"] = errors["mae_curves"]
    
    reconstructed_path = output_dir / "test_curves_reconstructed.csv"
    output_df.to_csv(reconstructed_path, index=False)
    print(f"  ✓ Reconstructed curves saved to: {reconstructed_path}")
    print(f"    Total rows: {len(output_df)}")
    print(f"    Total columns: {len(output_df.columns)}")
    
    # Save error metrics
    metrics = {
        "rmse_overall": float(errors["rmse_overall"]),
        "mae_overall": float(errors["mae_overall"]),
        "rmse_per_curve_mean": float(errors["rmse_curves"].mean()),
        "rmse_per_curve_std": float(errors["rmse_curves"].std()),
        "mae_per_curve_mean": float(errors["mae_curves"].mean()),
        "mae_per_curve_std": float(errors["mae_curves"].std()),
    }
    
    metrics_path = output_dir / "reconstruction_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved to: {metrics_path}")
    
    # ========================================================================
    # Step 7: Create visualizations
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 7: Create Visualizations")
    print(f"{'='*70}")
    
    # Visualization 1: Sample reconstructed curves
    n_samples_to_plot = min(5, len(reference_curves))
    
    fig, axes = plt.subplots(n_samples_to_plot, 1, figsize=(14, 3*n_samples_to_plot))
    if n_samples_to_plot == 1:
        axes = [axes]
    
    for idx, ax in enumerate(axes):
        x = np.arange(reference_curves.shape[1])
        
        ax.plot(x, reference_curves[idx], "o-", label="Reference (36 true PCs)", linewidth=2, markersize=4, alpha=0.7)
        ax.plot(x, reconstructed_curves[idx], "s--", label="Predicted (5 PCs + zeros)", linewidth=2, markersize=4, alpha=0.7)
        
        ax.set_xlabel("Point Index", fontsize=11)
        ax.set_ylabel("SOC(V)", fontsize=11)
        
        sample_id = df_test.iloc[idx]["sample_id"]
        rmse_val = errors["rmse_curves"][idx]
        ax.set_title(f"Sample {idx}: {sample_id} (RMSE={rmse_val:.6f})", fontsize=12, fontweight='bold')
        
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
    
    plt.tight_layout()
    curves_plot_path = output_dir / "reconstructed_curves_examples.png"
    plt.savefig(curves_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Reconstructed curves visualization saved to: {curves_plot_path}")
    
    # Visualization 2: Reconstruction error distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # RMSE distribution
    ax = axes[0]
    ax.hist(errors["rmse_curves"], bins=10, alpha=0.7, edgecolor='black')
    ax.axvline(errors["rmse_curves"].mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {errors["rmse_curves"].mean():.6f}')
    ax.set_xlabel("RMSE", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Distribution of Per-Curve RMSE", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # MAE distribution
    ax = axes[1]
    ax.hist(errors["mae_curves"], bins=10, alpha=0.7, edgecolor='black', color='orange')
    ax.axvline(errors["mae_curves"].mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {errors["mae_curves"].mean():.6f}')
    ax.set_xlabel("MAE", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Distribution of Per-Curve MAE", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    error_dist_path = output_dir / "reconstruction_error_distribution.png"
    plt.savefig(error_dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Error distribution visualization saved to: {error_dist_path}")
    
    # Visualization 3: Variance explained by 5 PCs
    if explained_var is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        cumsum_var = np.cumsum(explained_var)
        
        # All 36 components
        ax.plot(range(1, len(cumsum_var)+1), cumsum_var, "o-", linewidth=2, markersize=6, label="Full PCA model (36 PCs)")
        
        # Highlight first 5
        ax.axvline(x=5, color='r', linestyle='--', linewidth=2, alpha=0.5)
        ax.fill_between([0, 5], 0, 1, alpha=0.1, color='red', label='Predicted (5 PCs)')
        
        # Mark the variance at 5 PCs
        var_at_5 = cumsum_var[4]
        ax.plot(5, var_at_5, "ro", markersize=10)
        ax.text(5.5, var_at_5, f'{var_at_5:.2%}', fontsize=11, fontweight='bold')
        
        ax.set_xlabel("Number of Components", fontsize=12)
        ax.set_ylabel("Cumulative Explained Variance", fontsize=12)
        ax.set_title("PCA Variance Explained: First 5 Components", fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        variance_path = output_dir / "variance_explained_5pcs.png"
        plt.savefig(variance_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Variance explanation visualization saved to: {variance_path}")
    
    # Visualization 4: Superposed curves - Reference (all 36 PCs)
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Y-axis: Voltage from 2.51V (point 1) to 4.1800V (point 200)
    voltage_values = np.linspace(2.51, 4.18, reference_curves.shape[1])
    
    # Plot all reference curves: reference_curves contain SOC values
    # X-axis: SOC values from curves, Y-axis: voltages
    for idx in range(reference_curves.shape[0]):
        ax.plot(reference_curves[idx], voltage_values, alpha=0.5, linewidth=1.5)
    
    ax.set_xlabel("SOC (%)", fontsize=12)
    ax.set_ylabel("Voltage (V)", fontsize=12)
    ax.set_title("SOC(V) Curves: Reference (All 36 True PCs)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    ref_curves_path = output_dir / "superposed_curves_reference.png"
    plt.savefig(ref_curves_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed reference curves saved to: {ref_curves_path}")
    
    # Visualization 5: Superposed curves - Predicted (5 PCs)
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot all reconstructed curves
    for idx in range(reconstructed_curves.shape[0]):
        ax.plot(reconstructed_curves[idx], voltage_values, alpha=0.5, linewidth=1.5)
    
    ax.set_xlabel("SOC (%)", fontsize=12)
    ax.set_ylabel("Voltage (V)", fontsize=12)
    ax.set_title("SOC(V) Curves: Predicted (5 PCs + Zero-Padding)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    pred_curves_path = output_dir / "superposed_curves_predicted.png"
    plt.savefig(pred_curves_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed predicted curves saved to: {pred_curves_path}")
    
    # Visualization 6: Side-by-side comparison - Reference + Predicted
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Reference curves
    ax = axes[0]
    for idx in range(reference_curves.shape[0]):
        ax.plot(reference_curves[idx], voltage_values, alpha=0.5, linewidth=1.5)
    ax.set_xlabel("SOC (%)", fontsize=12)
    ax.set_ylabel("Voltage (V)", fontsize=12)
    ax.set_title("Reference (All 36 True PCs)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Predicted curves
    ax = axes[1]
    for idx in range(reconstructed_curves.shape[0]):
        ax.plot(reconstructed_curves[idx], voltage_values, alpha=0.5, linewidth=1.5)
    ax.set_xlabel("SOC (%)", fontsize=12)
    ax.set_ylabel("Voltage (V)", fontsize=12)
    ax.set_title("Predicted (5 PCs + Zero-Padding)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    comparison_path = output_dir / "superposed_curves_comparison.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed curves comparison saved to: {comparison_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"{'='*70}")
    print("Reconstruction Complete")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"\nReconstruction Summary:")
    print(f"  Method: Predicted 5 PCs + zero-padding for remaining 31 PCs")
    print(f"  Test samples: {len(reference_curves)}")
    print(f"  Curve length: {reference_curves.shape[1]} points")
    print(f"\n  Overall Error (Predicted vs Reference):")
    print(f"    RMSE: {errors['rmse_overall']:.6f}")
    print(f"    MAE:  {errors['mae_overall']:.6f}")
    if explained_var is not None:
        cumsum_5pc = np.sum(explained_var[:5])
        print(f"\n  Variance Explained by First 5 PCs:")
        print(f"    Cumulative: {cumsum_var[4]:.2%}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
