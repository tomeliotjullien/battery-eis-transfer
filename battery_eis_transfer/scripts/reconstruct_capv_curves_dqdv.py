"""
Reconstruct dQ/dV curves from predicted PCA coefficients.

This script takes the 3 predicted PCA coefficients from the fine-tuned model,
reconstructs the full 200-point Capacity(V) curves, and derives dQ/dV curves.

Workflow:
1. Load fitted PCA model and mean curve from training
2. Load predicted PCA coefficients (pc_1 to pc_3) from test predictions
3. Load original test curves for comparison
4. Reconstruct Capacity(V) curves from 3 predicted PCs
5. Calculate dQ/dV curves (derivative of capacity with respect to voltage)
6. Compute reconstruction errors in dQ/dV space
7. Generate visualizations for dQ/dV curves and statistics
8. Save reconstructed dQ/dV curves to CSV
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
PCA_MODEL_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "capv_pca.joblib"
MEAN_CURVE_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "capv_mean_curve.npy"
EXPLAINED_VAR_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "capv_explained_variance_ratio.npy"

# Data paths
PCA_COEFFS_DATA = Path(__file__).parent.parent / "data" / "processed" / "ev_capv_pca_coeffs.csv"
TEST_PREDICTIONS = Path(__file__).parent.parent / "outputs" / "capv_pca_finetune" / "test_predictions.csv"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "capv_reconstructed_dqdv"

# Configuration
NUM_PREDICTED_PCS = 3  # We only predict first 3 PCs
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
        print(f"  ✓ Explained variance (first 3 PCs): {cumsum_var[2]:.2%}")
    
    return pca_model, mean_curve, explained_var


def reconstruct_from_predicted_pcs(pca_model, mean_curve, predicted_pcs):
    """Reconstruct full 200-point curves from PCA coefficients."""
    n_samples = predicted_pcs.shape[0]
    n_components_input = predicted_pcs.shape[1]
    
    # Create full coefficient matrix
    if n_components_input < NUM_TOTAL_PCS:
        full_coeffs = np.zeros((n_samples, NUM_TOTAL_PCS))
        full_coeffs[:, :n_components_input] = predicted_pcs
    else:
        full_coeffs = predicted_pcs
    
    # Inverse transform
    reconstructed_centered = full_coeffs @ pca_model.components_
    reconstructed = reconstructed_centered + mean_curve
    
    return reconstructed


def load_test_data():
    """Load test split data and predictions."""
    print(f"\nLoading test data...")
    
    df_coeffs = pd.read_csv(PCA_COEFFS_DATA)
    test_df = df_coeffs[df_coeffs["split"] == "test"].reset_index(drop=True)
    print(f"  ✓ Loaded {len(test_df)} test samples from {PCA_COEFFS_DATA.name}")
    
    df_pred = pd.read_csv(TEST_PREDICTIONS)
    print(f"  ✓ Loaded {len(df_pred)} predictions from {TEST_PREDICTIONS.name}")
    
    if len(test_df) != len(df_pred):
        print(f"  ⚠ Warning: sample count mismatch ({len(test_df)} vs {len(df_pred)})")
    
    return test_df, df_pred


def extract_true_pca_coefficients(df_test):
    """Extract all 36 true PCA coefficients from test data."""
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


def calculate_dqdv(capacity_curves, voltage_min=2.51, voltage_max=4.18):
    """
    Calculate dQ/dV from Capacity(V) curves.
    
    Args:
        capacity_curves: (n_samples, n_points) array of capacity values
        voltage_min: minimum voltage value
        voltage_max: maximum voltage value
    
    Returns:
        dqdv_curves: (n_samples, n_points-1) array of dQ/dV values
        voltages: (n_points-1,) array of voltage points for dQ/dV
    """
    n_points = capacity_curves.shape[1]
    voltage_values = np.linspace(voltage_min, voltage_max, n_points)
    dv = voltage_values[1] - voltage_values[0]
    
    # Calculate dQ/dV using gradient (better handling of edges)
    dqdv_curves = np.gradient(capacity_curves, dv, axis=1)
    
    return dqdv_curves, voltage_values


def compute_reconstruction_errors(original, reconstructed):
    """Compute per-curve and overall reconstruction errors."""
    rmse_curves = np.sqrt(np.mean((original - reconstructed) ** 2, axis=1))
    mae_curves = np.mean(np.abs(original - reconstructed), axis=1)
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
    """Main reconstruction workflow for dQ/dV curves."""
    
    print("\n" + "="*70)
    print("dQ/dV Curve Reconstruction from Predicted PCA Coefficients")
    print("="*70)
    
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
    # Step 4: Reconstruct Capacity(V) curves
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 4: Reconstruct Capacity(V) Curves")
    print(f"{'='*70}")
    
    reference_curves = reconstruct_from_predicted_pcs(pca_model, mean_curve, true_pcs)
    print(f"  ✓ Ground truth curves shape: {reference_curves.shape}")
    
    reconstructed_curves = reconstruct_from_predicted_pcs(pca_model, mean_curve, predicted_pcs)
    print(f"  ✓ Reconstructed curves (3 PCs) shape: {reconstructed_curves.shape}")
    
    # ========================================================================
    # Step 5: Calculate dQ/dV curves
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 5: Calculate dQ/dV Curves")
    print(f"{'='*70}")
    
    reference_dqdv, voltage_values = calculate_dqdv(reference_curves)
    reconstructed_dqdv, _ = calculate_dqdv(reconstructed_curves)
    
    print(f"  ✓ Ground truth dQ/dV shape: {reference_dqdv.shape}")
    print(f"  ✓ Reconstructed dQ/dV shape: {reconstructed_dqdv.shape}")
    print(f"  ✓ Voltage range for dQ/dV: {voltage_values[0]:.2f}V to {voltage_values[-1]:.2f}V")
    
    # ========================================================================
    # Step 6: Compute reconstruction errors in dQ/dV space
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 6: Compute dQ/dV Reconstruction Errors")
    print(f"{'='*70}")
    
    errors = compute_reconstruction_errors(reference_dqdv, reconstructed_dqdv)
    
    print(f"\nOverall dQ/dV Reconstruction Error:")
    print(f"  RMSE (overall): {errors['rmse_overall']:.6f}")
    print(f"  MAE (overall):  {errors['mae_overall']:.6f}")
    
    print(f"\nPer-Curve dQ/dV Errors:")
    print(f"  RMSE: min={errors['rmse_curves'].min():.6f}, max={errors['rmse_curves'].max():.6f}, mean={errors['rmse_curves'].mean():.6f}")
    print(f"  MAE:  min={errors['mae_curves'].min():.6f}, max={errors['mae_curves'].max():.6f}, mean={errors['mae_curves'].mean():.6f}")
    
    # ========================================================================
    # Step 7: Save reconstructed dQ/dV curves
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 7: Save Reconstructed dQ/dV Curves")
    print(f"{'='*70}")
    
    output_df = df_test[["sample_id", "cell_id", "cycle_number", "temperature_c"]].copy()
    
    # Add reconstructed dQ/dV curves
    for i in range(reconstructed_dqdv.shape[1]):
        output_df[f"dqdv_pred_3pc_{i+1}"] = reconstructed_dqdv[:, i]
    
    # Add ground truth dQ/dV curves
    for i in range(reference_dqdv.shape[1]):
        output_df[f"dqdv_groundtruth_{i+1}"] = reference_dqdv[:, i]
    
    # Add errors
    output_df["rmse_dqdv_reconstruction"] = errors["rmse_curves"]
    output_df["mae_dqdv_reconstruction"] = errors["mae_curves"]
    
    reconstructed_path = output_dir / "test_curves_reconstructed_dqdv.csv"
    output_df.to_csv(reconstructed_path, index=False)
    print(f"  ✓ Reconstructed dQ/dV curves saved to: {reconstructed_path}")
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
    
    metrics_path = output_dir / "dqdv_reconstruction_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved to: {metrics_path}")
    
    # ========================================================================
    # Step 8: Create visualizations
    # ========================================================================
    print(f"\n{'='*70}")
    print("Step 8: Create Visualizations")
    print(f"{'='*70}")
    
    # Visualization 1: Sample dQ/dV curves
    n_samples_to_plot = min(5, len(reference_dqdv))
    
    fig, axes = plt.subplots(n_samples_to_plot, 1, figsize=(14, 3*n_samples_to_plot))
    if n_samples_to_plot == 1:
        axes = [axes]
    
    for idx, ax in enumerate(axes):
        sample_id = df_test.iloc[idx]["sample_id"]
        cycle_num = df_test.iloc[idx]["cycle_number"]
        
        ax.plot(voltage_values, reference_dqdv[idx], "o-", label=f"Ground Truth (Cycle {cycle_num})", linewidth=2, markersize=4, alpha=0.7)
        ax.plot(voltage_values, reconstructed_dqdv[idx], "s--", label=f"Predicted (3 PCs, Cycle {cycle_num})", linewidth=2, markersize=4, alpha=0.7)
        
        ax.set_xlabel("Voltage (V)", fontsize=11)
        ax.set_ylabel("dQ/dV (Ah/V)", fontsize=11)
        
        rmse_val = errors["rmse_curves"][idx]
        ax.set_title(f"Sample {idx}: {sample_id} (RMSE={rmse_val:.6f})", fontsize=12, fontweight='bold')
        
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
    
    plt.tight_layout()
    curves_plot_path = output_dir / "reconstructed_dqdv_examples.png"
    plt.savefig(curves_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Reconstructed dQ/dV visualization saved to: {curves_plot_path}")
    
    # Visualization 2: Error distribution with baseline comparison
    mean_dqdv_baseline = reference_dqdv.mean(axis=0)
    baseline_rmse_curves = np.sqrt(np.mean((reference_dqdv - mean_dqdv_baseline) ** 2, axis=1))
    baseline_mae_curves = np.mean(np.abs(reference_dqdv - mean_dqdv_baseline), axis=1)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Calculate consistent bins
    rmse_min = min(errors["rmse_curves"].min(), baseline_rmse_curves.min())
    rmse_max = max(errors["rmse_curves"].max(), baseline_rmse_curves.max())
    rmse_bins = np.linspace(rmse_min, rmse_max, 26)
    
    mae_min = min(errors["mae_curves"].min(), baseline_mae_curves.min())
    mae_max = max(errors["mae_curves"].max(), baseline_mae_curves.max())
    mae_bins = np.linspace(mae_min, mae_max, 26)
    
    # Top-left: RMSE for 3 PCs
    ax = axes[0, 0]
    ax.hist(errors["rmse_curves"], bins=rmse_bins, alpha=0.7, edgecolor='black', color='blue')
    ax.axvline(errors["rmse_curves"].mean(), color='darkblue', linestyle='--', linewidth=2.5, label=f'Mean: {errors["rmse_curves"].mean():.6f}')
    ax.set_xlabel("RMSE", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("3 PCs Prediction - Per-Curve RMSE", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Top-right: MAE for 3 PCs
    ax = axes[0, 1]
    ax.hist(errors["mae_curves"], bins=mae_bins, alpha=0.7, edgecolor='black', color='green')
    ax.axvline(errors["mae_curves"].mean(), color='darkgreen', linestyle='--', linewidth=2.5, label=f'Mean: {errors["mae_curves"].mean():.6f}')
    ax.set_xlabel("MAE", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("3 PCs Prediction - Per-Curve MAE", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Bottom-left: RMSE for Baseline
    ax = axes[1, 0]
    ax.hist(baseline_rmse_curves, bins=rmse_bins, alpha=0.7, edgecolor='black', color='orange')
    ax.axvline(baseline_rmse_curves.mean(), color='darkorange', linestyle='--', linewidth=2.5, label=f'Mean: {baseline_rmse_curves.mean():.6f}')
    ax.set_xlabel("RMSE", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Baseline (Mean dQ/dV) - Per-Curve RMSE", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Bottom-right: MAE for Baseline
    ax = axes[1, 1]
    ax.hist(baseline_mae_curves, bins=mae_bins, alpha=0.7, edgecolor='black', color='red')
    ax.axvline(baseline_mae_curves.mean(), color='darkred', linestyle='--', linewidth=2.5, label=f'Mean: {baseline_mae_curves.mean():.6f}')
    ax.set_xlabel("MAE", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Baseline (Mean dQ/dV) - Per-Curve MAE", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    error_dist_path = output_dir / "dqdv_error_distribution.png"
    plt.savefig(error_dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Error distribution visualization saved to: {error_dist_path}")
    print(f"    3 PCs vs Baseline Comparison:")
    print(f"      RMSE: 3 PCs mean={errors['rmse_curves'].mean():.6f}, Baseline mean={baseline_rmse_curves.mean():.6f}")
    print(f"      MAE:  3 PCs mean={errors['mae_curves'].mean():.6f}, Baseline mean={baseline_mae_curves.mean():.6f}")
    
    # Visualization 3: Peak analysis (find max dQ/dV value for each curve)
    print(f"\n  Creating peak analysis...")
    
    # Extract peak values (maximum dQ/dV)
    peak_true = reference_dqdv.max(axis=1)
    peak_pred = reconstructed_dqdv.max(axis=1)
    
    # Extract peak voltages (voltage where max dQ/dV occurs)
    peak_volt_true = voltage_values[reference_dqdv.argmax(axis=1)]
    peak_volt_pred = voltage_values[reconstructed_dqdv.argmax(axis=1)]
    
    peak_error = np.abs(peak_pred - peak_true)
    peak_error_pct = np.abs((peak_pred - peak_true) / peak_true) * 100
    
    # Create 2x2 subplot for peak analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Subplot 1: Parity plot for peak values
    ax = axes[0, 0]
    ax.scatter(peak_true, peak_pred, s=100, alpha=0.6, edgecolors='black', linewidth=1.5)
    min_val = min(peak_true.min(), peak_pred.min())
    max_val = max(peak_true.max(), peak_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    ax.set_xlabel("True Peak dQ/dV (Ah/V)", fontsize=11)
    ax.set_ylabel("Predicted Peak dQ/dV (Ah/V)", fontsize=11)
    ax.set_title("Parity Plot: Maximum dQ/dV Peak Value", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_aspect('equal', adjustable='box')
    
    # Subplot 2: Absolute error distribution
    ax = axes[0, 1]
    ax.hist(peak_error, bins=10, alpha=0.7, edgecolor='black', color='orange')
    ax.axvline(peak_error.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {peak_error.mean():.6f}')
    ax.set_xlabel("Absolute Error in Peak (Ah/V)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Distribution of Peak Value Errors", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Subplot 3: Percentage error distribution
    ax = axes[1, 0]
    ax.hist(peak_error_pct, bins=10, alpha=0.7, edgecolor='black', color='green')
    ax.axvline(peak_error_pct.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {peak_error_pct.mean():.2f}%')
    ax.set_xlabel("Absolute Percentage Error (%)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Distribution of Peak Percentage Errors", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Subplot 4: Peak voltage comparison
    ax = axes[1, 1]
    ax.scatter(peak_volt_true, peak_volt_pred, s=100, alpha=0.6, edgecolors='black', linewidth=1.5, color='purple')
    ax.plot([voltage_values.min(), voltage_values.max()], [voltage_values.min(), voltage_values.max()], 'r--', linewidth=2, label='Perfect prediction')
    ax.set_xlabel("True Peak Voltage (V)", fontsize=11)
    ax.set_ylabel("Predicted Peak Voltage (V)", fontsize=11)
    ax.set_title("Peak Voltage Location Comparison", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    peak_analysis_path = output_dir / "dqdv_peak_analysis.png"
    plt.savefig(peak_analysis_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Peak analysis visualization saved to: {peak_analysis_path}")
    
    # Print statistics
    print(f"\n  Peak dQ/dV Statistics:")
    print(f"    True peak values:  min={peak_true.min():.6f}, max={peak_true.max():.6f}, mean={peak_true.mean():.6f}")
    print(f"    Pred peak values:  min={peak_pred.min():.6f}, max={peak_pred.max():.6f}, mean={peak_pred.mean():.6f}")
    print(f"    Peak value errors: min={peak_error.min():.6f}, max={peak_error.max():.6f}, mean={peak_error.mean():.6f}, std={peak_error.std():.6f}")
    print(f"    Peak % errors:     min={peak_error_pct.min():.2f}%, max={peak_error_pct.max():.2f}%, mean={peak_error_pct.mean():.2f}%, std={peak_error_pct.std():.2f}%")
    print(f"    Peak voltage (True):  min={peak_volt_true.min():.2f}V, max={peak_volt_true.max():.2f}V, mean={peak_volt_true.mean():.2f}V")
    print(f"    Peak voltage (Pred):  min={peak_volt_pred.min():.2f}V, max={peak_volt_pred.max():.2f}V, mean={peak_volt_pred.mean():.2f}V")
    
    # Visualization 4: Superposed dQ/dV curves - Ground Truth
    fig, ax = plt.subplots(figsize=(12, 7))
    
    cycles = df_test["cycle_number"].values
    valid_cycles = cycles[~np.isnan(cycles)]
    
    if len(valid_cycles) > 0:
        cmap = plt.get_cmap('viridis')
        norm = plt.Normalize(vmin=valid_cycles.min(), vmax=valid_cycles.max())
    else:
        cmap = plt.get_cmap('viridis')
        norm = plt.Normalize(vmin=0, vmax=1)
    
    for idx in range(reference_dqdv.shape[0]):
        if np.isnan(cycles[idx]):
            color = 'gray'
        else:
            color = cmap(norm(cycles[idx]))
        ax.plot(voltage_values, reference_dqdv[idx], alpha=0.6, linewidth=1.5, color=color)
    
    ax.set_xlabel("Voltage (V)", fontsize=12)
    ax.set_ylabel("dQ/dV (Ah/V)", fontsize=12)
    ax.set_title("dQ/dV Curves: Ground Truth", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Cycle Number", fontsize=11)
    
    plt.tight_layout()
    ref_dqdv_path = output_dir / "superposed_dqdv_groundtruth.png"
    plt.savefig(ref_dqdv_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed ground truth dQ/dV curves saved to: {ref_dqdv_path}")
    
    # Visualization 5: Superposed dQ/dV curves - Predicted
    fig, ax = plt.subplots(figsize=(12, 7))
    
    cycles = df_test["cycle_number"].values
    valid_cycles = cycles[~np.isnan(cycles)]
    
    if len(valid_cycles) > 0:
        cmap = plt.get_cmap('viridis')
        norm = plt.Normalize(vmin=valid_cycles.min(), vmax=valid_cycles.max())
    else:
        cmap = plt.get_cmap('viridis')
        norm = plt.Normalize(vmin=0, vmax=1)
    
    for idx in range(reconstructed_dqdv.shape[0]):
        if np.isnan(cycles[idx]):
            color = 'gray'
        else:
            color = cmap(norm(cycles[idx]))
        ax.plot(voltage_values, reconstructed_dqdv[idx], alpha=0.6, linewidth=1.5, color=color)
    
    ax.set_xlabel("Voltage (V)", fontsize=12)
    ax.set_ylabel("dQ/dV (Ah/V)", fontsize=12)
    ax.set_title("dQ/dV Curves: Predicted (3 PCs)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Cycle Number", fontsize=11)
    
    plt.tight_layout()
    pred_dqdv_path = output_dir / "superposed_dqdv_predicted.png"
    plt.savefig(pred_dqdv_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed predicted dQ/dV curves saved to: {pred_dqdv_path}")
    
    # Visualization 6: Variance explained
    if explained_var is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        cumsum_var = np.cumsum(explained_var)
        
        ax.plot(range(1, len(cumsum_var)+1), cumsum_var, "o-", linewidth=2, markersize=6, label="Full PCA model (36 PCs)")
        ax.axvline(x=3, color='r', linestyle='--', linewidth=2, alpha=0.5)
        ax.fill_between([0, 3], 0, 1, alpha=0.1, color='red', label='Predicted (3 PCs)')
        
        var_at_3 = cumsum_var[2]
        ax.plot(3, var_at_3, "ro", markersize=10)
        ax.text(0.98, 0.92, f'Variance at 3 PCs: {var_at_3:.2%}', 
                fontsize=11, fontweight='bold', ha='right', va='top',
                transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax.set_xlabel("Number of Components", fontsize=12)
        ax.set_ylabel("Cumulative Explained Variance", fontsize=12)
        ax.set_title("PCA Variance Explained: First 3 Components", fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        variance_path = output_dir / "variance_explained_3pcs.png"
        plt.savefig(variance_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Variance explanation visualization saved to: {variance_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"{'='*70}")
    print("dQ/dV Reconstruction Complete")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"\nReconstruction Summary:")
    print(f"  Method: Predicted 3 PCs + inverse PCA transform")
    print(f"  Test samples: {len(reference_dqdv)}")
    print(f"  Curve length: {reference_dqdv.shape[1]} points")
    print(f"\n  Overall dQ/dV Error (Predicted vs Reference):")
    print(f"    RMSE: {errors['rmse_overall']:.6f}")
    print(f"    MAE:  {errors['mae_overall']:.6f}")
    if explained_var is not None:
        print(f"\n  Variance Explained by First 3 PCs:")
        print(f"    Cumulative: {cumsum_var[2]:.2%}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
