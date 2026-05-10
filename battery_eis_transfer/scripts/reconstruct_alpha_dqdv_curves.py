"""
Reconstruct Alpha dQ/dV curves from predicted PCA coefficients.

This script takes the predicted PCA coefficients from the fine-tuned model
and reconstructs the full 400-point dQ/dV curves.

Workflow:
1. Load fitted PCA model and mean curve from Alpha training
2. Load predicted PCA coefficients from test predictions
3. Load original test curves for comparison
4. Reconstruct curves by:
   - Padding predicted PCs with zeros for remaining components
   - Applying inverse PCA transform
   - Adding back mean curve
5. Compute reconstruction errors (RMSE, MAE per curve)
6. Generate visualizations (reconstructed vs original)
7. Save reconstructed curves to CSV
"""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings('ignore')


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


# ============================================================================
# Configuration
# ============================================================================

# Paths
PCA_MODEL_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "alpha_dqdv_pca.joblib"
MEAN_CURVE_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "alpha_dqdv_mean_curve.npy"
EXPLAINED_VAR_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "alpha_dqdv_explained_variance_ratio.npy"

# Data paths
PCA_COEFFS_DATA = Path(__file__).parent.parent / "data" / "processed" / "alpha_dqdv_pca_coeffs.csv"
SPLIT_MAPPING_FILE = Path(__file__).parent.parent / "data" / "processed" / "alpha_dqdv_split_mapping.json"
TEST_PREDICTIONS = Path(__file__).parent.parent / "outputs" / "alpha_dqdv_pca_finetune" / "test_predictions.csv"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "alpha_dqdv_reconstructed"

# Configuration
NUM_PREDICTED_PCS = 3  # We predict first 3 PCs in current training
NUM_TOTAL_PCS = 400   # Full PCA model has up to 400 components (dQ/dV has 400 points)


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
        print(f"  ✓ Explained variance (first {NUM_PREDICTED_PCS} PCs): {cumsum_var[NUM_PREDICTED_PCS-1]:.2%}")
    
    return pca_model, mean_curve, explained_var


def reconstruct_from_predicted_pcs(pca_model, mean_curve, predicted_pcs):
    """
    Reconstruct full 400-point curves from PCA coefficients.
    
    Args:
        pca_model: Fitted PCA model
        mean_curve: Mean curve from training (400,)
        predicted_pcs: PCA coefficients (n_samples, n_components)
                      If n_components < total, will pad with zeros
    
    Returns:
        Reconstructed curves (n_samples, 400)
    """
    n_samples = predicted_pcs.shape[0]
    n_components_input = predicted_pcs.shape[1]
    n_components_pca = pca_model.n_components_
    
    # Create full coefficient matrix
    if n_components_input < n_components_pca:
        # Pad with zeros for missing PCs
        full_coeffs = np.zeros((n_samples, n_components_pca))
        full_coeffs[:, :n_components_input] = predicted_pcs
    else:
        # Use all components as-is
        full_coeffs = predicted_pcs[:, :n_components_pca]
    
    # Inverse transform: coeffs @ components.T -> centered curves
    reconstructed_centered = full_coeffs @ pca_model.components_
    
    # Add back mean curve
    reconstructed = reconstructed_centered + mean_curve
    
    return reconstructed


def load_test_data():
    """Load test split data and predictions using split mapping."""
    print(f"\nLoading test data...")
    
    # Load split mapping
    with open(SPLIT_MAPPING_FILE, 'r') as f:
        split_mapping = json.load(f)
    
    test_indices = split_mapping.get('test_indices', [])
    print(f"  ✓ Loaded split mapping with {len(test_indices)} test indices")
    
    # Load full coefficients data
    df_coeffs = pd.read_csv(PCA_COEFFS_DATA)
    test_df = df_coeffs.iloc[test_indices].reset_index(drop=True)
    print(f"  ✓ Loaded {len(test_df)} test samples from {PCA_COEFFS_DATA.name}")
    
    # Load predictions
    df_pred = pd.read_csv(TEST_PREDICTIONS)
    print(f"  ✓ Loaded {len(df_pred)} predictions from {TEST_PREDICTIONS.name}")
    
    if len(test_df) != len(df_pred):
        print(f"  ⚠ Warning: sample count mismatch ({len(test_df)} vs {len(df_pred)})")
    
    return test_df, df_pred


def extract_true_pca_coefficients(df_test):
    """Extract all true PCA coefficients from test data for reference."""
    pc_cols = [f"pc_{i+1}" for i in range(400)]
    available_pc_cols = [col for col in pc_cols if col in df_test.columns]
    
    print(f"\n  Found {len(available_pc_cols)} true PCA coefficients")
    
    true_pcs = df_test[available_pc_cols].values
    return true_pcs, available_pc_cols


def extract_predicted_pcs(df_pred):
    """Extract predicted PC coefficients."""
    pc_cols = [f"pred_pc_{i+1}" for i in range(NUM_PREDICTED_PCS)]
    if not all(col in df_pred.columns for col in pc_cols):
        available_cols = [col for col in df_pred.columns if "pred" in col or "pc" in col]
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
    print("Alpha dQ/dV Curve Reconstruction from Predicted PCA Coefficients")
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
    print("Step 4: Reconstruct dQ/dV Curves")
    print(f"{'='*70}")
    
    # Reference: use all true PCs to create ground truth curves
    reference_curves = reconstruct_from_predicted_pcs(
        pca_model, mean_curve, true_pcs
    )
    print(f"  ✓ Ground truth curves shape: {reference_curves.shape}")
    
    # Predicted: use only predicted PCs
    reconstructed_curves = reconstruct_from_predicted_pcs(
        pca_model, mean_curve, predicted_pcs
    )
    print(f"  ✓ Reconstructed curves ({NUM_PREDICTED_PCS} predicted PCs) shape: {reconstructed_curves.shape}")
    print(f"  ✓ Method: Predicted {NUM_PREDICTED_PCS} PCs + inverse PCA transform + mean restoration")
    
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
    output_df = df_test[["sample_id", "cell_id", "temperature_c"]].copy()
    
    # Add reconstructed curves (from predicted PCs)
    for i in range(reconstructed_curves.shape[1]):
        output_df[f"dqdv_{i+1}_pred_{NUM_PREDICTED_PCS}pc"] = reconstructed_curves[:, i]
    
    # Add ground truth curves (from all PCs)
    for i in range(reference_curves.shape[1]):
        output_df[f"dqdv_{i+1}_groundtruth"] = reference_curves[:, i]
    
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
        "num_predicted_pcs": NUM_PREDICTED_PCS,
        "num_samples": len(output_df),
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
    
    # Voltage range for x-axis (2.5V to 4.18V with 400 points)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    for idx, ax in enumerate(axes):
        sample_id = df_test.iloc[idx]["sample_id"]
        cycle_num = df_test.iloc[idx]["cycle_number"]
        
        ax.plot(voltage_values, reference_curves[idx], "o-", label=f"Ground Truth (Cycle {cycle_num})", 
               linewidth=2.5, markersize=5, alpha=0.85, color=STANFORD_COLORS['palo_alto'])
        ax.plot(voltage_values, reconstructed_curves[idx], "s--", label=f"Predicted ({NUM_PREDICTED_PCS} PCs, Cycle {cycle_num})", 
               linewidth=2.5, markersize=5, alpha=0.85, color=STANFORD_COLORS['cardinal_red'])
        
        ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
        ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
        ax.set_xlim([2.5, 4.18])
        ax.tick_params(axis='both', labelsize=14)
        
        rmse_val = errors["rmse_curves"][idx]
        ax.set_title(f"Sample {idx}: {sample_id} (RMSE={rmse_val:.6f})", fontsize=19, fontweight='bold')
        
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.set_facecolor('#FAFAFA')
        ax.legend(fontsize=12, loc='best', framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])
    
    plt.tight_layout()
    curves_plot_path = output_dir / "reconstructed_curves_examples.png"
    plt.savefig(curves_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Reconstructed curves visualization saved to: {curves_plot_path}")
    
    # Visualization 2: Reconstruction error distribution with baseline comparison
    # Calculate baseline: predict using the mean curve for all samples
    mean_curve_baseline = reference_curves.mean(axis=0)
    baseline_rmse_curves = np.sqrt(np.mean((reference_curves - mean_curve_baseline) ** 2, axis=1))
    baseline_mae_curves = np.mean(np.abs(reference_curves - mean_curve_baseline), axis=1)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('white')
    
    # Calculate consistent bins for comparison (26 bins like in Cap-V)
    rmse_min = min(errors["rmse_curves"].min(), baseline_rmse_curves.min())
    rmse_max = max(errors["rmse_curves"].max(), baseline_rmse_curves.max())
    rmse_bins = np.linspace(rmse_min, rmse_max, 26)
    
    mae_min = min(errors["mae_curves"].min(), baseline_mae_curves.min())
    mae_max = max(errors["mae_curves"].max(), baseline_mae_curves.max())
    mae_bins = np.linspace(mae_min, mae_max, 26)
    
    # Top-left: RMSE for predicted PCs
    ax = axes[0, 0]
    ax.hist(errors["rmse_curves"], bins=rmse_bins, alpha=0.75, edgecolor=STANFORD_COLORS['black'], linewidth=1.5, color=STANFORD_COLORS['cardinal_red'])
    ax.axvline(errors["rmse_curves"].mean(), color=STANFORD_COLORS['cardinal_red_dark'], linestyle='--', linewidth=3, label=f'Mean: {errors["rmse_curves"].mean():.6f}')
    ax.set_xlabel("RMSE", fontsize=20, fontweight='bold')
    ax.set_ylabel("Frequency", fontsize=20, fontweight='bold')
    ax.set_title(f"{NUM_PREDICTED_PCS} PCs Prediction - Per-Curve RMSE", fontsize=22, fontweight='bold', color=STANFORD_COLORS['black'])
    ax.legend(fontsize=16, loc='upper right', framealpha=0.95)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], axis='y', linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Top-right: MAE for predicted PCs
    ax = axes[0, 1]
    ax.hist(errors["mae_curves"], bins=mae_bins, alpha=0.75, edgecolor=STANFORD_COLORS['black'], linewidth=1.5, color=STANFORD_COLORS['cardinal_red_light'])
    ax.axvline(errors["mae_curves"].mean(), color=STANFORD_COLORS['cardinal_red_dark'], linestyle='--', linewidth=3, label=f'Mean: {errors["mae_curves"].mean():.6f}')
    ax.set_xlabel("MAE", fontsize=20, fontweight='bold')
    ax.set_ylabel("Frequency", fontsize=20, fontweight='bold')
    ax.set_title(f"{NUM_PREDICTED_PCS} PCs Prediction - Per-Curve MAE", fontsize=22, fontweight='bold', color=STANFORD_COLORS['black'])
    ax.legend(fontsize=16, loc='upper right', framealpha=0.95)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], axis='y', linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Bottom-left: RMSE for Baseline
    ax = axes[1, 0]
    ax.hist(baseline_rmse_curves, bins=rmse_bins, alpha=0.75, edgecolor=STANFORD_COLORS['black'], linewidth=1.5, color=STANFORD_COLORS['palo_verde'])
    ax.axvline(baseline_rmse_curves.mean(), color=STANFORD_COLORS['palo_verde_dark'], linestyle='--', linewidth=3, label=f'Mean: {baseline_rmse_curves.mean():.6f}')
    ax.set_xlabel("RMSE", fontsize=20, fontweight='bold')
    ax.set_ylabel("Frequency", fontsize=20, fontweight='bold')
    ax.set_title("Baseline (Mean Curve) - Per-Curve RMSE", fontsize=22, fontweight='bold', color=STANFORD_COLORS['black'])
    ax.legend(fontsize=16, loc='upper right', framealpha=0.95)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], axis='y', linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Bottom-right: MAE for Baseline
    ax = axes[1, 1]
    ax.hist(baseline_mae_curves, bins=mae_bins, alpha=0.75, edgecolor=STANFORD_COLORS['black'], linewidth=1.5, color=STANFORD_COLORS['palo_verde_light'])
    ax.axvline(baseline_mae_curves.mean(), color=STANFORD_COLORS['palo_verde_dark'], linestyle='--', linewidth=3, label=f'Mean: {baseline_mae_curves.mean():.6f}')
    ax.set_xlabel("MAE", fontsize=20, fontweight='bold')
    ax.set_ylabel("Frequency", fontsize=20, fontweight='bold')
    ax.set_title("Baseline (Mean Curve) - Per-Curve MAE", fontsize=22, fontweight='bold', color=STANFORD_COLORS['black'])
    ax.legend(fontsize=16, loc='upper right', framealpha=0.95)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], axis='y', linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    plt.tight_layout()
    error_dist_path = output_dir / "reconstruction_error_distribution.png"
    plt.savefig(error_dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Error distribution visualization saved to: {error_dist_path}")
    print(f"    {NUM_PREDICTED_PCS} PCs vs Baseline Comparison:")
    print(f"      RMSE: {NUM_PREDICTED_PCS} PCs mean={errors['rmse_curves'].mean():.6f}, Baseline mean={baseline_rmse_curves.mean():.6f}")
    print(f"      MAE:  {NUM_PREDICTED_PCS} PCs mean={errors['mae_curves'].mean():.6f}, Baseline mean={baseline_mae_curves.mean():.6f}")
    
    # Visualization 3: Variance explained by predicted PCs
    if explained_var is not None:
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('white')
        
        cumsum_var = np.cumsum(explained_var)
        
        # All components
        ax.plot(range(1, min(len(cumsum_var)+1, 51)), cumsum_var[:50], "o-", linewidth=2.5, markersize=7, 
               color=STANFORD_COLORS['palo_verde'], markerfacecolor=STANFORD_COLORS['palo_verde_light'], 
               markeredgecolor=STANFORD_COLORS['palo_verde_dark'], markeredgewidth=1.5, label="Full PCA model")
        
        # Highlight predicted PCs
        ax.axvline(x=NUM_PREDICTED_PCS, color=STANFORD_COLORS['cardinal_red'], linestyle='--', linewidth=2, alpha=0.6)
        ax.fill_between([0, NUM_PREDICTED_PCS], 0, 1, alpha=0.1, color=STANFORD_COLORS['cardinal_red'], label=f'Predicted ({NUM_PREDICTED_PCS} PCs)')
        
        # Mark the variance at predicted PCs
        if NUM_PREDICTED_PCS <= len(cumsum_var):
            var_at_pred = cumsum_var[NUM_PREDICTED_PCS-1]
            ax.plot(NUM_PREDICTED_PCS, var_at_pred, "o", markersize=12, color=STANFORD_COLORS['cardinal_red'], 
                   markerfacecolor=STANFORD_COLORS['cardinal_red_light'], markeredgecolor=STANFORD_COLORS['black'], markeredgewidth=2)
            ax.text(NUM_PREDICTED_PCS + 1.5, var_at_pred, f"{var_at_pred:.1%}", fontsize=16, fontweight='bold', va='center')
        
        ax.set_xlabel("Number of Principal Components", fontsize=18, fontweight='bold')
        ax.set_ylabel("Cumulative Explained Variance", fontsize=18, fontweight='bold')
        ax.set_title("Alpha dQ/dV PCA: Cumulative Explained Variance", fontsize=20, fontweight='bold')
        ax.tick_params(axis='both', labelsize=14)
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.legend(fontsize=14, loc='lower right', framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])
        ax.set_ylim([0, 1.05])
        ax.set_facecolor('#FAFAFA')
        
        plt.tight_layout()
        var_plot_path = output_dir / "cumulative_explained_variance.png"
        plt.savefig(var_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Cumulative variance plot saved to: {var_plot_path}")
    
    # Visualization 4: Superposed curves - Ground Truth
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor('white')
    
    # X-axis: Voltage values (2.5V to 4.18V with 400 points)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    # Color by cycle number using Stanford color gradient
    cycles = df_test["cycle_number"].values
    valid_cycles = cycles[~np.isnan(cycles)]
    
    # Create custom colormap using Stanford colors
    stanford_colors_list = [STANFORD_COLORS['sky'], STANFORD_COLORS['palo_verde'], STANFORD_COLORS['poppy']]
    stanford_cmap = LinearSegmentedColormap.from_list("stanford", stanford_colors_list)
    
    if len(valid_cycles) > 0:
        norm = plt.Normalize(vmin=valid_cycles.min(), vmax=valid_cycles.max())
    else:
        norm = plt.Normalize(vmin=0, vmax=1)
    
    # Plot all reference curves
    for idx in range(reference_curves.shape[0]):
        cycle = df_test.iloc[idx]["cycle_number"]
        color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        ax.plot(voltage_values, reference_curves[idx], color=color, alpha=0.65, linewidth=1.8)
    
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim([2.5, 4.18])
    ax.set_title("dQ/dV Curves: Ground Truth", fontsize=20, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Add colorbar for cycle numbers
    sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Cycle Number', pad=0.02)
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label('Cycle Number', fontsize=16)
    
    plt.tight_layout()
    ref_curves_path = output_dir / "superposed_curves_groundtruth.png"
    plt.savefig(ref_curves_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed ground truth curves saved to: {ref_curves_path}")
    
    # Visualization 5: Superposed curves - Predicted
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor('white')
    
    # X-axis: Voltage values (2.5V to 4.18V with 400 points)
    voltage_values = np.linspace(2.5, 4.18, reconstructed_curves.shape[1])
    
    # Plot all reconstructed curves
    for idx in range(reconstructed_curves.shape[0]):
        cycle = df_test.iloc[idx]["cycle_number"]
        color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        ax.plot(voltage_values, reconstructed_curves[idx], color=color, alpha=0.65, linewidth=1.8)
    
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim([2.5, 4.18])
    ax.set_title(f"dQ/dV Curves: Predicted ({NUM_PREDICTED_PCS} PCs)", fontsize=20, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Add colorbar for cycle numbers
    sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Cycle Number', pad=0.02)
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label('Cycle Number', fontsize=16)
    
    plt.tight_layout()
    pred_curves_path = output_dir / "superposed_curves_predicted.png"
    plt.savefig(pred_curves_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed predicted curves saved to: {pred_curves_path}")
    
    # Visualization 6: Side-by-side comparison - Reference + Predicted
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor('white')
    
    # X-axis: Voltage values (2.5V to 4.18V with 400 points)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    # Reference curves
    ax = axes[0]
    for idx in range(reference_curves.shape[0]):
        cycle = df_test.iloc[idx]["cycle_number"]
        color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        ax.plot(voltage_values, reference_curves[idx], color=color, alpha=0.65, linewidth=1.8)
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim([2.5, 4.18])
    ax.set_title("Reference (Ground Truth)", fontsize=20, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
    sm.set_array([])
    cbar1 = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar1.ax.tick_params(labelsize=14)
    cbar1.set_label('Cycle Number', fontsize=16)
    
    # Predicted curves
    ax = axes[1]
    for idx in range(reconstructed_curves.shape[0]):
        cycle = df_test.iloc[idx]["cycle_number"]
        color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        ax.plot(voltage_values, reconstructed_curves[idx], color=color, alpha=0.65, linewidth=1.8)
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim([2.5, 4.18])
    ax.set_title(f"Predicted ({NUM_PREDICTED_PCS} PCs)", fontsize=20, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
    sm.set_array([])
    cbar2 = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar2.ax.tick_params(labelsize=14)
    cbar2.set_label('Cycle Number', fontsize=16)
    
    plt.tight_layout()
    comparison_path = output_dir / "superposed_curves_comparison.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed curves comparison saved to: {comparison_path}")
    
    # Visualization 7: Selected samples - detail view
    # Select a few samples for detailed visualization
    n_samples_to_show = min(5, len(reference_curves))
    sample_indices = np.random.choice(len(reference_curves), n_samples_to_show, replace=False)
    sample_indices = sorted(sample_indices)
    
    # Create a figure with subplots for each selected sample
    fig, axes = plt.subplots(len(sample_indices), 1, figsize=(12, 3.5*len(sample_indices)))
    if len(sample_indices) == 1:
        axes = [axes]
    
    # Voltage range for x-axis (2.5V to 4.18V with 400 points)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    for plot_idx, sample_idx in enumerate(sample_indices):
        ax = axes[plot_idx]
        
        sample_id = df_test.iloc[sample_idx]["sample_id"]
        cycle_num = df_test.iloc[sample_idx]["cycle_number"]
        
        ax.plot(voltage_values, reference_curves[sample_idx], "o-", 
               linewidth=2.5, markersize=4, alpha=0.85, label=f'Ground Truth (Cycle {cycle_num})', color=STANFORD_COLORS['palo_alto'])
        ax.plot(voltage_values, reconstructed_curves[sample_idx], "s--", 
               linewidth=2.5, markersize=4, alpha=0.85, label=f'Predicted ({NUM_PREDICTED_PCS} PCs, Cycle {cycle_num})', color=STANFORD_COLORS['cardinal_red'])
        
        rmse_val = errors['rmse_curves'][sample_idx]
        mae_val = errors['mae_curves'][sample_idx]
        
        ax.set_xlabel("Voltage (V)", fontsize=17, fontweight='bold')
        ax.set_ylabel("dQ/dV", fontsize=17, fontweight='bold')
        ax.tick_params(axis='both', labelsize=13)
        ax.set_xlim([2.5, 4.18])
        ax.set_title(f"Sample {sample_idx}: {sample_id} (RMSE={rmse_val:.6f}, MAE={mae_val:.6f})", 
                    fontsize=18, fontweight='bold')
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.set_facecolor('#FAFAFA')
        if plot_idx == 0:
            ax.legend(fontsize=13, loc='best', framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])
    
    plt.tight_layout()
    selected_samples_path = output_dir / "selected_samples_detail.png"
    plt.savefig(selected_samples_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Selected samples detail plot saved to: {selected_samples_path}")
    
    # Visualization 8: Superposed curves for selected samples only
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('white')
    
    # Voltage range for x-axis (2.5V to 4.18V with 400 points)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    # Select a few samples for superposed view
    n_superposed_samples = min(10, len(reference_curves))
    superposed_indices = np.random.choice(len(reference_curves), n_superposed_samples, replace=False)
    
    # Ground truth - selected samples only
    ax = axes[0]
    for sample_idx in superposed_indices:
        cycle = df_test.iloc[sample_idx]["cycle_number"]
        color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        ax.plot(voltage_values, reference_curves[sample_idx], color=color, alpha=0.65, linewidth=1.8)
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim([2.5, 4.18])
    ax.set_title(f"Ground Truth ({n_superposed_samples} Selected Samples)", fontsize=20, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Predicted - selected samples only
    ax = axes[1]
    for sample_idx in superposed_indices:
        cycle = df_test.iloc[sample_idx]["cycle_number"]
        color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        ax.plot(voltage_values, reconstructed_curves[sample_idx], color=color, alpha=0.65, linewidth=1.8)
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim([2.5, 4.18])
    ax.set_title(f"Predicted - {NUM_PREDICTED_PCS} PCs ({n_superposed_samples} Selected Samples)", fontsize=20, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Add colorbar for cycle numbers
    sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, label='Cycle Number', pad=0.02, fraction=0.046)
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label('Cycle Number', fontsize=16)
    
    plt.tight_layout()
    selected_superposed_path = output_dir / "superposed_curves_selected_samples.png"
    plt.savefig(selected_superposed_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed curves for selected samples saved to: {selected_superposed_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print(f"{'='*70}")
    print("Reconstruction Complete")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"\nReconstruction Summary:")
    print(f"  Method: Predicted {NUM_PREDICTED_PCS} PCs + inverse PCA transform")
    print(f"  Test samples: {len(reference_curves)}")
    print(f"  Curve length: {reference_curves.shape[1]} points")
    print(f"\n  Overall Error (Predicted vs Reference):")
    print(f"    RMSE: {errors['rmse_overall']:.6f}")
    print(f"    MAE:  {errors['mae_overall']:.6f}")
    if explained_var is not None:
        cumsum_var = np.cumsum(explained_var)
        print(f"    Variance explained by {NUM_PREDICTED_PCS} PCs: {cumsum_var[NUM_PREDICTED_PCS-1]:.2%}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
