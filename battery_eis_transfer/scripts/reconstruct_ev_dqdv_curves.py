"""
Reconstruct EV dQ/dV curves from predicted PCA coefficients.

This script takes the 5 predicted PCA coefficients from the fine-tuned model
and reconstructs the full 400-point dQ/dV curves.

Workflow:
1. Load fitted PCA model and mean curve from training
2. Load predicted PCA coefficients (pc_1 to pc_5) from test predictions
3. Load original test curves for comparison
4. Reconstruct curves by:
   - Padding predicted 5 PCs with zeros for remaining components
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
PCA_MODEL_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "ev_dqdv_pca.joblib"
MEAN_CURVE_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "ev_dqdv_mean_curve.npy"
EXPLAINED_VAR_PATH = Path(__file__).parent.parent / "outputs" / "pca" / "ev_dqdv_explained_variance_ratio.npy"

# Data paths
PCA_COEFFS_DATA = Path(__file__).parent.parent / "data" / "processed" / "ev_dqdv_pca_coeffs.csv"
SPLIT_MAPPING_FILE = Path(__file__).parent.parent / "data" / "processed" / "ev_dqdv_split_mapping.json"
TEST_PREDICTIONS = Path(__file__).parent.parent / "outputs" / "ev_dqdv_pca_finetune" / "test_predictions.csv"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "ev_dqdv_reconstructed"

# Configuration
NUM_PREDICTED_PCS = 5  # We predict first 5 PCs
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
    print("EV dQ/dV Curve Reconstruction from Predicted PCA Coefficients")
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
    
    fig, axes = plt.subplots(n_samples_to_plot, 1, figsize=(14, 3.5*n_samples_to_plot))
    if n_samples_to_plot == 1:
        axes = [axes]
    
    fig.patch.set_facecolor('white')
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    for idx, ax in enumerate(axes):
        sample_id = df_test.iloc[idx]["sample_id"]
        
        ax.plot(voltage_values, reference_curves[idx], "o-", label="Ground Truth", linewidth=2.5, 
               markersize=4, alpha=0.7, color=STANFORD_COLORS['palo_alto'])
        ax.plot(voltage_values, reconstructed_curves[idx], "s--", label=f"Predicted ({NUM_PREDICTED_PCS} PCs)", 
               linewidth=2.5, markersize=4, alpha=0.7, color=STANFORD_COLORS['cardinal_red'])
        
        ax.set_xlabel("Voltage (V)", fontsize=12, fontweight='bold')
        ax.set_ylabel("dQ/dV", fontsize=12, fontweight='bold')
        
        rmse_val = errors["rmse_curves"][idx]
        ax.set_title(f"Sample {idx}: {sample_id} (RMSE={rmse_val:.6f})", fontsize=13, fontweight='bold')
        
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.set_facecolor('#FAFAFA')
        if idx == 0:
            ax.legend(fontsize=11, loc='best', framealpha=0.95)
    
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
    
    # Calculate consistent bins for comparison
    rmse_min = min(errors["rmse_curves"].min(), baseline_rmse_curves.min())
    rmse_max = max(errors["rmse_curves"].max(), baseline_rmse_curves.max())
    rmse_bins = np.linspace(rmse_min, rmse_max, 26)
    
    mae_min = min(errors["mae_curves"].min(), baseline_mae_curves.min())
    mae_max = max(errors["mae_curves"].max(), baseline_mae_curves.max())
    mae_bins = np.linspace(mae_min, mae_max, 26)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('white')
    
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
        fig, ax = plt.subplots(figsize=(11, 7))
        fig.patch.set_facecolor('white')
        
        cumsum_var = np.cumsum(explained_var)
        
        # All components (up to 50 for visibility)
        n_show = min(50, len(cumsum_var))
        ax.plot(range(1, n_show+1), cumsum_var[:n_show], "o-", linewidth=2.5, markersize=7, 
               label="Full PCA model", color=STANFORD_COLORS['palo_verde'])
        
        # Highlight predicted PCs
        ax.axvline(x=NUM_PREDICTED_PCS, color=STANFORD_COLORS['cardinal_red'], 
                  linestyle='--', linewidth=2.5, alpha=0.7)
        ax.fill_between([0, NUM_PREDICTED_PCS], 0, 1, alpha=0.15, color=STANFORD_COLORS['cardinal_red_light'], 
                        label=f'Predicted ({NUM_PREDICTED_PCS} PCs)')
        
        # Mark the variance at predicted PCs
        if NUM_PREDICTED_PCS <= len(cumsum_var):
            var_at_pred = cumsum_var[NUM_PREDICTED_PCS-1]
            ax.plot(NUM_PREDICTED_PCS, var_at_pred, "o", markersize=12, 
                   color=STANFORD_COLORS['cardinal_red'], markeredgecolor=STANFORD_COLORS['black'], 
                   markeredgewidth=1.5)
            ax.text(NUM_PREDICTED_PCS, var_at_pred, f"  {var_at_pred:.1%}", fontsize=12, 
                   va='center', fontweight='bold')
        
        ax.set_xlabel("Number of Principal Components", fontsize=12, fontweight='bold')
        ax.set_ylabel("Cumulative Explained Variance", fontsize=12, fontweight='bold')
        ax.set_title("EV dQ/dV PCA: Cumulative Explained Variance", fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.legend(fontsize=11, loc='lower right', framealpha=0.95)
        ax.set_ylim([0, 1.0])
        ax.set_facecolor('#FAFAFA')
        
        plt.tight_layout()
        var_plot_path = output_dir / "cumulative_explained_variance.png"
        plt.savefig(var_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Cumulative variance plot saved to: {var_plot_path}")
    
    # Visualization 4: Superposed curves - Ground Truth
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor('white')
    
    # X-axis: Voltage from 2.5V to 4.18V (same as Cap-V)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    # Color by cycle number using Stanford color gradient
    if "cycle_number" in df_test.columns:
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
            if np.isnan(cycles[idx]):
                color = STANFORD_COLORS['cool_grey']
            else:
                color = stanford_cmap(norm(cycles[idx]))
            ax.plot(voltage_values, reference_curves[idx], alpha=0.65, linewidth=1.8, color=color)
        
        sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Cycle Number", fontsize=16, fontweight='bold')
        cbar.ax.tick_params(labelsize=14)
    else:
        # Fallback: use single color
        for idx in range(reference_curves.shape[0]):
            ax.plot(voltage_values, reference_curves[idx], alpha=0.65, linewidth=1.8, color=STANFORD_COLORS['palo_alto'])
    
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.set_title("dQ/dV Curves: Ground Truth", fontsize=20, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    plt.tight_layout()
    ref_curves_path = output_dir / "superposed_curves_groundtruth.png"
    plt.savefig(ref_curves_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed ground truth curves saved to: {ref_curves_path}")
    
    # Visualization 5: Superposed curves - Predicted
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor('white')
    
    # X-axis: Voltage from 2.5V to 4.18V (same as Cap-V)
    voltage_values = np.linspace(2.5, 4.18, reconstructed_curves.shape[1])
    
    # Color by cycle number using Stanford color gradient
    if "cycle_number" in df_test.columns:
        cycles = df_test["cycle_number"].values
        valid_cycles = cycles[~np.isnan(cycles)]
        
        # Create custom colormap using Stanford colors
        stanford_colors_list = [STANFORD_COLORS['sky'], STANFORD_COLORS['palo_verde'], STANFORD_COLORS['poppy']]
        stanford_cmap = LinearSegmentedColormap.from_list("stanford", stanford_colors_list)
        
        if len(valid_cycles) > 0:
            norm = plt.Normalize(vmin=valid_cycles.min(), vmax=valid_cycles.max())
        else:
            norm = plt.Normalize(vmin=0, vmax=1)
        
        # Plot all predicted curves
        for idx in range(reconstructed_curves.shape[0]):
            if np.isnan(cycles[idx]):
                color = STANFORD_COLORS['cool_grey']
            else:
                color = stanford_cmap(norm(cycles[idx]))
            ax.plot(voltage_values, reconstructed_curves[idx], alpha=0.65, linewidth=1.8, color=color)
        
        sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Cycle Number", fontsize=16, fontweight='bold')
        cbar.ax.tick_params(labelsize=14)
    else:
        # Fallback: use single color
        for idx in range(reconstructed_curves.shape[0]):
            ax.plot(voltage_values, reconstructed_curves[idx], alpha=0.65, linewidth=1.8, color=STANFORD_COLORS['cardinal_red'])
    
    ax.set_xlabel("Voltage (V)", fontsize=18, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=18, fontweight='bold')
    ax.set_title(f"dQ/dV Curves: Predicted ({NUM_PREDICTED_PCS} PCs)", fontsize=20, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    plt.tight_layout()
    pred_curves_path = output_dir / "superposed_curves_predicted.png"
    plt.savefig(pred_curves_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed predicted curves saved to: {pred_curves_path}")
    
    # Visualization 6: Side-by-side comparison - Reference + Predicted
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor('white')
    
    # X-axis: Voltage from 2.5V to 4.18V (same as Cap-V, 400 points)
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    # Color setup if cycle info available
    if 'cycle_number' in df_test.columns:
        cycles = df_test["cycle_number"].values
        valid_cycles = cycles[~np.isnan(cycles)]
        if len(valid_cycles) > 0:
            norm = plt.Normalize(vmin=valid_cycles.min(), vmax=valid_cycles.max())
            stanford_colors_list = [STANFORD_COLORS['sky'], STANFORD_COLORS['palo_verde'], STANFORD_COLORS['poppy']]
            stanford_cmap = LinearSegmentedColormap.from_list("stanford", stanford_colors_list)
        else:
            norm = None
            stanford_cmap = None
    else:
        norm = None
        stanford_cmap = None
    
    # Reference curves
    ax = axes[0]
    for idx in range(reference_curves.shape[0]):
        if stanford_cmap is not None and norm is not None:
            cycle = df_test.iloc[idx]["cycle_number"]
            color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        else:
            color = STANFORD_COLORS['palo_alto']
        ax.plot(voltage_values, reference_curves[idx], color=color, alpha=0.65, linewidth=1.8)
    ax.set_xlabel("Voltage (V)", fontsize=24, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=24, fontweight='bold')
    ax.set_title("Reference (Ground Truth)", fontsize=28, fontweight='bold')
    ax.tick_params(axis='both', labelsize=18)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    if stanford_cmap is not None:
        sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Cycle Number", fontsize=20, fontweight='bold')
    
    # Predicted curves
    ax = axes[1]
    for idx in range(reconstructed_curves.shape[0]):
        if stanford_cmap is not None and norm is not None:
            cycle = df_test.iloc[idx]["cycle_number"]
            color = stanford_cmap(norm(cycle)) if not np.isnan(cycle) else STANFORD_COLORS['cool_grey']
        else:
            color = STANFORD_COLORS['cardinal_red']
        ax.plot(voltage_values, reconstructed_curves[idx], color=color, alpha=0.65, linewidth=1.8)
    ax.set_xlabel("Voltage (V)", fontsize=24, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=24, fontweight='bold')
    ax.set_title(f"Predicted ({NUM_PREDICTED_PCS} PCs)", fontsize=28, fontweight='bold')
    ax.tick_params(axis='both', labelsize=18)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    if stanford_cmap is not None:
        sm = plt.cm.ScalarMappable(cmap=stanford_cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Cycle Number", fontsize=20, fontweight='bold')
    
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
    fig, axes = plt.subplots(len(sample_indices), 1, figsize=(14, 4*len(sample_indices)))
    if len(sample_indices) == 1:
        axes = [axes]
    
    fig.patch.set_facecolor('white')
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    for plot_idx, sample_idx in enumerate(sample_indices):
        ax = axes[plot_idx]
        
        sample_id = df_test.iloc[sample_idx]["sample_id"]
        
        ax.plot(voltage_values, reference_curves[sample_idx], "o-", 
               linewidth=2.5, markersize=3, alpha=0.7, label='Ground Truth',
               color=STANFORD_COLORS['palo_alto'])
        ax.plot(voltage_values, reconstructed_curves[sample_idx], "s--", 
               linewidth=2.5, markersize=3, alpha=0.7, label=f'Predicted ({NUM_PREDICTED_PCS} PCs)',
               color=STANFORD_COLORS['cardinal_red'])
        
        rmse_val = errors['rmse_curves'][sample_idx]
        mae_val = errors['mae_curves'][sample_idx]
        
        ax.set_xlabel("Voltage (V)", fontsize=12, fontweight='bold')
        ax.set_ylabel("dQ/dV", fontsize=12, fontweight='bold')
        ax.set_title(f"Sample {sample_idx}: {sample_id} (RMSE={rmse_val:.6f}, MAE={mae_val:.6f})", 
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
        ax.set_facecolor('#FAFAFA')
        if plot_idx == 0:
            ax.legend(fontsize=11, loc='best', framealpha=0.95)
    
    plt.tight_layout()
    selected_samples_path = output_dir / "selected_samples_detail.png"
    plt.savefig(selected_samples_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Selected samples detail plot saved to: {selected_samples_path}")
    
    # Visualization 8: Superposed curves for selected samples only
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor('white')
    
    voltage_values = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    # Select a few samples for superposed view
    n_superposed_samples = min(10, len(reference_curves))
    superposed_indices = np.random.choice(len(reference_curves), n_superposed_samples, replace=False)
    
    # Ground truth - selected samples only
    ax = axes[0]
    for sample_idx in superposed_indices:
        ax.plot(voltage_values, reference_curves[sample_idx], alpha=0.65, linewidth=1.8, 
               color=STANFORD_COLORS['palo_alto'])
    ax.set_xlabel("Voltage (V)", fontsize=13, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=13, fontweight='bold')
    ax.set_title(f"Ground Truth ({n_superposed_samples} Selected Samples)", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Predicted - selected samples only
    ax = axes[1]
    for sample_idx in superposed_indices:
        ax.plot(voltage_values, reconstructed_curves[sample_idx], alpha=0.65, linewidth=1.8, 
               color=STANFORD_COLORS['cardinal_red'])
    ax.set_xlabel("Voltage (V)", fontsize=13, fontweight='bold')
    ax.set_ylabel("dQ/dV", fontsize=13, fontweight='bold')
    ax.set_title(f"Predicted - {NUM_PREDICTED_PCS} PCs ({n_superposed_samples} Selected Samples)", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    plt.tight_layout()
    selected_superposed_path = output_dir / "superposed_curves_selected_samples.png"
    plt.savefig(selected_superposed_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Superposed curves for selected samples saved to: {selected_superposed_path}")
    
    # Visualization 9: Peak value analysis with percentage errors
    print(f"\n  Creating peak value analysis...")
    
    # Extract peak dQ/dV values (maximum in each curve)
    peak_dqdv_true = np.max(reference_curves, axis=1)
    peak_dqdv_pred = np.max(reconstructed_curves, axis=1)
    
    # Also track the index of peak for analysis
    peak_idx_true = np.argmax(reference_curves, axis=1)
    peak_idx_pred = np.argmax(reconstructed_curves, axis=1)
    
    # Calculate errors at peak positions
    peak_error_abs = np.abs(peak_dqdv_pred - peak_dqdv_true)
    peak_error_pct = np.abs((peak_dqdv_pred - peak_dqdv_true) / np.abs(peak_dqdv_true)) * 100
    
    # Create 2x2 subplot for peak value analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.patch.set_facecolor('white')
    
    # Subplot 1: Parity plot for peak values
    ax = axes[0, 0]
    ax.scatter(peak_dqdv_true, peak_dqdv_pred, s=120, alpha=0.65, edgecolors=STANFORD_COLORS['black'], 
              linewidth=1.5, color=STANFORD_COLORS['sky'])
    # Add diagonal line for perfect prediction
    min_val = min(peak_dqdv_true.min(), peak_dqdv_pred.min())
    max_val = max(peak_dqdv_true.max(), peak_dqdv_pred.max())
    margin = (max_val - min_val) * 0.05
    ax.plot([min_val-margin, max_val+margin], [min_val-margin, max_val+margin], '--', 
           linewidth=2.5, label='Perfect prediction', color=STANFORD_COLORS['cardinal_red'])
    ax.set_xlabel("True Peak dQ/dV", fontsize=20, fontweight='bold')
    ax.set_ylabel("Predicted Peak dQ/dV", fontsize=20, fontweight='bold')
    ax.set_title("Parity Plot: Peak dQ/dV Values", fontsize=22, fontweight='bold')
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.legend(fontsize=16)
    ax.set_facecolor('#FAFAFA')
    
    # Subplot 2: Absolute error in peak values
    ax = axes[0, 1]
    ax.hist(peak_error_abs, bins=10, alpha=0.75, edgecolor=STANFORD_COLORS['black'], 
           color=STANFORD_COLORS['poppy'], linewidth=1.5)
    ax.axvline(peak_error_abs.mean(), color=STANFORD_COLORS['cardinal_red_dark'], 
              linestyle='--', linewidth=2.5, label=f'Mean: {peak_error_abs.mean():.6f}')
    ax.set_xlabel("Absolute Error in Peak dQ/dV", fontsize=20, fontweight='bold')
    ax.set_ylabel("Frequency", fontsize=20, fontweight='bold')
    ax.set_title("Distribution of Absolute Peak Errors", fontsize=22, fontweight='bold')
    ax.tick_params(axis='both', labelsize=16)
    ax.legend(fontsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], axis='y', linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Subplot 3: Percentage error in peak values
    ax = axes[1, 0]
    ax.hist(peak_error_pct, bins=10, alpha=0.75, edgecolor=STANFORD_COLORS['black'], 
           color=STANFORD_COLORS['palo_verde'], linewidth=1.5)
    ax.axvline(peak_error_pct.mean(), color=STANFORD_COLORS['palo_verde_dark'], 
              linestyle='--', linewidth=2.5, label=f'Mean: {peak_error_pct.mean():.2f}%')
    ax.set_xlabel("Absolute Percentage Error (%)", fontsize=20, fontweight='bold')
    ax.set_ylabel("Frequency", fontsize=20, fontweight='bold')
    ax.set_title("Distribution of Peak Percentage Errors", fontsize=22, fontweight='bold')
    ax.tick_params(axis='both', labelsize=16)
    ax.legend(fontsize=16)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], axis='y', linestyle='--')
    ax.set_facecolor('#FAFAFA')
    
    # Subplot 4: Absolute error vs true peak value
    ax = axes[1, 1]
    scatter = ax.scatter(peak_dqdv_true, peak_error_pct, s=120, alpha=0.65, 
                        edgecolors=STANFORD_COLORS['black'], linewidth=1.5, 
                        c=peak_error_pct, cmap='RdYlGn_r')
    # Add mean error line
    ax.axhline(peak_error_pct.mean(), color=STANFORD_COLORS['cardinal_red_dark'], 
              linestyle='--', linewidth=2.5, alpha=0.7, label=f'Mean: {peak_error_pct.mean():.2f}%')
    ax.set_xlabel("True Peak dQ/dV", fontsize=12, fontweight='bold')
    ax.set_ylabel("Absolute Percentage Error (%)", fontsize=12, fontweight='bold')
    ax.set_title("Peak Percentage Error vs True Peak Value", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.set_facecolor('#FAFAFA')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("% Error", fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    peak_analysis_path = output_dir / "peak_value_analysis.png"
    plt.savefig(peak_analysis_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Peak value analysis saved to: {peak_analysis_path}")
    
    # Print statistics for peak analysis
    print(f"\n  Peak dQ/dV Analysis Statistics:")
    print(f"    True peak values:  min={peak_dqdv_true.min():.6f}, max={peak_dqdv_true.max():.6f}, mean={peak_dqdv_true.mean():.6f}")
    print(f"    Pred peak values:  min={peak_dqdv_pred.min():.6f}, max={peak_dqdv_pred.max():.6f}, mean={peak_dqdv_pred.mean():.6f}")
    print(f"    Abs error:         min={peak_error_abs.min():.6f}, max={peak_error_abs.max():.6f}, mean={peak_error_abs.mean():.6f}, std={peak_error_abs.std():.6f}")
    print(f"    Abs Pct error:     min={peak_error_pct.min():.2f}%, max={peak_error_pct.max():.2f}%, mean={peak_error_pct.mean():.2f}%, std={peak_error_pct.std():.2f}%")
    
    # Visualization 10: Percentage error heatmap across curve points
    print(f"\n  Creating percentage error heatmap...")
    
    # Calculate point-wise percentage errors
    with np.errstate(divide='ignore', invalid='ignore'):
        pct_error_per_point = np.abs((reconstructed_curves - reference_curves) / np.abs(reference_curves)) * 100
        # Replace inf/nan with max valid value for visualization
        pct_error_per_point = np.nan_to_num(pct_error_per_point, nan=0, posinf=100)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.patch.set_facecolor('white')
    
    # Heatmap: percentage error per point per sample (use voltage axis)
    ax = axes[0]
    n_show_samples = min(15, len(reference_curves))
    voltage_values_heat = np.linspace(2.5, 4.18, reference_curves.shape[1])
    
    im = ax.imshow(pct_error_per_point[:n_show_samples, :], aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=50)
    ax.set_xlabel("Voltage (V)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Sample Index", fontsize=12, fontweight='bold')
    ax.set_title(f"Point-wise Percentage Error Heatmap (First {n_show_samples} Samples)", fontsize=13, fontweight='bold')
    
    # Update x-axis to show voltage values
    n_ticks = 10
    tick_indices = np.linspace(0, reference_curves.shape[1]-1, n_ticks, dtype=int)
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([f"{voltage_values_heat[i]:.2f}" for i in tick_indices], rotation=45)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Percentage Error (%)", fontsize=16, fontweight='bold')
    cbar.ax.tick_params(labelsize=14)
    
    # Line plot: mean percentage error across all points
    ax = axes[1]
    mean_pct_error_per_point = np.mean(pct_error_per_point, axis=0)
    ax.plot(voltage_values_heat, mean_pct_error_per_point, linewidth=2.5, 
           color=STANFORD_COLORS['cardinal_red'], label='Mean % error across all samples')
    ax.fill_between(voltage_values_heat, 0, mean_pct_error_per_point, alpha=0.3, 
                    color=STANFORD_COLORS['cardinal_red_light'])
    
    # Mark peak region (around maximum dQ/dV)
    peak_indices = np.argmax(reference_curves, axis=1)
    peak_idx_range = [peak_indices.min() - 20, peak_indices.max() + 20]
    peak_idx_range = [max(0, peak_idx_range[0]), min(reference_curves.shape[1]-1, peak_idx_range[1])]
    
    # Convert peak indices to voltage values
    peak_voltage_min = voltage_values_heat[peak_idx_range[0]]
    peak_voltage_max = voltage_values_heat[peak_idx_range[1]]
    
    ax.axvspan(peak_voltage_min, peak_voltage_max, alpha=0.2, color=STANFORD_COLORS['spirited'], 
              label='Typical peak region')
    ax.set_xlabel("Voltage (V)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Mean Percentage Error (%)", fontsize=12, fontweight='bold')
    ax.set_title("Mean Percentage Error Profile Across Voltage Range", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')
    ax.legend(fontsize=11, loc='best', framealpha=0.95)
    ax.set_facecolor('#FAFAFA')
    
    plt.tight_layout()
    pct_error_heatmap_path = output_dir / "percentage_error_heatmap.png"
    plt.savefig(pct_error_heatmap_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Percentage error heatmap saved to: {pct_error_heatmap_path}")
    
    # Print point-wise error statistics
    print(f"\n  Point-wise Percentage Error Statistics:")
    print(f"    Mean across all points: {mean_pct_error_per_point.mean():.2f}%")
    print(f"    Max error at any point: {mean_pct_error_per_point.max():.2f}%")
    print(f"    Min error at any point: {mean_pct_error_per_point.min():.2f}%")
    print(f"    Std across points: {mean_pct_error_per_point.std():.2f}%")
    
    # Visualization 11: Signed error analysis (bias)
    print(f"\n  Creating signed error analysis...")
    
    # Calculate signed errors (pred - true)
    signed_error = reconstructed_curves - reference_curves
    signed_error_per_sample = np.mean(signed_error, axis=1)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Subplot 1: Signed error distribution
    ax = axes[0, 0]
    ax.hist(signed_error_per_sample, bins=10, alpha=0.7, edgecolor='black', color='steelblue')
    ax.axvline(signed_error_per_sample.mean(), color='r', linestyle='--', linewidth=2.5, 
              label=f'Mean: {signed_error_per_sample.mean():.6f}')
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.set_xlabel("Mean Signed Error (Predicted - True)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Distribution of Mean Signed Errors per Sample", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Subplot 2: Peak signed error
    peak_signed_error = peak_dqdv_pred - peak_dqdv_true
    ax = axes[0, 1]
    ax.hist(peak_signed_error, bins=10, alpha=0.7, edgecolor='black', color='coral')
    ax.axvline(peak_signed_error.mean(), color='r', linestyle='--', linewidth=2.5, 
              label=f'Mean: {peak_signed_error.mean():.6f}')
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.set_xlabel("Peak Signed Error (Predicted - True)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Distribution of Peak Signed Errors", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Subplot 3: Error magnitude vs true value (signed)
    ax = axes[1, 0]
    colors = ['red' if err > 0 else 'blue' for err in signed_error_per_sample]
    ax.scatter(np.arange(len(signed_error_per_sample)), signed_error_per_sample, 
              s=100, alpha=0.6, edgecolors='black', linewidth=1.5, c=colors)
    ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.axhline(signed_error_per_sample.mean(), color='r', linestyle='--', linewidth=2, alpha=0.7,
              label=f'Mean: {signed_error_per_sample.mean():.6f}')
    ax.set_xlabel("Sample Index", fontsize=11)
    ax.set_ylabel("Mean Signed Error", fontsize=11)
    ax.set_title("Signed Error per Sample (Red=Overprediction, Blue=Underprediction)", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Subplot 4: Heatmap of signed errors (first N samples)
    ax = axes[1, 1]
    n_samples_heatmap = min(10, len(reference_curves))
    im = ax.imshow(signed_error[:n_samples_heatmap, :], aspect='auto', cmap='RdBu_r', 
                   vmin=-np.abs(signed_error[:n_samples_heatmap, :]).max(), 
                   vmax=np.abs(signed_error[:n_samples_heatmap, :]).max())
    ax.set_xlabel("Curve Point Index", fontsize=11)
    ax.set_ylabel("Sample Index", fontsize=11)
    ax.set_title(f"Signed Error Heatmap (First {n_samples_heatmap} Samples)", fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Signed Error (Predicted - True)", fontsize=10)
    
    plt.tight_layout()
    signed_error_path = output_dir / "signed_error_analysis.png"
    plt.savefig(signed_error_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Signed error analysis saved to: {signed_error_path}")
    
    # Print bias statistics
    print(f"\n  Systematic Bias (Signed Error) Statistics:")
    print(f"    Mean signed error per sample: min={signed_error_per_sample.min():.6f}, max={signed_error_per_sample.max():.6f}, mean={signed_error_per_sample.mean():.6f}")
    print(f"    Peak signed error: min={peak_signed_error.min():.6f}, max={peak_signed_error.max():.6f}, mean={peak_signed_error.mean():.6f}")
    print(f"    Overprediction samples: {np.sum(signed_error_per_sample > 0)}/{len(signed_error_per_sample)}")
    print(f"    Underprediction samples: {np.sum(signed_error_per_sample < 0)}/{len(signed_error_per_sample)}")
    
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
    
    print(f"\n  Visualizations Generated:")
    print(f"    1. reconstructed_curves_examples.png - Sample curve comparisons")
    print(f"    2. reconstruction_error_distribution.png - RMSE/MAE distributions")
    print(f"    3. cumulative_explained_variance.png - PCA variance contribution")
    print(f"    4. superposed_curves_groundtruth.png - All ground truth curves")
    print(f"    5. superposed_curves_predicted.png - All predicted curves")
    print(f"    6. superposed_curves_comparison.png - Side-by-side comparison")
    print(f"    7. selected_samples_detail.png - Detailed view of selected samples")
    print(f"    8. superposed_curves_selected_samples.png - Selected samples superposed")
    print(f"    9. peak_value_analysis.png - Peak dQ/dV analysis with % errors")
    print(f"    10. percentage_error_heatmap.png - Point-wise % error profile")
    print(f"    11. signed_error_analysis.png - Bias and signed error analysis")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
