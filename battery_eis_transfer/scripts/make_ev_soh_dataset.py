"""
Create processed EV SOH fine-tuning dataset.

This script processes the EV dataset for scalar SOH prediction:
- Loads raw EV table
- Filters to one SOC level (default 50%)
- Ensures one row per (cell_id, sample_id)
- Validates EIS features and SOH target
- Saves clean fine-tuning table

Input:  battery_eis_transfer/data/finetune_data_soh.csv
Output: battery_eis_transfer/data/finetune_data_soh_clean.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================================
# Configuration
# ============================================================================

# File paths
INPUT_PATH = Path(__file__).parent.parent / "data" / "finetune_data_soh.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "finetune_data_soh_clean.csv"

# Expected columns in input data
METADATA_COLUMNS = [
    "sample_id",
    "cell_id",
    "cycle_number",
    "temperature_c",
    "state_id",
    "soh_target",
]

EIS_RE_COLUMNS = [f"z_re_{i:02d}" for i in range(1, 20)]  # z_re_01 to z_re_19
EIS_IM_COLUMNS = [f"z_im_{i:02d}" for i in range(1, 20)]  # z_im_01 to z_im_19
EIS_COLUMNS = EIS_RE_COLUMNS + EIS_IM_COLUMNS  # 38 total

EXPECTED_COLUMNS = METADATA_COLUMNS + EIS_COLUMNS

# Numeric columns (for type coercion)
NUMERIC_COLUMNS = [
    "cycle_number",
    "temperature_c",
    "state_id",
    "soh_target",
] + EIS_COLUMNS

# SOC level to filter (extracted from sample_id, e.g., "W3_C0_50" → 50)
DEFAULT_SOC = 50

# ============================================================================
# Main Function
# ============================================================================

def extract_soc_from_sample_id(sample_id: str) -> int:
    """
    Extract SOC level from sample_id string.
    
    Example: "W3_C0_50" → 50
    
    Args:
        sample_id: Sample ID string
    
    Returns:
        SOC level as integer
    
    Raises:
        ValueError: If cannot extract SOC
    """
    try:
        soc = int(sample_id.split("_")[-1])
        return soc
    except (IndexError, ValueError):
        raise ValueError(f"Cannot extract SOC from sample_id: {sample_id}")


def main():
    """Run the EV SOH dataset processing pipeline."""
    
    print("=" * 70)
    print("PROCESSING EV SOH FINE-TUNING DATASET")
    print("=" * 70)
    
    # ========================================================================
    # Step 1: Load CSV
    # ========================================================================
    print(f"\n[Step 1] Loading CSV from {INPUT_PATH}...")
    
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")
    
    df = pd.read_csv(INPUT_PATH)
    initial_shape = df.shape
    print(f"  ✓ Loaded: {initial_shape[0]} rows × {initial_shape[1]} columns")
    
    # ========================================================================
    # Step 2: Validate expected columns
    # ========================================================================
    print(f"\n[Step 2] Validating columns...")
    
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing expected columns: {sorted(missing_cols)}\n"
            f"Expected {len(EXPECTED_COLUMNS)} columns but found {len(df.columns)}"
        )
    
    print(f"  ✓ All {len(EXPECTED_COLUMNS)} expected columns present")
    
    # ========================================================================
    # Step 3: Keep only expected columns
    # ========================================================================
    print(f"\n[Step 3] Subsetting to expected columns...")
    
    df = df[EXPECTED_COLUMNS].copy()
    print(f"  ✓ Subset complete: {df.shape[1]} columns")
    
    # ========================================================================
    # Step 4: Extract SOC from sample_id and filter by SOC level
    # ========================================================================
    print(f"\n[Step 4] Extracting SOC from sample_id and filtering (SOC={DEFAULT_SOC})...")
    
    # Extract SOC from sample_id for each row
    df["soc"] = df["sample_id"].apply(extract_soc_from_sample_id)
    
    n_before = len(df)
    df = df[df["soc"] == DEFAULT_SOC].copy()
    n_after = len(df)
    
    if n_after == 0:
        available_soc = sorted(df["soc"].unique())
        raise ValueError(
            f"No rows found with SOC={DEFAULT_SOC}. "
            f"Available: {available_soc}"
        )
    
    print(f"  ✓ Filtered from {n_before} to {n_after} rows")
    
    # ========================================================================
    # Step 5: Ensure one row per (cell_id, sample_id)
    # ========================================================================
    print(f"\n[Step 5] Ensuring unique (cell_id, sample_id) pairs...")
    
    n_before = len(df)
    df = df.drop_duplicates(subset=["cell_id", "sample_id"], keep="first")
    n_after = len(df)
    
    if n_after < n_before:
        print(f"  ✓ Removed {n_before - n_after} duplicate pairs. Kept first occurrence.")
    else:
        print(f"  ✓ All {n_after} rows have unique (cell_id, sample_id) pairs")
    
    # ========================================================================
    # Step 6: Coerce numeric columns
    # ========================================================================
    print(f"\n[Step 6] Coercing numeric dtypes...")
    
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    print(f"  ✓ Numeric coercion complete")
    
    # ========================================================================
    # Step 7: Summarize missing values
    # ========================================================================
    print(f"\n[Step 7] Missing value summary:")
    
    missing_summary = df.isnull().sum()
    missing_summary = missing_summary[missing_summary > 0]
    
    if len(missing_summary) > 0:
        print(f"  Columns with missing values:")
        for col, count in missing_summary.items():
            print(f"    {col}: {count} ({100*count/len(df):.1f}%)")
    else:
        print(f"  ✓ No missing values")
    
    # ========================================================================
    # Step 8: Drop rows with missing EIS or SOH target
    # ========================================================================
    print(f"\n[Step 8] Dropping rows with missing EIS features or SOH target...")
    
    required_for_training = EIS_COLUMNS + ["soh_target"]
    n_before = len(df)
    df = df.dropna(subset=required_for_training)
    n_after = len(df)
    
    if n_after < n_before:
        print(f"  ✓ Dropped {n_before - n_after} rows with missing values")
    else:
        print(f"  ✓ No rows dropped")
    
    # ========================================================================
    # Step 9: Final summary
    # ========================================================================
    print(f"\n[Step 9] Final dataset summary:")
    
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Unique cells: {df['cell_id'].nunique()}")
    print(f"  Unique samples: {df['sample_id'].nunique()}")
    print(f"  SOC values: {sorted(df['soc'].unique())}")
    print(f"  State ID values: {sorted(df['state_id'].unique())}")
    
    soh_stats = df["soh_target"].describe()
    print(f"  SoH target statistics:")
    print(f"    Mean: {soh_stats['mean']:.4f}")
    print(f"    Std:  {soh_stats['std']:.4f}")
    print(f"    Min:  {soh_stats['min']:.4f}")
    print(f"    Max:  {soh_stats['max']:.4f}")
    
    # ========================================================================
    # Step 10: Select and reorder output columns
    # ========================================================================
    print(f"\n[Step 10] Selecting and reordering output columns...")
    
    # Columns already use soh_target naming from input
    
    # Desired column order for output
    output_cols = (
        ["cell_id", "sample_id", "cycle_number", "temperature_c", "state_id", "soc", "soh_target"] +
        EIS_COLUMNS
    )
    
    # Only keep columns that exist
    output_cols = [col for col in output_cols if col in df.columns]
    df = df[output_cols]
    
    print(f"  ✓ Selected {len(output_cols)} output columns")
    
    # ========================================================================
    # Step 11: Save to CSV
    # ========================================================================
    print(f"\n[Step 11] Saving to {OUTPUT_PATH}...")
    
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    
    print(f"  ✓ Saved {len(df)} rows")
    
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70 + "\n")
    
    return df


if __name__ == "__main__":
    try:
        df = main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
