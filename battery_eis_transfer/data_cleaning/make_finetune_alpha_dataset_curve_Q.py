"""
Create processed Alpha Capacity-Voltage curve fine-tuning dataset.

This script processes the Alpha capacity-voltage (Q-V) curve dataset:
- Loads raw Alpha Q-V curve table
- Keeps only state_id from metadata
- Renames cap_V_### columns to cap_V_1, cap_V_2, ... (sequential)
- Keeps EIS features for reference
- Filters to state_id == 9
- Removes all rows with missing values
- Validates and saves clean curve table

Input:  battery_eis_transfer/data/alpha_finetune_data_curve_Q.csv
Output: battery_eis_transfer/data/alpha_finetune_data_curve_Q_clean.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np
import re


# ============================================================================
# Configuration
# ============================================================================

# File paths
INPUT_PATH = Path(__file__).parent.parent / "data" / "alpha_finetune_data_curve_Q.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "alpha_finetune_data_curve_Q_clean.csv"

# Metadata column to keep
METADATA_COLUMNS = [
    "sample_id",
    "cell_id", 
    "cycle_number",
    "temperature_c",
    "state_id",
    "capacity_target",
    "soh_target",
]

# EIS columns (for reference, keep if present)
EIS_RE_COLUMNS = [f"z_re_{i:02d}" for i in range(1, 20)]  # z_re_01 to z_re_19
EIS_IM_COLUMNS = [f"z_im_{i:02d}" for i in range(1, 20)]  # z_im_01 to z_im_19
EIS_COLUMNS = EIS_RE_COLUMNS + EIS_IM_COLUMNS  # 38 total

# ============================================================================
# Main Function
# ============================================================================

def extract_cap_v_columns(df: pd.DataFrame) -> list:
    """
    Extract all cap_V_### columns from dataframe.
    
    Returns list of column names matching pattern cap_V_*
    """
    cap_v_cols = [col for col in df.columns if col.startswith("cap_V_")]
    return sorted(cap_v_cols)


def rename_cap_v_columns_sequentially(df: pd.DataFrame) -> tuple:
    """
    Rename cap_V_### columns to cap_V_1, cap_V_2, etc.
    
    Returns:
        Tuple of (dataframe_with_renamed_cols, rename_mapping)
    """
    cap_v_cols = extract_cap_v_columns(df)
    
    # Create mapping from old names to new names
    rename_mapping = {col: f"cap_V_{i+1}" for i, col in enumerate(cap_v_cols)}
    
    # Rename columns
    df_renamed = df.rename(columns=rename_mapping)
    
    return df_renamed, rename_mapping


def main():
    """Run the Alpha Q-V curve dataset processing pipeline."""
    
    print("=" * 70)
    print("PROCESSING ALPHA CAPACITY-VOLTAGE CURVE DATASET")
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
    # Step 2: Identify cap_V columns
    # ========================================================================
    print(f"\n[Step 2] Identifying Capacity-Voltage columns...")
    
    cap_v_cols = extract_cap_v_columns(df)
    n_cap_v = len(cap_v_cols)
    
    if n_cap_v == 0:
        raise ValueError("No cap_V_* columns found in dataset")
    
    print(f"  ✓ Found {n_cap_v} cap_V columns")
    print(f"    First: {cap_v_cols[0]}")
    print(f"    Last:  {cap_v_cols[-1]}")
    
    # ========================================================================
    # Step 3: Rename cap_V columns sequentially
    # ========================================================================
    print(f"\n[Step 3] Renaming cap_V_### columns to cap_V_1, cap_V_2, ...")
    
    df, rename_mapping = rename_cap_v_columns_sequentially(df)
    print(f"  ✓ Renamed {len(rename_mapping)} columns")
    
    # ========================================================================
    # Step 4: Identify EIS columns (if present)
    # ========================================================================
    print(f"\n[Step 4] Checking for EIS columns...")
    
    eis_cols_present = [col for col in EIS_COLUMNS if col in df.columns]
    n_eis = len(eis_cols_present)
    
    if n_eis > 0:
        print(f"  ✓ Found {n_eis} EIS columns")
    else:
        print(f"  ⚠ No EIS columns found")
    
    # ========================================================================
    # Step 5: Validate and identify metadata columns
    # ========================================================================
    print(f"\n[Step 5] Validating metadata columns...")
    
    # Keep only metadata columns that exist in the dataframe
    metadata_cols_present = [col for col in METADATA_COLUMNS if col in df.columns]
    
    if len(metadata_cols_present) == 0:
        raise ValueError(f"No metadata columns found. Expected some of: {METADATA_COLUMNS}")
    
    print(f"  ✓ Found {len(metadata_cols_present)} metadata columns:")
    print(f"    {metadata_cols_present}")
    
    # ========================================================================
    # Step 6: Select output columns
    # ========================================================================
    print(f"\n[Step 6] Selecting output columns...")
    
    # Renamed cap_V columns
    renamed_cap_v_cols = [f"cap_V_{i+1}" for i in range(n_cap_v)]
    
    # All output columns: metadata + cap_V + EIS
    output_cols = metadata_cols_present + renamed_cap_v_cols + eis_cols_present
    
    # Verify all columns exist
    missing_cols = set(output_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in dataframe: {missing_cols}")
    
    df = df[output_cols].copy()
    print(f"  ✓ Selected {len(output_cols)} output columns:")
    print(f"    - Metadata: {len(metadata_cols_present)}")
    print(f"    - Capacity-Voltage curves: {len(renamed_cap_v_cols)}")
    print(f"    - EIS features: {len(eis_cols_present)}")
    
    # ========================================================================
    # Step 7: Coerce numeric columns
    # ========================================================================
    print(f"\n[Step 7] Coercing numeric dtypes...")
    
    numeric_cols = renamed_cap_v_cols + eis_cols_present
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    print(f"  ✓ Numeric coercion complete")
    
    # ========================================================================
    # Step 8: Filter by state_id == 9
    # ========================================================================
    print(f"\n[Step 8] Filtering to state_id == 9...")
    
    n_before = len(df)
    df = df[df["state_id"] == 9].copy()
    n_after = len(df)
    
    print(f"  ✓ Filtered from {n_before} to {n_after} rows")
    
    if n_after == 0:
        available_states = sorted(df["state_id"].unique())
        raise ValueError(
            f"No rows found with state_id == 9. "
            f"Available state IDs: {available_states}"
        )
    
    # ========================================================================
    # Step 9: Summarize missing values before cleaning
    # ========================================================================
    print(f"\n[Step 9] Missing value summary (before cleaning):")
    
    missing_summary = df.isnull().sum()
    missing_summary = missing_summary[missing_summary > 0]
    
    if len(missing_summary) > 0:
        print(f"  Columns with missing values:")
        for col, count in missing_summary.items():
            print(f"    {col}: {count} ({100*count/len(df):.1f}%)")
    else:
        print(f"  ✓ No missing values")
    
    # ========================================================================
    # Step 10: Drop ALL rows with ANY missing values
    # ========================================================================
    print(f"\n[Step 10] Dropping rows with ANY missing values...")
    
    n_before = len(df)
    df = df.dropna()
    n_after = len(df)
    
    if n_after < n_before:
        print(f"  ✓ Dropped {n_before - n_after} rows with missing values")
    else:
        print(f"  ✓ No rows dropped (no missing values)")
    
    if n_after == 0:
        raise ValueError(
            f"All rows were dropped due to missing values! "
            f"Please check the input data."
        )
    
    # ========================================================================
    # Step 11: Final summary
    # ========================================================================
    print(f"\n[Step 11] Final dataset summary:")
    
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    if "state_id" in df.columns:
        state_ids = sorted(df["state_id"].dropna().unique())
        print(f"  State ID values: {state_ids}")
    
    print(f"  Capacity-Voltage curves: {len(renamed_cap_v_cols)} voltage points")
    
    if len(eis_cols_present) > 0:
        print(f"  EIS features: {len(eis_cols_present)}")
    
    # Verify no missing values remain
    total_missing = df.isnull().sum().sum()
    print(f"  Total missing values: {total_missing}")
    
    # ========================================================================
    # Step 12: Save to CSV
    # ========================================================================
    print(f"\n[Step 12] Saving to {OUTPUT_PATH}...")
    
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    
    print(f"  ✓ Saved {len(df)} rows")
    
    # ========================================================================
    # Step 13: Summary of column rename
    # ========================================================================
    print(f"\n[Step 13] Column rename summary:")
    print(f"  Old name → New name")
    for old, new in list(rename_mapping.items())[:5]:
        print(f"    {old} → {new}")
    if len(rename_mapping) > 5:
        print(f"    ... ({len(rename_mapping) - 5} more)")
    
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