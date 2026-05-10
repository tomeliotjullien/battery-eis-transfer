"""
Clean source pretraining dataset for battery EIS transfer learning.

This script loads the raw source dataset, validates columns, removes missing values,
enforces numeric typing, and outputs a cleaned CSV ready for model training.

Input:  data/source_pretrain.csv
Output: data/source_pretrain_clean.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================================
# Configuration
# ============================================================================

# File paths
INPUT_PATH = Path(__file__).parent.parent / "data" / "source_pretrain.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "source_pretrain_clean.csv"

# Expected columns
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
    "soh_target",
] + EIS_COLUMNS


# ============================================================================
# Main Function
# ============================================================================

def main():
    """Run the dataset cleaning pipeline."""
    
    print("=" * 70)
    print("CLEANING SOURCE PRETRAINING DATASET")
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
    # Step 4: Summarize missing values before cleaning
    # ========================================================================
    print(f"\n[Step 4] Missing value summary (before cleaning):")
    
    missing_summary = df.isnull().sum()
    missing_summary = missing_summary[missing_summary > 0]
    
    if len(missing_summary) > 0:
        print("  Columns with missing values:")
        for col, count in missing_summary.items():
            print(f"    - {col}: {count} missing")
    else:
        print("  (No missing values detected)")
    
    rows_before_drop = len(df)
    
    # ========================================================================
    # Step 5: Remove rows with missing soh_target or EIS features
    # ========================================================================
    print(f"\n[Step 5] Removing rows with missing critical values...")
    
    critical_columns = ["soh_target"] + EIS_COLUMNS
    df = df.dropna(subset=critical_columns, how="any")
    
    rows_dropped_missing = rows_before_drop - len(df)
    print(f"  ✓ Dropped {rows_dropped_missing} rows with missing values")
    print(f"  ✓ Remaining: {len(df)} rows")
    
    # ========================================================================
    # Step 6: Remove duplicate samples
    # ========================================================================
    print(f"\n[Step 6] Removing duplicate samples...")
    
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset="sample_id", keep="first")
    
    rows_dropped_dup = rows_before_dedup - len(df)
    print(f"  ✓ Dropped {rows_dropped_dup} duplicate rows")
    print(f"  ✓ Remaining: {len(df)} rows")
    
    # ========================================================================
    # Step 7: Filter by state_id == 6
    # ========================================================================
    print(f"\n[Step 7] Filtering by state_id == 6...")
    
    rows_before_state_filter = len(df)
    df = df[df["state_id"] == 9]
    
    rows_dropped_state = rows_before_state_filter - len(df)
    print(f"  ✓ Dropped {rows_dropped_state} rows with state_id != 6")
    print(f"  ✓ Remaining: {len(df)} rows")
    
    # ========================================================================
    # Step 8: Enforce numeric typing
    # ========================================================================
    print(f"\n[Step 7] Enforcing numeric typing...")
    
    rows_before_coerce = len(df)
    
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Drop rows where numeric coercion failed
    df = df.dropna(subset=NUMERIC_COLUMNS, how="any")
    
    rows_dropped_coerce = rows_before_coerce - len(df)
    print(f"  ✓ Dropped {rows_dropped_coerce} rows with non-numeric values")
    print(f"  ✓ Remaining: {len(df)} rows")
    
    # ========================================================================
    # Step 9: Sort and reset index
    # ========================================================================
    print(f"\n[Step 9] Sorting data...")
    
    df = df.sort_values(by=["cell_id", "cycle_number", "sample_id"], ignore_index=True)
    print(f"  ✓ Sorted by cell_id, cycle_number, sample_id")
    print(f"  ✓ Index reset")
    
    # ========================================================================
    # Step 10: Save cleaned CSV
    # ========================================================================
    print(f"\n[Step 10] Saving cleaned CSV to {OUTPUT_PATH}...")
    
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"  ✓ Saved successfully")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("CLEANING COMPLETE")
    print("=" * 70)
    
    print(f"\nDataset Summary:")
    print(f"  Initial shape:     {initial_shape[0]} rows × {initial_shape[1]} columns")
    print(f"  Final shape:       {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Rows dropped total: {initial_shape[0] - df.shape[0]}")
    print(f"    - Missing values: {rows_dropped_missing}")
    print(f"    - Duplicates:     {rows_dropped_dup}")
    print(f"    - State filter:   {rows_dropped_state}")
    print(f"    - Numeric coerce: {rows_dropped_coerce}")
    
    print(f"\nUnique Entities:")
    print(f"  Unique cells:    {df['cell_id'].nunique()}")
    print(f"  Unique samples:  {df['sample_id'].nunique()}")
    print(f"  Cycles per cell: min={df.groupby('cell_id')['cycle_number'].max().min()}, "
          f"max={df.groupby('cell_id')['cycle_number'].max().max()}")
    
    print(f"\nSOH Target Stats:")
    print(f"  Mean:   {df['soh_target'].mean():.4f}")
    print(f"  Median: {df['soh_target'].median():.4f}")
    print(f"  Std:    {df['soh_target'].std():.4f}")
    print(f"  Min:    {df['soh_target'].min():.4f}")
    print(f"  Max:    {df['soh_target'].max():.4f}")
    
    print(f"\nOutput:")
    print(f"  File: {OUTPUT_PATH}")
    print(f"  Size: {OUTPUT_PATH.stat().st_size / (1024**2):.2f} MB")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
