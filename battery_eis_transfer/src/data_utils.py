"""
Data utilities for battery EIS transfer learning.

Handles loading processed tabular data, scaling, splitting,
and creating PyTorch datasets and dataloaders for:
- Source task: SOH (State of Health) prediction from EIS
- Target task: PCA coefficient prediction from EIS

Assumes data is already processed and in tabular form (CSV/Parquet).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


# ============================================================================
# Loading Utilities
# ============================================================================

def load_table(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a processed data table from CSV or Parquet file.
    
    Args:
        path: Path to CSV or Parquet file
    
    Returns:
        Loaded DataFrame
    
    Raises:
        ValueError: If file extension is not .csv or .parquet
    """
    path = Path(path)
    
    if path.suffix == ".csv":
        return pd.read_csv(path)
    elif path.suffix == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}. Use .csv or .parquet")


# ============================================================================
# Column Helper Functions
# ============================================================================

def get_eis_feature_columns() -> List[str]:
    """
    Get list of EIS impedance feature column names.
    
    Returns: List of 38 column names:
        - z_re_01 ... z_re_19 (19 real impedance values)
        - z_im_01 ... z_im_19 (19 imaginary impedance values)
    """
    real_cols = [f"z_re_{i:02d}" for i in range(1, 20)]
    imag_cols = [f"z_im_{i:02d}" for i in range(1, 20)]
    return real_cols + imag_cols


def get_target_column() -> str:
    """
    Get the SOH target column name.
    
    Returns:
        Column name for SOH (State of Health) target
    """
    return "soh_target"


def get_pca_target_columns(df: pd.DataFrame) -> List[str]:
    """
    Auto-detect PCA target columns from DataFrame.
    
    Looks for columns matching pattern: pc_1, pc_2, ... pc_k
    Returns them in sorted numerical order.
    
    Args:
        df: DataFrame to search for PCA columns
    
    Returns:
        List of PCA column names sorted by component number
    """
    pca_cols = []
    for col in df.columns:
        if col.startswith("pc_"):
            try:
                component_num = int(col.split("_")[1])
                pca_cols.append((component_num, col))
            except (IndexError, ValueError):
                continue
    
    # Sort by component number
    pca_cols.sort(key=lambda x: x[0])
    return [col for _, col in pca_cols]


def select_eis_features(feature_indices: Optional[List[int]] = None) -> List[str]:
    """
    Select a subset of EIS features by indices.
    
    Args:
        feature_indices: List of feature indices to keep (0-37).
                        If None, returns all features.
                        Indices: 0-18 are real (z_re), 19-37 are imaginary (z_im)
    
    Returns:
        List of selected feature column names
    
    Example:
        # Select only real components (z_re_01 to z_re_19)
        features = select_eis_features([i for i in range(19)])
        
        # Select specific features from feature selection analysis
        features = select_eis_features([0, 1, 4, 10, 20, 25, 35])
    """
    all_features = get_eis_feature_columns()
    
    if feature_indices is None:
        return all_features
    
    # Validate indices
    invalid_indices = [i for i in feature_indices if not (0 <= i < len(all_features))]
    if invalid_indices:
        raise ValueError(f"Invalid feature indices: {invalid_indices}. Valid range: 0-{len(all_features)-1}")
    
    selected = [all_features[i] for i in sorted(feature_indices)]
    return selected


# ============================================================================
# Split Utilities
# ============================================================================

def get_unique_cell_ids(df: pd.DataFrame) -> List[str]:
    """
    Get list of unique cell IDs from DataFrame.
    
    Args:
        df: DataFrame with 'cell_id' column
    
    Returns:
        Sorted list of unique cell IDs
    """
    return sorted(df["cell_id"].unique().tolist())


def split_by_cell_ids(
    df: pd.DataFrame,
    train_cells: List[str],
    val_cells: List[str],
    test_cells: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame by cell IDs into train, validation, and test sets.
    
    Args:
        df: Full DataFrame with 'cell_id' column
        train_cells: List of cell IDs for training
        val_cells: List of cell IDs for validation
        test_cells: List of cell IDs for testing
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    
    Raises:
        ValueError: If cell lists overlap
    """
    # Check for overlaps
    train_set = set(train_cells)
    val_set = set(val_cells)
    test_set = set(test_cells)
    
    if train_set & val_set:
        raise ValueError("train_cells and val_cells overlap")
    if train_set & test_set:
        raise ValueError("train_cells and test_cells overlap")
    if val_set & test_set:
        raise ValueError("val_cells and test_cells overlap")
    
    train_df = df[df["cell_id"].isin(train_cells)].copy()
    val_df = df[df["cell_id"].isin(val_cells)].copy()
    test_df = df[df["cell_id"].isin(test_cells)].copy()
    
    return train_df, val_df, test_df


# ============================================================================
# Scaling Utilities
# ============================================================================

def fit_feature_scaler(X: np.ndarray) -> StandardScaler:
    """
    Fit a StandardScaler on feature data.
    
    Args:
        X: Feature array of shape (n_samples, n_features)
    
    Returns:
        Fitted StandardScaler object
    """
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def transform_features(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    """
    Transform features using a fitted scaler.
    
    Args:
        scaler: Fitted StandardScaler
        X: Feature array to transform
    
    Returns:
        Scaled features
    """
    return scaler.transform(X)


def fit_target_scaler(y: np.ndarray) -> StandardScaler:
    """
    Fit a StandardScaler on target data.
    
    Args:
        y: Target array of shape (n_samples,) or (n_samples, n_targets)
    
    Returns:
        Fitted StandardScaler object
    """
    scaler = StandardScaler()
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    scaler.fit(y)
    return scaler


def transform_target(scaler: StandardScaler, y: np.ndarray) -> np.ndarray:
    """
    Transform targets using a fitted scaler.
    
    Args:
        scaler: Fitted StandardScaler
        y: Target array to transform
    
    Returns:
        Scaled targets
    """
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    return scaler.transform(y)


def inverse_transform_target(scaler: StandardScaler, y: np.ndarray) -> np.ndarray:
    """
    Inverse transform targets using a fitted scaler.
    
    Args:
        scaler: Fitted StandardScaler
        y: Scaled target array
    
    Returns:
        Original-scale targets
    """
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    return scaler.inverse_transform(y)


# ============================================================================
# Validation Helpers
# ============================================================================

def validate_columns_exist(df: pd.DataFrame, columns: List[str]) -> None:
    """
    Validate that required columns exist in DataFrame.
    
    Args:
        df: DataFrame to check
        columns: List of column names to verify
    
    Raises:
        ValueError: If any column is missing
    """
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def validate_no_missing_values(df: pd.DataFrame, columns: List[str]) -> None:
    """
    Validate that selected columns have no NaN values.
    
    Args:
        df: DataFrame to check
        columns: List of column names to verify
    
    Raises:
        ValueError: If any NaN values found
    """
    for col in columns:
        if df[col].isna().any():
            nan_count = df[col].isna().sum()
            raise ValueError(f"Column '{col}' has {nan_count} NaN values")


# ============================================================================
# PyTorch Dataset Classes
# ============================================================================

class SourceEISDataset(Dataset):
    """
    PyTorch Dataset for source pretraining task.
    
    Input: EIS impedance features
    Output: State of Health (SOH) - scalar target
    """
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_columns: List[str],
        target_column: str,
        feature_scaler: Optional[StandardScaler] = None,
        target_scaler: Optional[StandardScaler] = None
    ):
        """
        Initialize source dataset.
        
        Args:
            dataframe: DataFrame with features and target
            feature_columns: List of feature column names
            target_column: Name of SOH target column
            feature_scaler: Optional fitted feature scaler
            target_scaler: Optional fitted target scaler
        """
        # Validate columns
        validate_columns_exist(dataframe, feature_columns + [target_column])
        validate_no_missing_values(dataframe, feature_columns + [target_column])
        
        # Extract features and target
        X = dataframe[feature_columns].values.astype(np.float32)
        y = dataframe[target_column].values.astype(np.float32)
        
        # Apply scalers if provided
        if feature_scaler is not None:
            X = feature_scaler.transform(X).astype(np.float32)
        
        if target_scaler is not None:
            y = target_scaler.transform(y.reshape(-1, 1)).flatten().astype(np.float32)
        
        self.X = torch.from_numpy(X)  # shape: (n_samples, 38)
        self.y = torch.from_numpy(y)  # shape: (n_samples,)
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Tuple of (x, y) where:
                - x: EIS features of shape (38,)
                - y: SOH (State of Health) target of shape (,)
        """
        return self.X[idx], self.y[idx]


class EVPcaDataset(Dataset):
    """
    PyTorch Dataset for EV fine-tuning task.
    
    Input: EIS impedance features
    Output: PCA coefficients of Q(V)
    Optional: Auxiliary capacity target
    """
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_columns: List[str],
        pca_target_columns: List[str],
        capacity_target_column: Optional[str] = None,
        feature_scaler: Optional[StandardScaler] = None,
        pca_target_scaler: Optional[StandardScaler] = None,
        capacity_target_scaler: Optional[StandardScaler] = None
    ):
        """
        Initialize EV dataset.
        
        Args:
            dataframe: DataFrame with features and targets
            feature_columns: List of feature column names
            pca_target_columns: List of PCA target column names
            capacity_target_column: Optional capacity target column name
            feature_scaler: Optional fitted feature scaler
            pca_target_scaler: Optional fitted PCA target scaler
            capacity_target_scaler: Optional fitted capacity target scaler
        """
        # Determine all required columns
        required_cols = feature_columns + pca_target_columns
        if capacity_target_column is not None:
            required_cols.append(capacity_target_column)
        
        # Validate columns
        validate_columns_exist(dataframe, required_cols)
        validate_no_missing_values(dataframe, required_cols)
        
        # Extract features
        X = dataframe[feature_columns].values.astype(np.float32)
        if feature_scaler is not None:
            X = feature_scaler.transform(X).astype(np.float32)
        self.X = torch.from_numpy(X)  # shape: (n_samples, 38)
        
        # Extract PCA targets
        y_pca = dataframe[pca_target_columns].values.astype(np.float32)
        if pca_target_scaler is not None:
            y_pca = pca_target_scaler.transform(y_pca).astype(np.float32)
        self.y_pca = torch.from_numpy(y_pca)  # shape: (n_samples, k)
        
        # Extract capacity target if provided
        if capacity_target_column is not None:
            y_cap = dataframe[capacity_target_column].values.astype(np.float32)
            if capacity_target_scaler is not None:
                y_cap = capacity_target_scaler.transform(y_cap.reshape(-1, 1)).flatten().astype(np.float32)
            self.y_cap = torch.from_numpy(y_cap)  # shape: (n_samples,)
        else:
            self.y_cap = None
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Get a single sample.
        
        Returns:
            If no auxiliary capacity target:
                Tuple of (x, y_pca) where:
                    - x: EIS features of shape (38,)
                    - y_pca: PCA coefficients of shape (k,)
            If auxiliary capacity target exists:
                Tuple of (x, y_pca, y_cap) where:
                    - x: EIS features of shape (38,)
                    - y_pca: PCA coefficients of shape (k,)
                    - y_cap: Capacity target of shape (,)
        """
        if self.y_cap is not None:
            return self.X[idx], self.y_pca[idx], self.y_cap[idx]
        else:
            return self.X[idx], self.y_pca[idx]


class EVSOHDataset(Dataset):
    """
    PyTorch Dataset for EV scalar SOH fine-tuning task.
    
    Input: EIS impedance features
    Output: State of Health (SOH) - scalar target
    """
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_columns: List[str],
        target_column: str,
        feature_scaler: Optional[StandardScaler] = None,
        target_scaler: Optional[StandardScaler] = None
    ):
        """
        Initialize EV SOH dataset.
        
        Args:
            dataframe: DataFrame with features and target
            feature_columns: List of feature column names
            target_column: Name of SOH target column
            feature_scaler: Optional fitted feature scaler
            target_scaler: Optional fitted target scaler
        """
        # Validate columns
        validate_columns_exist(dataframe, feature_columns + [target_column])
        validate_no_missing_values(dataframe, feature_columns + [target_column])
        
        # Extract features and target
        X = dataframe[feature_columns].values.astype(np.float32)
        y = dataframe[target_column].values.astype(np.float32)
        
        # Apply scalers if provided
        if feature_scaler is not None:
            X = feature_scaler.transform(X).astype(np.float32)
        
        if target_scaler is not None:
            y = target_scaler.transform(y.reshape(-1, 1)).flatten().astype(np.float32)
        
        self.X = torch.from_numpy(X)  # shape: (n_samples, 38)
        self.y = torch.from_numpy(y)  # shape: (n_samples,)
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Tuple of (x, y) where:
                - x: EIS features of shape (38,)
                - y: SOH (State of Health) target of shape (,)
        """
        return self.X[idx], self.y[idx]


# ============================================================================
# DataLoader Builders
# ============================================================================

def make_source_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 0,
    scale_features: bool = True,
    scale_target: bool = False,
    feature_indices: Optional[List[int]] = None
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Optional[StandardScaler]]]:
    """
    Create PyTorch DataLoaders for source pretraining task.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        scale_features: Whether to scale features (default: True)
        scale_target: Whether to scale targets (default: False)
        feature_indices: Optional list of feature indices to select (0-37).
                        If None, uses all 38 features.
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, scalers_dict) where:
            - scalers_dict contains:
                - "feature_scaler": fitted StandardScaler or None
                - "target_scaler": fitted StandardScaler or None
    """
    # Select features
    feature_cols = select_eis_features(feature_indices)
    if feature_indices is not None:
        print(f"Selected {len(feature_cols)}/{len(get_eis_feature_columns())} features")
    
    target_col = get_target_column()
    
    # Fit scalers on training data only
    feature_scaler = None
    target_scaler = None
    
    if scale_features:
        X_train = train_df[feature_cols].values.astype(np.float32)
        feature_scaler = fit_feature_scaler(X_train)
    
    if scale_target:
        y_train = train_df[target_col].values.astype(np.float32)
        target_scaler = fit_target_scaler(y_train)
    
    # Create datasets
    train_dataset = SourceEISDataset(
        train_df, feature_cols, target_col,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    val_dataset = SourceEISDataset(
        val_df, feature_cols, target_col,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    test_dataset = SourceEISDataset(
        test_df, feature_cols, target_col,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    scalers = {
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler
    }
    
    return train_loader, val_loader, test_loader, scalers


def make_ev_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 0,
    scale_features: bool = True,
    scale_pca_targets: bool = False,
    use_aux_capacity_target: bool = False,
    scale_capacity_target: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Optional[StandardScaler]]]:
    """
    Create PyTorch DataLoaders for EV fine-tuning task.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        scale_features: Whether to scale features (default: True)
        scale_pca_targets: Whether to scale PCA targets (default: False)
        use_aux_capacity_target: Whether to use auxiliary capacity target
        scale_capacity_target: Whether to scale capacity target
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, scalers_dict) where:
            - scalers_dict contains:
                - "feature_scaler": fitted StandardScaler or None
                - "pca_target_scaler": fitted StandardScaler or None
                - "capacity_target_scaler": fitted StandardScaler or None
    """
    feature_cols = get_eis_feature_columns()
    pca_cols = get_pca_target_columns(train_df)
    
    if not pca_cols:
        raise ValueError("No PCA target columns found (looking for pc_1, pc_2, ...)")
    
    # For EV fine-tuning, auxiliary capacity target column (if present)
    capacity_col = "capacity_target" if use_aux_capacity_target else None
    
    # Fit scalers on training data only
    feature_scaler = None
    pca_target_scaler = None
    capacity_target_scaler = None
    
    if scale_features:
        X_train = train_df[feature_cols].values.astype(np.float32)
        feature_scaler = fit_feature_scaler(X_train)
    
    if scale_pca_targets:
        y_pca_train = train_df[pca_cols].values.astype(np.float32)
        pca_target_scaler = fit_target_scaler(y_pca_train)
    
    if use_aux_capacity_target and scale_capacity_target:
        y_cap_train = train_df[capacity_col].values.astype(np.float32)
        capacity_target_scaler = fit_target_scaler(y_cap_train)
    
    # Create datasets
    train_dataset = EVPcaDataset(
        train_df, feature_cols, pca_cols,
        capacity_target_column=capacity_col,
        feature_scaler=feature_scaler,
        pca_target_scaler=pca_target_scaler,
        capacity_target_scaler=capacity_target_scaler
    )
    val_dataset = EVPcaDataset(
        val_df, feature_cols, pca_cols,
        capacity_target_column=capacity_col,
        feature_scaler=feature_scaler,
        pca_target_scaler=pca_target_scaler,
        capacity_target_scaler=capacity_target_scaler
    )
    test_dataset = EVPcaDataset(
        test_df, feature_cols, pca_cols,
        capacity_target_column=capacity_col,
        feature_scaler=feature_scaler,
        pca_target_scaler=pca_target_scaler,
        capacity_target_scaler=capacity_target_scaler
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    scalers = {
        "feature_scaler": feature_scaler,
        "pca_target_scaler": pca_target_scaler,
        "capacity_target_scaler": capacity_target_scaler
    }
    
    return train_loader, val_loader, test_loader, scalers


def make_ev_soh_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 0,
    scale_features: bool = True,
    scale_target: bool = False,
    feature_indices: Optional[List[int]] = None
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Optional[StandardScaler]]]:
    """
    Create PyTorch DataLoaders for EV SOH fine-tuning task.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        scale_features: Whether to scale features (default: True)
        scale_target: Whether to scale targets (default: False)
        feature_indices: Optional list of feature indices to select (0-37).
                        If None, uses all 38 features.
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, scalers_dict) where:
            - scalers_dict contains:
                - "feature_scaler": fitted StandardScaler or None
                - "target_scaler": fitted StandardScaler or None
    """
    # Select features
    feature_cols = select_eis_features(feature_indices)
    if feature_indices is not None:
        print(f"Selected {len(feature_cols)}/{len(get_eis_feature_columns())} features")
    
    target_col = get_target_column()
    
    # Fit scalers on training data only
    feature_scaler = None
    target_scaler = None
    
    if scale_features:
        X_train = train_df[feature_cols].values.astype(np.float32)
        feature_scaler = fit_feature_scaler(X_train)
    
    if scale_target:
        y_train = train_df[target_col].values.astype(np.float32)
        target_scaler = fit_target_scaler(y_train)
    
    # Create datasets
    train_dataset = EVSOHDataset(
        train_df, feature_cols, target_col,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    val_dataset = EVSOHDataset(
        val_df, feature_cols, target_col,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    test_dataset = EVSOHDataset(
        test_df, feature_cols, target_col,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    scalers = {
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler
    }
    
    return train_loader, val_loader, test_loader, scalers


# ============================================================================
# Dataset Summary Helper
# ============================================================================

def summarize_dataframe(df: pd.DataFrame, name: str = "Dataset") -> None:
    """
    Print summary statistics about a dataset.
    
    Args:
        df: DataFrame to summarize
        name: Name of dataset for printing
    """
    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"{'='*60}")
    print(f"Number of rows: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")
    
    if "cell_id" in df.columns:
        unique_cells = df["cell_id"].nunique()
        cell_ids = get_unique_cell_ids(df)
        print(f"Number of unique cells: {unique_cells}")
        print(f"Cell IDs: {cell_ids}")
    
    # Check for PCA columns
    pca_cols = get_pca_target_columns(df)
    if pca_cols:
        print(f"PCA components found: {len(pca_cols)}")
        print(f"PCA columns: {pca_cols}")
    
    # Check for SOH target column
    target_col = get_target_column()
    if target_col in df.columns:
        soh_mean = df[target_col].mean()
        soh_std = df[target_col].std()
        print(f"SOH target - Mean: {soh_mean:.4f}, Std: {soh_std:.4f}")
    
    # Check for missing values
    missing = df.isnull().sum()
    if missing.any():
        print(f"Columns with missing values:")
        for col, count in missing[missing > 0].items():
            print(f"  {col}: {count}")
    else:
        print("No missing values")
    
    print(f"{'='*60}\n")
