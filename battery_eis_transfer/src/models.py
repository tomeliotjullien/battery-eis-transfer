"""
Neural network architectures for battery EIS transfer learning.

This module implements PyTorch models for:
- Source task: predicting battery capacity from EIS data
- Target task: predicting PCA coefficients of Q(V) curves from EIS on EV dataset

Architecture overview:
- Shared EIS encoder (MLP: 38 -> 128 -> 64 -> 32)
- Task-specific heads (capacity, PCA coefficients)
- Support for auxiliary tasks and late fusion with metadata
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


def initialize_weights(module: nn.Module) -> None:
    """
    Initialize linear layer weights using Xavier uniform initialization.
    
    Args:
        module: PyTorch module to initialize
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class EISEncoder(nn.Module):
    """
    Shared encoder for EIS impedance data.
    
    Takes raw EIS measurements (19 real + 19 imaginary = 38 features)
    and encodes them into a latent representation.
    
    Architecture:
        Linear(38, 256) -> GELU -> LayerNorm -> Dropout
        -> Linear(256, 128) -> GELU -> LayerNorm -> Dropout
        -> Linear(128, 64) -> GELU -> LayerNorm -> Dropout
        -> Linear(64, 32)
    """
    
    def __init__(
        self,
        input_dim: int = 38,
        hidden_dim1: int = 256,
        hidden_dim2: int = 128,
        hidden_dim3: int = 64,
        latent_dim: int = 32,
        dropout: float = 0.1
    ):
        """
        Initialize the EIS encoder.
        
        Args:
            input_dim: Input dimension (default: 38 for 19 real + 19 imaginary)
            hidden_dim1: First hidden layer dimension (default: 256)
            hidden_dim2: Second hidden layer dimension (default: 128)
            hidden_dim3: Third hidden layer dimension (default: 64)
            latent_dim: Output latent dimension (default: 32)
            dropout: Dropout probability (default: 0.1)
        """
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.GELU(),
            nn.LayerNorm(hidden_dim1),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim2),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim2, hidden_dim3),
            nn.GELU(),
            nn.LayerNorm(hidden_dim3),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim3, latent_dim)
        )
        
        # Initialize weights
        self.apply(initialize_weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode EIS data to latent representation.
        
        Args:
            x: Input tensor of shape (batch_size, 38)
        
        Returns:
            Latent embedding of shape (batch_size, 32)
        """
        return self.encoder(x)


class CapacityHead(nn.Module):
    """
    Regression head for predicting battery capacity.
    
    Takes latent representation and outputs a single scalar value
    representing the predicted capacity.
    
    Architecture:
        Linear(32, 16) -> GELU -> Linear(16, 1)
    """
    
    def __init__(self, latent_dim: int = 32, hidden_dim: int = 16):
        """
        Initialize the capacity prediction head.
        
        Args:
            latent_dim: Input latent dimension (default: 32)
            hidden_dim: Hidden layer dimension (default: 16)
        """
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights
        self.apply(initialize_weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict capacity from latent representation.
        
        Args:
            x: Latent tensor of shape (batch_size, 32)
        
        Returns:
            Predicted capacity of shape (batch_size, 1)
        """
        return self.head(x)


class PCACoefficientHead(nn.Module):
    """
    Regression head for predicting PCA coefficients of Q(V) curves.
    
    Takes latent representation and outputs k PCA coefficients.
    
    Architecture:
        Linear(32, 16) -> GELU -> Linear(16, num_pca_components)
    """
    
    def __init__(
        self,
        num_pca_components: int,
        latent_dim: int = 32,
        hidden_dim: int = 16
    ):
        """
        Initialize the PCA coefficient prediction head.
        
        Args:
            num_pca_components: Number of PCA components to predict
            latent_dim: Input latent dimension (default: 32)
            hidden_dim: Hidden layer dimension (default: 16)
        """
        super().__init__()
        
        self.num_pca_components = num_pca_components
        
        self.head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_pca_components)
        )
        
        # Initialize weights
        self.apply(initialize_weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict PCA coefficients from latent representation.
        
        Args:
            x: Latent tensor of shape (batch_size, 32)
        
        Returns:
            Predicted PCA coefficients of shape (batch_size, num_pca_components)
        """
        return self.head(x)


class SourceCapacityModel(nn.Module):
    """
    Complete model for source task: predicting battery capacity from EIS.
    
    This model is used for pretraining on the source dataset.
    Combines EISEncoder + CapacityHead.
    
    Architecture: 38 → 256 → 128 → 64 → 32
    """
    
    def __init__(
        self,
        input_dim: int = 38,
        hidden_dim1: int = 256,
        hidden_dim2: int = 128,
        hidden_dim3: int = 64,
        latent_dim: int = 32,
        dropout: float = 0.1
    ):
        """
        Initialize the source capacity prediction model.
        
        Args:
            input_dim: Input dimension (default: 38)
            hidden_dim1: First hidden dimension (default: 256)
            hidden_dim2: Second hidden dimension (default: 128)
            hidden_dim3: Third hidden dimension (default: 64)
            latent_dim: Latent dimension (default: 32)
            dropout: Dropout probability (default: 0.1)
        """
        super().__init__()
        
        self.encoder = EISEncoder(
            input_dim=input_dim,
            hidden_dim1=hidden_dim1,
            hidden_dim2=hidden_dim2,
            hidden_dim3=hidden_dim3,
            latent_dim=latent_dim,
            dropout=dropout
        )
        
        self.capacity_head = CapacityHead(latent_dim=latent_dim)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get latent representation without prediction head.
        
        Args:
            x: Input EIS data of shape (batch_size, 38)
        
        Returns:
            Latent embedding of shape (batch_size, 32)
        """
        return self.encoder(x)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict capacity from EIS input.
        
        Args:
            x: Input EIS data of shape (batch_size, 38)
        
        Returns:
            Predicted capacity of shape (batch_size, 1)
        """
        latent = self.encoder(x)
        capacity = self.capacity_head(latent)
        return capacity


class EVFineTuneModel(nn.Module):
    """
    Model for EV fine-tuning task: predicting PCA coefficients from EIS.
    
    This model is used for fine-tuning on the target EV dataset.
    Combines EISEncoder + PCACoefficientHead, with optional auxiliary
    capacity prediction head for multi-task learning.
    
    Architecture: 38 → 256 → 128 → 64 → 32
    """
    
    def __init__(
        self,
        num_pca_components: int,
        input_dim: int = 38,
        hidden_dim1: int = 256,
        hidden_dim2: int = 128,
        hidden_dim3: int = 64,
        latent_dim: int = 32,
        dropout: float = 0.1,
        use_aux_capacity_head: bool = False
    ):
        """
        Initialize the EV fine-tuning model.
        
        Args:
            num_pca_components: Number of PCA components to predict
            input_dim: Input dimension (default: 38)
            hidden_dim1: First hidden dimension (default: 256)
            hidden_dim2: Second hidden dimension (default: 128)
            hidden_dim3: Third hidden dimension (default: 64)
            latent_dim: Latent dimension (default: 32)
            dropout: Dropout probability (default: 0.1)
            use_aux_capacity_head: Whether to include auxiliary capacity head (default: False)
        """
        super().__init__()
        
        self.use_aux_capacity_head = use_aux_capacity_head
        
        self.encoder = EISEncoder(
            input_dim=input_dim,
            hidden_dim1=hidden_dim1,
            hidden_dim2=hidden_dim2,
            hidden_dim3=hidden_dim3,
            latent_dim=latent_dim,
            dropout=dropout
        )
        
        self.pca_head = PCACoefficientHead(
            num_pca_components=num_pca_components,
            latent_dim=latent_dim
        )
        
        if use_aux_capacity_head:
            self.capacity_head = CapacityHead(latent_dim=latent_dim)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get latent representation without prediction heads.
        
        Args:
            x: Input EIS data of shape (batch_size, 38)
        
        Returns:
            Latent embedding of shape (batch_size, 32)
        """
        return self.encoder(x)
    
    def freeze_encoder(self) -> None:
        """Freeze encoder weights for feature extraction mode."""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder weights for fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor | Dict[str, torch.Tensor]:
        """
        Predict PCA coefficients (and optionally capacity) from EIS input.
        
        Args:
            x: Input EIS data of shape (batch_size, 38)
        
        Returns:
            If use_aux_capacity_head is False:
                Tensor of predicted PCA coefficients (batch_size, num_pca_components)
            If use_aux_capacity_head is True:
                Dictionary with keys:
                    - "pca_coeffs": tensor of shape (batch_size, num_pca_components)
                    - "capacity": tensor of shape (batch_size, 1)
        """
        latent = self.encoder(x)
        pca_coeffs = self.pca_head(latent)
        
        if self.use_aux_capacity_head:
            capacity = self.capacity_head(latent)
            return {
                "pca_coeffs": pca_coeffs,
                "capacity": capacity
            }
        else:
            return pca_coeffs