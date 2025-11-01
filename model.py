"""Minimal causal Transformer for time series regression."""
import torch
import torch.nn as nn
import math


class TinyTransformer(nn.Module):
    """
    Minimal Transformer encoder with causal masking for stock prediction.
    
    Args:
        input_dim: Number of features per timestep (e.g., 2 for [r, vol])
        d_model: Model dimension (default 64)
        n_heads: Number of attention heads (default 4)
        n_layers: Number of Transformer layers (default 1)
        d_ff: Feedforward dimension (default 128)
        dropout: Dropout rate (default 0.1)
    """
    def __init__(self, input_dim=2, d_model=64, n_heads=4, n_layers=1, d_ff=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Project input features to model dimension
        self.proj = nn.Linear(input_dim, d_model)
        
        # Transformer encoder with causal masking
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN (layer norm before attention/FFN)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Regression head (takes last token)
        self.head = nn.Linear(d_model, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stability."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.5)
    
    def _generate_causal_mask(self, sz):
        """Generate causal mask: position i can only attend to j <= i."""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask
    
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            [batch] predictions
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to d_model
        h = self.proj(x)  # [batch, seq_len, d_model]
        
        # Apply Transformer with causal mask
        mask = self._generate_causal_mask(seq_len).to(x.device)
        h = self.encoder(h, mask=mask, is_causal=True)  # [batch, seq_len, d_model]
        
        # Take last token and predict
        out = self.head(h[:, -1, :])  # [batch, 1]
        return out.squeeze(-1)  # [batch]
    
    def get_attention_weights(self, x):
        """
        Extract attention weights from first layer for collapse inspection.
        Returns average attention weights across heads.
        """
        batch_size, seq_len, _ = x.shape
        h = self.proj(x)
        
        # Get first layer
        layer = self.encoder.layers[0]
        
        # Manual forward through self-attention to extract weights
        # This is simplified; for production use hooks
        mask = self._generate_causal_mask(seq_len).to(x.device)
        
        # Pre-LN: apply norm first
        h_norm = layer.norm1(h)
        
        # Self-attention (we need to access internal _qkv for weights)
        # For simplicity, return None here; full implementation would use hooks
        # or custom attention module
        return None  # Placeholder for attention inspection


class LinearBaseline(nn.Module):
    """Simple linear baseline for comparison."""
    def __init__(self, input_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        # Flatten sequence for linear model
        batch_size = x.shape[0]
        x_flat = x.reshape(batch_size, -1)
        return self.fc(x_flat).squeeze(-1)
