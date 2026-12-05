
import torch
import torch.nn as nn

from model.attention import CausalSelfAttention
from model.feed_forward import SwiGLU


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(
            x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )

        return x * rms * self.weight


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.norm1 = RMSNorm(config.d_model)

        self.attention = CausalSelfAttention(config)

        self.norm2 = RMSNorm(config.d_model)

        self.feed_forward = SwiGLU(
            config.d_model,
            config.d_ff
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # Attention + residual connection
        x = x + self.dropout(
            self.attention(self.norm1(x))
        )

        # Feed Forward + residual connection
        x = x + self.dropout(
            self.feed_forward(self.norm2(x))
        )

        return x
