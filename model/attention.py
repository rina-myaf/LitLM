
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rope import RotaryEmbedding


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout

        assert self.d_model % self.n_heads == 0
        assert self.head_dim % 2 == 0

        self.qkv = nn.Linear(
            self.d_model,
            3 * self.d_model
        )

        self.out_proj = nn.Linear(
            self.d_model,
            self.d_model
        )

        self.rope = RotaryEmbedding(
            self.head_dim,
            config.max_seq_len
        )

    def forward(self, x):
        batch, seq_len, _ = x.shape

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        # [B, T, D] -> [B, H, T, head_dim]
        q = q.view(
            batch, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Rotary positional embedding
        q, k = self.rope(q, k)

        # Causal scaled dot-product attention
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch, seq_len, self.d_model
        )

        return self.out_proj(output)
