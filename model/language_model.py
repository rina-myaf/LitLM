
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.embedding import TokenEmbedding
from model.transformer import TransformerBlock, RMSNorm


class LiteraryTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = TokenEmbedding(
            config.vocab_size,
            config.d_model
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layers)
        ])

        self.final_norm = RMSNorm(config.d_model)

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        # Shared input and output embeddings
        if config.tie_weights:
            self.lm_head.weight = (
                self.token_embedding.embedding.weight
            )

        # Initialize model weights
        self.apply(self._init_weights)

        # Scale residual projections
        import math

        for block in self.blocks:
            nn.init.normal_(
                block.attention.out_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layers)
            )

            nn.init.normal_(
                block.feed_forward.down_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layers)
            )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        batch, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError("Sequence is too long")

        x = self.token_embedding(input_ids)

        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss
