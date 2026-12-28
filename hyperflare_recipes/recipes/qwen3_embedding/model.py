# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed Qwen3 text encoder: last-token pooling and L2 normalization inside the graph."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def unpack_texts(token_ids, lengths, tokens):
    """Lay texts packed end to end into right-padded rows of `tokens` positions; padding holds token 0."""
    starts = lengths.cumsum(0) - lengths
    positions = torch.arange(tokens, device=token_ids.device)
    source = (starts.unsqueeze(1) + positions).clamp_max(token_ids.shape[0] - 1)
    rows = token_ids.index_select(0, source.reshape(-1)).view_as(source)
    return rows.masked_fill(positions >= lengths.unsqueeze(1), 0)


class Qwen3TextEncoder(nn.Module):
    """Embed packed texts with the layers of a Transformers `Qwen3Model`.

    Attention is causal and padding stands to the right of every text, so no
    position of a text attends to padding and no mask is needed.
    """

    def __init__(self, model, max_tokens):
        super().__init__()
        self.embed_tokens = model.embed_tokens
        self.layers = model.layers
        self.norm = model.norm
        weight = model.embed_tokens.weight
        positions = torch.arange(max_tokens, device=weight.device).unsqueeze(0)
        cos, sin = model.rotary_emb(weight[:1].unsqueeze(0), positions)
        self.register_buffer("cos", cos.clone(), persistent=False)
        self.register_buffer("sin", sin.clone(), persistent=False)

    @property
    def dimension(self):
        return self.embed_tokens.weight.shape[1]

    def forward(self, token_ids, lengths, tokens):
        hidden = self.embed_tokens(unpack_texts(token_ids, lengths, tokens))
        rotary = (self.cos[:, :tokens], self.sin[:, :tokens])
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=None, position_embeddings=rotary)
        last = (lengths - 1).clamp_min(0).view(-1, 1, 1).expand(-1, 1, hidden.shape[2])
        pooled = self.norm(hidden.gather(1, last).squeeze(1))
        return F.normalize(pooled.float(), dim=-1)
