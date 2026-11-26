import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    sequence_length: int = 256
    layers: int = 6
    width: int = 384
    heads: int = 6
    hidden: int = 1024
    dropout: float = 0.0

    def __post_init__(self):
        dimensions = (self.vocab_size, self.sequence_length, self.layers,
                      self.width, self.heads, self.hidden)
        if any(value <= 0 for value in dimensions):
            raise ValueError("Model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("Each attention head must have an even width")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        full = x.float()
        inverse_rms = torch.rsqrt(full.square().mean(dim=-1, keepdim=True) + 1e-5)
        return (full * inverse_rms * self.weight).to(x.dtype)


def rotate(x, cosine, sine):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine,
                      second * cosine + first * sine), dim=-1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.dropout = config.dropout
        self.query = nn.Linear(config.width, config.width, bias=False)
        self.key = nn.Linear(config.width, config.width, bias=False)
        self.value = nn.Linear(config.width, config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cosine, sine):
        batch, length, _ = x.shape
        shape = (batch, length, self.heads, self.head_width)
        query = self.query(x).reshape(shape).transpose(1, 2)
        key = self.key(x).reshape(shape).transpose(1, 2)
        value = self.value(x).reshape(shape).transpose(1, 2)
        cosine, sine = cosine.to(query.dtype), sine.to(query.dtype)
        h = F.scaled_dot_product_attention(
            rotate(query, cosine, sine), rotate(key, cosine, sine), value,
            is_causal=True, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(h.transpose(1, 2).reshape(batch, length, -1))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.width)
        self.attention = Attention(config)
        self.mlp_norm = RMSNorm(config.width)
        self.gate = nn.Linear(config.width, config.hidden, bias=False)
        self.up = nn.Linear(config.width, config.hidden, bias=False)
        self.down = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x, cosine, sine):
        x = x + self.attention(self.attention_norm(x), cosine, sine)
        h = self.mlp_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Transformer(nn.Module):
    def __init__(self, config, activation_checkpointing=False):
        super().__init__()
        self.config = config
        self.activation_checkpointing = activation_checkpointing
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)

        half_head = config.width // config.heads // 2
        frequencies = 10_000 ** (-torch.arange(half_head).float() / half_head)
        angles = torch.outer(torch.arange(config.sequence_length).float(), frequencies)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out.weight, std=residual_std)
            nn.init.normal_(block.down.weight, std=residual_std)

    def forward(self, tokens, *, last_token_only=False):
        length = tokens.shape[1]
        if not 0 < length <= self.config.sequence_length:
            raise ValueError("Input length must fit the model context")
        x = self.embedding(tokens)
        cosine, sine = self.cosine[:length], self.sine[:length]
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                x = checkpoint(block, x, cosine, sine, use_reentrant=False)
            else:
                x = block(x, cosine, sine)
        if last_token_only:
            x = x[:, -1:]
        return self.head(self.norm(x))


class Stage(nn.Module):
    """A pipeline stage with the same parameter names as the full model."""

    def __init__(self, model, index, count):
        super().__init__()
        per_stage = len(model.blocks) // count
        start = index * per_stage
        self.blocks = nn.ModuleDict({str(i): model.blocks[i] for i in range(start, start + per_stage)})
        self.embedding = model.embedding if index == 0 else None
        self.norm = model.norm if index == count - 1 else None
        self.head = model.head if index == count - 1 else None
        self.register_buffer("cosine", model.cosine, persistent=False)
        self.register_buffer("sine", model.sine, persistent=False)

    def forward(self, x):
        if self.embedding is not None:
            x = self.embedding(x)
        length = x.shape[1]
        for block in self.blocks.values():
            x = block(x, self.cosine[:length], self.sine[:length])
        if self.head is not None:
            x = self.head(self.norm(x))
        return x
