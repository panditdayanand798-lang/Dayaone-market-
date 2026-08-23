from __future__ import annotations

import math
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float()[:, None] * freq[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class TextConditioner(nn.Module):
    """Small dependency-free text conditioner for the research starter.

    Replace this with a real licensed text encoder (for example, a T5/CLIP
    variant) when scaling the system.
    """

    def __init__(self, vocab_size=8192, dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embedding(tokens).mean(dim=1))


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.in_proj = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm = nn.GroupNorm(8, channels)
        self.out_proj = nn.Conv3d(channels, channels, 3, padding=1)
        self.cond = nn.Linear(cond_dim, channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.norm(h)
        h = h + self.cond(cond)[:, :, None, None, None]
        h = self.act(h)
        return x + self.out_proj(h)


class OpenVideoDiffusion(nn.Module):
    """Compact text-conditioned video denoiser.

    Input/output shape: [batch, channels, frames, height, width].
    This is a trainable foundation for experimentation, not a finished
    state-of-the-art video generator.
    """

    def __init__(self, channels=3, hidden=64, cond_dim=256):
        super().__init__()
        self.time = SinusoidalTimeEmbedding(cond_dim)
        self.input = nn.Conv3d(channels, hidden, 3, padding=1)
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden, cond_dim) for _ in range(6)]
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, channels, 3, padding=1),
        )

    def forward(self, video, timestep, text_condition):
        condition = text_condition + self.time(timestep)
        h = self.input(video)
        for block in self.blocks:
            h = block(h, condition)
        return self.output(h)
