"""DAYAVideo research model.

A compact spatiotemporal denoiser intended as a learning and training
foundation. It operates on latent video tensors shaped [B, C, T, H, W].
"""

from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class VideoConfig:
    channels: int = 4
    hidden: int = 128
    layers: int = 6
    text_dim: int = 768


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.net(t.float().view(-1, 1))


class VideoBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, dim)
        self.conv = nn.Conv3d(dim, dim, 3, padding=1)
        self.ff = nn.Sequential(nn.Conv3d(dim, dim * 2, 1), nn.GELU(), nn.Conv3d(dim * 2, dim, 1))

    def forward(self, x):
        h = self.conv(self.norm(x))
        return x + h + self.ff(h)


class DAYAVideoDenoiser(nn.Module):
    def __init__(self, cfg: VideoConfig = VideoConfig()):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Conv3d(cfg.channels, cfg.hidden, 3, padding=1)
        self.time = TimeEmbedding(cfg.hidden)
        self.text = nn.Linear(cfg.text_dim, cfg.hidden)
        self.blocks = nn.ModuleList([VideoBlock(cfg.hidden) for _ in range(cfg.layers)])
        self.out_proj = nn.Conv3d(cfg.hidden, cfg.channels, 3, padding=1)

    def forward(self, x, timestep, text_embedding=None):
        h = self.in_proj(x)
        cond = self.time(timestep).view(x.size(0), -1, 1, 1, 1)
        if text_embedding is not None:
            cond = cond + self.text(text_embedding).view(x.size(0), -1, 1, 1, 1)
        h = h + cond
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)
