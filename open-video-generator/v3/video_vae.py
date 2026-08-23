import torch
from torch import nn

class VideoVAE(nn.Module):
    """Compact 3D convolutional VAE-style codec for research training."""
    def __init__(self, latent_channels=4):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv3d(3,64,3,padding=1),nn.SiLU(),nn.Conv3d(64,128,4,stride=(1,2,2),padding=1),nn.SiLU(),nn.Conv3d(128,latent_channels,4,stride=(2,2,2),padding=1))
        self.decoder=nn.Sequential(nn.ConvTranspose3d(latent_channels,128,4,stride=(2,2,2),padding=1),nn.SiLU(),nn.ConvTranspose3d(128,64,4,stride=(1,2,2),padding=1),nn.SiLU(),nn.Conv3d(64,3,3,padding=1),nn.Tanh())
    def encode(self,x): return self.encoder(x)
    def decode(self,z): return self.decoder(z)
    def forward(self,x):
        z=self.encode(x); return self.decode(z),z
