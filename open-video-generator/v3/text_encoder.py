import torch
from torch import nn

class TextEncoderAdapter(nn.Module):
    """Offline trainable text adapter. Swap with a compatible licensed pretrained encoder when available."""
    def __init__(self,vocab=32768,dim=768,max_length=128):
        super().__init__(); self.max_length=max_length; self.embed=nn.Embedding(vocab,dim); self.pos=nn.Parameter(torch.randn(1,max_length,dim)*0.01); layer=nn.TransformerEncoderLayer(dim,12,dim*4,batch_first=True,norm_first=True); self.net=nn.TransformerEncoder(layer,4); self.norm=nn.LayerNorm(dim)
    def forward(self,tokens):
        x=self.embed(tokens[:,:self.max_length]); x=x+self.pos[:,:x.shape[1]]; return self.norm(self.net(x))
