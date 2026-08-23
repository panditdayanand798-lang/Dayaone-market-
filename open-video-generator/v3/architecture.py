from __future__ import annotations
import torch
from torch import nn

class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__(); self.net=nn.Sequential(nn.Linear(1,dim),nn.SiLU(),nn.Linear(dim,dim))
    def forward(self,t): return self.net(t.float().reshape(-1,1))

class CrossCondition(nn.Module):
    def __init__(self, dim:int, text_dim:int):
        super().__init__(); self.text=nn.Linear(text_dim,dim); self.time=nn.Linear(dim,dim)
    def forward(self,x,t,text):
        c=self.text(text.mean(1))+self.time(t); return x+c[:,:,None,None,None]

class SpatialTemporalBlock(nn.Module):
    def __init__(self, dim:int, heads:int=4):
        super().__init__()
        self.norm1=nn.GroupNorm(8,dim); self.conv=nn.Conv3d(dim,dim,3,padding=1)
        self.attn=nn.MultiheadAttention(dim,heads,batch_first=True)
        self.norm2=nn.LayerNorm(dim); self.ff=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Linear(dim*4,dim))
    def forward(self,x):
        h=self.conv(self.norm1(x)); b,c,f,hg,w=x.shape
        tokens=h.permute(0,2,3,4,1).reshape(b,f*hg*w,c)
        a,_=self.attn(self.norm2(tokens),self.norm2(tokens),self.norm2(tokens),need_weights=False)
        tokens=tokens+a+self.ff(self.norm2(tokens))
        return x+h+tokens.reshape(b,f,hg,w,c).permute(0,4,1,2,3)

class DayaVideoV3(nn.Module):
    '''Research-grade architecture skeleton: latent video denoiser with text conditioning and spatiotemporal attention.'''
    def __init__(self,in_channels=4,hidden=128,text_dim=768,depth=8):
        super().__init__(); self.time=TimeEmbedding(hidden); self.inp=nn.Conv3d(in_channels,hidden,3,padding=1)
        self.cond=CrossCondition(hidden,text_dim); self.blocks=nn.ModuleList([SpatialTemporalBlock(hidden) for _ in range(depth)])
        self.out=nn.Sequential(nn.GroupNorm(8,hidden),nn.SiLU(),nn.Conv3d(hidden,in_channels,3,padding=1))
    def forward(self,z,t,text):
        h=self.inp(z); h=self.cond(h,self.time(t),text)
        for block in self.blocks: h=block(h)
        return self.out(h)
