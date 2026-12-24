"""Exploratory bank + 27 private Transformer processors, still time-tied.
Each transmitter forms its own K,V. Receivers own their Q,out and FFN.
Only input/output alphabet, role encodings and the memory front end are shared.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from mesh import N,Array,Block

class PerSiteLinear(nn.Module):
    def __init__(self,dim,out):
        super().__init__()
        init=dim**-.5
        self.w=nn.Parameter(torch.empty(N,dim,out).uniform_(-init,init))
        self.b=nn.Parameter(torch.empty(N,1,out).uniform_(-init,init))
    def forward(self,x):
        return torch.baddbmm(self.b,x.transpose(0,1),self.w).transpose(0,1)

class PerSiteNorm(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.w=nn.Parameter(torch.ones(N,d))
        self.b=nn.Parameter(torch.zeros(N,d))
    def forward(self,x):
        return F.layer_norm(x,(x.shape[-1],))*self.w+self.b

class Parallel(Block):
    def __init__(self,d,h):
        nn.Module.__init__(self)
        self.h=h
        self.norm=PerSiteNorm(d)
        self.q=PerSiteLinear(d,d)
        self.kv=PerSiteLinear(d,d*2)
        self.out=PerSiteLinear(d,d)
        self.ff=nn.Sequential(PerSiteNorm(d),PerSiteLinear(d,2*d),nn.GELU(),PerSiteLinear(2*d,d))

class Untied(Array):
    def __init__(self,d=32,h=4):
        super().__init__(d,h)
        self.core=Parallel(d,h)
