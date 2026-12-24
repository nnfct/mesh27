"""Tiny synchronous memory/compute network. All masks use [destination, source]."""
import math
import torch
from torch import nn
from torch.nn import functional as F
U, K, V = 13, 14, 8
N = U + K
MASKS = {'capopt':15174938, 'check':44739242, 'cover':28001948, 'tier':133969408,
         'plane':40212787, 'chain':40265318, 'dense':44739242}

def distances(layout):
    bits = MASKS[layout] if isinstance(layout,str) else int(layout)
    dims = {'plane':(9,3,1), 'chain':(27,1,1)}.get(layout,(3,3,3))
    X,Y,Z=dims
    ids=sorted(range(N), key=lambda i: -(bits>>i&1))
    assert bits.bit_count()==U
    p=torch.tensor([(i%X,i//X%Y,i//(X*Y)) for i in ids])
    d=(p[:,None]-p[None]).abs().sum(-1)
    if layout=='dense': d=d.clamp_max(1)
    return d

def episode(b, generator):
    # Independent random-key permutations make a fixed spatial address useless.
    keys=torch.rand((b,K),generator=generator).argsort(dim=1)
    sources=torch.randint(K,(b,U),generator=generator)
    old,new=torch.randint(V,(2,b,K),generator=generator)
    commit=torch.randint(2,(b,K),generator=generator)
    queries=keys.gather(1,sources)
    target=torch.where(commit.bool(),new,old).gather(1,sources)
    return (keys,queries,old,new,commit),target,sources

class Block(nn.Module):
    """Each recipient runs a one-query pre-norm Transformer over its inbox."""
    def __init__(self,d,h):
        super().__init__()
        self.h=h
        self.norm=nn.LayerNorm(d)
        self.q=nn.Linear(d,d)
        self.kv=nn.Linear(d,d*2)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x,context,allow=None):
        B,T,D=x.shape
        def heads(y):
            return y.view(B,-1,self.h,D//self.h).transpose(1,2)
        n=self.norm(x)
        q=heads(self.q(n))
        k,v=map(heads,self.kv(n if context is x else self.norm(context)).chunk(2,-1))
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=allow)
        x=x+self.out(a.transpose(1,2).reshape(B,T,D))
        return x+self.ff(x)

class Array(nn.Module):
    def __init__(self,d=32,h=4):
        super().__init__()
        self.d=d
        self.key=nn.Embedding(K,d)
        self.value=nn.Embedding(V,d)
        self.flag=nn.Embedding(3,d)
        self.role=nn.Parameter(torch.randn(2,d)*0.35)
        self.bank=Block(d,h)
        self.core=Block(d,h)
        self.readout=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,V))
    def encode(self,keys,queries,old,new,commit):
        b,k=keys.shape
        init=self.value(old)+self.flag.weight[0]
        update=self.value(new)+self.flag(1+commit)
        rows=torch.stack([init,update],2).reshape(b*k,2,self.d)
        mem=(self.key(keys)+self.role[1]).reshape(b*k,1,self.d)
        m=self.bank(mem,rows).reshape(b,k,self.d)
        q=self.key(queries)+self.role[0]
        return torch.cat([q,m],1)
    def forward(self,x,masks,policy):
        base=self.encode(*x)
        state=base
        for mask in masks:
            # Packet routing reads the immutable round-zero messages that can
            # arrive by now. No later state takes a shortcut over multiple edges.
            state=self.core(state,state if policy=='latent' else base,mask)
        return self.readout(state[:,:U])

def route(d,T,policy):
    if policy=='broadcast':
        assert T==2
        from routing import broadcast
        return broadcast(d)
    if policy in ('cached','stream','greedy'):
        assert T==2
        from routing import bounded
        return bounded(d,policy)
    assert policy in ('latent','packet')
    return [d<=(t if policy=='packet' else 1) for t in range(1,T+1)]
