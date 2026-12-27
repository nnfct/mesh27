"""Train or replay the one-hop reference Transformer on CPU."""
import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn
from geometry import SITES, OTHER, DEG, ROLES, SEEDS, BATCH, STEPS, REPS, stream

WIDTH = dict(S=16, A=20, C=24, M=32, V=40, R=48, L=64)
LOCAL = 16


def block(width):
    return nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0,
                                      activation="gelu", batch_first=True)


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def fingerprint(net):
    h = hashlib.sha256()
    for k,t in net.state_dict().items():
        h.update(k.encode() + t.contiguous().numpy().tobytes())
    return h.hexdigest()


class Site(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embed = nn.Linear(8,d)
        self.send = nn.Linear(d,LOCAL)
        self.receive = nn.Linear(LOCAL,d)
        self.transformer = block(d)
        self.report = nn.Linear(d,2)

    def read(self,q,records):
        tokens = torch.cat([self.embed(q)[:,None], self.receive(records)],dim=1)
        return self.report(self.transformer(tokens)[:,0])


class Readers(nn.Module):
    def __init__(self):
        super().__init__()
        self.sites = nn.ModuleList(Site(WIDTH[ROLES[i]]) for i in SITES)

    def messages(self,records):
        # One projection per sender, before any private query is available.
        return torch.stack([m.send(m.embed(x)) for m,x in zip(self.sites,records.unbind(-2))],dim=-2)

    def forward(self,query,inboxes):
        # Inboxes already contain only local messages. Neither ID nor action is an input.
        return torch.stack([m.read(q,items) for m,q,items in zip(self.sites,query,inboxes,strict=True)])


def bits(keys):
    return ((keys[...,None] >> torch.arange(5)) & 1).float()*2 - 1


def encode(keys,values=None):
    z = torch.zeros(*keys.shape,8)
    z[...,:5] = bits(keys)
    if values is not None:
        z[...,5] = values.float()*2-1
        z[...,6] = 1
    else:
        z[...,7] = 1
    return z


def training_data(seed,step):
    g = torch.Generator().manual_seed(stream('fit',seed,step))
    keys = torch.rand(BATCH,32,generator=g).argsort(-1)[:,:26]
    values = torch.randint(2,(BATCH,26),generator=g)
    # Select a target uniformly before sorting the inbox, which hides its index.
    perm = torch.rand(26,BATCH,26,generator=g)
    forbidden = torch.tensor([[int(j not in OTHER[i]) for j in SITES] for i in SITES])
    choices = (perm + 2*forbidden[:,None]).argsort(dim=-1)
    target = choices[:,:,0]
    cols = torch.arange(BATCH)
    q = encode(keys[cols,target])
    incoming = [choices[k,:,:DEG[i]].sort(dim=1).values for k,i in enumerate(SITES)]
    return q, encode(keys,values), incoming, values[cols,target]


def train_step(net,opt,seed,step):
    q, records, incoming, y = training_data(seed,step)
    encoded = net.messages(records)
    rows = torch.arange(BATCH)[:,None]
    inboxes = [encoded[rows,idx] for idx in incoming]
    out = net(q,inboxes)
    loss = nn.functional.cross_entropy(out.flatten(0,1),y.flatten())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [loss.item(), int((out.argmax(-1)==y).sum())]


def build(seed):
    torch.manual_seed(seed)
    return Readers()


def evaluation_order(draw, seed, k):
    """Rank random priorities reproducibly, including the v1.2.0 input ties."""
    # Among 72 panels, eight rows have an equal pair of float32 priorities.
    # Only three pairs touch the first 26 positions AND appear in reverse
    # index order in the released inputs. Freeze just those tie breaks.
    # Coordinates are recipient, context, rank and the two equal-priority IDs.
    reversed_ties = {
        (7105, 2): (0, 84, 17, 4, 16),
        (7108, 0): (6, 41, 3, 19, 27),
        (8105, 1): (0, 58, 25, 6, 8),
    }
    order = draw.argsort(dim=-1, stable=True)
    if (seed, k) in reversed_ties:
        i, j, rank, a, b = reversed_ties[seed, k]
        pair = order[i, j, rank:rank+2]
        assert pair.tolist() == [a, b] and draw[i, j, a] == draw[i, j, b]
        pair.copy_(pair.flip(0))
    return order[:, :, :26]


def episodes(seed,k):
    # Include one query for each direction, eight fresh contexts, both signs.
    # Rows are independent across recipients. Even readers have two padding
    # groups that never enter a statistic, so the tensor stays rectangular.
    g=torch.Generator().manual_seed(stream('records',seed,k))
    n=max(map(len,OTHER.values()))*REPS
    keys=evaluation_order(torch.rand(26,n,32,generator=g),seed,k)
    values=torch.randint(2,(26,n,26),generator=g)
    targets=[]
    for r,i in enumerate(SITES):
        eligible=[SITES.index(j) for j in OTHER[i]]
        selected=(eligible+[eligible[0]]*(n//REPS-len(eligible)))
        targets.append(torch.tensor(selected).repeat_interleave(REPS))
    target=torch.stack(targets)
    rr=torch.arange(26)[:,None]
    bb=torch.arange(n)
    q=keys[rr,bb,target]
    twin=torch.tensor([SITES.index(next(j for j in SITES if j!=i and (i+j)%2==0)) for i in SITES])
    a,b=values.clone(),values.clone()
    a[rr,bb,target],b[rr,bb,target]=0,1
    a[rr,bb,twin[:,None]],b[rr,bb,twin[:,None]]=1,0
    assert torch.equal(a.sum(-1),b.sum(-1))
    assert (a!=b).sum(-1).eq(2).all()
    assert keys.sort(dim=-1).values.diff(dim=-1).gt(0).all()
    return encode(q.repeat_interleave(2,dim=1)),encode(
        keys.repeat_interleave(2,dim=1),torch.stack((a,b),dim=2).flatten(1,2))


def retrain(seed, output):
    """Write a separate fit. Numerical differences are possible across CPU builds."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    setup()
    output.mkdir(parents=True, exist_ok=False)
    net = build(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    for step in range(STEPS):
        loss, hits = train_step(net, opt, seed, step)
        if (step+1) % 60 == 0:
            print(seed, step+1, loss, hits, flush=True)
    torch.save(net.state_dict(), output / f"{seed}.pt")
    print("Retrained parameter digest", fingerprint(net))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("output", type=Path, help="New directory for this training run")
    args = p.parse_args()
    retrain(args.seed, args.output)
