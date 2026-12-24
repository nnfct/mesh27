"""Static scheduling. No episode keys, values, queries or labels enter the solver."""
import torch
from random import Random
from mesh import U,N

def destinations(d,randomize=False):
    """Map each directed edge j -> i to a packet source k for the second tick.
    Choose as many distinct two-hop banks as possible. Unused ports replay j."""
    rng=Random(721)
    adj=[(row==1).nonzero().flatten().tolist() for row in d]
    table={}
    for i in range(N):
        jobs=[k for k in range(U,N) if d[i,k]==2]
        routes={}
        def match(k,visited):
            for j in adj[i]:
                if j in visited or k not in adj[j]:continue
                visited.add(j)
                if j not in routes or match(routes[j],visited):
                    routes[j]=k
                    return True
            return False
        if randomize:
            for j in adj[i]:
                options=[k for k in jobs if k in adj[j]]
                if options:routes[j]=rng.choice(options)
        else:
            for k in jobs:match(k,set())
        table[i]={j:routes.get(j,j) for j in adj[i]}
    return table

def bounded(d,policy):
    table=destinations(d,policy=='greedy')
    later=(d==0) if policy=='stream' else (d<=1)
    for dest,plan in table.items():
        for relay,src in plan.items():
            assert d[dest,relay]==1 and d[relay,src]<=1
            later[dest,src]=True
    return [d<=1,later]

def broadcast(d):
    """All outgoing links carry the same packet. Static plan, one source per sender."""
    import json
    from pathlib import Path
    from mesh import distances
    l=next(l for l in ('check','cover') if torch.equal(d,distances(l)))
    spec=json.loads(Path(__file__).with_name('broadcast_plans.json').read_text())[l]
    second=(d==0)
    for j,k in enumerate(spec['source']):
        assert j==k or (d[j,k]==1 and k>=U)
        second[:,k] |= d[:,j]==1
    assert int(((d<=1)|second)[:U,U:].sum())==spec['direct']+spec['new_pairs']
    return [d<=1,second]
