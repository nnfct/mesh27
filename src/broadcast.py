"""Solve the static one-broadcast per transmitter problem for C and P.
Generate a report for review, with the chosen optimal route stored for replay.
"""
from mesh import U,N,distances
from scipy.optimize import milp, Bounds, LinearConstraint
import numpy as np
import json
from pathlib import Path

def solve(layout):
    d=distances(layout).tolist()
    options=[(j,k) for j in range(N) for k in range(N) if j==k or (k>=U and d[j][k]==1)]
    useful=[(i,k) for i in range(U) for k in range(U,N) if d[i][k]==2]
    n=len(options); m=len(useful)
    matrix=np.zeros((N+m,n+m))
    for col,(j,k) in enumerate(options):
        matrix[j,col]=1
        for row,(i,b) in enumerate(useful):
            if b==k and d[i][j]==1:matrix[N+row,col]=1
    matrix[N:,n:]=-np.eye(m)
    lo=np.r_[np.ones(N),np.zeros(m)]; hi=np.r_[np.ones(N),np.full(m,np.inf)]
    # Small deterministic secondary costs, total <1, favor default broadcasts.
    weights=np.r_[[0 if j==k else (col+1)/(2*N*n) for col,(j,k) in enumerate(options)],-np.ones(m)]
    sol=milp(weights,integrality=np.ones(n+m),bounds=Bounds(0,1),
        constraints=LinearConstraint(matrix,lo,hi),options={'mip_rel_gap':0.0})
    assert sol.success and sol.mip_gap==0
    dest=dict(options[c] for c in range(n) if sol.x[c]>.5)
    assert len(dest)==N
    calls=sum(any(d[i][j]==1 and dest[j]==k for j in range(N)) for i,k in useful)
    assert round(sol.x[n:].sum())==calls
    return dict(new_pairs=calls,direct=sum(d[i][k]==1 for i in range(U) for k in range(U,N)),source=[dest[j] for j in range(N)],mip_gap=sol.mip_gap)

if __name__=='__main__':
    res={l:solve(l) for l in ('check','cover')}
    save=Path('src/broadcast_plans.json')
    if save.exists():
        orig=json.loads(save.read_text())
        assert all(res[l]['new_pairs']==orig[l]['new_pairs'] for l in orig)
        print('Verified optimum. Keeping archived tie choices.')
    else:save.write_text(json.dumps(res,indent=2))
    print(res)
