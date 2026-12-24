"""Check study coverage, independent geometry, locality and re-score final weights."""
import argparse, csv, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import comb
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
from sweep import plans
from extras import extra_jobs
from private import jobs
from followup import series
from mesh import Array, episode, route, U, K, V, distances
from untied import Untied
from train import evaluate
import torch
torch.set_num_threads(1)
def read(name):
    with open("results/"+name+".csv") as f:
        return list(csv.DictReader(f))
def geometry():
    n=comb(27,U)
    for shape in ("3x3x3","9x3x1","27x1x1"):
        h=read('hist_'+shape)
        j=read('frontier_'+shape)
        assert sum(int(r['assignments']) for r in j)==n
        for r in read("exact_"+shape):
            v={int(s['cross_pairs']):int(s['assignments']) for s in h if r['radius']==s['radius']}
            assert sum(v.values())==n and min(v)==int(r['minimum']) and max(v)==int(r['maximum'])
            assert v[max(v)]==int(r['n_max'])
            assert abs(sum(k*l for k,l in v.items())/n - float(r['mean']))<.001
    assert sum(int(r['assignments']) for r in read('bounded_hist'))==n
    optimal=[int(r['mask']) for r in read('optimal2_3x3x3')]
    assert len(set(optimal))==len(optimal)==248
    def reach(i,rad):return int((distances(i)[:U,U:]<=rad).sum())
    assert all(reach(i,2)==93 for i in optimal)
    assert min(optimal,key=lambda i:(-reach(i,1),i))==28001948
    # Independent exhaustive matching by dynamic programming over occupied ports.
    for layout,expected in [('cover',87),('capopt',88),('check',54)]:
        d=distances(layout).tolist()
        total=reach(layout,1)
        for i in range(U):
            ways={0}
            for b in range(U,U+K):
                if d[i][b]!=2:continue
                ways|={q|(1<<j) for q in ways for j in range(U+K) if d[i][j]==d[j][b]==1 and not (q>>j)&1}
            total+=max(q.bit_count() for q in ways)
        assert total==expected
    print('Checked geometry, histogram totals, tied optima and independent port matchings.',flush=True)
@torch.no_grad()
def replay(job):
    s,l,p,t,f,dim,steps=job
    tag=f'{f}/{l}_{p}_{t}_{s}'
    r=json.loads(Path('results/'+tag+'.json').read_text())
    assert (r['layout'],r['policy'],r['rounds'],r['seed'],r['dim'],r['steps'],r['eval_n'],r['test_seed'])==(l,p,t,s,dim,steps,4096,900000+s)
    model=(Untied if f=='untied' else Array)(d=dim)
    model.load_state_dict(torch.load("models/"+tag+".pt",weights_only=True,map_location="cpu"))
    model.eval()
    assert sum(x.numel() for x in model.parameters())==r["nparam"]
    d=distances(l);ms=route(d,t,p)
    # For each reader modify only the contents of every bank outside its
    # receptive field. With static schedules this includes undelivered banks.
    x=episode(U,torch.Generator().manual_seed(200+s))[0]
    seen=(ms[0]|ms[-1]) if p in ('cached','greedy','stream','broadcast') else d<=t
    far=~seen[:U,U:]
    k,q,old,new,c=x
    y=(k,q,(old+far.long())%V,(new+far.long())%V,c^far.long())
    a=torch.arange(U)
    assert torch.equal(model(x,ms,p)[a,a],model(y,ms,p)[a,a]),tag
    out=evaluate(model,d,t,p,eval_n=r['eval_n'],test_seed=r['test_seed'])
    for key in ('hits','total','acc','reach','ceiling'):
        assert out[key]==r[key],(key,tag)
    return sum(out['total'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--quick',action='store_true')
    a=ap.parse_args()
    jobs_all=list(plans())+list(extra_jobs())+list(jobs())+list(series())
    assert len(set(jobs_all))==len(jobs_all)==178
    geometry()
    if a.quick: jobs_all=jobs_all[:4]
    count=0
    with ProcessPoolExecutor(a.workers) as pool:
        for n,v in enumerate(pool.map(replay,jobs_all),1):
            count+=v
            if n%20==0:print('Replayed',n,flush=True)
    print(f'PASS. {n} checkpoints. {count:,} predictions scored. All per-hop hit counts and denominators reproduced. Locality checks passed.')
