"""Deterministic CPU job list. A completed result + checkpoint is a resume marker."""
import os, argparse
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def plans():
    for s in range(101,111):
        for l in ('check','cover'):
            for p in ('latent','packet'):
                yield (s,l,p,2,'primary',32,1000)
    for s in range(101,106):
        for l in ('check','cover'):
            yield (s,l,'latent',1,'controls',32,1000)
            for p in ('latent','packet'): yield (s,l,p,3,'controls',32,1000)
        for l in ('tier','plane','chain','dense'):
            for p in ('latent','packet'): yield (s,l,p,2,'controls',32,1000)
def run(job):
    s,l,p,t,f,d,steps=job
    name=f'{l}_{p}_{t}_{s}'
    if (Path('results')/f/(name+'.json')).exists() and (Path('models')/f/(name+'.pt')).exists(): return name+' exists'
    from train import trial
    import torch
    torch.set_num_threads(1)
    trial(s,l,p,t,steps,32,d,4096,f)
    return name
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--workers',type=int,default=4)
    args.add_argument('--suite',default='all')
    a=args.parse_args()
    jobs=[j for j in plans() if a.suite=='all' or j[4]==a.suite]
    with ProcessPoolExecutor(a.workers) as pool:
        for n,r in enumerate(pool.map(run,jobs)):
            print(f'[{n+1}/{len(jobs)}] {r}',flush=True)
