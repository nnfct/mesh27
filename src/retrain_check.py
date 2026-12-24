"""Independently retrain all four primary fits for seed 101 in a fresh directory."""
from pathlib import Path
import os,json,tempfile,sys
from concurrent.futures import ProcessPoolExecutor
from sweep import plans,run
import torch
root=Path(__file__).resolve().parent.parent
from train import trial

def fit(job):
    tag=run(job)
    a=json.loads((root/'results'/'primary'/(tag+'.json')).read_text())
    b=json.loads((Path('results')/'primary'/(tag+'.json')).read_text())
    w,x=[torch.load(p/'models'/'primary'/(tag+'.pt'),weights_only=True,map_location='cpu') for p in [root,Path('.')]]
    delta=max(float((w[k]-x[k]).abs().max()) for k in w)
    print(tag,'training traces equal',a['train_curve']==b['train_curve'],'max abs parameter error',delta,'acc',b['acc'],flush=True)
    return delta==0. and a['train_curve']==b['train_curve'] and a['hits']==b['hits'] and a['total']==b['total']

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        with ProcessPoolExecutor(3) as pool:
            outcomes=list(pool.map(fit,[r for r in plans() if r[0]==101 and r[4]=='primary']))
        assert len(outcomes)==4 and all(outcomes)
        os.chdir(root)
    print('PASS. Exact weights, loss traces and hit counts in all four independent retrainings on this runtime.')
