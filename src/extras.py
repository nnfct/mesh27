import argparse
from concurrent.futures import ProcessPoolExecutor
from sweep import run
def extra_jobs():
    for seed in range(101,106):
        for layout,method in [('cover','cached'),('cover','stream'),('cover','greedy'),('capopt','cached'),('tier','cached')]:
            yield seed,layout,method,2,'bounded',32,1000
    for seed in [101,102,103]:
        yield seed,'cover','latent',2,'long',32,5000
        yield seed,'cover','latent',2,'wide',64,1500
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for i,j in enumerate(pool.map(run,extra_jobs())):print(i+1,j,flush=True)
