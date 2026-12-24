from concurrent.futures import ProcessPoolExecutor
from sweep import run
def jobs():
    for seed in [101,102,103]:
        for layout in ('check','cover'):
            for policy in ('latent','packet'):
                yield seed,layout,policy,2,'untied',32,1000
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for item in pool.map(run,jobs()):print(item,flush=True)
