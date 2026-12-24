from concurrent.futures import ProcessPoolExecutor
from sweep import run

def series():
    # At C the two policies are identical for reader outputs. Reuse the C stream.
    for s in range(101,111):
        yield (s,'check','stream',2,'bounded',32,1000)
        if s>105: yield (s,'cover','stream',2,'bounded',32,1000)
        yield (s,'cover','broadcast',2,'bounded',32,1000)
if __name__=='__main__':
    import torch
    from mesh import distances,route,U
    d=distances('check')
    assert all(torch.equal(a[:U],b[:U]) for a,b in zip(route(d,2,'broadcast'),route(d,2,'stream')))
    with ProcessPoolExecutor(3) as pool:
        for tag in pool.map(run,series()):print(tag,flush=True)
