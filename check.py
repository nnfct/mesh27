"""Fast standard-library verification. No model downloads, PyTorch, network or GPU."""
from pathlib import Path
import subprocess
import sys
import csv, json, math, statistics as st, hashlib, random
from fractions import Fraction
D=Path(__file__).resolve().parent
def read(name):
    with (D/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def record(path):return json.loads((D/path).read_text())
def check_files():
    path=D/'SHA256SUMS'
    if path.is_file():
        files=path.read_text().splitlines()
        for item in files:
            digest,name=item.split('  ',1)
            assert hashlib.sha256((D/name).read_bytes()).hexdigest()==digest,name
        print(f'PASS  {len(files)} SHA-256 digests.')
def grid(mask):
    xyz=[(i%3,i//3%3,i//9) for i in range(27)]
    d=[[sum(abs(u-v) for u,v in zip(a,b)) for b in xyz] for a in xyz]
    r=[i for i in range(27) if mask>>i & 1]
    b=[i for i in range(27) if i not in r]
    assert len(r)==13 and len(b)==14
    return d,r,b
def teach():
    # Independent, pure Python implementation of the explicit solution.
    rng=random.Random(927)
    for mask in [44739242,29826161,29826218,28001948]:
        d,rs,bs=grid(mask)
        reach=[sum(d[i][j]<=t for i in rs for j in bs)for t in [1,2]]
        line=next(r for r in read('results/envelope.csv') if int(r['mask'])==mask)
        assert reach==[int(line['one']),int(line['two'])]
        for _ in range(12):
            keys=rng.sample(range(14),14)
            values=[rng.randrange(8) for _ in bs]
            h=[[0]*14 for _ in range(27)]
            for b,k,v in zip(bs,keys,values):h[b][k]=v+1
            for t in range(1,4):
                h=[[max(h[j][k] for j in range(27) if d[i][j]<=1) for k in range(14)]for i in range(27)]
                for i in rs:
                    for b,k,v in zip(bs,keys,values):
                        assert h[i][k]==(v+1 if d[i][b]<=t else 0)
        print(f'PASS  mask {mask} | {reach[0]} direct, {reach[1]} in two | keyed maximum equals exact lookup.')
    f=read('results/frontier_3x3x3.csv')
    assert sum(int(a['assignments']) for a in f)==math.comb(27,13)==20058300
    assert sum(int(a['assignments']) for a in f if int(a['two'])==54)==109
    assert sum(int(a['assignments']) for a in f if int(a['two'])==93)==248
    def score(a,q):return int(a['one'])*(1-q)+int(a['two'])*q
    for item in read('results/envelope.csv'):
        for endpoint in ['left','right']:
            q=Fraction(item[endpoint])
            assert score(item,q)==max(score(a,q) for a in f)
    print('PASS  all envelope endpoints and total assignment count.')
def effects():
    data={}
    seeds=list(range(101,111))
    print('C and P mean accuracy (%), paired P-C and pointwise 95% t interval (percentage points)')
    for policy in ['latent','packet','stream','broadcast','mean','max','indexed']:
        data[policy]={}
        for l in ['check','cover']:
            a=[]
            for s in seeds:
                mode='stream' if l=='check' and policy=='broadcast' else policy
                if mode in ['latent','packet','stream','broadcast']:
                    folder='primary' if mode in ['latent','packet'] else 'bounded'
                    r=record(f'results/{folder}/{l}_{mode}_2_{s}.json')
                    hit,n=sum(r['hits']),sum(r['total'])
                else:
                    r=record(f'followup/metrics/{l}_{mode}_{s}.json')
                    hit,n=sum(r['hit']),sum(r['count'])
                assert n==53248 and math.isclose(r['acc'],hit/n)
                a.append(100*hit/n)
            data[policy][l]=a
        c,p=data[policy].values()
        delta=[y-x for x,y in zip(c,p)]
        data[policy]['d']=delta
        m=st.mean(delta);r=2.2621571628540993*st.stdev(delta)/math.sqrt(10)
        print(f'{policy:12s} {st.mean(c):.2f}   {st.mean(p):.2f}   {m:+.2f}   [{m-r:+.2f}, {m+r:+.2f}]')
    a=data['latent']['d']; b=data['packet']['d']
    assert all(x<0<y for x,y in zip(a,b))
    x=[u-v for u,v in zip(b,a)]
    m=st.mean(x);r=2.2621571628540993*st.stdev(x)/math.sqrt(10)
    print(f'Interaction {m:+.2f} [{m-r:+.2f}, {m+r:+.2f}]')
    print('Two-hop crossover for perfect direct reads = %.4f%%'%(100*(1/8+7/8*18/57)))
    assert len(list((D/'models').glob('*/*.pt')))==178
    assert len(list((D/'followup/weights').glob('*.pt')))==40
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without -O so assertions are active.')
    check_files();teach();effects()
    if (D/'SHA256SUMS').is_file():
        subprocess.run([sys.executable, '-B', str(D/'challenge/run.py')], check=True)
    # The legacy "fresh" command builds a two-hop-only experiment without a release manifest.
    if (D/'SHA256SUMS').is_file() or (D/'onehop').is_dir():
        for cmd in (('routing.py','--check'), ('reader.py',), ('audit.py',)):
            subprocess.run([sys.executable, '-B', *cmd], cwd=D/'onehop', check=True)

