"""Analytical design under a random second-round outage. All arithmetic exact."""
import csv
from fractions import Fraction
from pathlib import Path
from itertools import product
from collections import Counter
from subprocess import check_output,run
from tempfile import TemporaryDirectory
def table(f):
    return list(csv.DictReader(open("results/"+f+".csv")))
def export(f,r):
    with open("results/"+f+".csv","w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(r[0]))
        w.writeheader();w.writerows(r)
def regions():
    pts=[(int(a['one']),int(a['two']),int(a['assignments'])) for a in table('frontier_3x3x3')]
    by_pair={(a,b):n for a,b,n in pts}
    # Weak dominance can tie only at the two endpoints, reported separately.
    pareto=[r for r in pts if not any(s[0]>=r[0] and s[1]>=r[1] and s!=r for s in pts)]
    out=[]
    for x,y,n in sorted(pareto,reverse=True):
        lo=Fraction(0);hi=Fraction(1)
        for a,b,k in pareto:
            grad=y-x-(b-a)
            if grad>0:lo=max(lo,Fraction(a-x,grad))
            if grad<0:hi=min(hi,Fraction(a-x,grad))
        if hi>lo:
            for q in [lo,hi]:
                assert all(x+q*(y-x)>=a+q*(b-a) for a,b,k in pts)
            out.append(dict(one=x,two=y,assignments=n,left=str(lo),right=str(hi)))
    assert sum(s[2] for s in pts if s[1]==93)==248 and len(out)==4
    with TemporaryDirectory() as t:
        run(['g++','-O3','-std=c++17','-march=native','src/four.cpp','-o',t+'/scan'],check=True)
        masks=list(map(int,check_output([t+'/scan']).decode().split()))
        for r,i in zip(out,masks,strict=True):r['mask']=i
    export('envelope',out)
    print(out)
    return out
if __name__=='__main__':regions()
