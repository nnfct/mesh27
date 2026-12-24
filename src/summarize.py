import csv,math,sys,json
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
from scipy.stats import t

def save(path,rows):
    if rows:
        with open(path,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
def stats(xs):
    n=len(xs)
    sd=stdev(xs) if n>1 else 0.
    e=t.ppf(.975,n-1)*sd/math.sqrt(n) if n>1 else 0.
    return dict(n=n,avg=mean(xs),sd=sd,lo=mean(xs)-e,hi=mean(xs)+e)
def main():
    groups=defaultdict(list)
    primary=defaultdict(dict)
    trials=[]
    for f in sorted(Path('results').glob('*/*.json')):
        r=json.loads(f.read_text())
        group=f.parent.name
        key=(group, r['rounds'], r['layout'],r['policy'])
        groups[key].append(r)
        trials.append(dict(suite=group,**{k:v for k,v in r.items() if not isinstance(v,list)}))
        if group=='primary':
            primary[r['seed']][(r['layout'],r['policy'])]=100*r['acc']
    results=[]
    distance=[]
    for (group,T,l,p),rs in sorted(groups.items()):
        k=dict(suite=group,rounds=T,layout=l,policy=p)
        gen=stats([r['acc']*100 for r in rs])
        hits=[sum(r['hits'][i] for r in rs)for i in range(27)]
        total=[sum(r['total'][i] for r in rs)for i in range(27)]
        near=sum(hits[:T+1])/sum(total[:T+1])*100
        far=sum(hits[T+1:])/sum(total[T+1:])*100 if sum(total[T+1:]) else None
        results.append(dict(**k,reach=rs[0]['reach'],ceiling=rs[0]['ceiling']*100,**gen,mean_ce=mean(r['ce'] for r in rs),nparams=rs[0]['nparam'],pooled_physical_near=near,pooled_far=far))
        for i in range(1,27):
            if total[i]:
                distance.append(dict(**k,distance=i,hits=hits[i],count=total[i],acc=hits[i]/total[i]*100))
        print(f"{group:8s} {T} {l:6s} {p:7s} {len(rs):2d}   {gen['avg']:6.2f}  sd {gen['sd']:.2f}   bound {100*rs[0]['ceiling']:.2f}   d1..3", [round(hits[i]/total[i]*100,2) if total[i] else '-' for i in (1,2,3)])
    save('results/trials.csv',trials)
    save('results/summary.csv',results)
    save('results/distance.csv',distance)
    paired=[]
    for s,d in sorted(primary.items()):
        if len(d)!=4:continue
        a,b=[d['cover',p]-d['check',p] for p in ('latent','packet')]
        paired.append(dict(seed=s,latent=a,packet=b,interaction=b-a))
    if paired:
        save('results/paired.csv',paired)
        diffs=[dict(contrast=c,**stats([r[c] for r in paired])) for c in ('latent','packet','interaction')]
        for d in diffs: print(d)
        save('results/contrasts.csv',diffs)
if __name__=='__main__':main()
