"""Effect sizes for the exploratory bandwidth experiments."""
from summarize import save,stats
import csv
def main():
    m={(r['layout'],r['policy'],int(r['seed'])):float(r['acc'])*100 for r in csv.DictReader(open('results/trials.csv')) if r['suite'] in ('primary','bounded')}
    out=[]
    for p in ('stream','broadcast'):
        diff=[m['cover',p,s]-m['check','stream',s] for s in range(101,111)]
        interact=[v-(m['cover','latent',s]-m['check','latent',s]) for s,v in enumerate(diff,101)]
        for kind,data in [('P - C',diff),('interaction',interact)]:
            print(p,kind,stats(data))
            out.append(dict(policy=p,quantity=kind,**stats(data),minimum=min(data),maximum=max(data)))
    save('results/paired_bounded.csv',out)
if __name__=='__main__':main()
