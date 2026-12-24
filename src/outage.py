"""Frozen packet transfer, paired gate conditions, stratified bank choices."""
from probes import model_for,write
from mesh import episode,distances,U,K,V,route
from policy_scan import table
from statistics import mean
import torch
torch.set_num_threads(1)
@torch.no_grad()
def main():
    rows=[]
    for pat,row in zip('CDEP',table('envelope'),strict=True):
        d=distances(int(row['mask']))
        assert [int((d[:U,U:]<=k).sum()) for k in [1,2]]==[int(row['one']),int(row['two'])]
        for seed in range(101,111):
            model=model_for('cover','packet',seed)
            g=torch.Generator().manual_seed(1320000+seed)
            stats=[[0,0,0,0] for _ in range(2)]
            for _ in range(4):
                (keys,_,old,new,c),_,base=episode(64,g)
                for offset in range(K):
                    src=(base+offset)%K
                    queries=keys.gather(1,src)
                    target=torch.where(c.bool(),new,old).gather(1,src)
                    x=keys,queries,old,new,c
                    for on in range(2):
                        masks=[d<=1,d<=(1+on)]
                        pred=model(x,masks,'packet').argmax(-1)
                        vis=masks[1][torch.arange(U),src+U]
                        hit=pred==target
                        add=[int(hit.sum()),hit.numel(),int((hit&vis).sum()),int(vis.sum())]
                        stats[on]=[u+v for u,v in zip(stats[on],add)]
            for on,(a,n,b,v) in enumerate(stats):
                assert v==int(row['two' if on else 'one'])*256
                rows.append(dict(pattern=pat,mask=row['mask'],seed=seed,gate=on,hits=a,n=n,hit_visible=b,n_visible=v,empirical=100*a/n,adjusted=100*(b+(n-v)/V)/n))
        print(pat,'tested',flush=True)
    write('outage',rows)
    data=[]
    for q in [.15,.285,.36,.7]:
        for pat in 'CDEP':
            r=dict(q=q,pattern=pat)
            for k in ('empirical','adjusted'):
                g0,g1=[mean(e[k] for e in rows if e['pattern']==pat and e['gate']==on) for on in (0,1)]
                r[k]=(1-q)*g0+q*g1
            data.append(r)
            print(r)
    write('outage_mix',data)
if __name__=='__main__':main()
