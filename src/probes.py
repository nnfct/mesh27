"""Held-out placement and graph probes, oracle lookup and intervention."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import torch,random,csv,json
from pathlib import Path
from mesh import Array,route,distances,episode,U,N,K,V,MASKS
from train import evaluate
torch.set_num_threads(1)

def model_for(layout,policy,seed,suite='primary'):
    a=Array()
    a.load_state_dict(torch.load(f'models/{suite}/{layout}_{policy}_2_{seed}.pt',map_location='cpu',weights_only=True))
    return a.eval()

def write(name,rows):
    with open('results/'+name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def topology(seed):
    # Repeated degree-preserving double-edge swaps. No claim of uniform sampling.
    d=distances('cover')
    g=random.Random(seed)
    edges=[tuple(t) for t in torch.nonzero(torch.triu(d==1)).tolist()]
    backup=set(edges)
    accepted=0
    while accepted<540:
        i,j=g.sample(range(len(edges)),2)
        x,y=edges[i],edges[j]
        a,b=x;c,e=y
        if g.randrange(2): c,e=e,c
        if len({a,b,c,e})!=4:continue
        s=tuple(sorted([a,c])); t=tuple(sorted([b,e]))
        if s in backup or t in backup:continue
        backup.remove(x);backup.remove(y);backup.update([s,t])
        edges[i]=s;edges[j]=t
        accepted+=1
    r=torch.full_like(d,100)
    r.fill_diagonal_(0)
    for i,j in edges:r[i,j]=r[j,i]=1
    for j in range(N): r=torch.minimum(r,r[:,j,None]+r[j,None,:])
    assert ((d==1).sum(1)==(r==1).sum(1)).all()
    return r

@torch.no_grad()
def transfer():
    # One frozen network per communication policy, no finetuning.
    m={p:model_for('cover',p,101) for p in ['latent','packet']}
    rng=random.Random(3721)
    configs=[]
    for n in [int(row['mask']) for row in csv.DictReader(open('results/optimal2_3x3x3.csv'))]:
        configs.append(('optimal',n,distances(n)))
    for i in range(128):
        n=sum(1<<j for j in rng.sample(range(N),U))
        configs.append(('random',n,distances(n)))
        configs.append(('rewired',900+i,topology(900+i)))
    assert all(d.max()<N for _,_,d in configs)
    rows=[]
    for kind,idx,d in configs:
        a,b=[int((d[:U,U:]<=v).sum()) for v in (1,2)]
        rec=dict(group=kind,index=idx,one=a,two=b)
        for policy,model in m.items():
            rec[policy]=evaluate(model,d,2,policy,eval_n=256,test_seed=1100001)['acc']
        rows.append(rec)
    write('transfer',rows)
    for kind in ['optimal','random','rewired']:
        a=[r for r in rows if r['group']==kind]
        print(kind,len(a),[sum(r[k] for r in a)/len(a) for k in ('one','two','latent','packet')],flush=True)

@torch.no_grad()
def interventions():
    results=[]
    for layout,policy,suite in [('check','latent','primary'),('check','packet','primary'),('cover','latent','primary'),('cover','packet','primary'),('cover','stream','bounded')]:
        d=distances(layout)
        masks=route(d,2,policy)
        seen=(d<=2) if policy=='latent' else (masks[0]|masks[1])
        for seed in range(101,106):
            m=model_for(layout,policy,seed,suite)
            gen=torch.Generator().manual_seed(1200000+seed)
            collected=[]
            for _ in range(16):
                x,y,s=episode(64,gen)
                k,q,old,new,c=x
                # Flip *all* commit bits, independent of which key is queried.
                alt=1-c
                y2=torch.where(alt.bool(),new,old).gather(1,s)
                orig=m(x,masks,policy).argmax(-1)
                flip=m((k,q,old,new,alt),masks,policy).argmax(-1)
                hop=d[torch.arange(U),s+U]
                clear=seen[torch.arange(U),s+U]
                for dist in [1,2,3]:
                    sel=((hop==dist) if dist<3 else (hop>=dist))&(y!=y2)
                    if dist<3:sel &= clear
                    collected.append((dist,int(sel.sum()),int(((orig==y)&(flip==y2)&sel).sum()),int(((orig!=flip)&sel).sum())))
            for dist in [1,2,3]:
                n,b,f=[sum(r[j] for r in collected if r[0]==dist) for j in (1,2,3)]
                if n: results.append(dict(seed=seed,layout=layout,policy=policy,hop=dist,count=n,both_correct=b,changed=f))
    write('commit_flip',results)

@torch.no_grad()
def hard():
    rows=[]
    for l,p,suite in [('check','packet','primary'),('cover','packet','primary'),('cover','cached','bounded'),('cover','stream','bounded'),('capopt','cached','bounded')]:
        d=distances(l); masks=route(d,2,p)
        for seed in range(101,106):
            gen=torch.Generator().manual_seed(900000+seed)
            good=n=0
            for i in range(64):
                (k,q,old,new,c),y,s=episode(64,gen)
                visible=(masks[0]|masks[1])[:U,U:]
                matches=(q[:,:,None]==k[:,None,:]) & visible
                assert (matches.sum(2)<=1).all()
                hard_val=torch.where(c.bool(),new,old)
                guess=(matches.long()*hard_val[:,None,:]).sum(-1)
                good+=int((guess==y).sum());n+=y.numel()
            rows.append(dict(layout=l,policy=p,seed=seed,count=n,acc=good/n))
    write('hard_lookup',rows)
if __name__=='__main__':
    hard()
    transfer()
    interventions()
