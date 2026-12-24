"""Exploratory one-vector baselines. Run from benchmark root."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,math,json,csv,argparse
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import torch
from torch import nn
from torch.nn import functional as F
from mesh import U,K,V,N,Block,distances,episode
from statistics import mean,stdev
torch.set_num_threads(1)
root=Path('followup')
def destinations(d):
    rows=[(row<=1).nonzero().flatten().tolist() for row in d]
    t=max(map(len,rows))
    ids=torch.tensor([row+[row[0]]*(t-len(row)) for row in rows])
    weights=(d<=1).float()
    return ids,weights/weights.sum(-1,keepdim=True)

def indexed_max(x,ids):
    # First K components hold keyed values. Last field is the private query.
    k,q,old,new,flag=x
    h=torch.zeros(k.size(0),N,K+1,dtype=torch.float32)
    h[:,U:,:K].scatter_(2,k[:,:,None],(torch.where(flag.bool(),new,old)+1).float()[:,:,None])
    h[:,:U,K]=q+1
    for _ in range(2):
        h[:,:,:K]=h[:,ids,:K].amax(2)
    selected=h[:,:U,:K].gather(2,(h[:,:U,K].long()-1).unsqueeze(-1)).squeeze(-1)
    return (selected.long()-1).clamp_min(0),selected>0

class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        d=32
        self.key=nn.Embedding(K,d)
        self.value=nn.Embedding(V,d)
        self.flag=nn.Embedding(3,d)
        self.role=nn.Parameter(torch.randn(2,d)*.35)
        self.bank=Block(d,4)
        self.send=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.Softplus())
        self.out=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,128),nn.GELU(),nn.Linear(128,V))
    def forward(self,x,graph,policy):
        keys,q,old,new,c=x
        ids,W=graph
        b=keys.size(0)
        two=torch.stack([self.value(old)+self.flag.weight[0],self.value(new)+self.flag(c+1)],2).reshape(b*K,2,32)
        query=(self.key(keys)+self.role[1]).reshape(b*K,1,32)
        mem=self.send(self.bank(query,two)).reshape(b,K,32)
        h=torch.cat((mem.new_zeros(b,U,32),mem),dim=1)
        for _ in range(2):
            if policy=='max':h=h[:,ids].amax(2)
            elif policy=='mean':h=W@h
            else:raise ValueError(policy)
        return self.out(torch.cat([self.key(q)+self.role[0],h[:,:U]],dim=2))

@torch.no_grad()
def score(s,l,p,m=None):
    d=distances(l);graph=destinations(d)
    g=torch.Generator().manual_seed(900000+s)
    hits=torch.zeros(7,dtype=torch.long);count=hits.clone()
    for _ in range(64):
        x,y,src=episode(64,g)
        hop=d[torch.arange(U),src+U]
        if m is None:
            pred,found=indexed_max(x,graph[0])
            assert torch.equal(found,(hop<=2))
            assert torch.equal(pred,torch.where(hop<=2,y,0))
        else:
            pred=m(x,graph,p).argmax(-1)
        hits+=torch.bincount(hop[pred==y],minlength=7)
        count+=torch.bincount(hop.flatten(),minlength=7)
    return dict(hit=hits.tolist(),count=count.tolist(),acc=float(hits.sum())/int(count.sum()))

def fit(config):
    s,l,p=config
    tag=f'{l}_{p}_{s}';weights=root/'weights'/(tag+'.pt');metrics=root/'metrics'/(tag+'.json')
    if metrics.exists() and (p=='indexed' or weights.exists()):return tag+' cached'
    tr=[];nparams=0;m=None
    if p!='indexed':
        torch.manual_seed(s)
        m=Pool()
        nparams=sum(t.numel() for t in m.parameters())
        g=torch.Generator().manual_seed(10000+s)
        graph=destinations(distances(l))
        opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01,foreach=True)
        for n in range(1,1001):
            x,y,_=episode(32,g)
            a=m(x,graph,p)
            loss=F.cross_entropy(a.flatten(0,1),y.flatten())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.param_groups[0]['lr']=.003*min(1.,n/40.)*(.15+.85*(1+math.cos(math.pi*n/1000))/2)
            opt.step()
            if n%100==0:tr.append([n,float(loss.detach()),float((a.argmax(-1)==y).float().mean())])
        m.eval();torch.save(m.state_dict(),weights)
    row=dict(seed=s,layout=l,rule=p,nparams=nparams,training=tr,**score(s,l,p,m))
    metrics.write_text(json.dumps(row,indent=2))
    return (tag,nparams,round(row['acc']*100,4))

def replay(config):
    s,l,p=config;tag=f'{l}_{p}_{s}'
    row=json.loads((root/'metrics'/(tag+'.json')).read_text())
    m=None
    if p!='indexed':
        m=Pool();m.load_state_dict(torch.load(root/'weights'/(tag+'.pt'),map_location='cpu',weights_only=True));m.eval()
    ref=score(s,l,p,m)
    assert all(row[k]==ref[k] for k in ref)
    return tag+' verified'

def summarize():
    from scipy.stats import t
    rr=[json.loads(f.read_text()) for f in sorted((root/'metrics').glob('*.json'))]
    for p in ('indexed','mean','max'):
        by={(r['seed'],r['layout']):r for r in rr if r['rule']==p}
        if len(by)!=20:continue
        rows=[]
        for l in ['check','cover']:
            rs=[by[s,l] for s in range(101,111)]
            acc=[r['acc']*100 for r in rs]
            dh=[sum(r['hit'][i] for r in rs) for i in range(7)];dc=[sum(r['count'][i] for r in rs) for i in range(7)]
            rate=lambda i:100*dh[i]/dc[i] if dc[i] else ''
            rows.append(dict(rule=p,layout=l,params=rs[0]['nparams'],avg=mean(acc),sd=stdev(acc),one=rate(1),two=rate(2),far=100*sum(dh[3:])/sum(dc[3:])))
        delta=[100*(by[s,'cover']['acc']-by[s,'check']['acc']) for s in range(101,111)]
        ci=float(t.ppf(.975,9))*stdev(delta)/math.sqrt(10)
        print(p,rows,'P-C',mean(delta),mean(delta)-ci,mean(delta)+ci)
        for r in rows:r.update(diff=mean(delta),lo=mean(delta)-ci,hi=mean(delta)+ci)
        with (root/(p+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['indexed','fit','verify','summary'])
    parser.add_argument('--workers',type=int,default=3)
    arg=parser.parse_args()
    for d in ('weights','metrics'):(root/d).mkdir(exist_ok=True,parents=True)
    if arg.kind!='summary':
        rules=['indexed'] if arg.kind=='indexed' else ['mean','max'] if arg.kind=='fit' else ['indexed','mean','max']
        jobs=[(s,l,p) for s in range(101,111) for l in ('check','cover') for p in rules]
        with ProcessPoolExecutor(arg.workers) as pool:
            for n,out in enumerate(pool.map(replay if arg.kind=='verify' else fit,jobs),1):print(n,out,flush=True)
    summarize()
