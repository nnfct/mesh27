import argparse, math, json, time, os
from pathlib import Path
import torch
from torch.nn import functional as F
from mesh import Array,episode,distances,route,U,K,V

def trial(seed,layout,policy,T,steps,batch,dim,eval_n,folder,lr=0.003):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(10000+seed)
    if folder=="untied":
        from untied import Untied
        model=Untied(d=dim)
    else:
        model=Array(d=dim)
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,foreach=True)
    d=distances(layout)
    masks=route(d,T,policy)
    start=time.time()
    trace=[]
    for n in range(1,steps+1):
        x,y,s=episode(batch,gen)
        output=model(x,masks,policy)
        loss=F.cross_entropy(output.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.param_groups[0]['lr']=lr*min(1.,n/40.)*(.15+.85*(1+math.cos(math.pi*n/steps))/2)
        opt.step()
        if n%100==0 or n==steps:
            rec=(n,round(float(loss.detach()),5),round((output.argmax(-1)==y).float().mean().item(),5))
            trace.append(rec)
            if folder=='pilot': print(layout,policy,T,seed,*rec,round(time.time()-start,2),flush=True)
    elapsed=time.time()-start
    res=dict(seed=seed,layout=layout,policy=policy,rounds=T,steps=steps,batch=batch,dim=dim,eval_n=eval_n,lr=lr,
             nparam=nparam,train_time=elapsed,train_curve=trace,torch=str(torch.__version__))
    res["test_seed"]=900000+seed
    res.update(evaluate(model,d,T,policy,eval_n=eval_n,test_seed=res["test_seed"]))
    print(layout,policy,T,seed,"accuracy",round(res['acc'],5),"by hop",res['hits'][:5],res['total'][:5],"seconds",round(elapsed,2),flush=True)
    if folder!='pilot':
        tag=f'{layout}_{policy}_{T}_{seed}'
        for root,ext in [('models','pt'),('results','json')]:
            path=Path(root)/folder/(tag+'.'+ext)
            path.parent.mkdir(exist_ok=True,parents=True)
            tmp=path.with_suffix('.tmp')
            if ext=='pt': torch.save(model.state_dict(),tmp)
            else: tmp.write_text(json.dumps(res,indent=2))
            os.replace(tmp,path)
    return res
@torch.no_grad()
def evaluate(model,d,T,policy,eval_n=2048,test_seed=800001,edit=None,custom_masks=None):
    model.eval()
    gen=torch.Generator().manual_seed(test_seed)
    masks=route(d,T,policy) if custom_masks is None else custom_masks
    total=torch.zeros(27,dtype=torch.long)
    hits=total.clone()
    total_ce=0.
    per_episode=[]
    for start in range(0,eval_n,64):
        x,y,s=episode(min(64,eval_n-start),gen)
        if edit: x=edit(x)
        output=model(x,masks,policy)
        correct=output.argmax(-1)==y
        total_ce+=F.cross_entropy(output.flatten(0,1),y.flatten(),reduction='sum').item()
        ds=d[torch.arange(U),s+U]
        total+=torch.bincount(ds.flatten(),minlength=27)
        hits+=torch.bincount(ds[correct],minlength=27)
        per_episode.extend(correct.float().mean(-1).tolist())
    count=total.sum().item()
    acc=hits.sum().item()/count
    reach=int((d[:U,U:]<=T).sum())
    if policy in ("cached","stream","greedy","broadcast"):
        reach=int((masks[0] | masks[1])[:U,U:].sum())
    return dict(acc=acc,ce=total_ce/count,episode_se=torch.tensor(per_episode).std().item()/math.sqrt(eval_n),
                reach=reach,ceiling=1/V+(1-1/V)*reach/(U*K),hits=hits.tolist(),total=total.tolist())
if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('layout');p.add_argument('policy');p.add_argument('T',type=int)
    for key,default in dict(seed=7,steps=900,batch=32,dim=32,eval_n=2048,folder='pilot',lr=.003).items():
        p.add_argument('--'+key,default=default,type=type(default))
    trial(**vars(p.parse_args()))
