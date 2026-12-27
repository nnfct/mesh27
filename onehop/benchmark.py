"""One-thread CPU timings. Standard output is a portable record of raw nanoseconds."""
import json
import platform
from random import Random
import subprocess
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock

import torch
from baseline import setup
from geometry import layout, SEEDS, SITES, OTHER
from baseline import episodes
from evaluate import network
import model
import routing

SIZES = (1,32,224)


def timed(f,*args):
    t = clock()
    ret = f(*args)
    return ret, clock()-t


def series(net, fn, seed, q, records, k):
    start = layout(seed+1000,k)
    (roles, a, _), role_ns = timed(model.prepare,start,'roles')
    (slots, b, _), slot_ns = timed(model.prepare,start,'slots')
    old,new = model.hints(roles),model.hints(slots)
    direct = torch.tensor([1.]+[0.]*31)
    methods = {
        'reference': (model.reference, net, a, old),
        'checkpoint': (model.compiled_checkpoint, net, a, old),
        'torch_shared': (model.shared, seed, a, old),
        'fused_roles': (lambda s,t:model.fused(fn,s,t), seed, a, old),
        'fused_slots': (lambda s,t:model.fused(fn,s,t), seed, b, new),
        'byte_reference': (lambda n,t:model.from_bytes(model.reference(n,t)),net,a,old),
        'byte_roles': (lambda s,t:model.packed(fn,s,t),seed,a,old),
        'byte_slots': (lambda s,t:model.packed(fn,s,t),seed,b,new),
        'exact_slots': (lambda w,t:model.kernel_predictor(fn,t,w), direct, b, new),
    }
    callers = {}
    prep = dict(roles=role_ns,slots=slot_ns)
    for name,(builder,x,tab,_) in methods.items():
        callers[name], prep[name] = timed(builder,x,tab)
    data = {}
    names = list(methods)
    for size in SIZES:
        # Small batches sample nonpadding rows only. Full width is the original rectangular batch.
        gen = torch.Generator().manual_seed(seed*1000+size)
        idx = torch.stack([torch.randperm(16*len(OTHER[i]),generator=gen)[:size]
                           if size<224 else torch.arange(224) for i in SITES])
        take = lambda x: x[torch.arange(26)[:,None],idx].contiguous()
        batch = take(q),take(records)
        encoded = model.pack_inputs(*batch)
        args = {name:(*(encoded if name.startswith('byte') else batch),
                      take(methods[name][-1])) for name in names}
        first, raw, predictions = {}, {name:[] for name in names}, {}
        rng = Random(seed*1000+size)
        rng.shuffle(names)
        packing_ns = []
        for j in range(-1,len(names)):
            # Every path runs once in each ordinal position, with varying predecessors.
            order = names[j:]+names[:j]
            if j >= 0:
                _, dt = timed(model.pack_inputs,*batch)
                packing_ns.append(dt)
            for name in order:
                output,elapsed = timed(callers[name],*args[name])
                if j<0:
                    first[name]=elapsed
                    predictions[name]=output
                else:
                    raw[name].append(elapsed)
                    assert torch.equal(output,predictions[name])
        assert torch.equal(predictions['reference'],predictions['checkpoint'])
        assert torch.equal(predictions['torch_shared'],predictions['fused_roles'])
        for key,other in [('reference','byte_reference'),('fused_roles','byte_roles'),
                          ('fused_slots','byte_slots')]:
            assert torch.equal(predictions[key],predictions[other])
        data[size]=dict(first=first, ns=raw, packing_ns=packing_ns)
    return dict(seed=seed,k=k,prepare=prep,measurements=data)


def pipeline(seed, native, mode):
    # Fresh deployment on three complete layouts. Charge weight loading,
    # episode creation, updating the directory, hint construction and inference.
    if mode=='roles':
        net=network(seed)
    else:
        scores=model.compile_scores(seed)
    output = []
    for k in range(3):
        q,x=(model.byte_episodes if mode=='packed' else episodes)(seed+1000,k)
        labels,tab,_=model.directory(seed+1000,k,'roles' if mode=='roles' else 'slots')
        if mode=='roles':
            predict=model.reference(net,tab)
        elif mode=='slots':
            predict=model.kernel_predictor(native,tab,scores)
        else:
            predict=model.byte_predictor(native,tab,scores)
        y=predict(q,x,model.hints(labels))
        output.append(y)
    return output


def summarize(blocks):
    out = {}
    for size in SIZES:
        d = [b['measurements'][size] for b in blocks]
        out[size]={}
        for name in d[0]['ns']:
            ns = [median(x['ns'][name]) for x in d]
            out[size][name]=dict(median_ns=median(ns),min_ns=min(ns),max_ns=max(ns),
                                  first_ns=median(x['first'][name] for x in d))
    return out


@torch.inference_mode()
def main():
    setup()
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    blocks=[]
    with TemporaryDirectory() as work:
        fn, build = timed(model.compile_native,work)
        _, search = timed(routing.report)
        _, template = timed(model.template,routing.LABELS)
        for seed in SEEDS:
            k = (seed-7101)%3
            net, weights = timed(network,seed)
            q,records = episodes(seed+1000,k)
            row = series(net,fn,seed,q,records,k)
            row['prepare']['reference_load']=weights
            row['pipeline_ns']={}
            from itertools import permutations
            plans=list(permutations(('roles','slots','packed')))
            outputs={}
            for mode in plans[(seed-7101)%len(plans)]:
                predictions, duration = timed(pipeline,seed,fn,mode)
                row['pipeline_ns'][mode] = duration
                assert len(predictions)==3 and all(p.shape==(26,224) for p in predictions)
                outputs[mode]=predictions
            assert all(torch.equal(x,y) for x,y in zip(outputs['slots'],outputs['packed'],strict=True))
            blocks.append(row)
    chip = (subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
            if platform.system()=='Darwin' else platform.machine())
    meta = dict(cpu=chip,system=platform.system(),python=platform.python_version(),
                torch=str(torch.__version__),threads=1,
                compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0])
    print(json.dumps(dict(environment=meta,search_ns=search,compile_ns=build,
                          template_ns=template,preparation_ns={k:median(row['prepare'][k]
                          for row in blocks) for k in blocks[0]['prepare']},
                          summary=summarize(blocks),blocks=blocks),sort_keys=True,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    main()
