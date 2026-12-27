"""Replay the original study and evaluate every architecture on new inputs."""
from hashlib import sha256
import json
import tempfile
from pathlib import Path
from base64 import b64encode
import numpy as np
import torch
from baseline import build, fingerprint, setup
from baseline import episodes
from geometry import SITES, OTHER, SEEDS
from geometry import graphs_for, reached
import model
import routing

HERE = Path(__file__).resolve().parent
REFERENCES = json.loads((HERE/'references.json').read_text())
MODES = ('roles', 'fixed', 'slots')


def network(seed):
    net = build(seed).eval()
    state = torch.load(HERE/f'weights/{seed}.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(state)
    meta = REFERENCES[str(seed)]
    assert fingerprint(net) == meta['final']
    assert sum(p.numel() for p in net.parameters()) == 268212
    return net


def valid(x):
    return torch.cat([x[i,:len(OTHER[site])*16] for i,site in enumerate(SITES)])


def digest(y):
    return sha256(y.byte().numpy().tobytes()).hexdigest()


def pack(y):
    return b64encode(np.packbits(y.numpy()).tobytes()).decode('ascii')


def score(y, seen):
    paired = y.reshape(-1,2)
    assert torch.equal(paired[~seen[::2],0], paired[~seen[::2],1])
    correct = paired == torch.arange(2)
    errors = int((~correct.flatten() & seen).sum())
    hits = int(correct.sum())
    assert hits == (len(y)+int(seen.sum()))//2 - errors
    return hits


def experiment(seed, sample, k, net, native, compiled, neural):
    q, records = episodes(sample, k)
    keys, values = model.pack_inputs(q,records)
    q_codes, r_codes = model.byte_episodes(sample,k)
    assert torch.equal(q_codes,keys) and torch.equal(r_codes,values)
    def unchanged(x,y,_):
        assert torch.equal(x,q) and torch.equal(y,records)
    model.from_bytes(unchanged)(keys, values,None)
    archive = REFERENCES[str(seed)]['runs'][k]
    cube, ref = graphs_for(sample, k)
    inputs = sha256(records.numpy().tobytes()+q.numpy().tobytes()).hexdigest()
    if seed == sample:
        assert inputs == archive['data'], (seed, sample, k, inputs, archive['data'])
    row = dict(seed=seed, sample=sample, start=k, inputs=inputs)
    for mode in MODES:
        labels, table, choices = model.directory(sample,k,mode)
        control, checks = model.make_routes(cube, labels)
        assert choices == checks and torch.equal(table, control)
        code = model.hints(labels)
        ids = model.select(table,code)
        actions = [choices[c] for c in valid(code)[::16].tolist()]
        if mode == 'roles':
            assert actions == ref
        elif mode == 'slots':
            assert choices == [v for sub in json.loads(routing.CODE.read_text())['actions'] for v in sub]
        seen = torch.tensor(reached(cube, actions)).repeat_interleave(16)
        local = model.inbox(records, ids)
        match = (local[:,:,:5] == q.reshape(-1,1,8)[:,:,:5]).all(-1)
        assert torch.all(match.sum(-1) <= 1)
        assert torch.equal(valid(match.any(-1).view(code.shape)), seen)
        exact = valid((match & (local[:,:,5]>0)).any(-1).view(code.shape))
        # The reference runs the full archived module, without padding input tokens.
        base = valid(model.reference(net,table)(q,records,code))
        frozen = valid(compiled(q,records,ids))
        assert torch.equal(base,frozen), (seed, sample, k, mode, int((base!=frozen).sum()))
        if sample==seed and mode=='roles':
            assert digest(base)==archive['pred'], (seed, sample, k, digest(base), archive['pred'])
        shared = valid(neural(q.reshape(-1,8),local).view(code.shape))
        fused = valid(model.fused(native,seed,table)(q,records,code))
        packed = valid(model.packed(native,seed,table)(keys,values,code))
        assert torch.equal(fused,packed), 'wire format changed predictions'
        assert torch.equal(shared[seen], exact[seen]) and torch.equal(fused[seen],exact[seen])
        for y in (shared,fused,exact):
            assert score(y,seen)==(5376+int(seen.sum()))//2
        hard = model.kernel_predictor(native,table,torch.tensor([1.]+[0.]*31))
        assert torch.equal(valid(hard(q,records,code)),exact)
        row[mode] = dict(base_bits=pack(base), shared_bits=pack(shared), visible=int(seen.sum()), original=score(base,seen),
                         shared=score(shared,seen), frozen_digest=digest(base),
                         shared_digest=digest(shared), fused_digest=digest(fused),
                         changed_hidden=int(((shared!=base)&~seen).sum()),
                         rounding_changes=int((fused!=shared).sum()))
    return row


def aggregate(rows):
    output = {}
    for name in MODES:
        block = [r[name] for r in rows]
        output[name] = {k:sum(d[k] for d in block) for k in
                        ('visible','original','shared','changed_hidden','rounding_changes')}
    return output


@torch.inference_mode()
def main():
    setup()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        native = model.compile_native(folder)
        for seed in SEEDS:
            net = network(seed)
            compiled = model.checkpoint.compile_model(net)
            neural = model.reader.load(seed)
            for sample in (seed,seed+1000):
                for k in range(3):
                    rows.append(experiment(seed,sample,k,net,native,compiled,neural))
    assert len({r['inputs'] for r in rows})==72
    result = dict(original=aggregate([r for r in rows if r['sample']==r['seed']]),
                  fresh=aggregate([r for r in rows if r['sample']!=r['seed']]), blocks=rows)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    main()
