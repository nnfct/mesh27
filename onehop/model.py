"""CPU one-exchange model and frozen reference."""
import ctypes
from math import exp
from pathlib import Path
from functools import lru_cache
import subprocess

import torch

from geometry import DEG, OTHER, ROLES, SITES, STAGES, layout, orient, stream, REPS
from geometry import neighbors
from geometry import links, turn
from baseline import evaluation_order
import checkpoint
import reader
import routing

HERE = Path(__file__).resolve().parent
COMPACT = {i: k for k, i in enumerate(SITES)}
ROWS = torch.arange(26)[:, None, None]


def make_routes(cube, labels):
    """Prepare once per initial layout. No requested address, key or value is used."""
    from collections import Counter
    counts = [Counter((labels[i], labels[j]) for i, j in g) for g in cube]
    choices = [max(range(13), key=lambda m: counts[m][pair]) for pair in STAGES]
    inbox = []
    for site in SITES:
        ids = [[COMPACT[v] for v in neighbors(graph, site)] + [26]*(4-DEG[site])
               for graph in cube]
        inbox.append([ids[m] for m in choices])
    return torch.tensor(inbox, dtype=torch.uint8), choices


@lru_cache(maxsize=2)
def template(labels):
    return make_routes(tuple(routing.graphs()),labels)


def map_slots(start, labels=routing.LABELS):
    """Relabel the universal 26x36x4 template instead of solving each layout."""
    table, actions = template(labels)
    mapping = torch.tensor([COMPACT[start[i]] for i in SITES]+[26], dtype=torch.uint8)
    inverse = [start.index(i) for i in range(27)]
    order = torch.tensor([COMPACT[inverse[i]] for i in SITES])
    ids = mapping[table.long()].index_select(0,order)
    return ''.join(labels[i] for i in inverse), ids.sort(dim=2).values, actions


def prepare(start, mode):
    if mode == "roles":
        cube = [frozenset(orient(i,j) for i,j in links(turn(start,m))) for m in range(13)]
        return ROLES, *make_routes(cube,ROLES)
    if mode in ("fixed", "slots"):
        return map_slots(start, routing.LABELS if mode == "slots" else ROLES)
    raise ValueError(mode)


def directory(seed,k,mode):
    return prepare(layout(seed,k),mode)


def hints(labels):
    """Test harness only. Simulate the two supplied labels on the archived request order."""
    codes = {pair: i for i, pair in enumerate(STAGES)}
    out = []
    for site in SITES:
        partners = OTHER[site]
        row = [codes[tuple(labels[v] for v in orient(site,j))] for j in partners]
        out.append(row + [row[0]] * (14-len(row)))
    return torch.tensor(out, dtype=torch.uint8).repeat_interleave(16, dim=1)


def select(table, code):
    return torch.gather(table, 1, code.long().unsqueeze(-1).expand(-1,-1,4)).long()


def reference(net, table):
    """Archived encoder and readout, with a prebuilt policy shared by all arms."""
    def run(q, records, code):
        ids = select(table, code)
        messages = net.messages(records)
        boxes = []
        rows = torch.arange(q.shape[1])[:, None]
        for i, site in enumerate(SITES):
            boxes.append(messages[i, rows, ids[i, :, :DEG[site]]])
        return net(q, boxes).argmax(-1).byte()
    return run


def compiled_checkpoint(net, table):
    f = checkpoint.compile_model(net)
    return lambda q, records, code: f(q, records, select(table, code)).byte()


def inbox(records, ids):
    empty = ids == 26
    rows = torch.arange(records.shape[1])[None, :, None]
    local = records[ROWS, rows, torch.where(empty, ids[..., :1], ids)]
    return local.masked_fill_(empty.unsqueeze(-1), 0).reshape(-1,4,8)


def shared(seed, table):
    f = reader.load(seed)
    def run(q, records, code):
        local = inbox(records, select(table, code))
        return f(q.reshape(-1,8), local).view(q.shape[:2]).byte()
    return run


def compile_native(folder):
    path = Path(folder).resolve()/'mesh_reader.so'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',
                    str(HERE/'fused.cpp'),'-o',str(path)],check=True)
    library = ctypes.CDLL(str(path))
    for fn in (library.predict,library.packed):
        fn.argtypes = [ctypes.c_void_p]*6+[ctypes.c_size_t]
        fn.restype = ctypes.c_int
    return library


def compile_scores(seed):
    """Use the sign of the unnormalized attention numerator. No cached answers."""
    weights = reader.weights(seed)
    reader.certificate(weights)
    # With signed bits, the common exp(sum(w)) cancels. The softmax denominator
    # and positive readout scale cannot change the sign.
    kernel = torch.tensor([exp(-2*sum(w for i,w in enumerate(weights[:5]) if mask & (1<<i)))
                           for mask in range(32)], dtype=torch.float32)
    return kernel


def fused(fn,seed,table):
    return kernel_predictor(fn,table,compile_scores(seed))


def kernel_predictor(fn,table,kernel):
    if kernel.shape != (32,) or kernel.dtype != torch.float32 or kernel.device.type!="cpu" or not kernel.is_contiguous():
        raise ValueError("invalid kernel")
    if table.shape != (26,36,4) or table.dtype != torch.uint8 or table.device.type!='cpu':
        raise ValueError("invalid route table")
    routes = table.contiguous()
    def run(q, records, code):
        batch = q.shape[1]
        if (q.shape != (26,batch,8) or records.shape != (26,batch,26,8)
                or code.shape != (26,batch) or code.dtype != torch.uint8
                or q.dtype != torch.float32 or records.dtype != torch.float32
                or any(x.device.type!='cpu' or not x.is_contiguous() for x in (q, records, code))):
            raise ValueError('expected contiguous CPU sign vectors and byte hints')
        y = torch.empty_like(code)
        if fn.predict(q.data_ptr(), records.data_ptr(), code.data_ptr(), routes.data_ptr(),
              kernel.data_ptr(), y.data_ptr(), batch):
            raise ValueError('hint or neighbor out of range')
        return y
    return run


def pack_inputs(q,records):
    """Convert the signed inputs into natural six-bit record codes."""
    powers = torch.tensor([1.,2.,4.,8.,16.,32.])
    return (((q[..., :5] @ powers[:5] + 31)*0.5).byte(),
            ((records[..., :6] @ powers + 63)*0.5).byte())


def from_bytes(predict):
    """Fast table expansion for any reader taking the original signed inputs."""
    queries, alphabet = checkpoint._alphabet()
    def run(q, records, code):
        query = queries.index_select(0,q.flatten().long()).view(*q.shape,8)
        values = alphabet.index_select(0,records.flatten().long()).view(*records.shape,8)
        return predict(query,values,code)
    return run


def packed(fn,seed,table):
    return byte_predictor(fn,table,compile_scores(seed))


def byte_predictor(fn,table,strength):
    if strength.shape != (32,) or strength.dtype!=torch.float32 or strength.device.type!='cpu':
        raise ValueError('invalid attention scores')
    scores = torch.cat((-strength,strength))
    if table.shape != (26,36,4) or table.dtype != torch.uint8 or table.device.type!='cpu':
        raise ValueError("invalid route table")
    routes = table.contiguous().clone()
    native = fn.packed
    def run(q,records,code):
        if (q.ndim!=2 or q.shape[0]!=26 or records.shape!=(*q.shape,26)
                or code.shape!=q.shape or any(x.device.type!='cpu' or x.dtype!=torch.uint8
                or not x.is_contiguous() for x in (q,records,code))):
            raise ValueError('expected contiguous CPU byte inputs')
        y = torch.empty_like(code)
        if native(q.data_ptr(), records.data_ptr(), code.data_ptr(), routes.data_ptr(),
                  scores.data_ptr(), y.data_ptr(), q.shape[1]):
            raise ValueError('invalid byte key, record, hint or neighbor')
        return y
    return run


def byte_episodes(seed,k):
    """Archive-compatible input generator. Emit compact records at their source."""
    g = torch.Generator().manual_seed(stream('records',seed,k))
    n = max(map(len,OTHER.values()))*REPS
    keys = evaluation_order(torch.rand(26,n,32,generator=g),seed,k).byte()
    signs = torch.randint(2,(26,n,26),generator=g).byte()
    targets,partners = [],[]
    for site in SITES:
        eligible = [COMPACT[j] for j in OTHER[site]]
        targets.append(eligible+[eligible[0]]*(n//REPS-len(eligible)))
        partners.append(next(COMPACT[j] for j in SITES if site!=j and (j+site)%2==0))
    dest = torch.tensor(targets).repeat_interleave(REPS,dim=1)
    alt = torch.tensor(partners)[:,None]
    i = torch.arange(26)[:,None]
    j = torch.arange(n)
    query = keys[i,j,dest]
    records = (keys | (signs<<5)).repeat_interleave(2,dim=1)
    records[i,2*j,dest] = query
    records[i,2*j+1,dest] = query | 32
    records[i,2*j,alt] = keys[i,j,alt] | 32
    records[i,2*j+1,alt] = keys[i,j,alt]
    # Same invariants as baseline.episodes. No evaluation labels are used by the reader.
    assert keys.sort(dim=-1).values.diff(dim=-1).gt(0).all()
    assert torch.equal((records[:,::2]>>5).sum(-1),(records[:,1::2]>>5).sum(-1))
    assert (records[:,::2]!=records[:,1::2]).sum(-1).eq(2).all()
    return query.repeat_interleave(2,dim=1),records
