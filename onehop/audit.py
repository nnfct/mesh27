"""Read-only replay of saved predictions and timing summaries. Standard library only."""
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from itertools import product
from collections import Counter
from random import Random

import geometry
import reader
import routing

HERE = Path(__file__).resolve().parent
# Independently track coordinates by ID, instead of the slot-to-ID permutation.
POINTS = tuple((i % 3 - 1, i // 3 % 3 - 1, i // 9 - 1) for i in range(27))
SITES = tuple(i for i in range(27) if i != 13)
EVEN, ODD = (tuple(i for i in SITES if i % 2 == side) for side in (0, 1))
PAIRS = list(product(EVEN, ODD))
DIRECTIONS = [(i, j) for i in SITES for j in SITES if (i+j) % 2]
DEGREES = Counter({i: 4 if 0 in POINTS[i] else 3 for i in SITES})


def turn(point, move):
    if move == 0:
        return point
    axis, r = divmod(move - 1, 4)
    if point[axis] != (-1 if r < 2 else 1):
        return point
    sign = 1 if r % 2 == 0 else -1
    x, y, z = point
    return ((x, -sign*z, sign*y), (sign*z, y, -sign*x), (-sign*y, sign*x, z))[axis]


def menu(seed, k):
    """Track positions by permanent ID. Only layout randomness is regenerated."""
    rng = Random(20_000_000 + 1000*seed + k)
    p = POINTS
    for _ in range(24):
        move = rng.randrange(1, 13)
        p = [turn(x, move) for x in p]
    graphs = []
    for move in range(13):
        q = [turn(x, move) for x in p]
        g = frozenset((i, j) for i, j in PAIRS if
                      sum(abs(a-b) for a, b in zip(q[i], q[j])) == 1)
        assert len(g) == 48 and Counter(v for edge in g for v in edge) == DEGREES
        graphs.append(g)
    assert len(set(graphs)) == 13 and len(set().union(*graphs)) == 120
    binary_ceiling(p, graphs)
    return graphs


def binary_ceiling(positions, graphs):
    """Additional analytic check. Arbitrary site bits, independent of role and records."""
    assert max(len(a | b) for a, b in product(graphs, repeat=2)) == 64
    # Alternate under quarter turns on both the corner and midpoint cycles.
    # The top ring inverts the middle ring. The bottom ring copies it.
    bits = {}
    for i in SITES:
        x, y, z = positions[i]
        color = (x*y > 0) if x*y else (x == 0)
        bits[i] = color ^ (z == 1)
    table = schedule(graphs, bits)
    assert sum((i, j) in graphs[table[bits[i], bits[j]]] for i, j in PAIRS) == 64


def schedule(graphs, labels):
    counts = [Counter((labels[i], labels[j]) for i, j in g) for g in graphs]
    stages = {(labels[i], labels[j]) for i, j in PAIRS}
    return {s: max(range(13), key=lambda m: counts[m][s]) for s in stages}


def read(name):
    return json.loads((HERE/name).read_text())


def unpack(bits, expected_hash):
    values = bytes((byte >> k) & 1 for byte in b64decode(bits,validate=True) for k in range(7,-1,-1))
    assert len(values) == 5376 and sha256(values).hexdigest()==expected_hash
    return values


def check_record(row, name, graphs, labels):
    info = row[name]
    a = unpack(info['base_bits'],info['frozen_digest'])
    b = unpack(info['shared_bits'],info['shared_digest'])
    assert info['rounding_changes']==0 and info['shared_digest']==info['fused_digest']
    table = schedule(graphs, labels)
    visible = changed = 0
    for j, pair in enumerate(DIRECTIONS):
        i,k = geometry.orient(*pair)
        action = table[labels[i],labels[k]]
        left, right = a[16*j:16*j+16], b[16*j:16*j+16]
        if (i,k) in graphs[action]:
            visible += 16
            assert right == bytes([0,1])*8
        else:
            for values in (left,right):
                assert values[::2]==values[1::2]
            changed += sum(x!=y for x,y in zip(left,right))
    assert changed==info['changed_hidden'] and visible==info['visible']
    for key,values in [('original',a),('shared',b)]:
        assert info[key]==sum(bit==pos%2 for pos,bit in enumerate(values))
    assert info['shared']==(5376+visible)//2
    if name!='roles':
        assert visible == 32*(93 if name=='slots' else 79)


def panel():
    report = read('evaluation.json')
    rows = report['blocks']
    assert [(r['seed'],r['sample'],r['start']) for r in rows]==[
        (s,t,k) for s in geometry.SEEDS for t in (s,s+1000) for k in range(3)]
    assert len({row['inputs'] for row in rows})==72
    assert geometry.ROLES == routing.ORIGINAL
    references = read('references.json')
    for row in rows:
        seed,k = row['sample'],row['start']
        if seed==row['seed']:
            original = references[str(seed)]['runs'][k]
            assert original['data']==row['inputs']
            assert original['pred']==row['roles']['frozen_digest']
        graphs = menu(seed,k)
        # Reconstruct the initial slot occupied by each permanent ID.
        positions = POINTS
        rng = Random(20_000_000+1000*seed+k)
        for _ in range(24):
            move = rng.randrange(1,13)
            positions = [turn(x,move) for x in positions]
        check_record(row,'roles',graphs,geometry.ROLES)
        for name,template in [('slots',routing.LABELS),('fixed',routing.ORIGINAL)]:
            labels = ''.join(template[POINTS.index(x)] for x in positions)
            check_record(row,name,graphs,labels)
    for name in ('roles','fixed','slots'):
        for split in ('original','fresh'):
            group = [r[name] for r in rows if (r['seed']==r['sample'])==(split=='original')]
            keys = ('visible','original','shared','changed_hidden','rounding_changes')
            assert report[split][name]=={key:sum(v[key] for v in group) for key in keys}
    assert report['original']['roles']['original']==141435
    fresh = report['fresh']
    assert (fresh['roles']['original'],fresh['roles']['shared'])==(141419,141792)
    assert (fresh['slots']['original'],fresh['slots']['shared'])==(149893,150336)
    assert fresh['roles']['changed_hidden']==11440
    assert (HERE/'demo.html').read_text().count("const labels='"+routing.LABELS+"';")==1
    assert set(HERE.glob('weights/*.pt')) == {HERE/f'weights/{seed}.pt' for seed in geometry.SEEDS}
    for mode in ('roles','slots'):
        print(f"{mode:6}   {fresh[mode]['original']:6} original  {fresh[mode]['shared']:6} shared  / 193536 fresh")



def timings():
    report = read('timings.json')
    blocks = report['blocks']
    assert [b['seed'] for b in blocks]==list(geometry.SEEDS)
    assert report['environment']['threads']==1
    for key,t in report['preparation_ns'].items():
        assert t==median(b['prepare'][key] for b in blocks)>0
    methods={'reference','checkpoint','torch_shared','fused_roles','fused_slots','exact_slots',
             'byte_reference','byte_roles','byte_slots'}
    for key in ('compile_ns','search_ns','template_ns'):
        assert report[key] > 0
    for block in blocks:
        assert block['k']==(block['seed']-7101)%3
        assert set(block['pipeline_ns'])=={'roles','slots','packed'}
        assert min(block['pipeline_ns'].values())>0
    for size in ('1','32','224'):
        assert set(report['summary'][size])==methods
        data=[b['measurements'][size] for b in blocks]
        for record in data:
            assert len(record['packing_ns'])==len(methods) and min(record['packing_ns'])>0
            assert set(record['first'])==set(record['ns'])==methods and min(record['first'].values())>0
        for name in methods:
            assert all(len(r['ns'][name])==len(methods) and min(r['ns'][name])>0 for r in data)
            medians=[median(r['ns'][name]) for r in data]
            assert report['summary'][size][name]==dict(median_ns=median(medians), min_ns=min(medians),
                max_ns=max(medians),first_ns=median(r['first'][name] for r in data))


    pipeline={k:sum(b['pipeline_ns'][k] for b in blocks)/1e6 for k in ('roles','slots','packed')}
    print('Stored pipeline totals (ms)', {k:round(v,2) for k,v in pipeline.items()})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    assert reader.signature() == reader.RECIPE['train_signature']
    panel()
    timings()
    print('PASS  72 layouts, 3 directories, signed and byte reader records, timing summaries')
