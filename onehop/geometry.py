"""Geometry of the rotating Mesh27 prototype. No dependencies or training."""
from collections import Counter
from itertools import combinations, product
from random import Random

# Fixed identities in initial slot order. The leader L is always at slot 13.
ROLES = 'MVMACCCRRAVRVLSSSRAMRVMSAMC'
START = tuple(range(27))
MOVES = tuple(range(13))


def _xyz(i):
    return i % 3, i // 3 % 3, i // 9


def _order(move):
    """Source ID for each destination. Right-hand turns around positive axes."""
    if not move:
        return START
    a = (move - 1) // 4
    b, c = (a + 1) % 3, (a + 2) % 3
    face = (move - 1) & 2
    order = list(START)
    for i in START:
        p = list(_xyz(i))
        if p[a] == face:
            u, v = p[b], p[c]
            p[b], p[c] = (2-v, u) if move % 2 else (v, 2-u)
            order[p[0] + 3*p[1] + 9*p[2]] = i
    return tuple(order)


ORDERS = tuple(_order(m) for m in MOVES)
EDGES = tuple((i, j) for i, j in combinations(START, 2) if 13 not in (i, j)
              and sum(abs(a-b) for a, b in zip(_xyz(i), _xyz(j))) == 1)


def turn(layout, move):
    if move not in MOVES or tuple(sorted(layout)) != START or layout[13] != 13:
        raise ValueError('Expected a centered permutation and a move from 0 to 12.')
    return tuple(layout[i] for i in ORDERS[move])


def links(layout):
    """Return each undirected specialist pair once, indexed by identity."""
    return tuple((min(layout[i], layout[j]), max(layout[i], layout[j])) for i, j in EDGES)


SEEDS = tuple(range(7101,7113))
NSTART = 3
REPS = 8
STEPS = 480
BATCH = 32
SITES = tuple(i for i in START if i != 13)
OTHER = {i: tuple(j for j in SITES if (i+j)%2) for i in SITES}
DEG = {i:sum(i in e for e in links(START)) for i in SITES}
STAGES = tuple(product('MSAVRC',repeat=2))
DIRECTIONS = [(i,j) for i in SITES for j in OTHER[i]]
UNDIRECTED = [(i,j) for i,j in DIRECTIONS if i%2==0]


def stream(domain, seed, index=0):
    domains = ('fit','layout','records','rewire','audit')
    assert 0 <= index < 1000 and 0 <= seed < 10000
    return 10**7 * (1+domains.index(domain)) + seed * 1000 + index


def layout(seed, k):
    r = Random(stream('layout',seed,k))
    a = START
    for _ in range(24):
        a = turn(a,r.randrange(1,13))
    return a


def orient(i,j):
    return (i,j) if i%2==0 else (j,i)


def stage(i,j):
    a,b=orient(i,j)
    return ROLES[a],ROLES[b]


def schedule(graphs):
    counts=[Counter(stage(*p) for p in g) for g in graphs]
    move={t:max(range(13), key=lambda m: counts[m][t]) for t in STAGES}
    return [move[stage(i,j)] for i,j in DIRECTIONS], [move[t] for t in STAGES]


def reached(graphs, actions):
    return [orient(i,j) in graphs[m] for (i,j),m in zip(DIRECTIONS,actions,strict=True)]


def graphs_for(seed,k):
    init=layout(seed,k)
    cube=tuple(frozenset(orient(i,j) for i,j in links(turn(init,m))) for m in range(13))
    assert len(set(cube)) == 13 and len(set().union(*cube)) == 120
    for g in cube:
        assert len(g) == 48 and g.issubset(UNDIRECTED)
        assert dict(Counter(v for pair in g for v in pair)) == DEG
    policy, _ = schedule(cube)
    return cube, policy


def neighbors(g,i):
    return sorted((j if i==a else a) for a,j in g if i==a or i==j)
