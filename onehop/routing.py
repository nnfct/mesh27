"""Exact pre-turn slot directory design for Mesh27's one-turn cube.

No fits, responses or layouts are read. Labels are hints only. Keep the trained
module and its width attached to the original identity. For a layout mapping
slots to IDs, assign LABELS[slot] to layout[slot] BEFORE choosing the turn.

For even and odd label classes E and O, the contribution of that cell is
max_m |G_m intersect (E x O)|. The cells partition all 168 requests and
the action for one cell never constrains another. For fixed even classes
this gives a weight w(O) by summing over E. The odd classes must be one
singleton, one triple and four pairs. Enumerating the first two and solving
the rest by maximum-weight perfect matching is exact. Label names can be
permuted independently on each side within the same type-count profile.

All signed axis permutations conjugate the 13-action menu to itself.
They preserve optimal scores, even when the first maximizing action changes.
Orbit reduction is used for geometry only. This is not an optimality claim
about a trained reader, a different hint protocol, or another objective.

Run python3 -B routing.py --check to repeat the search and compare route.json.
Without --check, print the reconstructed record to standard output.
"""
import argparse
from collections import Counter
from itertools import combinations, permutations, product
from math import comb, factorial
from pathlib import Path
import json

ORIGINAL = 'MVMACCCRRAVRVLSSSRAMRVMSAMC'
LABELS = 'CAAMSAASCRCVSLVVMRRMMSVRMCR'
POINTS = tuple((i % 3 - 1, i // 3 % 3 - 1, i // 9 - 1) for i in range(27))
CORNERS = tuple(i for i,p in enumerate(POINTS) if p.count(0) == 0)
FACES = tuple(i for i,p in enumerate(POINTS) if p.count(0) == 2)
ODD = tuple(i for i,p in enumerate(POINTS) if p.count(0) == 1)
EVEN = CORNERS + FACES
PAIRS = tuple(product(EVEN, ODD))
CODE = Path(__file__).with_name('route.json')
ORDER = 'MSAVRC'


def turn(p, action):
    if action == 0:
        return p
    axis, face = divmod(action-1, 4)
    if p[axis] != (-1 if face < 2 else 1):
        return p
    a,b = (axis+1)%3, (axis+2)%3
    sign = 1 if face%2 == 0 else -1
    q = list(p)
    q[a],q[b] = -sign*p[b],sign*p[a]
    return tuple(q)


def graphs():
    for action in range(13):
        q = [turn(p,action) for p in POINTS]
        yield frozenset((i,j) for i,j in PAIRS if
                        sum(abs(x-y) for x,y in zip(q[i],q[j])) == 1)


def matchings(items):
    if not items:
        yield ()
        return
    for i in range(1,len(items)):
        for tail in matchings(items[1:i]+items[i+1:]):
            yield ((items[0],items[i]),) + tail


def partitions():
    # A,R are pure corner pairs, C,M each add a face, S,V are face pairs.
    for pairs in matchings(CORNERS):
        for left,right in combinations(pairs,2):
            pure = tuple(p for p in pairs if p not in (left,right))
            for u,v in permutations(FACES,2):
                rest = tuple(i for i in FACES if i not in (u,v))
                for faces in matchings(rest):
                    yield pure + (left+(u,),right+(v,)) + faces


def representatives(menus):
    # Every signed axis permutation conjugates the menu to itself (a
    # reflection can exchange the two directions). Independent label swaps
    # within a profile preserve the sum of cell maxima.
    sym = [tuple(POINTS.index(tuple(p[a]*s for a,s in zip(axes,signs)))
                 for p in POINTS) for axes in permutations(range(3))
           for signs in product((-1,1), repeat=3)]
    assert len(set(sym)) == 48
    for g in sym:
        assert {frozenset((g[i],g[j]) for i,j in graph) for graph in menus} == set(menus)
    seen = set()
    for part in partitions():
        if part in seen:
            continue
        before = len(seen)
        for g in sym:
            a,b,c,d,e,f = (tuple(sorted(g[i] for i in block[:2])) +
                            tuple(g[i] for i in block[2:]) for block in part)
            seen.add(tuple(sorted((a,b))+sorted((c,d))+sorted((e,f))))
        yield part, len(seen)-before


def weights(menus):
    # Score a cell (one even class, one odd class) independently of all others.
    odd = [(sum(1 << j for j in js), tuple(ODD[j] for j in js))
           for n in (1,2,3) for js in combinations(range(12),n)]
    groups = list(combinations(CORNERS,2)) + list(combinations(FACES,2))
    groups += [pair+(f,) for pair in combinations(CORNERS,2) for f in FACES]
    rows = {}
    for group in groups:
        counts = {j:tuple(sum((i,j) in m for i in group) for m in menus) for j in ODD}
        row = [0] * 4096
        for mask, slots in odd:
            row[mask] = max(map(sum,zip(*(counts[j] for j in slots))))
        rows[group] = row
    return rows, [mask for mask,_ in odd]


def transitions():
    # Remove one pair containing the least remaining bit, then use the
    # optimal matching of the rest. Any 8-set can remain after C and R.
    for n in (2,4,6,8):
        for bits in combinations([1<<j for j in range(12)], n):
            mask = sum(bits)
            yield mask, tuple((bits[0]+b,mask-bits[0]-b) for b in bits[1:])


def solve(menus):
    rows, masks = weights(menus)
    steps = list(transitions())
    finishes = [(1<<j,m,4095-m-(1<<j)) for j in range(12)
                for m in masks if m.bit_count()==3 and not m & (1<<j)]
    w, dp, take = [0]*4096, [0]*4096, [0]*4096
    best = -1
    total = Counter()
    orbits = Counter()
    for part,size in representatives(menus):
        orbits[size] += 1
        a,b,c,d,e,f = (rows[group] for group in part)
        for m in masks:
            w[m] = a[m]+b[m]+c[m]+d[m]+e[m]+f[m]
        for m, options in steps:
            score = -1
            for pair, rest in options:
                value = w[pair]+dp[rest]
                if value > score:
                    score, take[m] = value, pair
            dp[m] = score
        value,one,three,remaining = max((w[x]+w[y]+dp[z],x,y,z) for x,y,z in finishes)
        total[value] += size
        if value > best:
            best = value
            slots = ['L']*27
            for role, group in zip('ARCMSV',part,strict=True):
                for i in group:
                    slots[i] = role
            codes = [one,three]
            while remaining:
                codes.append(take[remaining])
                remaining ^= take[remaining]
            for role, mask in zip('CRAMSV',codes,strict=True):
                for j,i in enumerate(ODD):
                    if mask & (1<<j):
                        slots[i] = role
            labels = ''.join(slots)
    # The 105 pairings of corners each choose two mixed pairs. Assign
    # distinct faces to those two and match the four remaining faces.
    even = 105 * comb(4,2) * 6 * 5 * 3
    odd = 12 * comb(11,3) * 105
    assert total.total() == even
    assert sum(size*n for size,n in orbits.items()) == even
    assert labels == LABELS and best == max(total)
    return best, {
        'named_directories': even * odd * 2**3 * factorial(4),
        'even_partitions': even,
        'odd_partitions': odd,
        'even_orbits': orbits.total(),
        'orbit_size_counts': dict(sorted(orbits.items())),
        'even_partitions_by_best_score': dict(sorted(total.items())),
        'cell_counts_over_13_actions': len(rows) * len(masks) * len(menus),
        'pair_transitions_per_orbit': sum(len(options) for _,options in steps),
        'singleton_triple_choices_per_orbit': len(finishes),
    }


def schedule(labels, menus):
    """First maximizing action for each (even label, odd label)."""
    counts = [Counter((labels[i],labels[j]) for i,j in edges) for edges in menus]
    return {pair: max(range(13), key=lambda m: counts[m][pair])
            for pair in product(ORDER,repeat=2)}


def report():
    for slots in (CORNERS,FACES,ODD):
        assert Counter(LABELS[i] for i in slots) == Counter(ORIGINAL[i] for i in slots)
    assert len(LABELS) == 27 and LABELS[13] == 'L'
    menus = tuple(graphs())
    assert len(PAIRS) == 168 and len(set(menus)) == 13
    for edges in menus:
        assert len(edges) == 48
        assert Counter(i for edge in edges for i in edge) == {
            i: 3 if i in CORNERS else 4 for i in EVEN+ODD}
    union = len(set().union(*menus))
    assert union == 120
    best, stats = solve(menus)
    actions = schedule(LABELS, menus)
    baseline = schedule(ORIGINAL, menus)
    hits = sum((i,j) in menus[actions[LABELS[i],LABELS[j]]] for i,j in PAIRS)
    before = sum((i,j) in menus[baseline[ORIGINAL[i],ORIGINAL[j]]] for i,j in PAIRS)
    assert hits == best
    return {
        'objective': 'Maximize connected opposite-parity pairs under uniform demand.',
        'constraint': 'Fixed pre-turn slot hints. Preserve counts by corner, face and midpoint.',
        'labels': LABELS,
        'pairs': len(PAIRS),
        'fixed_action_contacts': len(menus[0]),
        'original_at_identity_layout_contacts': before,
        'optimal_slot_contacts': hits,
        'identified_endpoints_upper_bound': union,
        'perfect_reader_accuracy_pct': round(50 + 50 * hits / len(PAIRS), 8),
        'action_index': 'Even row, odd column. Hold first, then x y z, low then high, + then -.',
        'row_and_column_order': ORDER,
        'actions': [[actions[a,b] for b in ORDER] for a in ORDER],
        'construction': stats,
    }


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for geometry checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='compare the full reconstruction with route.json')
    args = parser.parse_args()
    result = report()
    text = json.dumps(result,indent=2) + '\n'
    if args.check:
        assert CODE.read_text() == text, 'Directory or construction record differs'
        print(f"Verified optimal slot hints: {result['optimal_slot_contacts']} of {result['pairs']} pairs.")
    else:
        print(text,end='')
