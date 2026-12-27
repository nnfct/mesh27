"""Shared diagonal attention for the signed-key task.

From onehop/ run "python3 -B reader.py" to check the saved certificate.
With the CPU PyTorch runtime, --train
emits the full training record and --stress replays the float32 stress cases.
The supplied feature layout separates aligned key bits, value and record flag.
The model never sees site IDs, access status, layouts or testing contexts.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

SAVED = Path(__file__).with_name("training.json")
SEEDS = range(7101, 7113)


def signature():
    h = sha256()
    for name in ("geometry.py", "baseline.py"):
        h.update(name.encode() + bytes(1) + SAVED.with_name(name).read_bytes())
    return h.hexdigest()



RECIPE = dict(steps=2, examples_per_step=832, learning_rate=16,
              initial=[0., 0., 0., 0., 0., 1.], optimizer="SGD",
              loss="mean binary cross entropy with logits",
              train_signature="04194482efab2f0c3b069edc89184b04533d2f390c4753b1724d25696d78a91e")


def logits(weights, query, inbox):
    """Five diagonal coefficients shared by all addresses, plus one output scale."""
    import torch
    q = query[:, :5] * weights[:5]
    scores = torch.bmm(inbox[:, :, :5], q.unsqueeze(2)).squeeze(2)
    scores = scores.masked_fill(inbox[:, :, 6] == 0, -torch.inf)
    return weights[5] * (scores.softmax(1) * inbox[:, :, 5]).sum(1)


def weights(seed):
    """Return five shared diagonal coefficients followed by the output scale."""
    if seed not in SEEDS:
        raise ValueError(seed)
    row = json.loads(SAVED.read_text())["runs"][seed - SEEDS.start]
    if row["seed"] != seed:
        raise ValueError("seed order")
    return row["weights"]


def load(seed):
    """CPU float32 query [N,8] and local records [N,4,8] -> binary labels [N]."""
    import torch
    w = torch.tensor(weights(seed), dtype=torch.float32)

    @torch.inference_mode()
    def predict(q, inbox):
        return logits(w, q, inbox) > 0

    return predict


def certificate(w):
    """Real arithmetic for the stored weights, independent of torch and test data."""
    if len(w) != 6 or not all(math.isfinite(x) for x in w) or w[5] <= 0:
        raise ValueError("invalid weights or value polarity")
    keys = [tuple(2 * ((k >> j) & 1) - 1 for j in range(5)) for k in range(32)]

    def score(q, k):
        return math.fsum(a * b * c for a, b, c in zip(q, k, w[:5], strict=True))

    gap = min(score(q, q) - score(q, k) for q in keys for k in keys if q != k)
    # For unique keys the three competing softmax terms sum to at most
    # 3 exp(-gap) times the target term. All may carry the opposite value.
    if gap <= math.log(3):
        raise ValueError("no strict majority guarantee")
    return dict(min_gap=gap, target_mass_floor=1 / (1 + 3 * math.exp(-gap)))


def stress(w):
    """Numerical probes only. For each key, put the heaviest rivals against it."""
    import torch
    from baseline import encode
    # With positive weights, select the actual nearest distinct keys, including
    # possible multi-bit neighbors, and exercise each legal target position.
    changes = sorted(range(1, 32), key=lambda mask: sum(
        w[j] for j in range(5) if mask & (1 << j)))
    cases = [(key, degree, slot, sign) for key in range(32) for degree in (3, 4)
             for slot in range(degree) for sign in (0, 1)]
    q = encode(torch.tensor([c[0] for c in cases]))
    inbox = torch.zeros(len(cases), 4, 8)
    for i, (key, degree, slot, sign) in enumerate(cases):
        neighbors = [key ^ mask for mask in changes[:degree-1]]
        neighbors.insert(slot, key)
        values = torch.full((degree,), 1 - sign)
        values[slot] = sign
        inbox[i, :degree] = encode(torch.tensor(neighbors), values)
    y = torch.tensor([c[3] for c in cases])
    z = logits(torch.tensor(w, dtype=torch.float32), q, inbox)
    signed = (z * (2 * y - 1)).min().item()
    if not math.isfinite(signed) or signed <= 0:
        raise ValueError("float32 stress failure")
    return dict(cases=len(cases), min_signed_logit=signed)


def train(seed):
    import torch
    from baseline import training_data
    w = torch.tensor(RECIPE["initial"], dtype=torch.float32, requires_grad=True)
    trace = []
    for step in range(RECIPE["steps"]):
        q, records, indices, target = training_data(seed, step)
        rows = torch.arange(records.size(0))[:, None]
        inbox = torch.stack([torch.nn.functional.pad(records[rows, idx],
                            (0, 0, 0, 4 - idx.size(1))) for idx in indices])
        y = target.flatten()
        z = logits(w, q.reshape(-1, 8), inbox.reshape(-1, 4, 8))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y.float())
        grad, = torch.autograd.grad(loss, w)
        trace.append(dict(loss=loss.item(), correct=int(((z > 0) == y).sum()),
                          examples=y.numel(), gradient=grad.tolist()))
        with torch.no_grad():
            w.sub_(grad * RECIPE["learning_rate"])
    weights = w.tolist()
    return dict(seed=seed, trace=trace, weights=weights, certificate=certificate(weights),
                stress=stress(weights))


def check(data, replay=False):
    if data["recipe"] != RECIPE or [r["seed"] for r in data["runs"]] != list(SEEDS):
        raise ValueError("training contract")
    for row in data["runs"]:
        w = row["weights"]
        if len(row["trace"]) != RECIPE["steps"]:
            raise ValueError("update count")
        expected = RECIPE["initial"]
        for step in row["trace"]:
            if not (step["examples"] == RECIPE["examples_per_step"] and
                    0 <= step["correct"] <= step["examples"] and
                    0 <= step["loss"] < math.inf):
                raise ValueError("invalid step")
            expected = [v - RECIPE["learning_rate"] * g
                        for v, g in zip(expected, step["gradient"], strict=True)]
        if not all(math.isclose(u, v, rel_tol=1e-6) for u, v in zip(expected, w, strict=True)):
            raise ValueError("gradient replay")
        for k, v in certificate(w).items():
            if not math.isclose(v, row["certificate"][k], rel_tol=1e-14):
                raise ValueError("certificate mismatch")
        probe = row["stress"]
        if probe["cases"] != 448 or not 0 < probe["min_signed_logit"] <= w[5]:
            raise ValueError("invalid stress record")
        if replay:
            stress(w)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_true")
    modes.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if args.train or args.stress:
        import torch
        from baseline import setup
        setup()
        if signature() != RECIPE["train_signature"]:
            raise ValueError("training source")
    if args.train:
        data = dict(recipe=RECIPE, torch=str(torch.__version__), runs=[train(s) for s in SEEDS])
        check(data)
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    else:
        check(json.loads(SAVED.read_text()), replay=args.stress)
        print("PASS  12 shared readers, SGD updates and 992 key comparisons per seed")
