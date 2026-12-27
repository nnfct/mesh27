"""Recount the 40 primary Mesh27 records offline with the standard library."""
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(101, 111)
MASKS = {"check": 44739242, "cover": 28001948}
POLICIES = ("latent", "packet")
N = 4096 * 13
# SHA-256 of the 40 v1.2.0 manifest lines, sorted bytewise with LF endings.
RELEASE = "29b2c6bc7bb289f1c6f49f3730f60f8848cc2abb687f643949da09dcd0488f51"
ISSUE = "https://github.com/nnfct/mesh27/issues/new?template=reproduction.md"


class Mismatch(Exception):
    """Only fixed messages and known experiment identifiers are safe to share."""


def revision():
    if (ROOT / ".git").exists():
        try:
            rev = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
            ).strip()
            if re.fullmatch(rb"[0-9a-f]{40,64}", rev):
                return rev.decode()
        except (OSError, subprocess.SubprocessError):
            pass
    return "unknown (archive or Git unavailable)"


def reach(mask):
    sites = [(i % 3, i // 3 % 3, i // 9) for i in range(27)]
    readers = [p for i, p in enumerate(sites) if mask & (1 << i)]
    banks = set(sites).difference(readers)
    distances = [sum(abs(a - b) for a, b in zip(r, bank))
                 for r in readers for bank in banks]
    if len(readers) != 13 or len(banks) != 14:
        raise Mismatch("grid size")
    return distances.count(1), distances.count(1) + distances.count(2)


def records():
    inputs = {f"results/primary/{layout}_{policy}_2_{seed}.json": (layout, policy, seed)
              for layout in MASKS for policy in POLICIES for seed in SEEDS}
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    primary = sorted(line for line in lines if "  results/primary/" in line)
    digest = hashlib.sha256(("\n".join(primary) + "\n").encode()).hexdigest()
    hashes = {line[66:]: line[:64] for line in primary}
    if digest != RELEASE or len(inputs) != 40 or hashes.keys() != inputs.keys():
        raise Mismatch("primary manifest differs from v1.2.0")
    counts = {}
    for name, key in inputs.items():
        layout, policy, seed = key
        cell = f"{layout} {policy} seed {seed}"
        try:
            raw = (ROOT / name).read_bytes()
        except OSError:
            raise Mismatch(f"{cell} missing or unreadable") from None
        if hashlib.sha256(raw).hexdigest() != hashes[name]:
            raise Mismatch(f"{cell} SHA-256 differs from v1.2.0")
        record = json.loads(raw)
        if (record["layout"], record["policy"], record["seed"], record["rounds"],
            record["eval_n"], record["test_seed"]) != (*key, 2, 4096, 900000 + seed):
            raise Mismatch(f"{cell} metadata")
        hits, totals = record["hits"], record["total"]
        if (len(hits) != 27 or len(totals) != 27 or sum(totals) != N
                or any(type(h) != int or type(n) != int or not 0 <= h <= n
                       for h, n in zip(hits, totals))):
            raise Mismatch(f"{cell} distance counts")
        counts[key] = sum(hits)
    return counts


def estimate(label, differences, expected):
    # Two-sided pointwise Student interval with nine degrees of freedom.
    mean = statistics.mean(differences)
    radius = 2.2621571628540993 * statistics.stdev(differences) / math.sqrt(10)
    result = tuple(round(x, 2) for x in (mean, mean - radius, mean + radius))
    same_sign = sum(x * expected[0] > 0 for x in differences)
    print(f"{label}: {mean:+.2f} [{mean-radius:+.2f}, {mean+radius:+.2f}], "
          f"{same_sign}/10 expected signs")
    if result != expected or same_sign != 10:
        raise Mismatch(f"{label} paired estimate or sign")


def recount():
    c, p = map(reach, MASKS.values())
    print(f"Direct / within two hops: C {c[0]}/{c[1]}, P {p[0]}/{p[1]} (182 pairs)")
    if (c, p) != ((54, 54), (36, 93)):
        raise Mismatch("geometry")
    counts = records()
    print(f"SHA-256 and distance counts OK: 40 records, seeds 101-110, {N} queries each")
    changes = {}
    print("Hits per 532480 queries per cell | P-C in pp [paired 95% t CI]")
    for policy in POLICIES:
        check, cover = [[counts[layout, policy, s] for s in SEEDS] for layout in MASKS]
        print(f"{policy} C {sum(check)}, P {sum(cover)}")
        changes[policy] = [100 * (p - c) / N for c, p in zip(check, cover)]
    estimate("latent", changes["latent"], (-8.25, -8.53, -7.96))
    estimate("packet", changes["packet"], (18.89, 18.74, 19.04))
    interaction = [p - l for p, l in zip(changes["packet"], changes["latent"])]
    estimate("packet minus latent", interaction, (27.14, 26.91, 27.37))


def main():
    print(f"Mesh27 saved-count recount | v1.2.0 data | checkout HEAD {revision()}")
    try:
        recount()
    except Mismatch as exc:
        print(f"MISMATCH: {exc}")
        return 1
    except (OSError, UnicodeError):
        print("INCOMPLETE: could not read the manifest")
        return 1
    print("MATCH: geometry, counts and paired effects")
    return 0


if __name__ == "__main__":
    status = main()
    print("Optional public report:", ISSUE)
    raise SystemExit(status)
