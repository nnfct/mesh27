# One turn, one exchange

**What can a smaller reader do when its target is out of reach?** On the paired binary task, it must miss one answer in every hidden pair. The way to improve that part of the score is to bring the target into view.

[Offline Korean exercise](demo.html) · [Directory and turn table](route.json) · [Predictions](evaluation.json) · [CPU measurements](timings.json) · [Two-hop benchmark](../README.md)

## What the endpoints have to know

The 26 outer sites of a 3 × 3 × 3 grid each hold a unique five-bit key and a sign. The neutral center carries no messages. A requester receives the desired key. It can read only its three or four neighbors after one action. The controller can hold the cube or turn either outer face of any axis by a quarter turn in either direction. It receives one six-valued hint from each endpoint, ordered even then odd. It never receives a key, target index, sign or answer.

A *role* follows a module when it moves. A *slot label* stays at a coordinate. Slot hints require both endpoints to know their current positions. The harness simulates this channel. The reader receives neither hint. The controller acts on each request separately. This is a synthetic access model, with no physical communication timing.

For an example, open `demo.html` locally. Sites 0 and 7 start three steps apart. Follow the selected turn and they become neighbors. Try another pair with the same two letters. The controller must choose the same action for both pairs.

## What changed the answer?

Each row covers **193,536 fresh requests** from 12 fits and three new layouts per fit. The evaluation uses all 168 even–odd pairs in both directions, eight independent contexts per direction and both signs. The same fits also ran on the original 36 layouts. This exploratory study reuses fits and adds fresh inputs.

| Hints | Target visible | Original Transformer | Shared attention | Exact match |
|---|---:|---:|---:|---:|
| Roles carried by modules | 46.528% | 73.071% | 73.264% | 73.264% |
| Original labels attached to slots | 47.024% | 73.308% | 73.512% | 73.512% |
| Optimized slot labels | 55.357% | 77.450% | 77.679% | 77.679% |

With role hints, changing the reader added 373 correct answers. Changing the hints and their allocation then added 8,544 more. In the reverse order the gains were 8,474 and 443. Both systems used the same records and answer labels. These comparisons isolate two different changes.

**Why the ceiling is attainable.** Each pair of trials reverses the target sign and flips a same-parity partner to keep the overall sign count fixed. That partner can never enter the inbox. When the target is absent, the two inboxes are identical and exactly one answer is correct. The shared reader changed 11,440 individual guesses on hidden requests with the original hints, without changing the total number of hidden hits. A perfect visible reader scores ½ + ½ × access rate.

**Search.** [The solver](routing.py) preserves the number of each label within corners, face centers and edge midpoints. For each pair of labels, it selects the action covering the most pairs. Fixing the six even groups makes the contributions of the odd groups additive. The solver reduces 56,700 even partitions to 1,340 cube symmetry classes. It tries every odd singleton and triple and uses exact matching for the remaining eight sites. The maximum is 93 of 168 pairs under uniform demand and these constraints. A fixed action connects 48 pairs. An internal second implementation checked all 56,700 even partitions without symmetry reduction and found the same maximum. This is a bound for this hint channel and action set.

**Reading.** The original [26 Transformers](baseline.py) have 268,212 trainable parameters together. [The shared reader](reader.py) learns five weights on aligned query–key bit products and one positive scale on the softmax-weighted sign. Each fit uses two SGD steps with 832 training requests per step. It relies on the supplied key/value split. Across all 12 fits and 992 ordered distinct-key comparisons per fit, the minimum score margin is 2.9021, above log(3). The correct record therefore outweighs up to three distractors. A direct key match needs no training and reaches the same score. These results concern exact binary retrieval. They give no estimate of performance on a language task.

## Reproduce the comparison

Use CPython 3.12 with assertions enabled. From the repository root, `python3 -B check.py` checks the release manifest and both experiments using the standard library. For one-hop checks alone, run the following in this directory.

```sh
python3 -B routing.py --check
python3 -B reader.py
python3 -B audit.py
```

For full replay, use the [CPU environment](../requirements.txt) with PyTorch 2.8.0, NumPy 2.3.5 and a C++17 compiler named `c++`. The following POSIX shell commands use a new temporary directory. They never overwrite the distributed records.

```sh
set -e
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B reader.py --train > "$work/training.json"
cmp training.json "$work/training.json"
python3 -B reader.py --stress
python3 -B evaluate.py > "$work/evaluation.json"
cmp evaluation.json "$work/evaluation.json"
python3 -B benchmark.py > "$work/timings.json"
```

[Evaluation](evaluate.py) verifies 12 tensor-only [checkpoints](weights/) against [parameter digests](references.json), regenerates the inputs and checks all 36 original role prediction digests. It then evaluates all three directories on both panels. It checks the native implementation against PyTorch, checks the exact-match control and records packed decisions. The old inputs use seeds 7101–7112 and the new ones use 8101–8112. Each seed supplies three layouts. The reader weights always come from 7101–7112. [The independent recount](audit.py) tracks positions by module ID and recomputes access, signed-pair consistency and all scores from saved decisions.

**Cross-platform replay.** In v1.2.0 two keys can receive identical random priorities before selection. An unstable sort produced different inputs on macOS arm64 and Ubuntu x64. Across the 72 layouts, 8 of the 209,664 rows contain such a tie. The current [evaluation order](baseline.py) uses stable sorting and preserves the three reversed ties that affect the archived records, including a tie at the selection boundary. Both input formats use this rule before assigning values. The checks still require the original input digests, reference decisions and scores. Use the current main branch for cross-platform replay. The v1.2.0 tag retains the original generator and timings.

The training signature covers all of `baseline.py`, including its evaluation code. Regenerating `training.json` on the original platform changed only that signature. The training algorithm, model weights, archived evaluation and reference digests are unchanged.

To retrain one reference model, run `python3 -B baseline.py 7101 "$work/ref-7101"` after creating the temporary directory above. Choose another unused output path for each run. The included reference weights were trained on Linux x86-64. Retraining seed 7101 on macOS arm64 gave a different weight digest and identical decisions on its 16,128 fresh role requests. Preserve and investigate differences if a comparison fails on another platform.

## CPU costs

[The benchmark](benchmark.py) times one Apple M4 CPU thread with CPython 3.12.13, PyTorch 2.8.0 and Apple Clang 17. Each path starts with inputs in the indicated format and includes routing, local reading and result allocation. Each seed uses one fresh layout, one initial measurement and nine repetitions with rotating order. Times below are medians across the 12 per-seed medians. There are 224 rows per site, including 448 padding rows across 5,824 total.

| Ready input | Path | Microseconds per full batch |
|---|---|---:|
| FP32 | Original with role hints | 18,283.48 |
| FP32 | Same weights, cached projections | 5,342.71 |
| FP32 | Shared PyTorch with role hints | 755.94 |
| FP32 | Fused shared with slot hints | 99.73 |
| Byte | Original with role hints, including table expansion | 18,894.31 |
| Byte | Fused shared with role hints | 13.00 |
| Byte | Fused shared with slot hints | 12.69 |

[Cached projections](checkpoint.py) use about 10.55 MiB of extra arrays per fit. Class decisions matched the original in all six panel/directory combinations. Floating-point logits can differ. The [native reader](fused.cpp) selects neighbors before reading and uses a table of 64 signed attention weights. It stores no answers. Packing existing FP32 inputs alone took 471 µs per full batch. Prefer the signed path for those inputs.

For ready byte inputs, ratios of the original median to the optimized-slot median were **472×, 946× and 1,489×** at 1, 32 and 224 rows per site. The largest-batch ratio exceeded 1,000× in 11 of 12 seeds. This comparison combines a new model, layout hints, a finite alphabet and native code.

**Across 36 fresh layouts**, loading each model once, generating inputs, forming hints, preparing routes and predicting took **1,122.5 ms** for the reference, **165.8 ms** for the signed design and **113.6 ms** for the byte-at-source design, a **9.88×** ratio for the last comparison. These totals exclude interpreter startup, training, scoring and one-time work. Compilation took 328.5 ms and the slot template took 1.4 ms. Repeating the 837.5 ms search as well would make a single pass slower than the reference. Use the included directory for inference. Wall times vary by machine and run.

See [NOTICE](../NOTICE) for attribution and the separate code and research-material licenses.
