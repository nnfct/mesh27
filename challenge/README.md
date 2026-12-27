# Mesh27 reproduction challenge

Does switching from layout C to P hurt recurrent attention and help full packets?
Try to find a counterexample. A mismatch, an inconclusive run or a failed setup is worth reporting.

## Five-minute route

1. [Open the browser challenge](https://nnfct.github.io/mesh27/). Run the four seed-101 checkpoints on the first 64 test episodes. That gives 13 readers × 64 episodes × 4 models = **3,328 predictions**. The episodes come from the original test set. A small slice can differ from the ten-seed average.
2. The same click starts a separate recount of **40 saved result records**. Compare the direction of each change below. This step uses saved hits and runs no models.
3. [Share your result in a public issue](https://github.com/nnfct/mesh27/issues/new?template=reproduction.md). Include the route, revision and counts. Review the text before posting. Skip personal details, paths and raw logs.

Five minutes is a target for the browser route. Load and run times vary by device and connection.

## Offline recount

From a clone of [main](https://github.com/nnfct/mesh27/tree/main), run this at the repository root with Python 3. No packages, downloads or training are needed after cloning.

```sh
python3 -B challenge/run.py
```

The script prints a short report you can paste into the issue. It returns zero on a match and one on a mismatch or incomplete check. HEAD identifies the checkout. Disclose local changes separately. For a ZIP, supply its source revision if known.

The challenge tools were added on main after [v1.2.0](https://github.com/nnfct/mesh27/tree/v1.2.0). The script checks the 40 primary entries in `SHA256SUMS` against a digest pinned to that tag, then verifies each JSON before counting. It checks only these inputs. It computes Manhattan distances directly from the reader masks. Among 182 reader–bank pairs, C (44739242) has 54 direct and 54 within two hops. P (28001948) has 36 direct and 93 within two hops.

| Two rounds | C hits | P hits | P − C in percentage points | Paired 95% t interval |
|---|---:|---:|---:|---:|
| Recurrent attention (latent) | 204,720 | 160,810 | −8.25 | [−8.53, −7.96] |
| Full packets (packet) | 204,616 | 305,207 | +18.89 | [18.74, 19.04] |

Each cell has 532,480 queries. Sum the distance bins for each seed, divide by 53,248 and subtract C from P within each seed (101–110). The signs above hold for all ten pairs. The packet change minus the latent change averages **+27.14 points** [26.91, 27.37]. Each interval uses ten paired differences and nine degrees of freedom.

## Rebuild the browser inputs

Use the CPU environment below to regenerate the files for the [browser implementation](https://github.com/nnfct/nnfct.github.io/tree/main/mesh27). From the repository root, choose a new output directory.

```sh
python3 -B challenge/export.py browser-inputs
```

The exporter uses the original `src/mesh.py` episode generator and test seed 900101. It exports four models, both routing masks, the first 64 episodes, the individual CPU predictions and per-distance counts from the 40 primary results. The browser computes its own forward passes. Its attention arithmetic and GELU approximation can round differently from PyTorch. Each of the 832 predictions per model is compared separately. Expected correct counts for C and P are 314 and 260 for merged attention, 313 and 473 for full packets.

## Full two-hop replay

Use a fresh writable clone on Linux x64 with Python 3.12. These steps install dependencies and rerun inference on saved checkpoints. Verification refreshes summary CSVs in `followup/`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
sh reproduce.sh verify
```

This covers 178 original fits, 40 pooling fits and 20 deterministic controls. Exact counts can vary with CPU and runtime. Record any difference before changing your setup.

## Independent work

For a separate implementation, start from the [protocol](../PROTOCOL.md) and describe what you wrote and what you reused. For new seeds, report every seed tried and pair C and P within seed. Identify changes to training, evaluation and data generation. [Retraining the supplied code](../README.md#replay-every-model-or-retrain) tests another source of variation. Label each result by the work you actually ran.
