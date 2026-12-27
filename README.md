# Mesh27

[![Mesh27 v1.2.0 software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25678253.svg)](https://doi.org/10.5281/zenodo.25678253)

[![CPU replay on main](https://github.com/nnfct/mesh27/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/nnfct/mesh27/actions/workflows/replay.yml)

**Does reaching more memory banks help a Transformer read them?** On a 3 × 3 × 3 grid, one change in placement moved two-round accuracy in opposite directions. The answer depended on what the relay forwarded.

![Two layouts of 13 readers and 14 memory banks. Switching to P from C reduces recurrent attention accuracy by 8.25 percentage points and increases full packet accuracy by 18.89 points.](mesh27.svg)

[한국어 10분 실습](QUICKSTART-KO.md) · [Experiment plan](PROTOCOL.md) · [One-vector controls](followup/PLAN.md) · [Per-seed results](results/trials.csv)

## Five-minute reproduction challenge

**[Run four models in your browser →](https://nnfct.github.io/mesh27/)** · [Report a match or discrepancy](https://github.com/nnfct/mesh27/issues/new?template=reproduction.md) · [View reports](https://github.com/nnfct/mesh27/issues?q=is%3Aissue%20%22%5BReproduction%5D%22%20in%3Atitle)

Compare 3,328 individual predictions with the PyTorch reference, then inspect the paired changes for ten seeds. The browser replays the first batch for seed 101 and separately recounts all 40 primary records. Nothing is posted automatically. To check the saved counts offline, run `python3 -B challenge/run.py` from the current main branch. The [guide](challenge/README.md) covers replay, fresh seeds and independent implementations. Please report negative results too.

## New in v1.2.0 · One turn, one exchange

Can a small reader recover a bit if it sees the right record? The [one-hop experiment](onehop/README.md) uses a different task from the two-hop benchmark below. It has 26 active sites, a neutral center, unique five-bit keys and a binary answer. Each endpoint supplies one of six labels before any record travels.

On **193,536 fresh requests**, sharing six learned parameters across sites raised accuracy from **73.071% to 73.264%** with the original hints. Reporting labels for current positions and optimizing their assignment raised it to **77.679%**. This second change requires position information at both endpoints. Exact key matching without training attained the same score. Almost all of the gain came from making more targets visible.

[Open the Korean cube exercise after downloading](onehop/demo.html) · [Search and proof](onehop/routing.py) · [CPU comparison and replay](onehop/README.md#reproduce-the-comparison)

## Try it

Download this repository with **Code → Download ZIP** and extract it. Open `Lab-KO.html` locally to change a stored value and see which model notices. Four seed-101 models run in the browser with embedded weights. The reliability slider shows an analytic expectation. For the one-hop exercise open `onehop/demo.html` and choose two sites to see which face turns. Both lessons are in Korean and work offline.

For a numerical check, run these commands in a terminal with Git and Python 3.12. If you already extracted the ZIP, run only the last command in the folder that contains `check.py`. Use `python3` on systems that require that command.

```sh
git clone https://github.com/nnfct/mesh27.git
cd mesh27
python check.py
```

This checks file hashes when present, reconstructs four layout scores, tests the explicit algorithm on generated inputs, checks the stored envelope and recomputes paired results from per-seed counts. For the one-hop experiment it also solves the routing problem again, checks the six-parameter certificates and recounts saved decisions. Training and full model replay are separate commands. Run without Python optimization flags. See [the Korean exercise](QUICKSTART-KO.md) for a short lesson.

### Automated CPU replay

The [workflow](.github/workflows/replay.yml) runs on pushes to `main` and on manual requests for that branch. The badge reports the project's own checks on a GitHub-hosted Ubuntu x64 runner. Independent replication by another group remains unverified.

To run the same checks locally, use Python 3.12 in a fresh virtual environment with a C++17 compiler named `c++`. On Linux x64, run these commands from the repository root.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test -s SHA256SUMS
python -B check.py
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5
python -B src/verify.py --quick --workers 2
python -B .github/replay.py
```

The quick check scores 212,992 predictions from four two-hop checkpoints. The [one-hop check](.github/replay.py) evaluates the 12 published reference models with the published shared readers, then trains 12 shared readers in a temporary copy and repeats the evaluation. Both runs must reproduce the inputs, reference decisions, visibility and exact hit counts for each of 72 layouts and three routing modes. The logs separately report byte equality for training and evaluation JSON. Runtime labels, floating-point weights and decisions on hidden targets can differ across platforms even when scores match. The full two-hop replay and retraining remain manual.

## Two-hop task and results

Each of 14 banks has a distinct random key, an original symbol, a proposed symbol and a commit bit. Each of 13 readers requests a key and must predict its committed symbol. Symbols are uniform from 0 to 7. A round of communication moves information one face-adjacent edge. The 27 sites update synchronously and the main model shares weights across sites and rounds. The grid is a software simulation. Episodes reset, and seeds generate every sample without an external corpus.

Across all 20,058,300 placements, the checkerboard C has the most directly connected reader–bank pairs. P is chosen from the 248 layouts with the most pairs in two hops, using direct reach and then integer mask to settle ties. Switching to P gives up 18 direct pairs and gains 57 pairs at distance two. With perfect direct reads and random guessing beyond reach, this exchange helps if accuracy at distance two exceeds **40.13%**. On P the two primary models achieved 13.88% and 100% on the distance-two subset respectively. Their overall accuracies are below.

All differences below are P minus C in percentage points for two rounds. Each estimate compares ten paired seeds. The diagnostic interaction is +27.14 points, with a paired 95% Student interval of [26.91, 27.37].

| Communication rule | C accuracy (%) | P accuracy (%) | Change (pp) |
|---|---:|---:|---:|
| Recurrent merged attention | 38.45 | 30.20 | −8.25 |
| Original packets, full | 38.43 | 57.32 | +18.89 |
| Per-link routing | 38.43 | 54.47 | +16.04 |
| One packet broadcast | 38.43 | 52.04 | +13.61 |
| Learned mean | 20.82 | 23.17 | +2.35 |
| Learned maximum | 24.06 | 35.73 | +11.67 |
| Key-indexed maximum, deterministic | 38.46 | 57.29 | +18.83 |

Full packet transmission requires more storage and transport in general. The first two rows are the primary comparison. The additional rows are exploratory. Per-link routing and broadcast reuse equivalent C trials. Pooling controls change the decoder and private state relative to recurrent attention. The key-indexed rule has a slot per key and relies on uniqueness. Its ten seeds vary the evaluation inputs only. See `PROTOCOL.md` and `followup/PLAN.md` for decisions, pilots and reuse of equivalent checkerboard trials. Neither plan was publicly preregistered. These are synthetic retrieval results. Hardware latency, bandwidth and large-language-model quality were not tested.

## Replay every model or retrain

Tested on Linux, Python 3.12, PyTorch 2.8.0 CPU, NumPy 2.3.5 and SciPy 1.17.0. Use a writable working copy. Exact replay compares integer hit counts and can be sensitive to runtime and CPU differences. The optional exact search needs g++ with C++17 support.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python src/verify.py --quick --workers 2
sh reproduce.sh verify
```

The commands in this section apply to the two-hop benchmark. The quick PyTorch command tests geometry and four checkpoints. Full verification replays 178 original fits, 40 pooling fits and 20 deterministic controls. It also refreshes three summary CSVs in `followup/`. The check programs use `weights_only=True`. Inspect code before running downloaded software.

```sh
sh reproduce.sh retrain
WORKERS=3 sh reproduce.sh fresh ../mesh27-new
```

The first command retrains four primary seed-101 fits in temporary storage. The second rebuilds geometry and trains all 218 models in a new directory. It takes substantially longer. Choose a previously unused directory. If interrupted, go to that new directory and run `sh reproduce.sh resume`. For only the exhaustive geometry calculation, run `sh exact.sh` in a throwaway copy. These commands may overwrite generated tables in their working directory. Keep the original archive for comparison.

## Evidence map

* `src/mesh.py`, `src/train.py`, `src/routing.py`, `src/untied.py` and `src/one_vector.py` define the task, policies and controls.
* `src/enumerate.cpp` and `src/bounded.cpp` support the exhaustive searches. `results/frontier_3x3x3.csv` counts all 20,058,300 assignments. `results/envelope.csv` lists the four supported placement scores.
* `models/` and `results/` pair the 178 original checkpoints with run records. The four primary cells live in `primary/`. `results/paired.csv`, `results/distance.csv` and `results/commit_flip.csv` cover paired effects, distance and interventions.
* `followup/weights/` stores the 40 new checkpoints. `followup/metrics/` holds the 60 per-seed evaluations. `followup/{indexed,mean,max}.csv` summarizes them.
* `logs/` records the initial runs and checks. `references.json` is a reading list. The file `SHA256SUMS` covers distributed files other than itself.
* In the raw files, `check` denotes C and `cover` denotes P. Accuracy in per-run JSON is a fraction. The table above uses percentages.

## Research status

Version 1.2.0 adds the separate one-hop experiment, 12 reference checkpoints, 12 shared fits, a CPU benchmark and a Korean routing exercise. All original two-hop results remain unchanged. Version 1.1.0 added the explicit key-indexed control, both learned pooling controls, a standard-library checker and the teaching exercise. The original 178 fits are retained. OpenAI Codex assisted extensively with design, code, execution, analysis and writing after a human proposed the spatial compute and memory arrangement. This is independent research software and has not been peer reviewed.

To report a reproduction issue, include the command, CPU, library versions, seed, expected result and observed result. Please omit private file paths and credentials.

## Citation and reuse

[Byun, Geonwoo](https://orcid.org/0009-0002-5021-1538) (2026). *Mesh27: A Reproducible Benchmark for Two-Hop Retrieval in Transformer Meshes* (v1.2.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25678253](https://doi.org/10.5281/zenodo.25678253)

This DOI identifies the software and its archived experiments. For the exact files behind these results, use the [v1.2.0 release](https://github.com/nnfct/mesh27/releases/tag/v1.2.0) or the [Zenodo archive](https://zenodo.org/records/25678253). [Citation metadata](CITATION.cff) lists the author, release date and source commit.

- The code is licensed under [Apache 2.0](LICENSE).
- The documentation, figures, experimental results and trained weights are licensed under [CC BY 4.0](LICENSE-CC-BY-4.0.txt). When sharing, credit the creator, link the license and indicate any changes.
- In `Lab-KO.html` and `onehop/demo.html`, the program is under Apache 2.0. The lesson and embedded model weights are under CC BY 4.0. See [NOTICE](NOTICE) for the scope of each license.
