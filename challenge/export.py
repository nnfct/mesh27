"""From repository root, run with Python 3.12, torch 2.8.0 and numpy 2.3.5

    python -B challenge/export.py /path/to/site/mesh27

Writes worker.js, weights.json, counts.json and batch.json into that directory.
Mesh27, Copyright 2026 Geonwoo Byun. Apache-2.0 (see ../LICENSE).
Adapted from src/train.py to export the first evaluation batch and CPU labels.
"""
import argparse
import base64
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from mesh import Array, distances, episode, route
from run import records

CREDIT = ("Mesh27 v1.2.0, Geonwoo Byun, 2026, https://github.com/nnfct/mesh27 "
          "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ ")


@torch.inference_mode()
def export(destination):
    if destination.exists():
        raise FileExistsError("Choose a new output directory")
    records()  # Check all 40 inputs against the v1.2.0 manifest before export.
    counts = {"credit": CREDIT + "Primary hit and total counts by distance, retaining bins 0 through 6.",
              "version": "1.2.0", "rows": []}
    for path in sorted((ROOT / "results" / "primary").glob("*.json")):
        row = json.loads(path.read_text())
        counts["rows"].append([row["seed"], row["layout"] + "_" + row["policy"],
                               row["hits"][:7], row["total"][:7]])
    if len(counts["rows"]) != 40:
        raise ValueError("Expected exactly forty primary records")
    torch.set_num_threads(1)
    inputs, target, _ = episode(64, torch.Generator().manual_seed(900101))
    batch = {
        "credit": CREDIT + "First test batch, routing lists and CPU predictions exported to JSON.",
        "test_seed": 900101,
        "episodes": [dict(zip(("keys", "queries", "old", "new", "commit", "target"), rows))
                     for rows in zip(*(v.tolist() for v in (*inputs, target)))],
        "routes": {},
        "predictions": {},
    }
    weights = {"credit": CREDIT + "Four primary state dictionaries converted to base64 little-endian float32.",
               "models": {}}
    for policy in ("latent", "packet"):
        for layout in ("check", "cover"):
            name = f"{layout}_{policy}"
            path = ROOT / "models" / "primary" / f"{name}_2_101.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            model = Array().eval()
            model.load_state_dict(state)
            masks = route(distances(layout), 2, policy)
            predicted = model(inputs, masks, policy).argmax(-1)
            print(name, int((predicted == target).sum()), "/", target.numel())
            batch["predictions"][name] = predicted.tolist()
            batch["routes"][name] = [
                [row.nonzero().flatten().tolist() for row in mask] for mask in masks
            ]
            weights["models"][name] = {
                key: base64.b64encode(t.numpy().astype("<f4").tobytes()).decode("ascii")
                for key, t in state.items()
            }

    destination.mkdir(parents=True)
    for name, data in (("weights", weights), ("batch", batch), ("counts", counts)):
        (destination / f"{name}.json").write_text(
            json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    if destination.resolve() != HERE:
        shutil.copyfile(HERE / "worker.js", destination / "worker.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
