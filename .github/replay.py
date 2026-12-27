"""Compare one-hop scores on the same inputs with archived and retrained readers."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "onehop"


def run(folder, script, *args):
    return subprocess.check_output([sys.executable, "-B", script, *args], cwd=folder)


def evaluate(folder, label):
    expected = (SOURCE / "evaluation.json").read_bytes()
    actual = run(folder, "evaluate.py")
    print(f"{label} evaluation.json byte-identical: {actual == expected}", flush=True)
    rows = json.loads(actual)["blocks"]
    for row, archived in zip(rows, json.loads(expected)["blocks"], strict=True):
        for key in ("seed", "sample", "start", "inputs"):
            assert row[key] == archived[key], (label, key, row[key])
        for mode in ("roles", "fixed", "slots"):
            for key in ("visible", "original", "base_bits", "shared"):
                assert row[mode][key] == archived[mode][key], (
                    label, row["seed"], row["sample"], row["start"], mode, key)
    print(f"PASS  {label}: reference decisions and exact hit counts across {len(rows)} layouts × 3 modes")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    evaluate(SOURCE, "Published")
    with tempfile.TemporaryDirectory() as tmp:
        folder = shutil.copytree(SOURCE, Path(tmp) / "onehop")
        trained = run(folder, "reader.py", "--train")
        saved = folder / "training.json"
        print(f"Retrained training.json byte-identical: {trained == saved.read_bytes()}", flush=True)
        saved.write_bytes(trained)
        evaluate(folder, "Retrained")
