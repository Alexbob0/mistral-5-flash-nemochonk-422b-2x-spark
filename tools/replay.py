"""Recompute the aggregate figures offline with Python's standard library."""
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
if not __debug__:
    sys.exit("Run without -O so validation checks are enabled.")
with tempfile.TemporaryDirectory() as tmp:
    for name in ("raw.jsonl", "cold4.jsonl"):
        shutil.copyfile(DATA / name, Path(tmp) / name)
    # Both files must exist. Without a recorded cold4.jsonl, cold4.py would send live calls.
    subprocess.run([sys.executable, "-B", ROOT / "bench/summary.py"], cwd=tmp, check=True)
    subprocess.run([sys.executable, "-B", ROOT / "bench/cold4.py"], cwd=tmp, check=True,
                   stdout=subprocess.DEVNULL)
    for name in ("summary.json", "cold4.json"):
        expected = json.loads((DATA / name).read_text())
        actual = json.loads((Path(tmp) / name).read_text())
        if actual != expected:
            sys.exit(f"Summary mismatch: {name}")
print("Matched the 49 original waves and the separate cold C4 replay.")
quality = DATA / "quality"
for path in sorted(quality.glob("*.csv")):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    expected = json.loads(path.with_suffix(".json").read_text())["overall"]["all"]
    if len(rows) != expected["n"] or len(set(r["conversation"] for r in rows)) != 204:
        sys.exit(f"Unexpected sample count in {path.name}")
    means = {}
    for key in ("kl", "top1", "top5"):
        means[key] = math.fsum(float(r[key]) for r in rows) / len(rows)
        if not math.isclose(means[key], expected[key], abs_tol=1e-10):
            sys.exit(f"{path.name}: {key} mismatch")
    print(path.stem, means)
