"""Generate one portable TP2 manifest from the pinned public EXL3 index."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "checkpoint.json").read_text())
EXPERT = re.compile(r"layers\.\d+\.experts\.(\d+)\.")
MASK_SHA = "fd73bdf5f071bbcb6946d352cb5e568da089adb983db5de4fb077b485a64431c"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(folder, full):
    for name, spec in LOCK["files"].items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != spec["size"]:
            raise ValueError(f"Missing file or unexpected size: {path}")
        if (full or name.endswith(".json")) and sha(path) != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def main_map(folder, rank):
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {name for name in LOCK["files"] if name.endswith(".safetensors")}
    if len(index) != 150051 or set(index.values()) != shards:
        raise ValueError("Unexpected Mia tensor index")
    result = {}
    for key, name in index.items():
        match = EXPERT.match(key)
        if match and int(match.group(1)) // 256 != rank:
            continue
        result[key] = name
    projections = sum(".experts." in k and k.endswith(".trellis") for k in result)
    if len(result) != 76323 or projections != 18432:
        raise ValueError("Unexpected rank layout")
    return result


def add_mtp(mapping, folder, rank):
    aux = json.loads((HERE / f"mtp-rank{rank}.json").read_text())
    if len(aux) != 1589 or len(set(aux.values())) != 6 or aux.keys() & mapping.keys():
        raise ValueError("Unexpected auxiliary map")
    if sha(folder / "mtp-masks.safetensors") != MASK_SHA:
        raise ValueError("Wrong P24 MTP-only K3 masks")
    for name in set(aux.values()):
        path = folder / name
        with path.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            if not 0 < length < 128 << 20:
                raise ValueError(f"Bad header: {name}")
            header = json.loads(f.read(length))
        for key, filename in aux.items():
            if filename == name:
                if key not in header:
                    raise ValueError(f"{name} lacks {key}")
                mapping[key] = str(path.absolute())


def prepare(folder, rank, output, mtp=None, full=False):
    verify(folder, full)
    mapping = main_map(folder, rank)
    if mtp:
        add_mtp(mapping, mtp, rank)
    result = dict(schema="tensorfold.mistral5.multi_root_manifest.v2", rank=rank,
                  model=LOCK["repo"], revision=LOCK["revision"], weight_map=mapping)
    output.mkdir(parents=True, exist_ok=True)
    name = output / f"rank{rank}{'-mtp' if mtp else ''}.json"
    temp = name.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, separators=(",", ":")))
    temp.replace(name)
    print(f"{name}  {len(mapping)} tensors, MTP={bool(mtp)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("rank", type=int, choices=[0, 1])
    parser.add_argument("--out", type=Path, default=Path("manifests"))
    parser.add_argument("--download", action="store_true", help="Download the pinned files using hf")
    parser.add_argument("--full", action="store_true", help="Hash all 154 GiB of model shards")
    parser.add_argument("--mtp-dir", type=Path, help="Optional original local P24 auxiliary pack")
    args = parser.parse_args()
    if args.download:
        subprocess.run(["hf", "download", LOCK["repo"], *LOCK["files"], "--revision",
                        LOCK["revision"], "--local-dir", str(args.model)], check=True)
    prepare(args.model, args.rank, args.out, args.mtp_dir, args.full)
