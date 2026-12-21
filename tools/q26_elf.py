"""Compare the ordered hashes of executable ELF64 sections to the measured Q26 build."""
import argparse
import hashlib
from pathlib import Path
import struct

REFERENCE = {
    "AllOpt.cubin": (205, "8320aed25653ed28a8202eb2b1695bd2fbfc55e9806a4ff4d34e582ea93eef36"),
    "mistral5-server-tp2.dual": (4, "d0bdb82917c17ae0d7b885be14c998048fc5605aaf661c5a6489201438ef46b1"),
}


def fingerprint(path):
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"{path} requires a little-endian ELF64 file")
    offset, = struct.unpack_from("<Q", data, 40)
    size, count = struct.unpack_from("<HH", data, 58)
    if size != 64 or not count or offset + size * count > len(data):
        raise ValueError(f"Unsupported section table in {path}")
    hashes = []
    for i in range(count):
        flags, _, start, length = struct.unpack_from("<QQQQ", data, offset + i * size + 8)
        if flags & 4:  # SHF_EXECINSTR
            if start + length > len(data):
                raise ValueError(f"Truncated executable section in {path}")
            hashes.append(hashlib.sha256(data[start:start+length]).hexdigest())
    return len(hashes), hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    folder = parser.parse_args().build
    ok = True
    for name, reference in REFERENCE.items():
        value = fingerprint(folder / name)
        print(name, *value, "match" if value == reference else "different")
        ok &= value == reference
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
