"""Compatibility entry point for generating the public benchmark charts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from charts import render

if __name__ == "__main__":
    render(write=True)
