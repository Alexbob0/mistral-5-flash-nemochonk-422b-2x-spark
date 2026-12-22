"""Check the published benchmark archive and all local documentation links offline."""
import re
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def verify_docs():
    count = 0
    figures = set()
    for folder in (".", "docs", "p25", "results", "results/history", "results/q26", "q26", "q45", "results/q45", "results/v1", "experiments/q46", "experiments/pixtral", "recipe", "results/v1.1"):
        for doc in (ROOT / folder).glob("*.md"):
            # Upstream license inventory also describes files outside this source snapshot.
            if doc.name == "THIRD_PARTY_NOTICES.md":
                continue
            for target in re.findall(r'\]\(([^)]+)\)|href="([^"]+)"', doc.read_text()):
                url = target[0] or target[1]
                if url.startswith(("https://", "http://")):
                    continue
                path, _, anchor = url.partition("#")
                dest = (doc.parent / path).resolve() if path else doc
                assert dest.is_relative_to(ROOT) and dest.exists(), (doc, url)
                if dest.suffix == ".svg":
                    ET.parse(dest)
                    figures.add(dest.name)
                if anchor and dest.suffix == ".md":
                    headings = [re.sub(r"[^\w -]", "", h.lstrip("# ").lower()).replace(" ", "-")
                                for h in dest.read_text().splitlines() if h.startswith("#")]
                    assert anchor in headings, (doc, anchor)
                if re.fullmatch(r"L\d+", anchor):
                    assert 0 < int(anchor[1:]) <= len(dest.read_text().splitlines()), (doc, anchor)
                count += 1
    assert figures == {f.name for f in (ROOT / ".github").glob("*.svg")}
    print(f"Checked {count} local links, including {len(figures)} figures.")


def main():
    if not __debug__:
        sys.exit("Run without -O so validation checks are enabled.")
    for script in ("tools/progress.py", "tools/replay.py", "p25/bench/replay.py",
                   "tools/wave8.py", "tools/charts.py", "tools/q26.py", "tools/q45.py", "experiments/q46/summary.py", "tools/milestones.py",
                   "tools/recipe.py", "results/v1.1/check.py"):
        subprocess.run([sys.executable, "-B", ROOT / script], cwd=ROOT, check=True)
    verify_docs()


if __name__ == "__main__":
    main()
