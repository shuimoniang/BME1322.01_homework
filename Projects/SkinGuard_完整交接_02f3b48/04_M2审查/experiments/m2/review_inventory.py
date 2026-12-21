"""Print local evidence for the paired audit; reads no raw pictures and writes no files."""
import argparse
import ast
import hashlib
from pathlib import Path
from collections import defaultdict


def inventory(project, historical):
    experiment = Path(__file__).resolve().parent
    snapshot = experiment.parents[1]
    core = snapshot / "src/skinguard"
    old = project / "src/skinguard"
    differences = defaultdict(list)
    for path in sorted(old.glob("*.py")):
        other = core / path.name
        if not other.exists():
            kind = "course_only"
        elif other.read_bytes() == path.read_bytes():
            kind = "identical"
        elif other.read_text("utf-8-sig") == path.read_text("utf-8-sig"):
            kind = "line_endings_or_BOM"
        elif ast.dump(ast.parse(other.read_text("utf-8-sig"))) == ast.dump(ast.parse(path.read_text("utf-8-sig"))):
            kind = "same_syntax"
        else:
            kind = "different_syntax"
        differences[kind].append(path.name)
    for kind, names in differences.items():
        print(kind, len(names), ", ".join(names))
    for name in ("manifest.json", "inputs.json", "cache", "numeric.csv", "calibrated.csv", "paths.csv", "SHA256SUMS"):
        print(name, (experiment/name).exists())
    for path in [historical/"scale_private.json", *sorted((experiment/"results").glob("*"))]:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("historical", type=Path)
    args = parser.parse_args()
    inventory(args.project, args.historical)
