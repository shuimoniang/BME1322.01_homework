"""Prepare an offline blind batch and run the controlled audit study."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinguard.phase11_archive import build_archives
from skinguard.phase11_injection import controlled
from skinguard.phase11_metrics import CV
from skinguard.phase11_sampling import freeze

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("allocate", "prepare", "study", "all"), default="allocate")
    p.add_argument("--mode", choices=("local", "full"), default="full")
    args = p.parse_args()
    if args.stage in ("allocate", "all"):
        freeze()
    if args.stage in ("prepare", "all"):
        build_archives(args.mode, CV + ["test90"])
    if args.stage in ("study", "all"):
        if args.mode != "full":
            p.error("The registered five-defect study requires full VLM source records")
        if not controlled()["passed"]:
            raise SystemExit("Controlled audit gate not met")
