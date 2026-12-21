"""Verify sealed sources and generate aggregate tables and narrative. No external publication."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinguard.phase11_release import publish

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("local", "full"), required=True)
    publish(p.parse_args().mode)
