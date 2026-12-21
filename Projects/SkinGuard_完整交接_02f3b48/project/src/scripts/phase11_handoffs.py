"""Compile only the approved, text-only handoffs. Default is local verification."""

import argparse
from pathlib import Path
import sys
from dataclasses import asdict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinguard.phase11_archive import Archive
from skinguard.phase11_demo import demonstration
from skinguard.phase11_audit import materialize
from skinguard.phase11_brief import brief, collect, DEMO
from skinguard.phase11_workflow import make_state

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--retry-transport", action="store_true",
                   help="Allow one separately counted retry after a past transport error.")
    args = p.parse_args()
    archive = demonstration(Archive("full", "cv1"))
    for did in DEMO:
        s = asdict(make_state(archive, did, materialize(archive, did), "observed", "fixed"))
        if args.live:
            status = collect(s, retry_transport=args.retry_transport)
            if status != "ok":
                raise SystemExit("Handoff failed: " + status)
        part = brief(s)
        print(part["source"], len(part["facts"]), "verified facts", flush=True)
