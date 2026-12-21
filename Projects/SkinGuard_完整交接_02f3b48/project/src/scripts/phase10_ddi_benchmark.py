"""Run the strict, versioned DDI benchmark. See docs/phase11_protocol.md.

Old retrospective artifacts in phase10/ are historical only. This command never
overwrites them. The original script is available at Git revision b9b4ca5.
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinguard.phase11_benchmark import run
from skinguard.phase11_collect import collect
from skinguard.phase11_data import build_cv5_splits, load_clean_split, prepare
from skinguard.phase11_metrics import export, incomplete_counts
from skinguard.phase11_transport import Ledger, Paused


__all__ = ["build_cv5_splits", "load_clean_split", "main"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-mode", choices=("cv5_all651", "holdout90", "both"), default="both")
    parser.add_argument("--mode", choices=("local", "full"), default="local")
    parser.add_argument(
        "--stage", choices=("prepare", "collect", "fit", "report", "all", "ledger"), default="all"
    )
    parser.add_argument(
        "--live", action="store_true", help="Explicitly allow budgeted school inference in collect only"
    )
    parser.add_argument("--pairs", type=int, help="Stop collection after this many verified case pairs")
    parser.add_argument("--rag-mode", choices=("contrastive_2m2b",), default="contrastive_2m2b")
    args = parser.parse_args()
    if args.live and args.stage != "collect":
        parser.error("Live collection is an explicit separate step")
    if args.stage == "ledger":
        print(Ledger().stats())
        return
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage == "collect":
        if args.eval_mode == "cv5_all651":
            if args.pairs is not None:
                parser.error("Use --eval-mode both with --pairs")
            for i in range(1, 6):
                collect(args.live, fold_only="cv" + str(i))
        else:
            collect(args.live, args.pairs, fold_only="test90" if args.eval_mode == "holdout90" else None)
        return
    if args.stage in ("fit", "all"):
        only = {"cv5_all651": ["cv" + str(i) for i in range(1, 6)], "holdout90": ["test90"], "both": None}[
            args.eval_mode
        ]
        status = run(args.mode, only)
        if not all(r["status"] == "complete" for r in status.values()):
            for name, r in status.items():
                if r["status"] == "incomplete":
                    print(incomplete_counts(name))
            raise SystemExit("Missing or failed evidence. See .runtime/phase11/<mode>/<fold>/coverage.json")
    if args.stage in ("report", "all"):
        if args.eval_mode != "holdout90":
            export(args.mode)
        if args.eval_mode != "cv5_all651":
            export(args.mode, held=True)


if __name__ == "__main__":
    try:
        main()
    except Paused as err:
        raise SystemExit(str(err))
