"""Run fixed expansion and the prefix-only controller. Network is OFF by default."""

import argparse
import sys
from contextlib import closing, nullcontext
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from filelock import FileLock

from skinguard.phase11_benchmark import load_snapshots
from skinguard.phase11_collect import manifest
from skinguard.phase11_data import WORK, load_inputs
from skinguard.phase11_decision import experiment
from skinguard.phase11_evaluation import report
from skinguard.phase11_metrics import CV
from skinguard.phase11_transport import Ledger, Paused


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["local", "full"], default="local")
    p.add_argument("--arm", choices=["fixed", "paired"], default="fixed")
    p.add_argument("--live", action="store_true")
    p.add_argument("--limit", type=int, help="Stop after the first N case decisions in fold 1")
    review = p.add_mutually_exclusive_group()
    for option in ("review-unknown", "review-pending", "review-connect", "review-rate", "quarantine"):
        review.add_argument("--" + option, type=int)
    p.add_argument(
        "--finalize-incomplete",
        action="store_true",
        help="Offline snapshot only. Preserve resumable files.",
    )
    args = p.parse_args()
    paired = args.arm == "paired"
    action = next(
        (
            (key, v)
            for key, v in vars(args).items()
            if (key.startswith("review_") or key == "quarantine") and v is not None
        ),
        None,
    )
    if args.finalize_incomplete and (not paired or args.live or args.limit or action is not None):
        p.error("Use --finalize-incomplete only with a fully offline paired run")
    if (
        (args.live or args.limit or action is not None)
        and not paired
        or (paired and args.mode != "full")
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("The judge is only available for full, paired runs")
    lock = FileLock(str(WORK / "collection.lock"), timeout=0) if args.live else nullcontext()
    requests = closing(Ledger()) if paired else nullcontext()
    with FileLock(str(WORK / (args.mode + "-decisions.lock")), timeout=0), lock, requests as ledger:
        snapshots = load_snapshots(args.mode, CV + ["test90"])
        libs = manifest(*load_inputs())
        if action:
            name, seq = action
            getattr(ledger, name)(seq)
            if name == "review_pending":
                print("Interrupted request charged. Reconcile separately after the cooldown.")
                return

        def decide(messages):
            key, result, hit = ledger.call("judge", messages, live=args.live)
            if not hit and not args.live and not args.finalize_incomplete:
                raise Paused("No recorded decision. Collection requires --live")
            return key, result, hit

        for snap in snapshots:
            lib = libs[snap["lock"]["fold"]]
            experiment(
                snap,
                lib,
                args.mode,
                judge=decide if paired else None,
                limit=args.limit,
                finalize_incomplete=args.finalize_incomplete,
            )
            if args.limit:
                return
        for held in [False, True]:
            report(args.mode, held=held, judge=paired, incomplete=args.finalize_incomplete)


if __name__ == "__main__":
    try:
        main()
    except Paused as e:
        raise SystemExit(str(e))
