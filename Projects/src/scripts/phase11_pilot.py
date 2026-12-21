"""Replay one frozen outer fold. Live operation is limited to its text-only controller."""

import argparse
import sys
from contextlib import closing
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from filelock import FileLock

from skinguard.phase11_benchmark import load_snapshots
from skinguard.phase11_collect import manifest
from skinguard.phase11_data import WORK, canonical, digest, load_inputs, read_json
from skinguard.phase11_decision import band, experiment, fingerprint, message
from skinguard.phase11_transport import Ledger, Paused, parameters

RUN = "1dfbd5a10423ec6094cb2583524646eff00daef0a93561aaae92f3ac3a847c7b"
BAND = "c96e67406ea354fcab95c6d9f5d97512330b49e99082d22bdfe403cdc149c12a"
FIXED = "2afa90dabe8f0b6c6aec457cb66bf10060da61723233034ff5c652cd33d2aca7"
PREFIXES = "86c456771bda16ddf98676941de641cf6a770bf05ba71a50441f54c9bd6db348"


def eligible(snap, fixed):
    b = band(snap["rows"], snap["lock"]["k"])
    records = fixed["records"]
    params = {k: v for k, v in fixed.items() if k not in ("records", "signature")}
    if (
        snap["run_id"] != RUN
        or digest(canonical(b).encode()) != BAND
        or fixed["signature"] != FIXED
        or fingerprint(params, records) != FIXED
        or [r["id"] for r in records] != b["ids"]
        or len(records) != 22
    ):
        raise Paused("Pilot cohort or fixed arm changed")
    keys = [
        Ledger.request_key("judge", message(row["history"][: t + 1], b), parameters("judge"))
        for row in records
        for t in range(len(row["hashes"]))
    ]
    if digest(canonical(keys).encode()) != PREFIXES:
        raise Paused("Pilot decision prefixes changed")
    return keys


def decisions(live=False, incomplete=False):
    snap = load_snapshots("full", ["cv1"])[0]
    if snap["run_id"] != RUN:
        raise Paused("Unexpected pilot model")
    lib = manifest(*load_inputs())["cv1"]
    experiment(snap, lib, "full")
    keys = eligible(snap, read_json(WORK / "full" / "cv1" / "arm_A.json"))
    with closing(Ledger()) as ledger:
        if live:
            if sum(r["n"] for r in ledger.stats() if r["stage"] == "p0") != 1538:
                raise Paused("Image ledger changed or missing")
            ledger.restrict_to_pilot(keys)

        def decide(messages):
            if Ledger.request_key("judge", messages, parameters("judge")) not in keys:
                raise Paused("Unexpected decision prefix")
            key, result, hit = ledger.call("judge", messages, live=live)
            if not hit and not live and not incomplete:
                raise Paused("Missing cached decision")
            return key, result, hit

        experiment(snap, lib, "full", judge=decide, finalize_incomplete=incomplete)
        print(ledger.stats())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("decisions", "report"), default="decisions")
    p.add_argument("--live", action="store_true")
    p.add_argument("--finalize-incomplete", action="store_true")
    args = p.parse_args()
    if args.live and (args.stage != "decisions" or args.finalize_incomplete):
        p.error("Network access is limited to the text-only decisions stage")
    with (
        FileLock(str(WORK / "collection.lock"), timeout=0),
        FileLock(str(WORK / "full-decisions.lock"), timeout=0),
    ):
        if args.stage == "decisions":
            decisions(args.live, args.finalize_incomplete)
        else:
            from plot_miccai_figures import figure
            from skinguard.phase11_pilot import publish_pilot

            decisions(incomplete=args.finalize_incomplete)
            publish_pilot(RUN, plot=figure, incomplete=args.finalize_incomplete)


if __name__ == "__main__":
    try:
        main()
    except Paused as e:
        raise SystemExit(str(e))
