"""Freeze, run and verify the single Phase 7B nested experiment."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase07b_data import LOCK,OUT,checked_lock,freeze
    from medical_ai_lab.phase07b_run import adjust,start,status,worker
    from medical_ai_lab.resumable import NESTED,inventory
    from medical_ai_lab.uci_source import sha256
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for flag in ("probe","freeze","start","status","verify"):
        actions.add_argument(f"--{flag}",action="store_true")
    for flag in ("worker","pause","resume","cancel"):
        actions.add_argument(f"--{flag}")
    args = parser.parse_args()
    if args.probe:
        from medical_ai_lab.core import write_json
        from medical_ai_lab.phase05_probe import probe
        if LOCK.exists():
            parser.error("The current device evidence is frozen")
        OUT.mkdir(parents=True,exist_ok=True)
        write_json(OUT/"DEVICE_PROBE.json",probe())
    elif args.freeze:
        freeze()
        print(sha256(LOCK))
    elif args.start:
        print(*start())
    elif args.worker:
        worker(args.worker)
    elif args.status or args.verify:
        if args.verify:
            checked_lock()
        row,tasks,attempts = status()
        if row and args.verify:
            tasks,attempts = inventory(NESTED,row["id"])
        if row:
            print(row["id"],Counter((t["kind"],t["state"]) for t in tasks),"attempts",len(attempts))
            for task in tasks:
                if task["state"] in ("Running","Failed","Interrupted","Invalidated"):
                    print(task["trial"],task["batch"],task["fold"],task["state"],task["reason"])
    else:
        action,run = next((flag,getattr(args,flag)) for flag in ("pause","resume","cancel") if getattr(args,flag))
        adjust(run,action)


if __name__=="__main__":
    main()
