"""Freeze, run, resume and verify the Phase 7C research plan."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase07c_data import LOCK, freeze
    from medical_ai_lab.phase07c_engine import CHECKPOINTS, adjust, scoped_engine, start, status, verify, worker
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    for key in ("freeze","start","status","verify"):
        options.add_argument(f"--{key}",action="store_true")
    for key in ("worker","pause","resume","cancel"):
        options.add_argument(f"--{key}")
    args = parser.parse_args()
    if args.freeze:
        freeze()
        print(LOCK.name)
    elif args.start:
        print(*start())
    elif args.worker:
        worker(args.worker)
    elif args.status or args.verify:
        row,tasks,attempts = status()
        if row and args.verify:
            verify(CHECKPOINTS,row["id"])
            tasks,attempts = scoped_engine().inventory(CHECKPOINTS,row["id"])
        if row:
            print(row["id"],Counter((t["kind"],t["state"]) for t in tasks),"attempts",len(attempts))
            for task in tasks:
                if task["state"] in ("Running","Failed","Interrupted","Invalidated"):
                    print(task["trial"],task["fold"],task["batch"],task["state"],task["reason"])
    else:
        action,run = next((name,getattr(args,name)) for name in ("pause","resume","cancel") if getattr(args,name))
        adjust(run,action)


if __name__=="__main__":
    main()

