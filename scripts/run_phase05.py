"""Freeze, start and control the single authorized Phase 5 run."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.phase05_data import LOCK, OUT, checked_lock, freeze
    from medical_ai_lab.phase05_run import adjust, start, status, worker
    from medical_ai_lab.resumable import ENSEMBLE, inventory
    from medical_ai_lab.uci_source import sha256

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_mutually_exclusive_group(required=True)
    for flag in ("probe", "freeze-config", "start", "status", "verify"):
        sub.add_argument(f"--{flag}", action="store_true")
    for flag in ("worker", "resume", "pause", "cancel"):
        sub.add_argument(f"--{flag}")
    args = parser.parse_args()
    if args.probe:
        from medical_ai_lab.core import write_json
        from medical_ai_lab.phase05_probe import probe
        if LOCK.exists():
            parser.error("The device probe is already bound to a frozen run")
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "DEVICE_PROBE.json", probe())
    elif args.freeze_config:
        freeze()
        print(sha256(LOCK))
    elif args.start:
        print(*start())
    elif args.worker:
        worker(args.worker)
    elif args.status or args.verify:
        run, tasks, attempts = status()
        if args.verify:
            print(checked_lock()["config_sha256"])
            if run:
                tasks, attempts = inventory(ENSEMBLE, run["id"])
        if run:
            from collections import Counter
            print(run["id"], Counter(t["state"] for t in tasks), len(attempts))
            for task in tasks:
                if task["state"] in ("Running","Failed","Interrupted","Invalidated"):
                    print(task["trial"],task["fold"],task["state"],task["reason"])
    else:
        operation, run = next((k,getattr(args,k)) for k in ("resume","pause","cancel") if getattr(args,k))
        adjust(run, operation)


if __name__ == "__main__":
    main()
