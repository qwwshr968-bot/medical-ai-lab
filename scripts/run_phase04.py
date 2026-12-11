"""Freeze and run the authorized Phase 4 development baselines."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.phase04_data import LOCK, check_lock, freeze
    from medical_ai_lab.phase04_run import change_run, execute, registered, start
    from medical_ai_lab.resumable import FORMAL, inventory
    from medical_ai_lab.uci_source import sha256

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze-config", action="store_true")
    action.add_argument("--start", action="store_true")
    action.add_argument("--worker")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--pause")
    action.add_argument("--cancel")
    action.add_argument("--resume")
    args = parser.parse_args()
    if args.freeze_config:
        freeze()
        print(sha256(LOCK))
    elif args.start:
        print(*start())
    elif args.worker:
        execute(args.worker)
    elif args.verify:
        check_lock()
        print(sha256(LOCK))
        if row := registered():
            tasks, attempts = inventory(FORMAL, row["id"])
            print(row["id"], sum(t["state"] == "Completed" for t in tasks), len(tasks), len(attempts))
    else:
        operation, run = next((key, getattr(args, key)) for key in ("resume", "pause", "cancel")
                              if getattr(args, key))
        change_run(run, operation)


if __name__ == "__main__":
    main()
