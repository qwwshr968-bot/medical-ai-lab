"""Audit, freeze, run and verify Phase 6 without base-model training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase06_data import LOCK,audit,checked_lock,freeze
    from medical_ai_lab.phase06_run import checked_evaluation,run
    from medical_ai_lab.uci_source import sha256
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for option in ("audit","freeze","run","verify"):
        action.add_argument(f"--{option}",action="store_true")
    args = parser.parse_args()
    if args.audit:
        if LOCK.exists():
            parser.error("Audit evidence is frozen. Use --verify instead.")
        print("OOF candidates",len(audit()["all_oof"]))
    elif args.freeze:
        freeze()
        print(sha256(LOCK))
    elif args.run:
        print("Evaluation variants",len(run()["results"]))
    else:
        checked_lock()
        data = checked_evaluation()
        print("Validation scope",data["validation_counts"],"variants",len(data["results"]),"Test decoded",data["test_decoded"])


if __name__ == "__main__":
    main()
