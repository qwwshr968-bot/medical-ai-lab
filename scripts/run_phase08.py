"""Explicit CLI for the authorized internal holdout, with no training entry point."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase08_access import audit,checked_lock,checkpoint,freeze,inference,status_log
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group(required=True)
    for action in ("audit","freeze","evaluate-holdout","verify"):
        actions.add_argument(f"--{action}",action="store_true")
    args=parser.parse_args()
    if args.audit:
        proof,_,_=audit()
        print("Pre-unseal audit",proof["passed"],"Test payload decoded",proof["test_decoded_by_phase08"])
    elif args.freeze:
        print(freeze()["status"])
    elif args.evaluate_holdout:
        from medical_ai_lab.phase08_evaluate import evaluate
        receipt=inference()
        print("Predictions locked",receipt["attempt"],flush=True)
        print("Evaluation records",len(evaluate()["files"]),flush=True)
    else:
        from medical_ai_lab.phase08_evaluate import verified_results
        checked_lock()
        print("Prediction hash",checkpoint()["files"]["TEST_PREDICTIONS.parquet"],"Access events",len(status_log()))
        print("Evaluation records",len(verified_results()["files"]))


if __name__=="__main__":
    main()
