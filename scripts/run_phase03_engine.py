"""Run Phase 3 synthetic experiments in an independent process."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.resumable import HOME, control, demo, launch, location, reserve
    from medical_ai_lab.synthetic_jobs import execute

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--new-synthetic", action="store_true")
    action.add_argument("--worker")
    action.add_argument("--resume")
    action.add_argument("--pause")
    action.add_argument("--cancel")
    parser.add_argument("--workspace", type=Path, default=HOME)
    parser.add_argument("--fault", choices=("fit", "write"))
    args = parser.parse_args()
    if not location(args.workspace).is_relative_to(HOME.resolve()):
        parser.error("Use the authorized Phase 4 entry point for formal runs")
    if args.worker:
        execute(args.workspace, args.worker, args.fault)
    elif args.new_synthetic:
        run = reserve(demo(), args.workspace)
        launch(run, args.workspace)
        print(run)
    else:
        operation, run = next((key, getattr(args, key)) for key in ("resume", "pause", "cancel")
                              if getattr(args, key))
        control(args.workspace, run, operation)
        if operation == "resume":
            launch(run, args.workspace)


if __name__ == "__main__":
    main()
