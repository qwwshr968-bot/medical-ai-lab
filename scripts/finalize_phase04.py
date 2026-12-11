"""Verify the completed formal checkpoints and publish Phase 4 evidence."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.phase04_publish import prepare_outputs
    from medical_ai_lab.phase04_reports import finalize, write_reports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Publish clinical aggregates before acceptance")
    args = parser.parse_args()
    bundle = prepare_outputs()
    rendered = write_reports(bundle)
    if not args.draft:
        acceptance = finalize(bundle, rendered)
        print(acceptance["git_commit"], acceptance["real_fit_count"], acceptance["tests"]["passed"])


if __name__ == "__main__":
    main()
