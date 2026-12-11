"""Publish and verify Phase 5 evaluation, scientific figures and acceptance."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.phase05_publish import publish
    from medical_ai_lab.phase05_reports import baseline_review, finish, research_reports
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--draft",action="store_true")
    options.add_argument("--prior-review",action="store_true")
    args = parser.parse_args()
    if args.prior_review:
        baseline_review()
    else:
        bundle = publish()
        rendered = research_reports(bundle)
        if not args.draft:
            finish(bundle,rendered)


if __name__ == "__main__":
    main()
