"""Publish Phase 6 reports and verify the requested deliverables."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase06_reports import finish,prepare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft",action="store_true",help="Publish research reports before test and UI verification")
    args = parser.parse_args()
    ready = prepare()
    if not args.draft:
        finish(*ready)


if __name__=="__main__":
    main()
