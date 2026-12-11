"""Verify and publish the completed Phase 7B development study."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase07b_reports import finish,prepare
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft",action="store_true")
    args=parser.parse_args()
    bundle=prepare()
    if not args.draft:
        finish(*bundle)


if __name__=="__main__":
    main()
