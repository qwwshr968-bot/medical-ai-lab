"""Publish verified Phase 7C clinical research evidence."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    from medical_ai_lab.phase07c_reports import draft, finish
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft",action="store_true")
    args=parser.parse_args()
    bundle,report=draft()
    if not args.draft:
        finish(bundle,report)


if __name__=="__main__":
    main()
