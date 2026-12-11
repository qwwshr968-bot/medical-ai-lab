"""Acquire or verify the pinned official Phase 1 source."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.uci_source import acquire, verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify local bytes without network")
    args = parser.parse_args()
    print(json.dumps(verify() if args.verify else acquire(), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
