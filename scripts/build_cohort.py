"""Build or verify the authorized cohort; downstream modeling is out of scope."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    import pandas as pd

    from medical_ai_lab.cohort import COHORT_PARENT, PHASE02, build, load_config, verify_cohort
    from medical_ai_lab.cohort_figures import render as render_figures
    from medical_ai_lab.cohort_reports import render as render_reports
    from medical_ai_lab.cohort_stats import export, statistics
    from medical_ai_lab.core import ROOT
    from medical_ai_lab.uci_audit import PHASE01, read_mapping
    from medical_ai_lab.uci_source import MAPPING, RAW, verify

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidate", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    config = load_config()
    source = verify()
    if args.verify:
        manifest = verify_cohort(COHORT_PARENT / config["version"], require_frozen=True)
        if manifest["raw_files"] != source["files"]:
            raise ValueError("Source differs from the frozen cohort source")
        print(json.dumps(manifest, ensure_ascii=True, indent=2))
        return
    if args.candidate and (COHORT_PARENT / config["version"]).exists():
        raise PermissionError("A formal version already exists; a candidate cannot replace its reports")
    path, result = build(freeze=args.freeze)
    manifest = verify_cohort(path, require_frozen=args.freeze)
    tables = statistics(result, read_mapping(RAW / MAPPING),
                        pd.read_csv(PHASE01 / "tables" / "missingness.csv"))
    export(path.relative_to(ROOT), result, tables, manifest)
    render_figures(result["summary"], tables, PHASE02,
                   f"Frozen {manifest['version']}" if args.freeze else "Draft candidate")
    render_reports(result["summary"], tables, manifest, config, PHASE02)
    if verify() != source:
        raise ValueError("Raw sources changed during analysis")
    print(f"{manifest['status']} {manifest['version']}: {manifest['records']:,} encounters, "
          f"{manifest['patients']:,} patients")


if __name__ == "__main__":
    main()
