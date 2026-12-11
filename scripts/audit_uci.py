"""Regenerate Phase 1 aggregate statistics, reports and figures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.uci_audit import export_audit
    from medical_ai_lab.uci_figures import render_figures
    from medical_ai_lab.uci_reports import render_reports

    summary = export_audit()
    render_figures()
    render_reports(summary)
    print(f"{summary['scope']}: {summary['records']:,} encounters; "
          f"{summary['patients']['unique_patients']:,} patients; {summary['fields']} fields")


if __name__ == "__main__":
    main()
