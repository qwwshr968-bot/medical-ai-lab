"""Capture the command, wall time, pytest counts and process output."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--evidence-phase", choices=("phase03", "phase04", "phase05", "phase06", "phase07b", "phase07c", "phase08"), default="phase03")
args, pytest_args = parser.parse_known_args()
evidence = root / "outputs" / args.evidence_phase / "test_evidence"
evidence.mkdir(parents=True, exist_ok=True)
xml = evidence / "pytest.xml"
xml.unlink(missing_ok=True)
command = [sys.executable, "-m", "pytest", "--cov=medical_ai_lab", "--cov-report=term-missing",
           f"--junitxml={xml.relative_to(root).as_posix()}", *pytest_args]
if args.evidence_phase in {"phase07c","phase08"}:
    command.append(f"--cov-report=json:{(evidence / 'coverage.json').relative_to(root).as_posix()}")
env = os.environ.copy()
env.update({"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "PYTHONIOENCODING": "utf-8"})
start = perf_counter()
result = subprocess.run(command, cwd=root, capture_output=True, encoding="utf-8",
                        errors="replace", check=False, env=env)
elapsed = perf_counter() - start
log = subprocess.list2cmdline(command) + "\n" + result.stdout + result.stderr
(evidence / "pytest.log").write_text(log, encoding="utf-8")
counts = {}
if xml.is_file():
    suite = ElementTree.parse(xml).getroot().find("testsuite")
    counts = {key: int(suite.attrib[key]) for key in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - sum(counts[key] for key in ("failures", "errors", "skipped"))
summary = counts | {"command": command, "exit_code": result.returncode, "wall_seconds": elapsed}
(evidence / "pytest-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
raise SystemExit(result.returncode)
