"""Import direct dependencies and persist the environment checks."""
import importlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.core import OUTPUTS, ROOT, initialize_paths, write_json
    from medical_ai_lab.system import diagnostics, packages

    initialize_paths()
    evidence = OUTPUTS / "environment"
    checks = {}
    aliases = {"scikit-learn": "sklearn", "pyyaml": "yaml", "pytest-cov": "pytest_cov"}
    direct = [line.split("==")[0] for line in
              (ROOT / "requirements.in").read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#")]
    for name in direct:
        try:
            importlib.import_module(aliases.get(name, name))
            checks[name] = True
        except Exception as error:
            checks[name] = f"{type(error).__name__}: {error}"
    result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True,
                            text=True, check=False)
    (evidence / "pip-check.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    (evidence / "packages.json").write_text(json.dumps(packages(), indent=2), encoding="utf-8")
    environment = diagnostics()
    environment.update(imports=checks, pip_check_exit=result.returncode)
    write_json(evidence / "python-environment.json", environment)
    print(json.dumps(environment, ensure_ascii=True, indent=2))
    ok = sys.version_info[:2] == (3, 12) and environment["isolated_venv"] and all(
        value is True for value in checks.values())
    return 0 if ok and result.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
