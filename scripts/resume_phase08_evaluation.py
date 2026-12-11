"""Recover Phase 8 aggregate analysis without reopening the holdout."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

if __name__=="__main__":
    from medical_ai_lab.phase08_recovery import recover
    print("Evaluation records",len(recover()["files"]))
