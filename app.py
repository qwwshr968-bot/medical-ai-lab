"""Local Streamlit entry point."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from medical_ai_lab.ui import main  # noqa: E402

main()
