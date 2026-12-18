import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

    runpy.run_path(
        str(root / "src" / "cancel_model.py"),
        run_name="__main__",
    )
