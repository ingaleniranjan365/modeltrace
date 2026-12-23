"""The IOI patching experiment with the s2 corruption: only the repeated name changes, so the right answer flips and
every other token is identical. The residual-stream table then shows where the information travels cleanly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ioi_patching  # noqa: E402

if __name__ == "__main__":
    sys.argv += ["--corruption", "s2"]
    ioi_patching.main()
