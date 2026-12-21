"""Re-export engine normalize for scoring (scoring may import engine; engine must not import gold/scoring)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from engine.normalize import *  # noqa: F401,F403
