import sys
from pathlib import Path

# tests/ holds fixtures.py; the repo root holds the package.
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
