"""Allow gunicorn backend.app:app with the historical sibling imports."""
import sys
from pathlib import Path
p=str(Path(__file__).resolve().parent)
if p not in sys.path:sys.path.insert(0,p)
