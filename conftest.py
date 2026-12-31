"""Put the repo root on sys.path so the tests can `import src...` the same way
the experiments do."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
