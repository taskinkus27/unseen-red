"""Code of the unseen-red study. Makes the separately cloned MiniCAGE importable."""

import sys
from pathlib import Path

CYBORG_PLUS_PLUS = Path(__file__).resolve().parents[1] / "external" / "CybORG_plus_plus"

if not (CYBORG_PLUS_PLUS / "mini_CAGE").is_dir():
    raise ImportError(
        f"MiniCAGE not found in {CYBORG_PLUS_PLUS}. Clone CybORG++ there at the commit "
        "named in .gitignore."
    )
if str(CYBORG_PLUS_PLUS) not in sys.path:
    sys.path.insert(0, str(CYBORG_PLUS_PLUS))
