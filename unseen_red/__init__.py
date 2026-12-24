"""Code of the unseen-red study. Makes the separately cloned simulators importable."""

import sys
from pathlib import Path

CYBORG_PLUS_PLUS = Path(__file__).resolve().parents[1] / "external" / "CybORG_plus_plus"

# the folders that hold the packages mini_CAGE and CybORG
for folder in (CYBORG_PLUS_PLUS, CYBORG_PLUS_PLUS / "Debugged_CybORG" / "CybORG"):
    if not folder.is_dir():
        raise ImportError(
            f"{folder} not found. Clone CybORG++ into external/ at the commit named in "
            ".gitignore."
        )
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
