"""Import helper for the vendored upstream package.

``.assets/upstream`` is a checkout of the upstream Hunyuan3D code. Its
``hy3dgen.shapegen.__init__`` pulls in optional mesh-editing dependencies that
this project never uses, so ``models/baseline.py`` imports the subpackage
through a stub module that only carries ``__path__``. The same trick is needed
by anything else that imports upstream modules (profiling scripts, tests), so
it lives here once.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".assets/upstream"


def ensure() -> Path:
    """Put the vendored package on ``sys.path`` and register the stub package."""
    path = str(UPSTREAM)
    if path not in sys.path:
        sys.path.insert(0, path)
    if "hy3dgen.shapegen" not in sys.modules:
        shape = ModuleType("hy3dgen.shapegen")
        shape.__path__ = [str(UPSTREAM / "hy3dgen/shapegen")]
        sys.modules["hy3dgen.shapegen"] = shape
    return UPSTREAM
