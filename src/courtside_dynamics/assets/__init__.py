"""MJCF model files for the Courtside Dynamics environments."""
from __future__ import annotations

import atexit
import threading
from contextlib import ExitStack
from importlib.resources import as_file, files
from pathlib import Path

_ASSET_STACK = ExitStack()
atexit.register(_ASSET_STACK.close)
_ASSET_LOCK = threading.Lock()
_EXTRACTED_ASSETS: dict[str, str] = {}


def asset_path(name: str) -> str:
    """Return an absolute filesystem path to a bundled MJCF asset.

    Parameters
    ----------
    name:
        File name of the asset, e.g. ``"ball_balance.xml"``.

    Notes
    -----
    MuJoCo's loader requires a real filesystem path. For editable installs
    (``pip install -e .``) the asset is already on disk and we can return
    the path directly. For wheel installs the resource may live inside a
    zip; in that case we materialize it through a process-scoped
    ``ExitStack`` (cleaned up at interpreter exit) so the returned path
    remains valid after this function returns.
    """
    resource = files(__name__).joinpath(name)
    try:
        return str(Path(str(resource)).resolve(strict=True))
    except (FileNotFoundError, OSError):
        with _ASSET_LOCK:
            cached = _EXTRACTED_ASSETS.get(name)
            if cached is not None and Path(cached).is_file():
                return cached
            extracted = _ASSET_STACK.enter_context(as_file(resource))
            resolved = str(Path(extracted).resolve(strict=True))
            _EXTRACTED_ASSETS[name] = resolved
            return resolved


__all__ = ["asset_path"]
