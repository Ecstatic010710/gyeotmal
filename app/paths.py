"""Locate bundled assets and the inference pipeline for both supported layouts.

* Source checkout: ``<repo>/app/live_gui.py`` with ``<repo>/assets`` and ``<repo>/pipeline``.
* Release archive: ``orin-reader/live_gui.py`` with ``orin-reader/assets`` and
  ``orin-reader/pipeline`` side by side (the flat layout ``scripts/build_release.py`` writes).

Standard library only, so it can be imported without the GUI dependencies.
"""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent


def find_root(app_dir=APP_DIR):
    """Return the folder that holds ``assets/``: the app folder itself (flat release)
    or its parent (source checkout). Falls back to the source-checkout layout."""
    app_dir = Path(app_dir)
    for candidate in (app_dir, app_dir.parent):
        if (candidate / "assets").is_dir():
            return candidate
    return app_dir.parent


REPO_ROOT = find_root()
ASSETS_DIR = REPO_ROOT / "assets"
LOGO_DIR = ASSETS_DIR / "logo"
FONT_DIR = ASSETS_DIR / "fonts"
CHIME_FILE = ASSETS_DIR / "sounds" / "chime.wav"
DEFAULT_PIPELINE = REPO_ROOT / "pipeline"
