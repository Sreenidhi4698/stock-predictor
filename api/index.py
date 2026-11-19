"""Vercel entry point for the API.

Vercel's Python runtime looks for files under `api/` and serves each as a
function. It detects an ASGI application exported as `app`, so this file only
has to make the project root importable and re-export the FastAPI instance
that `main.py` already builds.

Everything of substance stays in main.py, which still runs unchanged under
`uvicorn main:app` locally.
"""

import sys
from pathlib import Path

# On Vercel the function's working directory is not the repository root, so
# `import main` fails without this.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import app  # noqa: E402,F401  (re-exported for the runtime)
