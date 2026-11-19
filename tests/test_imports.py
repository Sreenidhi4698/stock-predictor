"""The API must not pull in a pipeline dependency.

requirements.txt is deliberately small so the API fits in a serverless
function's 250MB limit. torch alone is about 2GB. Nothing enforces that at
import time, so this does: if an API module ever grows an import of torch,
transformers, xgboost, scikit-learn, shap, gnews, pandas-ta or optuna, the
deploy would fail on size — this fails first, with a clear reason.
"""
import importlib.abc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("MARKET_DB_URL", "sqlite:///:memory:")

HEAVY = {"torch", "transformers", "xgboost", "sklearn", "shap",
         "gnews", "pandas_ta", "optuna"}
attempted = []


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root in HEAVY:
            attempted.append(name)
            raise ImportError(f"API imported a pipeline-only dependency: {name}")
        return None


sys.meta_path.insert(0, Blocker())

import main  # noqa: E402

routes = [r for r in main.app.routes if hasattr(r, "methods")]
print(f"  main.py imported with {len(HEAVY)} heavy packages blocked")
print(f"  heavy imports attempted : {attempted or 'none'}")
print(f"  routes exposed          : {len(routes)}")

ok = not attempted and len(routes) > 0
print("\nIMPORT TEST PASSED" if ok else "\nIMPORT TEST FAILED")
sys.exit(0 if ok else 1)
