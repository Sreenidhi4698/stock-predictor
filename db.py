"""
Database connection — the single place the credential is resolved.

Why this exists
---------------
The connection string was written out in 20 places across 19 files: seven with
the password hardcoded outright, thirteen as the default of an environment
lookup, which is the same thing with extra steps. Committing that to a
repository advertises the password, and scrubbing it from history afterwards is
considerably more work than not putting it there.

It also blocked moving the nightly job to GitHub Actions, where the connection
string has to arrive as a secret rather than be baked into the source.

Resolution order
----------------
1. MARKET_DB_URL in the environment  — how CI and any host will supply it
2. a .env file beside this module    — how local development supplies it
3. nothing: raise, with instructions

There is deliberately no working fallback. A default that happens to connect is
how a credential ends up in source in the first place, and a silent default is
also how a job quietly writes to the wrong database.

Usage
-----
    from db import get_engine
    engine = get_engine()
"""

import os
from pathlib import Path

from sqlalchemy import create_engine

ENV_VAR = "MARKET_DB_URL"
_ENV_FILE = Path(__file__).resolve().parent / ".env"

_cached_url = None


def _read_env_file(path=_ENV_FILE):
    """Minimal KEY=VALUE reader.

    Deliberately not python-dotenv: this needs to work on a bare CI runner with
    nothing installed beyond the project's real dependencies.
    """
    if not path.exists():
        return {}
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            out[key.strip()] = value
    return out


def database_url():
    """Resolve the connection string, or explain how to provide one."""
    global _cached_url
    if _cached_url:
        return _cached_url

    url = os.environ.get(ENV_VAR)
    if not url:
        url = _read_env_file().get(ENV_VAR)

    if not url:
        raise RuntimeError(
            f"{ENV_VAR} is not set.\n\n"
            f"Local development — create a .env file beside db.py:\n"
            f'    {ENV_VAR}=mysql+pymysql://USER:PASSWORD@localhost:3306/market_data\n'
            f"  (.env is gitignored; see .env.example for the format)\n\n"
            f"CI or a host — set it as an environment variable or secret:\n"
            f'    $env:{ENV_VAR} = "mysql+pymysql://..."      # PowerShell\n'
            f'    export {ENV_VAR}="mysql+pymysql://..."       # bash\n'
        )
    _cached_url = url
    return url


def get_engine(**kwargs):
    """SQLAlchemy engine for the market database."""
    return create_engine(database_url(), **kwargs)


def safe_url():
    """The URL with the password masked — for logs and health endpoints."""
    try:
        url = database_url()
    except RuntimeError:
        return "<unset>"
    if "@" not in url or "//" not in url:
        return url
    scheme, _, rest = url.partition("//")
    creds, _, host = rest.rpartition("@")
    if ":" in creds:
        user, _, _pw = creds.partition(":")
        creds = f"{user}:***"
    return f"{scheme}//{creds}@{host}"
