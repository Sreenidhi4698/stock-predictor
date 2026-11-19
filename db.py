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


def _host_of(url):
    """Host portion of a SQLAlchemy URL, lowercased, without port."""
    if "//" not in url:
        return ""
    _, _, rest = url.partition("//")
    _, _, hostpart = rest.rpartition("@")
    host = hostpart.split("/")[0].split("?")[0]
    return host.rsplit(":", 1)[0].strip("[]").lower()


_LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "::1"}


def get_engine(**kwargs):
    """SQLAlchemy engine for the market database.

    Two defaults matter once the database is no longer on the same machine:

    TLS. A managed MySQL (TiDB Cloud and the rest) refuses plaintext
    connections, and PyMySQL does not verify a certificate unless it is given a
    CA bundle. The obvious bundle path is not portable — Ubuntu runners keep it
    at /etc/ssl/certs, Amazon Linux at /etc/pki/tls — so this uses certifi,
    which ships its own and is the same on every host. Applied only when the
    host is remote, so a local MariaDB without TLS still connects, and skipped
    if the URL already configures ssl itself.

    Connection reuse. A pooled connection outlives the request that made it,
    and both a serverless invocation and an idle gateway will have dropped it
    by the time it is handed out again. pool_pre_ping discards dead connections
    instead of raising on first use; pool_recycle retires them before the
    server does.
    """
    url = database_url()
    opts = {"pool_pre_ping": True, "pool_recycle": 280, **kwargs}

    remote = _host_of(url) not in _LOCAL_HOSTS
    if url.startswith("mysql") and remote:
        url, ca = _tls_params(url)
        connect_args = dict(opts.get("connect_args") or {})
        connect_args.setdefault("ssl", {"ca": ca})
        opts["connect_args"] = connect_args

    # SQLite takes neither pooling option.
    if url.startswith("sqlite"):
        opts.pop("pool_recycle", None)

    return create_engine(url, **opts)


def _tls_params(url):
    """Strip any ssl_* query parameters and return (clean_url, ca_path).

    TiDB Cloud's console hands out a URL ending in
    `?ssl_ca=<CA_PATH>&ssl_verify_cert=true&ssl_verify_identity=true`. Passed
    through as query parameters, that connects over TLS but does NOT verify the
    server certificate -- measured against the live instance, a CA bundle that
    never signed TiDB's certificate was accepted without complaint. The same
    bundle supplied through connect_args is correctly refused.

    So the parameters are moved rather than trusted: an ssl_ca that points at a
    real file is kept and used on the path that verifies, and anything else
    (including the literal <CA_PATH> placeholder) falls back to certifi.
    """
    if "?" not in url:
        return url, _ca_bundle()

    from urllib.parse import parse_qsl, urlencode

    base, _, query = url.partition("?")
    pairs = parse_qsl(query, keep_blank_values=True)
    kept = [(k, v) for k, v in pairs if not k.lower().startswith("ssl")]
    ca = next((v for k, v in pairs if k.lower() == "ssl_ca"), None)

    if not ca or not os.path.isfile(ca):
        ca = _ca_bundle()

    clean = base + ("?" + urlencode(kept) if kept else "")
    return clean, ca

def _ca_bundle():
    """Path to a CA bundle that exists on every host this runs on."""
    try:
        import certifi
        return certifi.where()
    except ImportError:
        # Fall back to the platform store rather than failing outright.
        for path in ("/etc/ssl/certs/ca-certificates.crt",
                     "/etc/pki/tls/certs/ca-bundle.crt"):
            if os.path.exists(path):
                return path
        raise RuntimeError(
            "A TLS connection needs a CA bundle. Install certifi "
            "(pip install certifi) or set MARKET_DB_URL to a URL that "
            "configures ssl_ca itself."
        )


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
