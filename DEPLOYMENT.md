# Deployment

Nothing runs on your PC. Three free services carry the whole system:

| Part | Runs on | Free tier |
|---|---|---|
| Database | TiDB Cloud Starter | 5 GiB storage, 50M request units/month |
| Nightly pipeline | GitHub Actions | free on a public repo; 2,000 minutes/month on a private one |
| API | Vercel Functions | same project type as the UI |
| UI | Vercel | already deployed |

The pipeline is the only heavy part. A weekday run takes 70 to 125 minutes, about
2,000 a month, which is the whole private allowance. On 30 Dec 2026 it ran out,
and GitHub refused to start the pipeline and the watchdog alike.

> **Public repository.** The backend repo is public for that reason. Three
> things follow from it:
>
> - **Actions logs are public.** Nothing about holdings may be printed in a
>   workflow. `exits.py` and `digest.py` withhold it when `GITHUB_ACTIONS` is set.
> - **Schedules stop after 60 days without activity.** `track-record.yml` commits
>   the scorecard every Sunday, which is useful history and also that activity.
> - **Secrets live in GitHub and Vercel settings only,** never in the tree.
>
> The UI repo can stay private: it uses no Actions minutes.

---

## 1. Database — TiDB Cloud Starter

TiDB speaks the MySQL wire protocol, so SQLAlchemy, PyMySQL and every query in
this project work unchanged.

> **The tier was renamed.** What used to be "TiDB Serverless" is now **TiDB
> Cloud Starter**, and what it creates is an *instance*, not a cluster. The
> console says Starter.

### Free quota, and the catch

Each instance gets **5 GiB row storage, 5 GiB columnar, and 50 million Request
Units per month**. (The 25 GiB / 250M figure quoted in some places is the
*organization* total across five instances, not what one database gets.)

Storage is not the problem — five years of bars for ~500 tickers plus the
bhavcopy history lands well under 5 GiB. **Request Units are.** TiDB charges
RUs for writes, and roughly: three storage replicas per row, two write requests
per RU, 2 KiB of payload per RU. Call it ~2 RU per row upserted, as a floor.

The nightly pipeline currently re-fetches `range: '5y'` and re-upserts every
bar, then `features.py` upserts every indicator over all history again — about
1.16M row-writes a night. At ~2 RU each that is ~2.3M RU per run, and over 22
weekdays **roughly 50M RU, which is the entire monthly quota**.

So before the first scheduled run settles in, make ingestion incremental:
fetch the recent window and recompute only the tail. That is roadmap task 8.1,
which was deprioritised on runtime grounds — it is only 6% of the clock — but
on a metered database the calculus flips. It is not about the 20 minutes, it is
about staying inside the free tier.

Until that lands, watch the usage panel in the TiDB console after the first few
runs rather than assuming it fits.

### Creating it

1. Sign up at <https://tidbcloud.com>. New accounts get a default Starter
   instance called `Instance0` — you can use that instead of creating one.
2. Otherwise click **Create Resource**; **Starter** is selected by default.
   Name it, pick the provider and region, and click **Create**. It takes about
   30 seconds.
3. **Region: choose Singapore (`ap-southeast-1`)** — it is the closest offered
   to India, and it is where the Vercel function should also run so the API is
   not crossing an ocean for every query. The other options are Oregon,
   N. Virginia, Tokyo, Frankfurt and São Paulo.
4. Create a database named `market_data` (the SQL Editor in the console is the
   quickest way: `CREATE DATABASE market_data;`).
5. Click **Connect**, choose **SQLAlchemy** → **PyMySQL** in the *Connect With*
   list, and **Generate Password** if you have not already. Build the URL:

```
mysql+pymysql://USER:PASSWORD@HOST:4000/market_data
```

**Paste the URL without the `?ssl_...` query string.** The console appends
`?ssl_ca=<CA_PATH>&ssl_verify_cert=true&ssl_verify_identity=true`. Keeping it is
not merely redundant — measured against the live instance, that form connects
over TLS but does **not** verify the server certificate: a CA bundle that never
signed TiDB's certificate was accepted without complaint. The same bundle passed
through `connect_args` is correctly refused.

`db.py` now defends against this. It strips any `ssl_*` parameters out of the URL
and supplies the CA itself — `certifi`'s bundle, because the OS path differs
between the Actions runner and Vercel — on the code path that genuinely verifies.
An `ssl_ca` pointing at a file that really exists is still honoured; the literal
`<CA_PATH>` placeholder falls back to certifi. Either way a forged certificate is
refused.

If the password contains `@`, `:`, `/` or `#`, percent-encode it, or the URL
will parse with the wrong host.

### Moving your existing data

Only three tables cannot be rebuilt from public sources — your prediction
track record, your trades, and the thesis snapshots behind them. Everything
else the pipeline regenerates.

With the old MariaDB running, once:

```bash
py -3.13 export_irreplaceable.py
```

It writes `export/irreplaceable_<timestamp>.json` and prints the path. `--out`
takes a directory, not a filename.

Then against the new database:

```bash
MARKET_DB_URL="mysql+pymysql://..." py -3.13 import_irreplaceable.py export/irreplaceable_<timestamp>.json --create-schema
```

`--create-schema` creates the three tables first, which a fresh database
needs — the importer only inserts. Add `--dry-run` to see what it would do
without writing anything (that skips schema creation too).

The importer is idempotent — running it twice inserts nothing the second time —
so a half-finished run is safe to repeat.

---

## 2. Pipeline — GitHub Actions

`.github/workflows/nightly.yml` is already in the repository.

In **Settings → Secrets and variables → Actions**, add:

| Secret | Value |
|---|---|
| `MARKET_DB_URL` | the TiDB URL above |

The run must start after the NSE close settles (16:00 IST) and finish before the
next close (15:30 IST), because that close is what the next-day ranges predict.
GitHub starts scheduled jobs 6–7 hours late on a normal day, so the workflow has
six start times on weekdays and `run_due.py` lets one through. Seeing several
short runs a day in the Actions tab is normal.

> **Read `run_due.py` before changing the times.** Runs that start after about
> 17:40 UTC find the day's closing prices blank at Yahoo. This was measured, not
> guessed.

**First run.** Trigger it by hand from the Actions tab (`Run workflow`). The
cold start backfills five years of prices and the full bhavcopy history, which
takes far longer than a nightly run — the timeout is set to 180 minutes for
this reason. Later runs take 70–125 minutes.

Each run writes a stage-by-stage timing table to the run summary and uploads
`logs/` as an artifact kept for 14 days.

---

## 3. API — Vercel

The backend repository deploys as its own Vercel project, separate from the UI.

There is nothing to configure for routing. Vercel's Python runtime looks for a
FastAPI instance named `app` at a set of known entrypoints — `app.py`,
`index.py`, `server.py`, `main.py`, `wsgi.py` or `asgi.py`, at the root or
inside `src/` or `app/` — and `main.py` already defines one. Every request is
routed to it, so the app deploys as it runs locally.

An earlier version of this file described an `api/index.py` shim and a
`vercel.json` with rewrites. Both have been removed: they were written from
memory, they were the one part of the migration that could not be tested
locally, and the documented setup does not need them.

- `requirements.txt` is the API's dependency list, and deliberately small. The
  Python bundle limit is 500 MB uncompressed and torch alone is about 2 GB, so
  the modelling and NLP stack lives in `requirements-pipeline.txt` and is
  installed only by the nightly job.

  This split is load-bearing. `main.py` is verified to import with torch,
  transformers, xgboost, scikit-learn, shap, pandas-ta and optuna all
  blocked, and `tests/test_imports.py` enforces it in CI. If an API module ever
  imports one of them, the test fails before the deploy does.

- `.python-version` pins 3.13. Vercel defaults to 3.12 otherwise.

### Setting it up

1. In Vercel, **Add New → Project**, and import the backend repository.
2. Leave the framework preset on whatever it detects; it reads
   `requirements.txt` and recognises FastAPI.
3. Add the environment variables below, then deploy.

| Name | Value |
|---|---|
| `MARKET_DB_URL` | the TiDB URL, with no `?ssl...` query string |
| `WRITE_KEY` | a long random string you invent |
| `ALLOWED_ORIGINS` | `https://your-ui.vercel.app` |

Check it with:

```bash
curl https://your-api.vercel.app/api/health
```

Expect `"database": true` and a recent `latest_bar`.

### Region

Put the function in Singapore (`sin1`), the same region as the TiDB instance.
The default is US East, which would send every query across the Pacific and
back for a database and a reader that are both in Asia.

### Cold starts

A serverless function sleeps when idle, and importing pandas takes a second or
two, so the first request after a quiet period is slow and the rest are not.
`db.py` sets `pool_pre_ping` and `pool_recycle`, so a connection that died
while the function slept is discarded rather than raising on first use.

## 4. UI — Vercel

| Name | Value |
|---|---|
| `NEXT_PUBLIC_API_BASE` | `https://your-api.vercel.app/api` |

Include the `/api` suffix, and use `https`. `NEXT_PUBLIC_*` values are baked in
at build time, so **redeploy after changing it** — editing the variable alone
does nothing.

The UI builds from `quant-frontend/`, which is its own git repository.

---

## Holdings, trades and the write key

Market data is open. Seeing your holdings and recording a trade both require the
`WRITE_KEY` you set on the API, sent as an `X-Write-Key` header. `/api/today` is
open but leaves out anything about holdings unless the key is sent.

If `WRITE_KEY` is unset, both are refused with 503 rather than left open.
Failing closed is the only safe default for a credential that might simply not
have been configured yet.

**The key is never stored in the deployment.** It cannot go in a
`NEXT_PUBLIC_*` variable, because those are inlined into the JavaScript bundle
and would be published to anyone who opens the site. Nor does a server-side
proxy help: that would just be an unauthenticated write endpoint on a public
URL — the same hole wearing a hat.

Instead the Portfolio page asks for it once and keeps it in that browser's
`localStorage`. Enter it on each device you use. "Forget the
write key on this device" clears it.

CORS is not a substitute. `ALLOWED_ORIGINS` stops a *browser* on another site
from calling the API; it stops nothing else, because CORS is a browser policy,
not a server one.

---

## Shutting down the old setup

Once the first cloud pipeline run succeeds and the UI reads from it:

1. Disable both Windows scheduled tasks (needs an elevated prompt):
   ```powershell
   Disable-ScheduledTask -TaskName "Nexus Quant Nightly Update"
   Disable-ScheduledTask -TaskName "Nexus Quant Weekly Optimizer"
   ```
   `Disable-` rather than `Unregister-` so they can be switched back on if the
   cloud run turns out to need them. Replace with `Unregister-ScheduledTask
   -TaskName "..." -Confirm:$false` once you are sure.
2. Stop the MariaDB container.
3. Keep the export file until you have confirmed your trades and prediction
   history are present in the new database. It is the only copy of data that
   cannot be rebuilt — and it is gitignored, so it will not travel with the
   repository. Put a copy somewhere that is backed up.

---

## Diagnosing a broken deployment

Ordered by how often each is the cause.

| Symptom | Cause |
|---|---|
| Every panel shows its error state | API deploy failed, or `MARKET_DB_URL` is wrong on the API project |
| Health says `database: false` | Wrong credentials, or the TiDB cluster is paused |
| Console: "Mixed Content" | `NEXT_PUBLIC_API_BASE` is `http`; it must be `https` |
| Console: CORS policy | `ALLOWED_ORIGINS` does not list the UI domain |
| Portfolio is locked with no key box (503) | `WRITE_KEY` is not set on the API project |
| Portfolio rejects the key (401) | The key in this browser does not match the server's |
| Data is days stale | Check the Actions tab — the nightly run failed or was skipped |
| Deploy fails on function size | Something in the API import path pulled in a pipeline dependency |

`GET /api/health` reports database reachability and the latest bar. It is public,
so it never names the database or its user; the reason for a failed connection
is in the Vercel function log.

---

## What this does not solve

The write key is a shared secret, not authentication. Anyone holding it can
record trades. That is proportionate for a single-user app, but it is not a
login, and the roadmap still carries real authentication as an open task.
