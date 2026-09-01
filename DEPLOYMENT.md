# Deployment

The UI runs on Vercel. The API, database and nightly pipeline run on your own
Windows machine. That split works, but three things have to line up or the app
loads and every panel fails.

## The three things that break it

**1. HTTPS is not optional.** Vercel serves the page over `https`. A browser
refuses to let an `https` page call an `http` endpoint — mixed content. It fails
silently in the console, not with a useful error. So the backend must be reached
over `https`, which means a tunnel.

**2. CORS must name the Vercel origin.** The API defaults to `*`, which works
but is open to anyone who finds the tunnel URL. Set `ALLOWED_ORIGINS`.

**3. Your machine must be awake.** Vercel is always up; your API is not. When
the PC sleeps, the site loads and every panel shows its error state. That is
expected, not a bug.

---

## Backend (your machine)

### Start the API

```powershell
cd "D:\Workspace\Stock Predictor"
$env:ALLOWED_ORIGINS = "https://your-app.vercel.app,http://localhost:3000"
py -3.13 -m uvicorn main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` matters: bound to `127.0.0.1` the tunnel cannot reach it.

### Expose it over HTTPS

Free options, any one of them:

```powershell
ngrok http 8000                          # simplest; free tier rotates the URL
cloudflared tunnel --url http://localhost:8000   # free, more stable
tailscale funnel 8000                    # if you already use tailscale
```

Copy the `https://...` URL it prints.

> The free ngrok tier serves an HTML interstitial to browsers instead of your
> JSON. The frontend already sends `ngrok-skip-browser-warning: true` on every
> request to bypass it.

### Confirm it is reachable

```bash
curl https://your-tunnel-url/api/health
```

Expect `"status": "ok"`, `"database": true`, and a recent `latest_bar`. If
`database` is false, MariaDB is not running.

---

## Frontend (Vercel)

In **Project Settings → Environment Variables**:

| Name | Value |
|---|---|
| `NEXT_PUBLIC_API_BASE` | `https://your-tunnel-url/api` |

Include the `/api` suffix. It must be `https`.

`NEXT_PUBLIC_*` variables are baked in at build time, so **redeploy after
changing it** — editing the variable alone does nothing.

The Vercel project builds from `quant-frontend/`, which is its own git
repository. The backend repository is separate and is not deployed anywhere.

---

## When the tunnel URL changes

The free ngrok tier issues a new URL each restart. Every time it does:

1. Update `NEXT_PUBLIC_API_BASE` in Vercel
2. Redeploy
3. Update `ALLOWED_ORIGINS` only if the *Vercel* domain changed

Cloudflare Tunnel with a named tunnel avoids this entirely and is also free.

---

## Diagnosing a broken deployment

Work down this list; it is ordered by how often each one is the cause.

| Symptom | Cause |
|---|---|
| Every panel shows its error state | API down, PC asleep, or tunnel stopped |
| Console: "Mixed Content" | `NEXT_PUBLIC_API_BASE` is `http`, must be `https` |
| Console: CORS policy | `ALLOWED_ORIGINS` does not list the Vercel domain |
| JSON parse error, 200 status | ngrok interstitial — check the skip header is sent |
| Health says `database: false` | MariaDB is not running |
| Data is days stale | Nightly job failed: `py -3.13 run_pipeline.py --history` |

The frontend surfaces a specific message for network failures rather than
"Failed to fetch", naming all three likely causes.

---

## Security note

This exposes an API with no authentication to the public internet for as long as
the tunnel is up. It is read-mostly, but `POST /api/portfolio/transaction` and
`POST /api/asset/jit-trigger` are writable by anyone with the URL. Setting
`ALLOWED_ORIGINS` stops a *browser* on another site from calling it; it stops
nothing else, because CORS is a browser policy, not a server one.

Roadmap task 8.6 covers real authentication. Until then, prefer a tunnel you
stop when you are not using it.
