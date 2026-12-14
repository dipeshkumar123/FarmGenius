# Security Policy — FarmGenius

## Reporting a vulnerability

Do not open a public issue for security problems. Report privately to the maintainers (repository security
advisory) with: affected endpoint/file, reproduction steps, impact, and any suggested fix. You will get an
acknowledgement within 72 hours. Please do not access other users' data, run destructive tests, or use
production credentials while reproducing.

## Supported versions

Only the current `main` branch is supported. Deployments should track `main` and rebuild the API container on
every release.

## ⚠️ Required operator action: rotate leaked credentials

The repository's git history still contains a root `.env` file (added in commit `9c3fcb7`, deleted in
`2203bb3`) with **live-looking third-party keys**, and `.env.vercel` contained a Vercel OIDC token. The files are
no longer tracked after this remediation, but **history is not rewritten automatically** and any clone made
before the fix may contain them.

Rotate/revoke every credential that ever appeared in the repository's history:

| Credential | Where it appeared | Action |
|---|---|---|
| data.gov.in API key (`PRICE_API_KEY`) | git history (root `.env`) | Regenerate in the data.gov.in account; revoke the old key |
| OpenRouter / DeepSeek key (`DEEPSEEK_API_KEY`) | git history (root `.env`) | Revoke at openrouter.ai, issue a new key, check usage/billing for abuse |
| WeatherAPI key (`WEATHER_API_KEY`) | git history (root `.env`) | Regenerate in the WeatherAPI dashboard |
| MongoDB connection URI | git history (root `.env`) | Rotate the database user password; restrict network access |
| Vercel OIDC token (`VERCEL_OIDC_TOKEN`) | `.env.vercel` at HEAD | Delete the token in Vercel (Project → Settings → Tokens / `vercel env pull` is local-only); re-link the project |
| Supabase service-role key / JWT secret / DB password (`backend/.env`, untracked) | local working tree only | Rotate immediately if the machine or any backup/image was shared; never commit |

After rotating:

1. Purge the files from history so future clones cannot recover them:

   ```bash
   pip install git-filter-repo
   git filter-repo --path .env --path .env.vercel --path data/users.db \
     --path data/history/ --invert-paths
   git push --force --all && git push --force --tags
   ```

   Coordinate with every collaborator — force-pushing rewrites shared history.

2. Enable **Secret scanning** and **Push protection** on the GitHub repository.
3. Add a pre-commit secret scan (`gitleaks protect --staged`) — CI already runs `gitleaks` (see
   `.github/workflows/ci.yml`).

## Secrets handling in this codebase

- Real secrets live only in the environment (`.env` locally, platform env vars in production). `.env*` is
  git-ignored; `.env.example` contains placeholders only.
- `JWT_SECRET_KEY` is **required** in production (≥ 32 chars). The API refuses to start with `ENV=production`
  unless it is set; development generates an ephemeral random secret and warns loudly.
- No secret is ever returned by an API response. OTP codes are hashed at rest and are never echoed to clients;
  enable `OTP_DEBUG_LOG=true` only on a developer machine to log them server-side.
- External API keys are only sent in request headers, never in URLs or logs.

## Application security model

- **AuthN:** HS256 JWT (`iss=farmgenius`, `aud=farmgenius-web`, 24 h). Bearer token required for `/my/*`,
  `/admin/*` and used optionally for `/chat`. Tokens are validated on every request against the database user
  record; deactivated users are rejected.
- **AuthZ:** role hierarchy `farmer < expert < admin`. Admin endpoints require admin. User-scoped resources are
  resolved **only** from the token subject — client-supplied ids are ignored.
- **OTP:** 6-digit code, 5-min TTL, single use, max 5 attempts, 60-s resend cooldown, hashed storage, generic
  response messages. Demo login is disabled in production (`ALLOW_DEMO=false`).
- **Rate limiting:** in-memory sliding-window limiter (auth/OTP strictly limited). For multi-worker deployments
  use one worker per instance or front the API with a distributed limiter (documented limitation).
- **Uploads:** 5 MB max, jpg/png/webp only, magic-byte + Pillow verification, decompression-bomb guard.
- **CORS:** explicit allow-list from `CORS_ORIGINS` (no regex, no wildcard with credentials).
- **Errors:** stable envelope `{"error":{"code","message","request_id"}}`; internals are logged, never returned.
- **Headers:** `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, HSTS in
  production. API docs are disabled when `ENV=production`.

## Deployment hardening checklist

- [ ] `ENV=production`, `DEBUG=false`, `ALLOW_DEMO=false`
- [ ] `JWT_SECRET_KEY` from a secret manager (32+ random bytes)
- [ ] `DATABASE_URL` points at managed Postgres with TLS; least-privilege role; automated backups
- [ ] `CORS_ORIGINS` set to the exact frontend origin(s)
- [ ] TLS terminated in front of the API; HSTS enabled
- [ ] Container runs as non-root, read-only root filesystem where possible, no `.env` baked into the image
- [ ] Rate limiting placed at the edge as well (CDN/WAF) for multi-instance deployments
- [ ] CI green; dependency and container scanning enabled; logs shipped without PII
- [ ] Rotate keys on a schedule and immediately on any suspected exposure

## PII

User records contain email, phone, district/state, farm size and preferences. They are never logged in full;
analytics endpoints expose only aggregate counts. Data deletion: `DELETE /api/admin/users/{id}` deactivates the
account; hard deletion is an operator task (documented in the README).
