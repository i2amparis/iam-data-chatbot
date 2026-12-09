# Public endpoint authentication (production, observed 2026-12-09)

This note records what the deployed Python chatbot (`https://chat.iamparis.eu`, revision `be86ae3`) accepts without a credential, and the options for closing that gap. Nothing in production was changed while writing it.

## What was observed

Each check was a read-only request from outside the server:

| Endpoint | Without a key | Why |
|---|---|---|
| `GET /health` | 200, readiness only | Public by design |
| `POST /query` | 200, full answers | `IAM_API_KEY` is not set, so no key is required |
| `GET /status` | 200, build digest, cache counts, source identity summary | Same setting |
| `GET /api/v1/capabilities`, `POST /api/v1/discovery` | 503 `NOT_READY` | `IAM_DISCOVERY_API_KEY` is not set, so Discovery is off. This is the safe state until the assistant is connected. |

The production configuration contains only `OPENAI_API_KEY`, `REST_API_FULL`, `REST_MODELS_URL` and Dokku's own settings. I listed key names only; no values were read.

## Why it matters

- **Cost.** Production answers with OpenAI models, and anyone who finds the URL can send questions that are paid for by the project.
- **Rate limit.** The limit is 30 requests a minute per client address. Behind the Dokku proxy, every client appears with the proxy's address unless `IAM_TRUST_PROXY=1` is set. So either all users share one 30-a-minute allowance, or (with the setting but a proxy that passes on a client-supplied `X-Forwarded-For`) the limit can be bypassed. Which of the two applies depends on the proxy configuration, which has not been checked.
- **Information.** `/status` exposes build and cache details. This is not secret, but it is more than a public page needs.

## What not to do

Do not put `IAM_API_KEY` (or the Discovery key) into the browser frontend. Anything shipped to a browser is public, so the key would protect nothing and would have to be rotated.

## Options, from smallest change

1. **Bound abuse while `/query` stays public.**
   - Confirm that the Dokku nginx sets `X-Forwarded-For` from the connecting address and does not pass on the client's value.
   - Then set `IAM_TRUST_PROXY=1`, so the per-client limit applies to real clients.
   - Choose `IAM_RATE_LIMIT_PER_MINUTE` deliberately.
   - Set a spending limit on the OpenAI key.
2. **Server-side relay.** The public page calls a small backend it already trusts, which adds `X-API-Key` server-side and forwards to `/query`. Then set `IAM_API_KEY` on the Python app. The browser never sees the key, and `/status` is protected by the same setting.
3. **Use the assistant as the only public front end.** The TypeScript assistant already calls Python server-to-server with a key (Discovery). If `/query` is no longer needed publicly, set `IAM_API_KEY` and leave the Python app reachable only by trusted callers.

Each option is a production configuration change, to be made by the maintainer after testing on a staging app. This note does not make any of them.
