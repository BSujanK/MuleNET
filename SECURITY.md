# Security

## Reporting a problem

Report security problems privately through this repository's Security tab ("Report a vulnerability"), not in a public
issue. Include the commit, the steps to reproduce and what an attacker gains.

## How the dashboard is meant to run

MuleNet is a research prototype on synthetic data. The dashboard runs on one analyst's machine and has no login, so
anyone who can reach its ports can read every account and transfer and write to the case log. Do not expose it to a
network or put real customer data in it.

What the code does to keep it local:

- The API listens on 127.0.0.1 and the Next.js server on localhost (`scripts/dev.mjs`, `npm start`).
- The API answers only requests whose `Host` header is in `MULENET_ALLOWED_HOSTS` (default `127.0.0.1,localhost`),
  which blocks DNS-rebinding pages.
- Cross-origin requests are limited to the dashboard's own origin, and the only write route,
  `POST /api/cases/{id}/events`, needs a JSON content type, so a form on another site cannot post to it.
- Request bodies above 16 KiB are refused, and case fields are checked for length and control characters.
- Case events are append-only: database triggers reject updates and deletes.
- Pages are sent with `X-Frame-Options: DENY` and `frame-ancestors 'none'`, so other sites cannot frame them.

The analyst name in the case log is whatever the user types. It records who said they acted, not who did.
