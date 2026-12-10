# MuleNet analyst dashboard

Run the dashboard from the repository root with Python 3.13 and Node.js 24.

```sh
python -m pip install -r requirements-dev.txt
npm ci --prefix app/frontend
node scripts/dev.mjs
```

Open [the dashboard](http://localhost:3000). The API listens on port 8000.
Press Ctrl+C to stop both servers. Set `MULENET_PYTHON` to use a specific
Python executable. The launcher also looks in `.venv` and in the sibling
`MuleNet/.venv`, so a linked worktree can share the main checkout's environment.

To start the servers separately, run these commands in two terminals from the
repository root. The frontend defaults to the same API base as the launcher.

```sh
python -m uvicorn app.backend.main:app --port 8000
npm run dev --prefix app/frontend
```

| Variable | Purpose | Default |
| --- | --- | --- |
| `MULENET_ARTIFACTS` | Directory containing the version 2 Parquet and metrics files | `artifacts/fixtures` |
| `MULENET_CASES` | SQLite file for early-warning case events; created at startup when the early artifacts are present | `.mulenet/cases.sqlite` |
| `MULENET_ALLOWED_HOSTS` | Comma-separated `Host` values the API accepts; any other host gets 400. Add the host name if the API is reached by one other than loopback | `127.0.0.1,localhost` |
| `MULENET_FRONTEND_ORIGIN` | Single browser origin allowed by the API | `http://localhost:3000` |
| `NEXT_PUBLIC_API_BASE` | API base URL when running the frontend separately | `http://127.0.0.1:8000` |

The fixtures contain synthetic transactions and sample metrics. Set
`MULENET_ARTIFACTS` before starting the backend to load another export with the
same contract.

Run `node scripts/verify.mjs` to check the artifact contract, API and frontend.
For verification in a linked worktree, set `MULENET_PYTHON` to the shared
environment's executable before running the script.
