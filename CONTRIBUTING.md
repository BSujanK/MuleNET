# Contributing

Issues and pull requests are welcome. For a large change, open an issue first so the approach can be agreed.

## Set up

Needs Python 3.13 and Node.js 24.

```sh
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
npm ci --prefix app/frontend
node scripts/dev.mjs                 # dashboard on http://localhost:3000, using artifacts/fixtures
```

## Check your change

`node scripts/verify.mjs` runs everything CI runs: the Python tests, then the frontend's lint, typecheck, tests and
production build. A pull request should pass it.

- Add a test for each behaviour you add or change. A bug fix comes with a test that fails without the fix.
- Model and pipeline changes must keep the time split: nothing may be chosen on the test days, and the early-warning
  features may only use transfers from earlier minutes (`ml/early/tests` checks this).
- The artifact files are a contract between the pipeline and the dashboard (`ml/post/contract.py`,
  `ml/early/contract.py`). If you change one, update the contract, the fixtures (`python -m ml.post.make_fixtures`,
  `python -m ml.post.make_early_fixtures`) and the docs in the same pull request.
- Do not commit data, model outputs, credentials or local paths. AMLworld files come from Kaggle under their own licence.

## Security

Report security problems privately, as described in [SECURITY.md](SECURITY.md).
