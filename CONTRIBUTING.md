# Contributing

Thanks for taking a look. Bug reports, fixes and features from the roadmap are all welcome.

## Before you start

- For a bug or a small fix, open a pull request directly.
- For anything bigger (a new feature, a new dependency, a change to how data is stored), open an issue first, so we can agree on the approach before you spend time on it.
- Issues labelled [`good first issue`](https://github.com/VakaruGIT/personal-ai/labels/good%20first%20issue) are small and well defined. [`help wanted`](https://github.com/VakaruGIT/personal-ai/labels/help%20wanted) ones are bigger.

## Setup

Python 3.12:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests use an in-memory Qdrant and fake models, so no services need to run.

To try the app itself, follow "Setup 1 and 2" in the [README](README.md) (Docker Compose with Qdrant and Ollama).

## Pull requests

- One change per pull request, on its own branch.
- Add or update tests for what you change. CI runs the tests and a Docker build, and both must pass.
- Commit messages: one short line, `type: what changed`, e.g. `fix: retry embedding on timeout` or `feat: image input`. Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`.
- Keep the project's choices: no login (it is meant for a private network), no models downloaded automatically, no telemetry, and settings for personal setups only in `.env`.

## Security

The app has no login by design. If you find a way for a website or another device to read or change data without access to the UI, please report it privately through GitHub's "Report a vulnerability" on the Security tab instead of opening a public issue.
