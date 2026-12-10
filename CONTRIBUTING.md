# Contributing

## Setup

Use `python3`. On Debian or Ubuntu, install `python3.12-venv` first when `python3 -m venv` says `ensurepip` is unavailable. `python` is not on `PATH` until the virtual environment is activated.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## What to keep out

Do not add personal data, mission data, credentials, or absolute home-directory paths. The lab stays on fictional `UNCLASSIFIED//TRAINING ONLY` records.

## Tests

`pytest` is the check. It must not call a model provider or the network.
