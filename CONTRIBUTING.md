# Contributing

Thanks for taking a look. This is a portfolio project but PRs and issues are welcome.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[local,ui,dev]"
```

## Before you push

```bash
pytest -q                                            # 11 offline tests, ~1s
python evals/retrieval_eval.py --embedder hashing:512 --reranker ""   # offline smoke
```

CI (`.github/workflows/ci.yml`) runs the test suite on Python 3.10–3.12 and a
hashing-embedder smoke run of the retrieval ablation on every push and PR.

## Guidelines

- Keep the hot path dependency-light; heavy ML libraries stay behind the `local`
  and `ui` optional extras so the core and the tests run offline.
- New retrieval or agent behaviour should come with a test using the synthetic
  corpus (`evals/corpus.py`) or the `tests/` fixtures — no network in tests.
- Match the surrounding style: type hints, short modules, docstrings that explain
  *why* a design choice was made.
