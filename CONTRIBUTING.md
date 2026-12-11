# Contributing

This is a personal coursework archive, so changes are mostly corrections. Issues and pull
requests are welcome for broken links, wrong numbers or reproduction problems.

## Local setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt ruff nbformat
```

## Checks

CI runs the same two checks on every push and pull request:

```bash
ruff check .                                   # lints the notebooks' code cells
python -c "import glob, nbformat; [nbformat.validate(nbformat.read(p, as_version=4)) for p in glob.glob('*/*.ipynb')]"
```

Training is not run in CI; results come from the saved notebook outputs and the reports.

## Commits

Conventional Commits (`feat:`, `fix:`, `docs:`, `ci:`, `chore:`). Keep the notebooks' outputs
when you edit them, since the README tables are checked against those outputs.
