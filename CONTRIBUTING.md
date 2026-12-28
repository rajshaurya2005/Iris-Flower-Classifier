# Contributing

Issues and pull requests are welcome. For a useful report, include the command you ran, expected behavior, actual output, and relevant environment details. Avoid posting private data.

## Development setup

Use Python 3.10 or newer and install the project in editable mode with development tools:

```bash
python -m pip install -e '.[dev]'
```

## Before opening a pull request

Run the test suite and linter:

```bash
pytest
ruff check .
```

Keep changes focused, update documentation when behavior or commands change, and describe the motivation and validation in the pull request. New data processing should avoid fitting transformations on validation or test data.
