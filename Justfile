test:
    uv run pytest

check:
    uv run ruff check src/ test/ benchmark/
    uv run mypy src/ test/ benchmark/

build-docs:
    uv run pdoc -o site -d numpy zarr_sqlite

doc:
    uv run pdoc -d numpy zarr_sqlite

tag-version:
    git tag v$(uv version --short)

format:
    uv run ruff format src/ test/ benchmark/

check-format:
    uv run ruff format --check src test benchmark

ci: test check check-format
