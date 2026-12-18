tests:
	uv run pytest -n auto --dist=loadfile --durations=10

self-contained-tests:
	uv run pytest -n auto --dist=loadfile --durations=10 -m "not makes_remote_calls"

remote-call-tests:
	uv run pytest -n auto --dist=loadfile --durations=10 -m "makes_remote_calls"



format-lint:
	uv run ruff format
	uv run ruff check --fix

format-lint-check:
	uv run ruff format --check
	uv run ruff check