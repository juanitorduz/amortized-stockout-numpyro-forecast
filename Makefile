.PHONY: help setup tests prek

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/'

setup: ## install the package with every extra
	uv sync --extra all

tests: ## run the tests in parallel
	uv run pytest -n auto

prek: ## ruff, ty and the file checks
	uv run prek run --all-files
