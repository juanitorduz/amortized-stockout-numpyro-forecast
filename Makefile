.PHONY: help setup tests prek study notebook

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/'

setup: ## install the package with every extra
	uv sync --extra all

tests: ## run the tests in parallel
	uv run pytest -n auto

prek: ## ruff, ty and the file checks
	uv run prek run --all-files

ORIGIN ?= 62
STAGES = panel warm recovery train checks amortized refit timing nixtla lightgbm chronos score

study: ## run every stage for one origin: make study ORIGIN=62 (development) or 76 (final)
	@for stage in $(STAGES); do \
		echo "== $$stage (origin $(ORIGIN))"; \
		uv run python scripts/run.py $$stage --origin $(ORIGIN) || exit 1; \
	done

notebook: ## convert the jupytext source to an executed notebook
	uv run jupytext --to notebook --execute notebooks/amortized_cold_start.py
