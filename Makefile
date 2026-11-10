.PHONY: help setup tests isolation prek study notebook

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/'

setup: ## install the package with every extra
	uv sync --extra all

tests: ## run the tests in parallel, one worker per test file
	uv run pytest -n auto --dist loadfile

isolation: ## check that importing the package loads no benchmark library
	uv run python -c "import sys, src; leaked = [m for m in ('torch', 'statsforecast', 'mlforecast', 'lightgbm', 'chronos') if m in sys.modules]; assert not leaked, leaked"

prek: ## ruff, ty and the file checks
	uv run prek run --all-files

ORIGIN ?= 62
STAGES = panel warm recovery train checks amortized refit timing nixtla lightgbm chronos score

study: ## run every stage for one origin: make study ORIGIN=62 (development) or 76 (final)
	@for stage in $(STAGES); do \
		echo "== $$stage (origin $(ORIGIN))"; \
		uv run python scripts/run.py $$stage --origin $(ORIGIN) || exit 1; \
	done

notebook: ## execute the notebook in place from the tables in results/
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/amortized_cold_start.ipynb
