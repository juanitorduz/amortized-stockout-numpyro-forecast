.PHONY: help setup tests isolation prek study run notebook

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
PANEL ?= full
FORCE ?=
STAGES = panel warm recovery train checks amortized refit timing nixtla lightgbm chronos score

study: ## run every stage for one origin (34, 48, 62, 76): make study ORIGIN=62. FORCE=1 runs an origin again
	@for stage in $(STAGES); do \
		echo "== $$stage (origin $(ORIGIN))"; \
		uv run python scripts/run.py $$stage --origin $(ORIGIN) $(if $(filter-out 0,$(FORCE)),--force) || exit 1; \
	done

run: ## run the stages of one origin on a GPU in Modal: make run ORIGIN=62. STAGES="refit score" runs those stages only, FORCE=1 runs an origin again
	uv run modal run --detach scripts/modal_run.py --origin $(ORIGIN) --panel $(PANEL) --stages "$(STAGES)" $(if $(filter-out 0,$(FORCE)),--force)

notebook: ## execute the notebook in place from the tables in results/
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/amortized_cold_start.ipynb
