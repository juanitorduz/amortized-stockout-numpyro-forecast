.PHONY: help setup tests isolation prek study run notebook one-pager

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
PANEL ?= top_15k
BUDGET ?= 2
FORCE ?=
STAGES = panel warm recovery train checks amortized refit timing nixtla lightgbm chronos counterfactual counterfactual_chronos score

study: ## run every stage for one origin (34, 48, 62, 76): make study ORIGIN=62. FORCE=1 runs an origin again
	@for stage in $(STAGES); do \
		echo "== $$stage (origin $(ORIGIN))"; \
		uv run python scripts/run.py $$stage --origin $(ORIGIN) $(if $(filter-out 0,$(FORCE)),--force) || exit 1; \
	done

run: ## run the stages of one origin in Modal, one container per stage: make run ORIGIN=62 BUDGET=9. The launch stops at BUDGET USD, PANEL=smoke rehearses the launcher, STAGES="refit score" runs those stages only, FORCE=1 runs an origin again
	uv run modal run --detach scripts/modal_run.py --origin $(ORIGIN) --panel $(PANEL) --stages "$(STAGES)" --budget $(BUDGET) $(if $(filter-out 0,$(FORCE)),--force)

NOTEBOOK ?= notebooks/v2/amortized_cold_start.ipynb

notebook: ## execute the notebook of version 2 in place from the tables in results/v2/
	uv run jupyter nbconvert --to notebook --execute --inplace $(NOTEBOOK)

ONE_PAGER = docs/one_pager/v2/one-pager-amortized-stockout-numpyro-forecast-v2
ONE_PAGER_IMAGE = docs/images/one-pager-v2

one-pager: ## render the one-pager of version 2 and the image of it in the README (needs quarto and poppler)
	quarto render $(ONE_PAGER).qmd
	pdftoppm -r 200 -png -singlefile $(ONE_PAGER).pdf $(ONE_PAGER_IMAGE)
	@# A palette keeps the image below the 500 KB of the file checks, and MAXCOVERAGE keeps the colors of the figures.
	uv run python -c "from PIL import Image; p = '$(ONE_PAGER_IMAGE).png'; Image.open(p).quantize(method=Image.Quantize.MAXCOVERAGE).save(p, optimize=True)"
