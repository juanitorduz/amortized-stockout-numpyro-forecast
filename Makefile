# Reproduce the results (RESULTS.md).
#   `make all`                 final preset (~1 h on a 2-core CPU)
#   `make all PRESET=smoke`    the same pipeline in a few minutes
PRESET ?= final
REPLICATES ?= 2
PY := uv run python
export KERAS_BACKEND := jax

.PHONY: all data panel priors amortizers sbc evaluate figures summary notebook applications applications-notebook test lint typecheck check clean

all: data panel priors amortizers sbc evaluate figures summary

data:
	$(PY) scripts/01_make_data.py --preset $(PRESET)

panel:
	$(PY) scripts/02_fit_panel.py --preset $(PRESET)

priors:
	$(PY) scripts/03_build_priors.py --preset $(PRESET)

amortizers:
	for r in $$(seq 0 $$(($(REPLICATES) - 1))); do \
		$(PY) scripts/04_train_amortizer.py --preset $(PRESET) --prior hierarchical --replicate $$r || exit 1; \
	done
	$(PY) scripts/04_train_amortizer.py --preset $(PRESET) --prior mixture --replicate 0

sbc:
	$(PY) scripts/05_sbc.py --preset $(PRESET)

evaluate:
	$(PY) scripts/06_evaluate.py --preset $(PRESET)

figures:
	$(PY) scripts/07_figures.py --preset $(PRESET)

summary:
	$(PY) scripts/08_summary.py --preset $(PRESET)

# The Kalman-filter applications: four fits of the panel model (~30 min), then the notebook.
applications:
	$(PY) scripts/09_fit_applications.py --preset $(PRESET)

applications-notebook:
	cd notebooks && uv run jupytext --to ipynb kalman_filter_applications.py
	cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace kalman_filter_applications.ipynb

# The walkthrough notebook: edit the jupytext source (.py), then convert and execute it.
notebook:
	cd notebooks && uv run jupytext --to ipynb cold_start_walkthrough.py
	cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace cold_start_walkthrough.ipynb

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run ty check

check: lint typecheck test

clean:
	rm -rf outputs/$(PRESET)
