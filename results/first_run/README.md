# Tables of the first run

`origin_62/` and `origin_76/` hold the tables of the first run of the development origin and of the origin that was then the final one, as committed in `474eac7`. They were produced at code commit `4278188` on 2026-11-10 (see `runs.jsonl` in `results/origin_62/` and `results/origin_76/`, where the lines of these runs are marked as backfilled).

Both origins were run again after the review of pull request 1. The notebook compares the two runs in *The history of this study*. Nothing here is overwritten by `scripts/run.py`.

The label of the SVI refit in the `method` and `reference` columns was renamed after the runs, here and in `results/origin_<n>/`: `svi` became `svi (population prior)`, and `svi (base prior)` in the rows of the refit with the base prior. No stage ran for it, and no other value of a table changed.
