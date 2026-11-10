# History: how the final system was reached

The documents and code of the two earlier iterations, kept as they were when
each was finished. The final system (top-level `PLAN_FINAL.md`,
`RESULTS.md`) consolidates them; their forecasts are frozen as daily scores
in `outputs/references/` and compared with the final system on the same cold
series. The earlier code (`scripts/`, `tests/`) ran against the library as it
was then and does not run against the current one; the complete earlier tree
is in the previous release.

| iteration | plan | review | results |
| --- | --- | --- | --- |
| v1: the example panel model fitted as is, a Gaussian-mixture population prior, a fixed 14-day amortizer | `PLAN.md` | `REVIEW_PLAN.md`, `REVIEW_CODE.md` | `RESULTS.md` |
| v2: hierarchical panel with the path filtered by dynestyx, a hierarchical predictive prior with store context, any context length | `PLAN_V2.md` | `REVIEW_PLAN_V2.md` | `RESULTS_V2.md` (section 9: the v1-vs-v2 head-to-head) |

`logs/` holds the console logs of those runs; `scripts/0*` are v1's
pipeline, `scripts/1*` v2's.
