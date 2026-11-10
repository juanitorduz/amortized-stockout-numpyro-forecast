"""The Kalman-filtered panel model in production: fits, daily filtering and decisions.

- `study`: the panel model fitted four ways on the same series (random walk
  filtered by dynestyx, random walk sampled through its innovations, a
  filtered fit that ignores availability, and one with the example's
  availability-curve prior), cached to disk;
- `filtering`: dynestyx's filter and RTS smoother re-run for posterior draws,
  daily one-step updates and one-step-ahead forecasts;
- `decisions`: ordering, lost-sales accounting, the value of availability
  and phantom-inventory alerts;
- `analysis`: everything the notebook shows, computed once from a study;
- `report`: its tables and figures (the applications notebook calls only
  these).
"""
