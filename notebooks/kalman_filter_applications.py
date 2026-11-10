# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Filtering the random walk: the stockout model with dynestyx, and what it is for
#
# Fresh products sell out. When the shelf is empty for part of a day, sales
# fall short of demand. A forecast trained on sales reads that shortfall as
# customers wanting less, so the next order is smaller and the next stockout
# more likely. The fresh-retail example of
# [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast)
# breaks this loop with a hierarchical panel model whose observation knows
# the day's availability. Sales are demand thinned by an availability factor,
# so demand stays identified on stockout days.
#
# The model's demand moves through a latent **level/slope random walk**. This
# notebook fits the same model with that random walk handled two ways:
#
# 1. **sampled**: the random walk is written out as daily innovations, and
#    SVI approximates their posterior together with everything else (as in
#    the `numpyro_forecast` example);
# 2. **filtered**: `dynestyx`'s Kalman filter (the integration pattern of
#    [numpyro_forecast#148](https://github.com/juanitorduz/numpyro_forecast/pull/148))
#    integrates the random walk out exactly, so SVI only approximates the
#    static parameters.
#
# It shows what the difference buys, then puts the filtered model to work on
# four production tasks. Each task is scored against the generator's hidden
# true demand:
#
# - **ordering** perishables (the newsvendor problem);
# - **lost-sales accounting** for past stockouts;
# - **the value of availability**: what a product would sell if it never ran
#   out (a counterfactual);
# - **phantom-inventory alerts**: the stock record says "in stock", but the
#   sales say otherwise.
#
# **This notebook is a presentation layer.** It reads a fitted study
# (`make data applications`, about half an hour on two CPU cores) and calls
# `amortized_stockout.applications.report`; the logic lives in
# `amortized_stockout.applications`. On load, dynestyx's filter and smoother
# are re-run for 100 posterior draws of every series, which takes under a
# minute.
#
# **The data are synthetic.** They are a schema-faithful stand-in for
# FreshRetailNet-50K, with endogenous hourly stockouts and a hidden true
# demand. The hidden demand is what lets every application be scored.

# %%
# %matplotlib inline

from amortized_stockout.applications import report
from amortized_stockout.applications.analysis import Analysis
from amortized_stockout.applications.study import Study
from amortized_stockout.report.tables import show

study = Study.for_preset("final")
analysis = Analysis(study, draws=100)

# %% [markdown]
# ## 1. The data
#
# Each series is one product in one store, observed daily. The model is
# fitted on the training window. The test window (the last two weeks) is held
# out and plays the role of "the next two weeks" in production. Availability
# is the sales-weighted share of the day the product was in stock: each
# hourly stock flag is weighted by that hour's usual share of the day's sales.

# %%
show(report.data_overview(analysis))

# %% [markdown]
# ## 2. The model
#
# For series $i$ on day $t$, with sales scaled by the series' training mean
# (the index $i$ is dropped):
#
# $$
# \begin{aligned}
# \text{slope:}\quad & s_t = \phi\, s_{t-1} + \zeta_t, & \zeta_t &\sim \mathcal N(0, \tau^2) \\
# \text{level:}\quad & \ell_t = \ell_{t-1} + s_t + \delta_t, & \delta_t &\sim \mathcal N(0, d^2) \\
# \text{demand:}\quad & \mu_t = \ell_t + \gamma_{\mathrm{dow}(t)} + b^\top z_t \\
# \text{sales:}\quad & y_t = f(a_t)\,\mu_t + \varepsilon_t, & \varepsilon_t &\sim \mathcal N\big(0, (f(a_t)\,\sigma + 0.02)^2\big)
# \end{aligned}
# $$
#
# with the availability factor
# $f(a) = \mathrm{floor} + (1 - \mathrm{floor})\,\frac{1 - e^{-\beta a}}{1 - e^{-\beta}}$,
# which is one when the product is in stock all day. $\gamma$ is the weekly
# profile and $z_t$ holds the covariates (discount depth, promotion activity,
# holiday, and a panel-wide launch step). Pooling of the static parameters
# $\theta = (\ell_0, d, \phi, \tau, \beta, \mathrm{floor}, \sigma, \gamma, b)$:
#
# - the random-walk scales $(d, \phi, \tau)$ are shared by the panel;
# - the initial level and the noise are pooled across series;
# - the covariate effects are pooled by store;
# - the weekly profile and the availability curve are per series.
#
# One prior departs from the example: the curvature $\beta$ of the
# availability curve. Section 4 explains why and checks the choice.
#
# Two quantities come out of this model:
#
# - **demand** $\mu_t$: what the product would sell at full availability;
# - **sales** under any availability $a_t$: demand thinned by $f(a_t)$.
#
# Stockouts enter only through $f(a_t)$. That is why a counterfactual
# question ("what if it had been in stock?") only requires changing one
# input.
#
# The property this notebook is about: **given $\theta$, the state
# $(\ell_t, s_t)$ follows a linear-Gaussian state-space model.** The
# transition is linear with Gaussian noise. The observation is linear in the
# state, with a coefficient $f(a_t)$ and an offset $f(a_t)(\gamma + b^\top z_t)$
# that are known and change every day. That is exactly the problem a Kalman
# filter solves.

# %% [markdown]
# ## 3. The same random walk, sampled or filtered
#
# | | sampled (innovations) | filtered (dynestyx Kalman) |
# | --- | --- | --- |
# | what SVI approximates | $\theta$ **and** every daily innovation $(\delta_t, \zeta_t)$ of every series | $\theta$ only |
# | likelihood inside the ELBO | $p(y \mid \theta, \delta, \zeta)$ | $p(y \mid \theta) = \int p(y \mid x)\,p(x \mid \theta)\,dx$, exact |
# | the path afterwards | draws from the variational guide | the Kalman smoother, exact for each $\theta$ draw |
# | a new day of sales | two new latent variables per series: refit | one Kalman step from yesterday's state |
#
# Both fits bound the same quantity, $\log p(\text{sales})$, so their losses
# are directly comparable. At its optimum, the filtered bound can only be the
# tighter one. The sampled guide approximates the path with a factorized
# Gaussian, while the filter integrates the path out exactly.

# %%
show(report.fit_comparison(study))

# %%
report.elbo_traces(study)

# %% [markdown]
# The filtered fit's bound is about 900 nats tighter, with a tenth of the
# latent variables. Its test-window sales forecast is about 13% more accurate
# (CRPS 0.216 vs 0.248) and better calibrated (86% vs 80% coverage of the 90%
# interval). The price is the sequential scan: a filtered step costs about 11
# times a sampled one. Even with fewer steps, the filtered fit takes more
# than four times as long here (9 vs 2 minutes).
#
# **What goes wrong with the sampled path.** The level on day $t$ is the sum
# of every innovation before it, so in the posterior the innovations are
# strongly correlated with each other and with their scale $d$. A mean-field
# guide treats them as independent. The cheapest way for such a guide to keep
# the bound high is to shrink the innovations and their scale toward zero.
# The level then barely moves, and the noise, the weekly profile and the
# covariates absorb the moves in demand. This is the well-known collapse of
# mean-field VI on hierarchical scales, and it shows up directly in the
# recovered dynamics. The generator's random-walk scales are known here, so
# each bar below is the posterior mean divided by the truth (one is exact):

# %%
report.dynamics(study)

# %% [markdown]
# The sampled fit lets the level move at about 4% of the true rate. The
# filtered fit errs the other way, at about twice the true drift (it is also
# absorbing what the Gaussian random walk does not model, such as the
# generator's multiplicative noise). For forecasting, that is the safer
# error. The consequences of the collapse:
#
# - **forecast uncertainty**: a random walk with almost no drift barely
#   widens with the horizon, so the sampled fit's intervals are too narrow
#   (see the coverage column above);
# - **reaction to new data**: the Kalman gain on a new day is set by the
#   ratio of the random-walk scale to the noise. With the scale collapsed,
#   the level would hardly move however far sales moved;
# - **size**: the sampled guide carries two latent variables per series and
#   day, so it grows with the history. The filtered guide stays the size of
#   $\theta$.
#
# Below is the expected demand on past days for four well-selling series
# with several stockouts, chosen where the true demand moved most. The
# filtered fit's demand is the smoothed level, with every day conditioned on
# the whole window; the sampled fit's comes from its path draws. On shaded
# days (stockouts) sales drop while demand does not, and both fits see
# through the drop. Only the filtered fit follows the slow moves of demand
# (47::1 from day 30, 85::2 after day 60):

# %%
report.level_paths(analysis)

# %% [markdown]
# ## 4. The availability curve: where every counterfactual lives
#
# Every "what if it had been in stock" answer in this notebook is a statement
# about $f(a)$: the share of a day's demand the shelf lets through when it is
# in stock for a sales-weighted share $a$ of the day. Each series sees only
# about a dozen stockout days, so the data identify its curve weakly and
# **the prior decides much of its shape**.
#
# The `numpyro_forecast` example's prior, $\log\beta \sim \mathcal N(1, 0.5)$,
# puts almost all of its mass on strongly concave curves: under it, a day
# that is 75% in stock keeps over 90% of its sales. That shape suits
# availability measured as the share of *hours* in stock, because the empty
# hours are usually the quiet evening ones. Our availability already weights
# each hour by its share of the day's demand, so the natural expectation is
# $f(a) \approx a$. The fits in this notebook therefore use
# $\log\beta \sim \mathcal N(-1, 1)$, which is centred near linear and still
# reaches the example's centre at two standard deviations. A fourth fit keeps
# the example's prior for comparison.
#
# Two of the checks below need no hidden truth: the evidence bound
# ($-$ELBO; the lower one is the prior the data prefer) and the test-window
# accuracy of the sales forecast. The last column of the table and the black
# dots in the figure use the truth: the lost sales the model infers against
# the units actually lost, and the share of true demand actually sold in each
# availability bin.

# %%
show(report.availability_prior(analysis))

# %%
report.availability_curve(analysis)

# %% [markdown]
# The data prefer the near-linear prior: its bound is about 220 nats tighter,
# and its sales forecast is slightly more accurate. Its fitted curve moves
# most of the way to the truth. At $a = 0.75$, it predicts that 81% of demand
# is sold; the truth is 73%, and the example's prior gives 92%. The
# consequence is direct: the lost sales the model infers go from 66% to 75%
# of the truth.
#
# The fitted curve is still more concave than the truth, because each
# series' curve leans on its prior. The model pools the level and the noise
# across series but not the availability curve. Pooling the curvature as
# well would let the panel's ~3,800 stockout days set it, and is the natural
# next step.

# %% [markdown]
# ## 5. Fit slow, filter fast
#
# The filtered fit splits the model into two time scales, which is what a
# production system needs:
#
# - **static parameters** $\theta$ (weekly profile, price and promotion
#   response, availability curve, random-walk scales) change slowly. They are
#   refitted with SVI on a schedule, e.g. weekly or monthly, which takes
#   minutes;
# - **the state** $(\ell_t, s_t)$ moves every day. Given all sales so far, it
#   is Gaussian, summarized by a mean and a $2 \times 2$ covariance per series
#   and posterior draw. Each morning, one Kalman step updates it with
#   yesterday's sales and availability: no refit, and no re-filtering of the
#   history.
#
# The check below filters the panel up to a week before the end, then updates
# one day at a time. The result matches filtering the whole history in one
# pass to float precision. One daily update of every series and draw takes a
# few tens of milliseconds once compiled.

# %%
show(report.daily_update(analysis))

# %% [markdown]
# Updating daily is not just cheap; it is more accurate. The next figure shows
# the accuracy of the demand forecast per test day (CRPS scaled by the
# training mean; lower is better). The daily curve updates the state with
# each day's sales before forecasting the next day. The other curve is a
# single two-week forecast made on the last training day. The two start
# together. The fixed forecast degrades with the horizon (about 40% worse by
# day 14), while the daily one stays flat:

# %%
report.forecast_horizon(analysis)

# %% [markdown]
# ## 6. Applications
#
# Each application uses one output of the filtered model, and each is scored
# against the hidden true demand.
#
# ### 6.1 Ordering perishables
#
# Every day, a store orders tomorrow's stock of a fresh product. A unit short
# loses its margin (cost 1); a unit left over is written off (cost 0.5). The
# newsvendor's answer is to order the $c_u / (c_u + c_o) = 2/3$ quantile of
# tomorrow's **demand**. Four forecasts compete over the two test weeks:
#
# - **filtered model, updated daily**: the production loop of section 5;
# - **filtered model, two-week forecast**: the same model, not updated;
# - **same model ignoring availability**: refitted with availability pinned
#   to one, i.e. sales treated as demand (the usual practice), forecasting
#   two weeks ahead;
# - **seasonal naive on sales**: last week's sales, with their spread.

# %%
show(report.ordering(analysis))

# %% [markdown]
# Taking availability into account halves the units lost (1,861 vs 3,698 at
# two weeks), for a cost about 28% lower. Updating daily cuts the cost by
# another 21% and lifts the fill rate to about 96%. The seasonal naive
# forecast is the costliest by far: it orders for last week's sales, which
# already carry last week's stockouts.
#
# Varying the service level traces each forecast's trade-off between units
# lost and units wasted. A curve closer to the origin is a better forecast,
# whatever the cost ratio:

# %%
report.ordering_tradeoff(analysis)

# %% [markdown]
# ### 6.2 Lost-sales accounting
#
# How many units did stockouts cost over the training window? The model's
# answer is the smoothed expected demand minus sales, summed over stockout
# days, with uncertainty from the posterior draws. The usual heuristic
# multiplies each series' in-stock average by the share of the day out of
# stock. Both are compared with the truth (hidden demand minus sales):

# %%
show(report.lost_sales(analysis))

# %%
report.lost_sales_scatter(analysis)

# %% [markdown]
# The model beats the heuristic on the total and on the per-series error,
# though the heuristic ranks the series slightly better (correlation 0.89 vs
# 0.88). All three estimates fall short: the model recovers about 75% of the
# true loss. Its interval reflects parameter uncertainty only, and it does
# not cover the truth.
#
# Most of the gap comes from the generator's **endogenous stockouts**:
# sell-outs happen on strong days. Days that were almost entirely out of
# stock had about 1.6 times the series' average demand. A full day out of
# stock shows nothing of that day's demand, so a model that treats
# availability as given imputes an ordinary day. Days below 30% availability
# hold about 44% of the gap. Six series with long sell-outs at the start of
# the panel (the points near zero on the left panel) hold about a fifth of
# it.
#
# Read the model's figure as a well-ranked lower bound. Closing the gap needs
# the stockout itself as a signal of demand (a selection model), which is
# beyond this model.

# %% [markdown]
# ### 6.3 The value of availability
#
# The counterfactual question: how much more would each product sell over
# the next two weeks if it were never out of stock? The model answers by
# simulating sales twice from the same filtered state at the forecast origin:
# once with the availability the products will have, and once with
# availability pinned to one. The difference is the expected gain, with its
# uncertainty. Here "the availability they will have" is the realized
# test-window availability, so the answer can be checked against the units
# actually lost. In production, it would be the planned or forecast
# availability.
#
# Ranking products by expected gain tells replenishment where fixing
# availability pays most:

# %%
show(report.availability_value(analysis))

# %%
show(report.availability_value_agreement(analysis))

# %%
report.availability_value_scatter(analysis)

# %% [markdown]
# The ranking is good: a rank correlation of 0.90 with the units actually
# lost, and the top 10% of products by expected gain hold 43% of them. The
# expected total is about 91% of the realized loss.

# %% [markdown]
# ### 6.4 Phantom-inventory alerts
#
# Phantom inventory means the stock system says the product is on the shelf,
# but customers cannot find it: it is misplaced, damaged, or the record is
# wrong. The symptom is sales far below what the model expects at the
# recorded availability. To test detection, two consecutive days of zero
# sales are injected into 40 series in the test window, on days that were in
# stock and sold well.
#
# The **daily monitor** is the production loop of section 5. Each morning, it
# forecasts the day's sales from yesterday's state at the recorded
# availability. It raises an alert if the recorded sales fall below the
# forecast's 0.5% quantile. It then updates the state, but skips any day it
# flagged, so that a suspected phantom day does not drag the level down and
# hide the next one. Two rules are compared with it:
#
# - the same forecast, learning from every day, alerts included;
# - "sales below 20% of the series' 4-week average", which ignores
#   availability.

# %%
show(report.alerts(analysis))

# %% [markdown]
# The sales-drop rule catches every event, but over these two weeks it also
# raises about 300 false alarms against 80 injected events: about 140 on
# normal days and about 160 on genuine stockouts, where low sales are
# expected. The monitor catches three quarters of the events with about 45
# false alarms.
# Skipping flagged days raises its second-day detection from 60% to 75%.
# The availability input is what keeps the false alarms down: on a genuine
# stockout the model expects low sales and stays quiet.
#
# Below are four of the series with an injected event, with the forecast the
# monitor made each morning:

# %%
report.phantom_examples(analysis)

# %% [markdown]
# ## 7. What this gives a retailer
#
# | application | what the filtered model provides | instead of | here |
# | --- | --- | --- | --- |
# | ordering | tomorrow's demand distribution, updated each morning | a forecast of sales, refitted occasionally | cost 2,776 vs 4,826 ignoring availability |
# | lost-sales accounting | smoothed past demand, with uncertainty | in-stock average times the share of the day out of stock | 75% of the true loss vs 71%, smaller per-series error |
# | value of availability | sales under any availability scenario, from the same state | no counterfactual at all | rank correlation 0.90 with the units actually lost |
# | phantom-inventory alerts | a one-day-ahead forecast given the recorded availability | sales-drop thresholds | 3/4 of events at about 45 false alarms vs about 300 |
#
# All four come from one fitted model, and all four rest on the Kalman
# filter:
#
# - ordering and alerts need the daily update;
# - lost sales need the smoother;
# - the counterfactual needs the random-walk scales and the availability
#   curve to be right, which the sampled fit and the example's prior,
#   respectively, do not get.
#
# **Caveats.**
#
# - The data are synthetic. The generator differs from the model in the
#   noise (multiplicative Gamma), the hour-level stockout mechanism and the
#   endogeneity of sell-outs, but the scores here are still likely to be
#   optimistic for real data.
# - Stockouts are endogenous, and the model treats availability as given.
#   Lost sales on full-day sell-outs are therefore underestimated (6.2).
# - The availability curve is per series and leans on its prior (section 4).
#   Pooling it across series is the next modelling step.
# - Sales are modelled as Gaussian on the scaled axis. Small counts and
#   zero-heavy series would call for a count observation, which a Kalman
#   filter cannot handle exactly (that would need an extended or unscented
#   filter, or a particle filter).
# - Between refits, the static parameters are fixed. A change in the weekly
#   profile or in the promotion response waits for the next refit, and the
#   level absorbs it meanwhile.
# - Future availability must be supplied, as a plan or as a forecast of its
#   own. The counterfactual answers "what if availability were X", not "what
#   will availability be".
# - A series needs its own $\theta$ before it can be filtered. For a new
#   product with no history, $\theta$ has to come from the hierarchy: that is
#   the cold-start problem of `cold_start_walkthrough.ipynb`.
