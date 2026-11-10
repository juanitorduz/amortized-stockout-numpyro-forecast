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
# # Amortized cold-start forecasting under stockouts
#
# A store starts selling a product it has never sold. How much will it sell
# over the next two weeks, given the days it expects the shelf to be empty?
# And how much *would* it sell if it never ran out?
#
# This notebook walks through a system that answers both questions for any
# new store-product series, from any number of days of history (none, a
# week, four weeks), in about a second for hundreds of series and without
# refitting anything. It is built from three libraries, each doing one job:
#
# - [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast):
#   the hierarchical panel model of the fresh-retail stockout example, fitted
#   with SVI;
# - `dynestyx`: a Kalman filter that integrates the model's latent
#   level/slope path out exactly;
# - [BayesFlow](https://bayesflow.org) (JAX backend): a neural posterior
#   estimator trained on simulations from what the panel learned.
#
# **This notebook is a presentation layer.** It only reads the outputs of a
# finished run (`make all`, about 50 minutes on two CPU cores) and calls the
# package's reporting functions (`amortized_stockout.report`); every number
# and figure here is also produced by the pipeline scripts. The full write-up,
# including the pre-registered success criteria, is in `RESULTS.md`.
#
# **The data are synthetic.** A schema-faithful stand-in for FreshRetailNet-50K
# with endogenous hourly stockouts and a *hidden true demand*, which lets us
# score the counterfactual demand forecast and check recovered parameters
# against the truth.

# %%
# %matplotlib inline

from amortized_stockout.report import figures, tables
from amortized_stockout.report.results import Results

results = Results.load("final")
K = results.cfg.headline_context

# %% [markdown]
# ## 1. The problem and the data
#
# Sales are censored demand: on a day the product is out of stock for part of
# the day, sales fall below what customers wanted. A forecast that ignores
# availability learns "demand dips on Thursdays" when the shelf was simply
# empty on Thursdays. The data carry an hourly stock flag, aggregated into a
# **sales-weighted availability** `a` in [0, 1] per day.
#
# The panel is split three ways. The model is fitted on the *panel-training*
# series only; the two cold-start splits are never seen by it:
#
# - **known store**: a new product in a store that has other products in the
#   panel;
# - **new store**: every product of 15 stores the panel never saw.
#
# A cold series is observed for the last `k` training days and forecast over
# the 14 test days, given the realized availability on those days.

# %%
tables.show(tables.data_overview(results))

# %% [markdown]
# Four of the largest cold series with sold-out days. The dotted line is the
# demand the generator drew (never shown to any model); sales drop to near
# zero on sold-out days (shaded) while demand does not. The vertical line is
# the forecast origin.

# %%
figures.panel_examples(results.panel("cold_known"))

# %% [markdown]
# ## 2. The model
#
# The `numpyro_forecast` fresh-retail stockout model, on sales divided by
# each series' training mean. For series $s$ on day $t$:
#
# $$
# \begin{aligned}
# \text{slope}_t &= \phi\, \text{slope}_{t-1} + \eta_t, &\eta_t &\sim N(0, \tau^2) \\
# \text{level}_t &= \text{level}_{t-1} + \text{slope}_t + \delta_t, &\delta_t &\sim N(0, d^2) \\
# \mu_t &= \text{level}_t + \text{weekly}_{s}[\text{dow}(t)] + x_t^\top b_s
#   && \text{(expected demand)} \\
# y_t &= f_s(a_t)\, \mu_t + \varepsilon_t, &\varepsilon_t &\sim N\!\left(0, (f_s(a_t)\,\sigma_s + 0.02)^2\right)
# \end{aligned}
# $$
#
# with the floored saturating **availability factor**
#
# $$
# f_s(a) = \text{floor}_s + (1 - \text{floor}_s)\,
#   \frac{1 - e^{-\beta_s a}}{1 - e^{-\beta_s}},
# $$
#
# which equals the floor on a fully sold-out day and one when in stock all
# day. Pinning $a = 1$ gives the counterfactual demand forecast.
#
# Parameters are shared according to what 76 days of one series can identify:
#
# | how | parameters |
# | --- | --- |
# | population (learned location and spread) | initial level, noise scale $\sigma$ |
# | hierarchical | weekly profile (zero-sum, learned scale); promotion effects $b$ pooled by store |
# | shared by the panel | the dynamics $d$, $\phi$, $\tau$ |
# | per series, with the example's fixed prior | the availability curve (floor, $\beta$) |
#
# The last row turns out to matter (section 7).

# %% [markdown]
# ## 3. Step 1: fit the panel, with the path integrated out
#
# The latent level/slope path has two innovations per series and day: 46 816
# latent variables for 308 series. A mean-field variational guide cannot
# represent the strong negative correlations between consecutive innovations
# (only their running sums are identified by the data), pays the KL price of
# every one of them, and prefers to switch the random walk off.
#
# Given the static parameters the path is linear-Gaussian, so dynestyx's
# Kalman filter computes its exact marginal likelihood instead. The guide is
# then left with the static parameters only. The same model is fitted both
# ways with the same optimizer:

# %%
tables.show(tables.path_comparison(results))

# %%
figures.path_comparison(results)

# %% [markdown]
# With the path sampled, the drift and slope scales collapse to a few percent
# of the generator's: the fit believes levels hardly move. The filtered fit
# keeps them, recovers the per-series levels (its 90% intervals cover the
# truth about three times as often), reaches a tighter bound in fewer steps, and
# forecasts the panel's test window better. The price is compute: on a 2-core
# CPU, a filtered SVI step costs about 8 times a sampled one.

# %% [markdown]
# ## 4. Step 2: from the panel to a prior for a new series
#
# A new series' parameters are drawn from the panel model's **posterior
# predictive**: pick a posterior draw of the population-level parameters,
# then draw a series from the population that draw describes. This is the
# prior the final system's simulator draws from.
#
# The ablation is the construction of the first iteration: a Gaussian
# mixture fitted to the panel's pooled per-series posterior draws. The
# predictive's marginals are wider: it carries the population spread,
# whereas the mixture carries the shrunk per-series posteriors.

# %%
figures.prior_marginals(results)

# %% [markdown]
# Simulated from either prior over real covariate windows that end on the
# forecast origin, the sales look like the panel's last four training weeks,
# with heavier tails (quantiles over series):

# %%
tables.show(tables.prior_check(results))

# %% [markdown]
# ## 5. Step 3: an amortized posterior for any history length
#
# 49 152 windows are simulated from the prior. Each one runs the state from
# the panel's day 0 to the forecast origin, so a window looks like the tail
# of a real running series. A context length $k \in \{1, \dots, 28\}$ is
# drawn per window. The context is left-padded to 28 days with an
# "observed" mask channel, so the forecast origin is always the last
# position and one network serves every $k$.
#
# The network reads log sales, the mask, availability, the promotion and
# holiday features and the weekday through a unidirectional GRU summary. A
# coupling flow outputs the posterior of the unconstrained parameters and of
# the level and slope at the forecast origin. Two replicates with different
# simulations and initialisations are pooled into the final ensemble.

# %%
figures.training_curves(results)

# %% [markdown]
# On held-out simulations the posteriors are calibrated: the largest
# per-parameter calibration error is below 0.035 for every amortizer and
# context length. The identified quantity, the log expected demand at the
# origin, contracts by 98-99%. The availability floor barely contracts: a
# context without sold-out days says nothing about it.

# %%
tables.show(tables.sbc(results))

# %%
figures.sbc_overview(results, K)

# %% [markdown]
# ## 6. Cold-start results
#
# Every method is scored on the same cold series with the CRPS divided by
# the series' training mean (lower is better). The methods:
#
# - **final**: the amortizer ensemble on the hierarchical predictive (at day
#   0, the predictive itself);
# - **mixture-prior amortizer**: the same machinery on the mixture prior;
# - **reference VI**: per-series variational inference under the same prior,
#   the context filtered exactly by the same dynestyx filter (no amortization);
# - **v1, v2**: the forecasts of the two earlier iterations, frozen before
#   this run;
# - seasonal naive (plain and availability-adjusted) and, at day 0, the
#   store's other products by weekday.
#
# First, the criteria fixed before the run:

# %%
tables.show(tables.criteria(results))

# %% [markdown]
# Scores against the amount of history. One week of sales takes the forecast
# most of the way; the amortizer tracks the exact per-series VI at every
# $k$, and its 90% intervals stay near 90% from a week on.

# %%
figures.scores_by_context(results)

# %%
tables.show(tables.scores_by_context(results))

# %% [markdown]
# At the headline context of two weeks, every method side by side. "seconds"
# is the wall clock for all series of the split: the amortizer includes
# sampling and forecast simulation, and the reference VI is a single
# vectorized SVI run over all series, its most favourable setting.

# %%
tables.show(tables.scores(results, K))

# %% [markdown]
# Paired bootstraps over series of the final system minus each other method
# (left of zero: the final system is better; filled: sales, hollow:
# counterfactual demand). It beats v2 clearly, ties v1 on sales and beats it
# on counterfactual demand. It ties the reference VI and the mixture-prior
# ablation, and the two replicates are interchangeable.

# %%
figures.bootstrap_forest(results, K)

# %%
tables.show(tables.bootstrap(results, k=K))

# %% [markdown]
# Some forecasts: half of these series have a sold-out day in the test
# window. Sales forecasts dip on those days because they are conditional on
# the realized availability.

# %%
figures.example_forecasts(results, "cold_known", K)

# %% [markdown]
# ## 7. Stockout days: what is fixed, and what is not
#
# Splitting the test days by their realized availability shows where the
# methods differ.

# %%
figures.scores_by_availability(results, K)

# %%
tables.show(
    tables.by_availability(
        results, K, methods=("final", "mixture_prior", "v1", "v2", "reference_vi")
    )
)

# %% [markdown]
# v2 learned one panel-wide availability curve that came out flat, and
# over-forecast every sold-out day. The final system gives each series its
# own curve, and its error on severe-stockout days drops by about a third.
#
# But v1 and the mixture-prior ablation are better still on those days. The
# final system over-forecasts sold-out days, and its 90% interval covers only
# about half of them. The figure below shows why. The final system's prior
# hands every new series the example's availability prior (blue). The panel
# fit learned that floors are about half as high (pink), but a site with a
# fixed prior has no learned population, so that knowledge never reaches a
# new series. The mixture prior carries it, and so did v1.

# %%
figures.availability_curves(results)

# %% [markdown]
# ## 8. Day 0: no history at all
#
# Without sales the forecast is the prior's predictive. The hierarchical
# predictive is too wide (coverage 97-98%) and behind v1 and the mixture. It
# draws the level, noise and promotion effects independently at their
# population spreads. The mixture, fitted to the shrunk per-series
# posteriors, is narrower and, on these series, better calibrated. Which of
# the two spreads is right for genuinely new series, these results alone
# cannot tell.

# %%
tables.show(tables.scores(results, 0))

# %% [markdown]
# ## 9. Do the posteriors find the truth?
#
# The synthetic generator's per-series parameters let us check the cold
# series' posteriors directly. The expected demand at the forecast origin is
# ranked almost perfectly (rank correlation about 0.98), with near-nominal
# 90% coverage, for the amortizer and the exact VI alike. Promotion effects
# are recovered moderately. The slope damping is not recovered at all: the
# panel shares it, so no prior here has a population for it.

# %%
figures.coldstart_recovery(results)

# %%
tables.show(tables.recovery(results, K, methods=("final", "reference_vi")))

# %% [markdown]
# ## 10. Takeaways
#
# - **Integrate latent paths out.** With mean-field SVI on a state-space
#   model, a Kalman filter (here dynestyx's, inside a `numpyro_forecast`
#   model) is the difference between a random walk that moves and one that
#   does not. Everything downstream inherits that.
# - **Amortization is nearly free in accuracy.** The amortizer matches exact
#   per-series VI under the same prior, at a small fraction of the cost, for
#   any amount of history.
# - **The prior is the model for a new series.** Both remaining weaknesses
#   (sold-out days, day 0) come from how the new-series prior was built, not
#   from the amortizer.
#
# **Next steps** (`RESULTS.md`, section 8). Give the availability curve a
# learned population, as for the noise scale. Then validate the change on a
# fresh synthetic seed and on FreshRetailNet-50K rather than on these cold
# series, which have already been used to choose between designs. Add a
# time-series foundation model as a baseline.
