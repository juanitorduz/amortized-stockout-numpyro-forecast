# Generated summary (final)

500 forecast samples per series; final = ensemble of 2 amortizer replicates. Scaled scores divide by the series' training-window mean (floored at one unit).

## Data

| quantity | value |
| --- | --- |
| panel series (training) | 308 in 130 stores |
| cold series, known stores | 210 |
| cold series, new stores | 82 in 15 stores |
| training days / horizon | 76 / 14 |
| median training-window mean sales | 5.5 |
| share of days with a severe stockout | 4.8% |
| share of days fully in stock | 83.4% |
| hidden true demand available | yes |

## Pre-registered success criteria

| criterion | cold_known | cold_new |
| --- | --- | --- |
| 1. scaled CRPS below v1 at the headline k | fail | fail |
| 2. stockout days better than v2, in-stock days not worse | pass | pass |
| 3. 90% coverage within the target range at every k | fail | fail |
| 4. better than reference VI and baselines at every k | fail | fail |

## Panel fit: path filtered (dynestyx) vs sampled

| path | SVI steps | ms / step | fit seconds | latent dimensions | final -ELBO | test CRPS / scale | test 90% coverage | init_level rank corr. | init_level 90% coverage | drift_scale / truth | tau_trend / truth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kalman | 10000 | 55.452 | 554.524 | 5679 | 10143.379 | 0.218 | 0.863 | 0.824 | 0.805 | 1.870 | 0.620 |
| latent | 25000 | 6.946 | 173.651 | 52495 | 10949.350 | 0.246 | 0.816 | 0.598 | 0.295 | 0.036 | 0.038 |

## Scaled sales CRPS by context length

| split | method | day 0 | k = 7 | k = 14 | k = 28 |
| --- | --- | --- | --- | --- | --- |
| cold_known | final | 0.617 | 0.228 | 0.221 | 0.221 |
| cold_known | final_r0 | - | 0.228 | 0.221 | 0.221 |
| cold_known | final_r1 | - | 0.229 | 0.221 | 0.221 |
| cold_known | mixture_prior | 0.594 | 0.227 | 0.220 | 0.219 |
| cold_known | reference_vi | - | 0.229 | 0.219 | 0.216 |
| cold_known | v1 | 0.592 | - | 0.220 | 0.221 |
| cold_known | v2 | 0.610 | 0.236 | 0.229 | 0.230 |
| cold_known | seasonal_naive_adjusted | - | 0.290 | 0.321 | 0.281 |
| cold_known | seasonal_naive | - | 0.358 | 0.400 | 0.348 |
| cold_known | store_siblings | 0.706 | - | - | - |
| cold_new | final | 0.551 | 0.241 | 0.230 | 0.223 |
| cold_new | final_r0 | - | 0.241 | 0.230 | 0.224 |
| cold_new | final_r1 | - | 0.242 | 0.231 | 0.224 |
| cold_new | mixture_prior | 0.529 | 0.238 | 0.230 | 0.221 |
| cold_new | reference_vi | - | 0.240 | 0.230 | 0.220 |
| cold_new | v1 | 0.522 | - | 0.229 | 0.230 |
| cold_new | v2 | 0.564 | 0.256 | 0.244 | 0.238 |
| cold_new | seasonal_naive_adjusted | - | 0.308 | 0.350 | 0.312 |
| cold_new | seasonal_naive | - | 0.388 | 0.443 | 0.394 |
| cold_new | store_siblings | 0.537 | - | - | - |

## Scaled counterfactual-demand CRPS by context length

| split | method | day 0 | k = 7 | k = 14 | k = 28 |
| --- | --- | --- | --- | --- | --- |
| cold_known | final | 0.635 | 0.181 | 0.175 | 0.175 |
| cold_known | final_r0 | - | 0.182 | 0.175 | 0.176 |
| cold_known | final_r1 | - | 0.182 | 0.176 | 0.175 |
| cold_known | mixture_prior | 0.616 | 0.183 | 0.175 | 0.175 |
| cold_known | reference_vi | - | 0.183 | 0.173 | 0.168 |
| cold_known | v1 | 0.623 | - | 0.182 | 0.182 |
| cold_known | v2 | 0.616 | 0.191 | 0.186 | 0.188 |
| cold_known | seasonal_naive_adjusted | - | - | - | - |
| cold_known | seasonal_naive | - | - | - | - |
| cold_known | store_siblings | - | - | - | - |
| cold_new | final | 0.556 | 0.191 | 0.185 | 0.177 |
| cold_new | final_r0 | - | 0.192 | 0.187 | 0.180 |
| cold_new | final_r1 | - | 0.190 | 0.185 | 0.177 |
| cold_new | mixture_prior | 0.541 | 0.191 | 0.188 | 0.178 |
| cold_new | reference_vi | - | 0.194 | 0.190 | 0.174 |
| cold_new | v1 | 0.537 | - | 0.191 | 0.191 |
| cold_new | v2 | 0.562 | 0.208 | 0.210 | 0.207 |
| cold_new | seasonal_naive_adjusted | - | - | - | - |
| cold_new | seasonal_naive | - | - | - | - |
| cold_new | store_siblings | - | - | - | - |

## 90% coverage by context length

| split | method | day 0 | k = 7 | k = 14 | k = 28 |
| --- | --- | --- | --- | --- | --- |
| cold_known | final | 0.971 | 0.903 | 0.885 | 0.884 |
| cold_known | final_r0 | - | 0.904 | 0.882 | 0.878 |
| cold_known | final_r1 | - | 0.900 | 0.884 | 0.889 |
| cold_known | mixture_prior | 0.940 | 0.904 | 0.893 | 0.893 |
| cold_known | reference_vi | - | 0.912 | 0.894 | 0.890 |
| cold_known | v1 | 0.894 | - | 0.898 | 0.896 |
| cold_known | v2 | 0.998 | 0.885 | 0.872 | 0.866 |
| cold_known | seasonal_naive_adjusted | - | 0.666 | 0.713 | 0.829 |
| cold_known | seasonal_naive | - | 0.652 | 0.697 | 0.839 |
| cold_known | store_siblings | 0.714 | - | - | - |
| cold_new | final | 0.978 | 0.875 | 0.861 | 0.864 |
| cold_new | final_r0 | - | 0.879 | 0.872 | 0.853 |
| cold_new | final_r1 | - | 0.868 | 0.860 | 0.864 |
| cold_new | mixture_prior | 0.945 | 0.894 | 0.886 | 0.875 |
| cold_new | reference_vi | - | 0.883 | 0.875 | 0.874 |
| cold_new | v1 | 0.915 | - | 0.887 | 0.890 |
| cold_new | v2 | 0.998 | 0.862 | 0.850 | 0.843 |
| cold_new | seasonal_naive_adjusted | - | 0.639 | 0.662 | 0.803 |
| cold_new | seasonal_naive | - | 0.652 | 0.672 | 0.817 |
| cold_new | store_siblings | 0.954 | - | - | - |

## All scores at k = 0

| split | method | n_series | sales CRPS / scale | demand CRPS / scale | 90% coverage | 90% width | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | 210 | 0.617 | 0.635 | 0.971 | 21.120 | 2.909 |
| cold_known | mixture_prior | 210 | 0.594 | 0.616 | 0.940 | 18.511 | 1.885 |
| cold_known | v1 | 210 | 0.592 | 0.623 | 0.894 | 16.221 | - |
| cold_known | v2 | 210 | 0.610 | 0.616 | 0.998 | 30.334 | - |
| cold_known | store_siblings | 210 | 0.706 | - | 0.714 | 13.062 | 0.069 |
| cold_new | final | 82 | 0.551 | 0.556 | 0.978 | 21.029 | 2.360 |
| cold_new | mixture_prior | 82 | 0.529 | 0.541 | 0.945 | 18.183 | 1.328 |
| cold_new | v1 | 82 | 0.522 | 0.537 | 0.915 | 15.804 | - |
| cold_new | v2 | 82 | 0.564 | 0.562 | 0.998 | 29.688 | - |
| cold_new | store_siblings | 82 | 0.537 | - | 0.954 | 16.905 | 0.035 |

## All scores at k = 7

| split | method | n_series | sales CRPS / scale | demand CRPS / scale | 90% coverage | 90% width | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | 210 | 0.228 | 0.181 | 0.903 | 8.462 | 1.808 |
| cold_known | final_r0 | 210 | 0.228 | 0.182 | 0.904 | 8.509 | 1.516 |
| cold_known | final_r1 | 210 | 0.229 | 0.182 | 0.900 | 8.393 | 1.573 |
| cold_known | mixture_prior | 210 | 0.227 | 0.183 | 0.904 | 7.798 | 1.650 |
| cold_known | reference_vi | 210 | 0.229 | 0.183 | 0.912 | 8.782 | 50.575 |
| cold_known | v2 | 210 | 0.236 | 0.191 | 0.885 | 8.981 | - |
| cold_known | seasonal_naive_adjusted | 210 | 0.290 | - | 0.666 | 5.535 | 0.022 |
| cold_known | seasonal_naive | 210 | 0.358 | - | 0.652 | 6.916 | 0.022 |
| cold_new | final | 82 | 0.241 | 0.191 | 0.875 | 8.230 | 1.059 |
| cold_new | final_r0 | 82 | 0.241 | 0.192 | 0.879 | 8.315 | 0.750 |
| cold_new | final_r1 | 82 | 0.242 | 0.190 | 0.868 | 8.117 | 0.694 |
| cold_new | mixture_prior | 82 | 0.238 | 0.191 | 0.894 | 7.688 | 0.804 |
| cold_new | reference_vi | 82 | 0.240 | 0.194 | 0.883 | 8.488 | 32.022 |
| cold_new | v2 | 82 | 0.256 | 0.208 | 0.862 | 8.626 | - |
| cold_new | seasonal_naive_adjusted | 82 | 0.308 | - | 0.639 | 5.583 | 0.007 |
| cold_new | seasonal_naive | 82 | 0.388 | - | 0.652 | 7.118 | 0.007 |

## All scores at k = 14

| split | method | n_series | sales CRPS / scale | demand CRPS / scale | 90% coverage | 90% width | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | 210 | 0.221 | 0.175 | 0.885 | 7.763 | 1.907 |
| cold_known | final_r0 | 210 | 0.221 | 0.175 | 0.882 | 7.770 | 1.559 |
| cold_known | final_r1 | 210 | 0.221 | 0.176 | 0.884 | 7.737 | 1.446 |
| cold_known | mixture_prior | 210 | 0.220 | 0.175 | 0.893 | 7.327 | 1.376 |
| cold_known | reference_vi | 210 | 0.219 | 0.173 | 0.894 | 7.945 | 46.935 |
| cold_known | v1 | 210 | 0.220 | 0.182 | 0.898 | 7.398 | - |
| cold_known | v2 | 210 | 0.229 | 0.186 | 0.872 | 8.039 | - |
| cold_known | seasonal_naive_adjusted | 210 | 0.321 | - | 0.713 | 6.807 | 0.018 |
| cold_known | seasonal_naive | 210 | 0.400 | - | 0.697 | 8.583 | 0.016 |
| cold_new | final | 82 | 0.230 | 0.185 | 0.861 | 7.586 | 1.076 |
| cold_new | final_r0 | 82 | 0.230 | 0.187 | 0.872 | 7.623 | 0.756 |
| cold_new | final_r1 | 82 | 0.231 | 0.185 | 0.860 | 7.582 | 0.670 |
| cold_new | mixture_prior | 82 | 0.230 | 0.188 | 0.886 | 7.224 | 0.723 |
| cold_new | reference_vi | 82 | 0.230 | 0.190 | 0.875 | 7.639 | 27.126 |
| cold_new | v1 | 82 | 0.229 | 0.191 | 0.887 | 7.398 | - |
| cold_new | v2 | 82 | 0.244 | 0.210 | 0.850 | 7.829 | - |
| cold_new | seasonal_naive_adjusted | 82 | 0.350 | - | 0.662 | 6.838 | 0.012 |
| cold_new | seasonal_naive | 82 | 0.443 | - | 0.672 | 8.565 | 0.011 |

## All scores at k = 28

| split | method | n_series | sales CRPS / scale | demand CRPS / scale | 90% coverage | 90% width | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | 210 | 0.221 | 0.175 | 0.884 | 7.614 | 1.771 |
| cold_known | final_r0 | 210 | 0.221 | 0.176 | 0.878 | 7.556 | 1.226 |
| cold_known | final_r1 | 210 | 0.221 | 0.175 | 0.889 | 7.665 | 1.243 |
| cold_known | mixture_prior | 210 | 0.219 | 0.175 | 0.893 | 7.299 | 1.439 |
| cold_known | reference_vi | 210 | 0.216 | 0.168 | 0.890 | 7.617 | 86.681 |
| cold_known | v1 | 210 | 0.221 | 0.182 | 0.896 | 7.397 | - |
| cold_known | v2 | 210 | 0.230 | 0.188 | 0.866 | 7.765 | - |
| cold_known | seasonal_naive_adjusted | 210 | 0.281 | - | 0.829 | 8.309 | 0.018 |
| cold_known | seasonal_naive | 210 | 0.348 | - | 0.839 | 10.578 | 0.016 |
| cold_new | final | 82 | 0.223 | 0.177 | 0.864 | 7.336 | 1.136 |
| cold_new | final_r0 | 82 | 0.224 | 0.180 | 0.853 | 7.237 | 0.788 |
| cold_new | final_r1 | 82 | 0.224 | 0.177 | 0.864 | 7.413 | 0.734 |
| cold_new | mixture_prior | 82 | 0.221 | 0.178 | 0.875 | 7.076 | 0.708 |
| cold_new | reference_vi | 82 | 0.220 | 0.174 | 0.874 | 7.265 | 42.956 |
| cold_new | v1 | 82 | 0.230 | 0.191 | 0.890 | 7.416 | - |
| cold_new | v2 | 82 | 0.238 | 0.207 | 0.843 | 7.459 | - |
| cold_new | seasonal_naive_adjusted | 82 | 0.312 | - | 0.803 | 8.270 | 0.006 |
| cold_new | seasonal_naive | 82 | 0.394 | - | 0.817 | 10.203 | 0.007 |

## Strata at k = 14 (scaled sales CRPS)

| split | method | all | stockout_in_context | no_stockout_in_context | low_volume | regular_volume | few_siblings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | 0.221 | 0.227 | 0.216 | 0.181 | 0.221 | 0.214 |
| cold_known | final_r0 | 0.221 | 0.228 | 0.215 | 0.172 | 0.222 | 0.216 |
| cold_known | final_r1 | 0.221 | 0.228 | 0.216 | 0.186 | 0.222 | 0.215 |
| cold_known | mixture_prior | 0.220 | 0.224 | 0.217 | 0.167 | 0.221 | 0.214 |
| cold_known | reference_vi | 0.219 | 0.224 | 0.214 | 0.189 | 0.219 | 0.207 |
| cold_known | v1 | 0.220 | 0.223 | 0.218 | 0.165 | 0.221 | 0.216 |
| cold_known | v2 | 0.229 | 0.236 | 0.223 | 0.172 | 0.230 | 0.221 |
| cold_known | seasonal_naive_adjusted | 0.321 | 0.328 | 0.315 | 0.458 | 0.319 | 0.288 |
| cold_known | seasonal_naive | 0.400 | 0.454 | 0.355 | 0.459 | 0.399 | 0.390 |
| cold_new | final | 0.230 | 0.262 | 0.201 | 0.014 | 0.233 | - |
| cold_new | final_r0 | 0.230 | 0.261 | 0.201 | 0.016 | 0.233 | - |
| cold_new | final_r1 | 0.231 | 0.264 | 0.202 | 0.013 | 0.234 | - |
| cold_new | mixture_prior | 0.230 | 0.262 | 0.201 | 0.035 | 0.232 | - |
| cold_new | reference_vi | 0.230 | 0.263 | 0.200 | 0.001 | 0.233 | - |
| cold_new | v1 | 0.229 | 0.262 | 0.200 | 0.003 | 0.232 | - |
| cold_new | v2 | 0.244 | 0.275 | 0.216 | 0.007 | 0.247 | - |
| cold_new | seasonal_naive_adjusted | 0.350 | 0.382 | 0.322 | 0.000 | 0.355 | - |
| cold_new | seasonal_naive | 0.443 | 0.506 | 0.386 | 0.000 | 0.449 | - |

## By test-day availability at k = 14

| split | method | availability | share_of_days | crps_scaled | median_bias_scaled | coverage |
| --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | in stock | 0.791 | 0.224 | -0.013 | 0.905 |
| cold_known | final_r0 | in stock | 0.791 | 0.224 | -0.011 | 0.901 |
| cold_known | final_r1 | in stock | 0.791 | 0.225 | -0.014 | 0.902 |
| cold_known | mixture_prior | in stock | 0.791 | 0.225 | -0.013 | 0.896 |
| cold_known | reference_vi | in stock | 0.791 | 0.222 | -0.015 | 0.910 |
| cold_known | v1 | in stock | 0.791 | 0.227 | -0.011 | 0.898 |
| cold_known | v2 | in stock | 0.791 | 0.227 | -0.032 | 0.905 |
| cold_known | seasonal_naive_adjusted | in stock | 0.791 | 0.335 | 0.035 | 0.716 |
| cold_known | seasonal_naive | in stock | 0.791 | 0.358 | -0.016 | 0.727 |
| cold_known | final | partial stockout | 0.159 | 0.239 | 0.054 | 0.903 |
| cold_known | final_r0 | partial stockout | 0.159 | 0.240 | 0.056 | 0.910 |
| cold_known | final_r1 | partial stockout | 0.159 | 0.237 | 0.053 | 0.918 |
| cold_known | mixture_prior | partial stockout | 0.159 | 0.236 | 0.027 | 0.897 |
| cold_known | reference_vi | partial stockout | 0.159 | 0.235 | 0.032 | 0.903 |
| cold_known | v1 | partial stockout | 0.159 | 0.232 | 0.006 | 0.912 |
| cold_known | v2 | partial stockout | 0.159 | 0.253 | 0.087 | 0.903 |
| cold_known | seasonal_naive_adjusted | partial stockout | 0.159 | 0.326 | -0.028 | 0.667 |
| cold_known | seasonal_naive | partial stockout | 0.159 | 0.445 | 0.158 | 0.659 |
| cold_known | final | severe stockout | 0.050 | 0.119 | 0.087 | 0.507 |
| cold_known | final_r0 | severe stockout | 0.050 | 0.119 | 0.086 | 0.500 |
| cold_known | final_r1 | severe stockout | 0.050 | 0.119 | 0.088 | 0.493 |
| cold_known | mixture_prior | severe stockout | 0.050 | 0.093 | 0.026 | 0.824 |
| cold_known | reference_vi | severe stockout | 0.050 | 0.114 | 0.071 | 0.601 |
| cold_known | v1 | severe stockout | 0.050 | 0.083 | 0.013 | 0.865 |
| cold_known | v2 | severe stockout | 0.050 | 0.188 | 0.209 | 0.264 |
| cold_known | seasonal_naive_adjusted | severe stockout | 0.050 | 0.082 | -0.054 | 0.811 |
| cold_known | seasonal_naive | severe stockout | 0.050 | 0.910 | 1.127 | 0.331 |
| cold_new | final | in stock | 0.756 | 0.232 | -0.039 | 0.893 |
| cold_new | final_r0 | in stock | 0.756 | 0.232 | -0.038 | 0.901 |
| cold_new | final_r1 | in stock | 0.756 | 0.233 | -0.035 | 0.893 |
| cold_new | mixture_prior | in stock | 0.756 | 0.235 | -0.034 | 0.888 |
| cold_new | reference_vi | in stock | 0.756 | 0.232 | -0.044 | 0.896 |
| cold_new | v1 | in stock | 0.756 | 0.237 | -0.027 | 0.889 |
| cold_new | v2 | in stock | 0.756 | 0.239 | -0.061 | 0.892 |
| cold_new | seasonal_naive_adjusted | in stock | 0.756 | 0.367 | 0.072 | 0.661 |
| cold_new | seasonal_naive | in stock | 0.756 | 0.385 | -0.030 | 0.700 |
| cold_new | final | partial stockout | 0.172 | 0.247 | 0.070 | 0.894 |
| cold_new | final_r0 | partial stockout | 0.172 | 0.249 | 0.063 | 0.894 |
| cold_new | final_r1 | partial stockout | 0.172 | 0.248 | 0.073 | 0.889 |
| cold_new | mixture_prior | partial stockout | 0.172 | 0.243 | 0.033 | 0.899 |
| cold_new | reference_vi | partial stockout | 0.172 | 0.250 | 0.039 | 0.884 |
| cold_new | v1 | partial stockout | 0.172 | 0.235 | 0.030 | 0.894 |
| cold_new | v2 | partial stockout | 0.172 | 0.266 | 0.096 | 0.889 |
| cold_new | seasonal_naive_adjusted | partial stockout | 0.172 | 0.358 | 0.070 | 0.646 |
| cold_new | seasonal_naive | partial stockout | 0.172 | 0.514 | 0.227 | 0.652 |
| cold_new | final | severe stockout | 0.071 | 0.165 | 0.055 | 0.451 |
| cold_new | final_r0 | severe stockout | 0.071 | 0.166 | 0.055 | 0.512 |
| cold_new | final_r1 | severe stockout | 0.071 | 0.166 | 0.057 | 0.439 |
| cold_new | mixture_prior | severe stockout | 0.071 | 0.145 | -0.026 | 0.829 |
| cold_new | reference_vi | severe stockout | 0.071 | 0.159 | 0.006 | 0.622 |
| cold_new | v1 | severe stockout | 0.071 | 0.138 | -0.044 | 0.841 |
| cold_new | v2 | severe stockout | 0.071 | 0.241 | 0.224 | 0.317 |
| cold_new | seasonal_naive_adjusted | severe stockout | 0.071 | 0.154 | -0.113 | 0.707 |
| cold_new | seasonal_naive | severe stockout | 0.071 | 0.885 | 1.095 | 0.415 |

## Paired bootstraps, final - other: sales, k = 0

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | mixture_prior | 210 | 0.023 | 0.015 | 0.032 | 0.329 | no | yes |
| cold_known | v1 | 210 | 0.025 | 0.017 | 0.034 | 0.281 | no | yes |
| cold_known | v2 | 210 | 0.007 | -0.012 | 0.029 | 0.705 | no | no |
| cold_known | store_siblings | 210 | -0.089 | -0.148 | -0.034 | 0.581 | yes | no |
| cold_new | mixture_prior | 82 | 0.021 | 0.010 | 0.035 | 0.317 | no | yes |
| cold_new | v1 | 82 | 0.029 | 0.015 | 0.043 | 0.305 | no | yes |
| cold_new | v2 | 82 | -0.013 | -0.038 | 0.017 | 0.793 | no | no |
| cold_new | store_siblings | 82 | 0.013 | -0.014 | 0.043 | 0.549 | no | no |

## Paired bootstraps, final - other: sales, k = 7

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.000 | -0.001 | 0.001 | 0.481 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.002 | 0.000 | 0.524 | no | no |
| cold_known | mixture_prior | 210 | 0.000 | -0.003 | 0.003 | 0.338 | no | no |
| cold_known | reference_vi | 210 | -0.001 | -0.004 | 0.002 | 0.467 | no | no |
| cold_known | v2 | 210 | -0.008 | -0.011 | -0.004 | 0.643 | yes | no |
| cold_known | seasonal_naive_adjusted | 210 | -0.063 | -0.072 | -0.055 | 0.871 | yes | no |
| cold_known | seasonal_naive | 210 | -0.130 | -0.145 | -0.115 | 0.933 | yes | no |
| cold_new | final_r0 | 82 | 0.000 | -0.001 | 0.002 | 0.561 | no | no |
| cold_new | final_r1 | 82 | -0.001 | -0.002 | 0.000 | 0.598 | no | no |
| cold_new | mixture_prior | 82 | 0.003 | -0.000 | 0.007 | 0.305 | no | no |
| cold_new | reference_vi | 82 | 0.002 | -0.002 | 0.005 | 0.585 | no | no |
| cold_new | v2 | 82 | -0.014 | -0.020 | -0.009 | 0.793 | yes | no |
| cold_new | seasonal_naive_adjusted | 82 | -0.067 | -0.083 | -0.052 | 0.854 | yes | no |
| cold_new | seasonal_naive | 82 | -0.147 | -0.172 | -0.125 | 0.939 | yes | no |

## Paired bootstraps, final - other: sales, k = 14

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.000 | -0.001 | 0.001 | 0.500 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.002 | 0.000 | 0.533 | no | no |
| cold_known | mixture_prior | 210 | 0.001 | -0.002 | 0.003 | 0.405 | no | no |
| cold_known | reference_vi | 210 | 0.002 | -0.001 | 0.005 | 0.438 | no | no |
| cold_known | v1 | 210 | 0.000 | -0.003 | 0.004 | 0.443 | no | no |
| cold_known | v2 | 210 | -0.008 | -0.011 | -0.005 | 0.681 | yes | no |
| cold_known | seasonal_naive_adjusted | 210 | -0.100 | -0.117 | -0.083 | 0.852 | yes | no |
| cold_known | seasonal_naive | 210 | -0.179 | -0.200 | -0.159 | 0.933 | yes | no |
| cold_new | final_r0 | 82 | 0.000 | -0.001 | 0.001 | 0.585 | no | no |
| cold_new | final_r1 | 82 | -0.001 | -0.002 | 0.000 | 0.537 | no | no |
| cold_new | mixture_prior | 82 | 0.000 | -0.003 | 0.004 | 0.378 | no | no |
| cold_new | reference_vi | 82 | 0.000 | -0.003 | 0.003 | 0.415 | no | no |
| cold_new | v1 | 82 | 0.000 | -0.004 | 0.004 | 0.427 | no | no |
| cold_new | v2 | 82 | -0.014 | -0.018 | -0.010 | 0.805 | yes | no |
| cold_new | seasonal_naive_adjusted | 82 | -0.120 | -0.150 | -0.095 | 0.890 | yes | no |
| cold_new | seasonal_naive | 82 | -0.213 | -0.249 | -0.181 | 0.976 | yes | no |

## Paired bootstraps, final - other: sales, k = 28

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.000 | -0.001 | 0.000 | 0.524 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.001 | 0.000 | 0.529 | no | no |
| cold_known | mixture_prior | 210 | 0.001 | -0.001 | 0.003 | 0.414 | no | no |
| cold_known | reference_vi | 210 | 0.005 | 0.002 | 0.008 | 0.386 | no | yes |
| cold_known | v1 | 210 | 0.000 | -0.004 | 0.004 | 0.476 | no | no |
| cold_known | v2 | 210 | -0.009 | -0.012 | -0.006 | 0.729 | yes | no |
| cold_known | seasonal_naive_adjusted | 210 | -0.061 | -0.072 | -0.050 | 0.810 | yes | no |
| cold_known | seasonal_naive | 210 | -0.128 | -0.143 | -0.112 | 0.895 | yes | no |
| cold_new | final_r0 | 82 | -0.001 | -0.003 | 0.001 | 0.512 | no | no |
| cold_new | final_r1 | 82 | -0.001 | -0.002 | 0.001 | 0.622 | no | no |
| cold_new | mixture_prior | 82 | 0.002 | -0.001 | 0.005 | 0.402 | no | no |
| cold_new | reference_vi | 82 | 0.004 | -0.001 | 0.009 | 0.427 | no | no |
| cold_new | v1 | 82 | -0.006 | -0.014 | 0.001 | 0.488 | no | no |
| cold_new | v2 | 82 | -0.015 | -0.019 | -0.010 | 0.841 | yes | no |
| cold_new | seasonal_naive_adjusted | 82 | -0.089 | -0.111 | -0.069 | 0.878 | yes | no |
| cold_new | seasonal_naive | 82 | -0.171 | -0.198 | -0.146 | 0.988 | yes | no |

## Paired bootstraps, final - other: demand, k = 0

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | mixture_prior | 210 | 0.019 | 0.009 | 0.029 | 0.390 | no | yes |
| cold_known | v1 | 210 | 0.012 | 0.002 | 0.021 | 0.329 | no | yes |
| cold_known | v2 | 210 | 0.018 | -0.001 | 0.039 | 0.676 | no | no |
| cold_new | mixture_prior | 82 | 0.015 | 0.002 | 0.032 | 0.378 | no | yes |
| cold_new | v1 | 82 | 0.020 | 0.003 | 0.034 | 0.329 | no | yes |
| cold_new | v2 | 82 | -0.006 | -0.030 | 0.023 | 0.720 | no | no |

## Paired bootstraps, final - other: demand, k = 7

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.001 | -0.002 | 0.001 | 0.505 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.002 | 0.001 | 0.490 | no | no |
| cold_known | mixture_prior | 210 | -0.002 | -0.006 | 0.002 | 0.486 | no | no |
| cold_known | reference_vi | 210 | -0.001 | -0.005 | 0.001 | 0.514 | no | no |
| cold_known | v2 | 210 | -0.010 | -0.015 | -0.005 | 0.552 | yes | no |
| cold_new | final_r0 | 82 | -0.001 | -0.005 | 0.002 | 0.512 | no | no |
| cold_new | final_r1 | 82 | 0.001 | -0.001 | 0.003 | 0.537 | no | no |
| cold_new | mixture_prior | 82 | 0.000 | -0.006 | 0.007 | 0.549 | no | no |
| cold_new | reference_vi | 82 | -0.003 | -0.011 | 0.003 | 0.476 | no | no |
| cold_new | v2 | 82 | -0.018 | -0.025 | -0.011 | 0.683 | yes | no |

## Paired bootstraps, final - other: demand, k = 14

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.001 | -0.002 | 0.001 | 0.500 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.003 | 0.000 | 0.495 | no | no |
| cold_known | mixture_prior | 210 | -0.000 | -0.004 | 0.004 | 0.486 | no | no |
| cold_known | reference_vi | 210 | 0.002 | -0.001 | 0.006 | 0.424 | no | no |
| cold_known | v1 | 210 | -0.007 | -0.012 | -0.002 | 0.524 | yes | no |
| cold_known | v2 | 210 | -0.011 | -0.016 | -0.006 | 0.614 | yes | no |
| cold_new | final_r0 | 82 | -0.002 | -0.005 | 0.001 | 0.512 | no | no |
| cold_new | final_r1 | 82 | -0.000 | -0.003 | 0.002 | 0.537 | no | no |
| cold_new | mixture_prior | 82 | -0.003 | -0.008 | 0.002 | 0.561 | no | no |
| cold_new | reference_vi | 82 | -0.005 | -0.011 | 0.000 | 0.549 | no | no |
| cold_new | v1 | 82 | -0.006 | -0.012 | -0.000 | 0.476 | yes | no |
| cold_new | v2 | 82 | -0.025 | -0.034 | -0.017 | 0.817 | yes | no |

## Paired bootstraps, final - other: demand, k = 28

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.001 | -0.002 | 0.001 | 0.557 | no | no |
| cold_known | final_r1 | 210 | -0.000 | -0.002 | 0.001 | 0.510 | no | no |
| cold_known | mixture_prior | 210 | -0.000 | -0.004 | 0.003 | 0.481 | no | no |
| cold_known | reference_vi | 210 | 0.007 | 0.003 | 0.011 | 0.419 | no | yes |
| cold_known | v1 | 210 | -0.007 | -0.013 | -0.001 | 0.552 | yes | no |
| cold_known | v2 | 210 | -0.013 | -0.017 | -0.009 | 0.648 | yes | no |
| cold_new | final_r0 | 82 | -0.003 | -0.006 | 0.000 | 0.427 | no | no |
| cold_new | final_r1 | 82 | 0.000 | -0.002 | 0.003 | 0.549 | no | no |
| cold_new | mixture_prior | 82 | -0.001 | -0.006 | 0.003 | 0.585 | no | no |
| cold_new | reference_vi | 82 | 0.003 | -0.004 | 0.014 | 0.476 | no | no |
| cold_new | v1 | 82 | -0.014 | -0.025 | -0.001 | 0.585 | yes | no |
| cold_new | v2 | 82 | -0.030 | -0.041 | -0.021 | 0.780 | yes | no |

## Paired bootstraps, final - other: sales|severe stockout, k = 0

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | mixture_prior | 99 | 0.029 | 0.020 | 0.039 | 0.192 | no | yes |
| cold_known | v1 | 99 | 0.038 | 0.026 | 0.053 | 0.192 | no | yes |
| cold_known | v2 | 99 | -0.053 | -0.092 | -0.026 | 0.879 | yes | no |
| cold_known | store_siblings | 99 | -0.725 | -0.869 | -0.593 | 0.960 | yes | no |
| cold_new | mixture_prior | 44 | 0.027 | 0.006 | 0.054 | 0.205 | no | yes |
| cold_new | v1 | 44 | 0.034 | 0.008 | 0.070 | 0.205 | no | yes |
| cold_new | v2 | 44 | -0.045 | -0.079 | -0.014 | 0.841 | yes | no |
| cold_new | store_siblings | 44 | -0.479 | -0.628 | -0.342 | 0.909 | yes | no |

## Paired bootstraps, final - other: sales|severe stockout, k = 7

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 99 | 0.001 | -0.001 | 0.003 | 0.384 | no | no |
| cold_known | final_r1 | 99 | -0.001 | -0.003 | 0.001 | 0.586 | no | no |
| cold_known | mixture_prior | 99 | 0.020 | 0.014 | 0.028 | 0.172 | no | yes |
| cold_known | reference_vi | 99 | 0.001 | -0.015 | 0.012 | 0.263 | no | no |
| cold_known | v2 | 99 | -0.063 | -0.078 | -0.047 | 0.919 | yes | no |
| cold_known | seasonal_naive_adjusted | 99 | 0.038 | 0.013 | 0.061 | 0.212 | no | yes |
| cold_known | seasonal_naive | 99 | -0.778 | -0.867 | -0.688 | 0.960 | yes | no |
| cold_new | final_r0 | 44 | -0.003 | -0.006 | 0.001 | 0.455 | no | no |
| cold_new | final_r1 | 44 | -0.000 | -0.004 | 0.003 | 0.500 | no | no |
| cold_new | mixture_prior | 44 | 0.022 | 0.009 | 0.036 | 0.250 | no | yes |
| cold_new | reference_vi | 44 | 0.003 | -0.006 | 0.012 | 0.341 | no | no |
| cold_new | v2 | 44 | -0.093 | -0.130 | -0.056 | 0.864 | yes | no |
| cold_new | seasonal_naive_adjusted | 44 | 0.005 | -0.033 | 0.045 | 0.386 | no | no |
| cold_new | seasonal_naive | 44 | -0.604 | -0.728 | -0.490 | 0.886 | yes | no |

## Paired bootstraps, final - other: sales|severe stockout, k = 14

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 99 | 0.000 | -0.001 | 0.002 | 0.374 | no | no |
| cold_known | final_r1 | 99 | -0.001 | -0.004 | 0.002 | 0.505 | no | no |
| cold_known | mixture_prior | 99 | 0.026 | 0.018 | 0.033 | 0.222 | no | yes |
| cold_known | reference_vi | 99 | 0.005 | -0.012 | 0.018 | 0.283 | no | no |
| cold_known | v1 | 99 | 0.036 | 0.026 | 0.045 | 0.172 | no | yes |
| cold_known | v2 | 99 | -0.069 | -0.087 | -0.052 | 0.899 | yes | no |
| cold_known | seasonal_naive_adjusted | 99 | 0.037 | 0.011 | 0.061 | 0.232 | no | yes |
| cold_known | seasonal_naive | 99 | -0.791 | -0.910 | -0.685 | 0.929 | yes | no |
| cold_new | final_r0 | 44 | -0.001 | -0.004 | 0.001 | 0.455 | no | no |
| cold_new | final_r1 | 44 | -0.001 | -0.004 | 0.001 | 0.636 | no | no |
| cold_new | mixture_prior | 44 | 0.020 | 0.007 | 0.031 | 0.295 | no | yes |
| cold_new | reference_vi | 44 | 0.005 | -0.004 | 0.015 | 0.341 | no | no |
| cold_new | v1 | 44 | 0.027 | 0.012 | 0.041 | 0.250 | no | yes |
| cold_new | v2 | 44 | -0.076 | -0.105 | -0.048 | 0.864 | yes | no |
| cold_new | seasonal_naive_adjusted | 44 | 0.010 | -0.022 | 0.041 | 0.386 | no | no |
| cold_new | seasonal_naive | 44 | -0.721 | -0.902 | -0.543 | 0.909 | yes | no |

## Paired bootstraps, final - other: sales|severe stockout, k = 28

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 99 | 0.000 | -0.001 | 0.002 | 0.414 | no | no |
| cold_known | final_r1 | 99 | -0.001 | -0.003 | 0.001 | 0.586 | no | no |
| cold_known | mixture_prior | 99 | 0.031 | 0.021 | 0.041 | 0.222 | no | yes |
| cold_known | reference_vi | 99 | 0.008 | -0.012 | 0.024 | 0.354 | no | no |
| cold_known | v1 | 99 | 0.033 | 0.023 | 0.042 | 0.172 | no | yes |
| cold_known | v2 | 99 | -0.072 | -0.092 | -0.053 | 0.909 | yes | no |
| cold_known | seasonal_naive_adjusted | 99 | 0.036 | 0.012 | 0.058 | 0.222 | no | yes |
| cold_known | seasonal_naive | 99 | -0.721 | -0.810 | -0.627 | 0.949 | yes | no |
| cold_new | final_r0 | 44 | 0.000 | -0.002 | 0.002 | 0.432 | no | no |
| cold_new | final_r1 | 44 | -0.003 | -0.005 | -0.001 | 0.705 | yes | no |
| cold_new | mixture_prior | 44 | 0.021 | 0.009 | 0.032 | 0.227 | no | yes |
| cold_new | reference_vi | 44 | 0.012 | 0.000 | 0.024 | 0.273 | no | yes |
| cold_new | v1 | 44 | 0.026 | 0.014 | 0.038 | 0.227 | no | yes |
| cold_new | v2 | 44 | -0.074 | -0.100 | -0.048 | 0.864 | yes | no |
| cold_new | seasonal_naive_adjusted | 44 | 0.009 | -0.023 | 0.039 | 0.364 | no | no |
| cold_new | seasonal_naive | 44 | -0.618 | -0.767 | -0.469 | 0.909 | yes | no |

## Paired bootstraps, final - other: sales|in stock, k = 0

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | mixture_prior | 210 | 0.024 | 0.014 | 0.034 | 0.338 | no | yes |
| cold_known | v1 | 210 | 0.023 | 0.014 | 0.032 | 0.314 | no | yes |
| cold_known | v2 | 210 | 0.021 | -0.000 | 0.045 | 0.700 | no | no |
| cold_known | store_siblings | 210 | -0.040 | -0.096 | 0.021 | 0.490 | no | no |
| cold_new | mixture_prior | 82 | 0.020 | 0.007 | 0.039 | 0.317 | no | yes |
| cold_new | v1 | 82 | 0.024 | 0.008 | 0.039 | 0.317 | no | yes |
| cold_new | v2 | 82 | -0.001 | -0.031 | 0.038 | 0.768 | no | no |
| cold_new | store_siblings | 82 | 0.055 | 0.024 | 0.087 | 0.390 | no | yes |

## Paired bootstraps, final - other: sales|in stock, k = 7

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.000 | -0.001 | 0.001 | 0.495 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.002 | 0.000 | 0.529 | no | no |
| cold_known | mixture_prior | 210 | -0.001 | -0.004 | 0.002 | 0.443 | no | no |
| cold_known | reference_vi | 210 | -0.001 | -0.005 | 0.002 | 0.510 | no | no |
| cold_known | v2 | 210 | -0.003 | -0.006 | 0.000 | 0.576 | no | no |
| cold_known | seasonal_naive_adjusted | 210 | -0.069 | -0.079 | -0.060 | 0.852 | yes | no |
| cold_known | seasonal_naive | 210 | -0.086 | -0.098 | -0.076 | 0.900 | yes | no |
| cold_new | final_r0 | 82 | 0.001 | -0.001 | 0.003 | 0.585 | no | no |
| cold_new | final_r1 | 82 | -0.001 | -0.003 | -0.000 | 0.585 | yes | no |
| cold_new | mixture_prior | 82 | 0.001 | -0.003 | 0.005 | 0.402 | no | no |
| cold_new | reference_vi | 82 | 0.001 | -0.002 | 0.005 | 0.549 | no | no |
| cold_new | v2 | 82 | -0.006 | -0.010 | -0.001 | 0.671 | yes | no |
| cold_new | seasonal_naive_adjusted | 82 | -0.076 | -0.093 | -0.059 | 0.817 | yes | no |
| cold_new | seasonal_naive | 82 | -0.095 | -0.116 | -0.076 | 0.902 | yes | no |

## Paired bootstraps, final - other: sales|in stock, k = 14

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | 0.000 | -0.001 | 0.001 | 0.471 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.002 | -0.000 | 0.571 | yes | no |
| cold_known | mixture_prior | 210 | -0.001 | -0.004 | 0.002 | 0.471 | no | no |
| cold_known | reference_vi | 210 | 0.002 | -0.001 | 0.004 | 0.457 | no | no |
| cold_known | v1 | 210 | -0.003 | -0.007 | 0.001 | 0.514 | no | no |
| cold_known | v2 | 210 | -0.003 | -0.006 | 0.000 | 0.562 | no | no |
| cold_known | seasonal_naive_adjusted | 210 | -0.111 | -0.131 | -0.092 | 0.867 | yes | no |
| cold_known | seasonal_naive | 210 | -0.135 | -0.154 | -0.115 | 0.890 | yes | no |
| cold_new | final_r0 | 82 | 0.001 | -0.001 | 0.002 | 0.512 | no | no |
| cold_new | final_r1 | 82 | -0.001 | -0.003 | 0.000 | 0.561 | no | no |
| cold_new | mixture_prior | 82 | -0.002 | -0.006 | 0.001 | 0.463 | no | no |
| cold_new | reference_vi | 82 | 0.000 | -0.003 | 0.003 | 0.512 | no | no |
| cold_new | v1 | 82 | -0.005 | -0.009 | -0.001 | 0.561 | yes | no |
| cold_new | v2 | 82 | -0.007 | -0.010 | -0.003 | 0.671 | yes | no |
| cold_new | seasonal_naive_adjusted | 82 | -0.135 | -0.166 | -0.103 | 0.915 | yes | no |
| cold_new | seasonal_naive | 82 | -0.153 | -0.181 | -0.127 | 0.951 | yes | no |

## Paired bootstraps, final - other: sales|in stock, k = 28

| split | other | n_series | mean_diff | ci_low | ci_high | share_series_better | final better | final worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final_r0 | 210 | -0.000 | -0.001 | 0.001 | 0.500 | no | no |
| cold_known | final_r1 | 210 | -0.001 | -0.002 | 0.000 | 0.548 | no | no |
| cold_known | mixture_prior | 210 | -0.001 | -0.004 | 0.001 | 0.481 | no | no |
| cold_known | reference_vi | 210 | 0.005 | 0.002 | 0.008 | 0.390 | no | yes |
| cold_known | v1 | 210 | -0.003 | -0.008 | 0.002 | 0.557 | no | no |
| cold_known | v2 | 210 | -0.004 | -0.007 | -0.001 | 0.629 | yes | no |
| cold_known | seasonal_naive_adjusted | 210 | -0.067 | -0.079 | -0.054 | 0.810 | yes | no |
| cold_known | seasonal_naive | 210 | -0.085 | -0.099 | -0.072 | 0.867 | yes | no |
| cold_new | final_r0 | 82 | -0.001 | -0.003 | 0.001 | 0.524 | no | no |
| cold_new | final_r1 | 82 | -0.001 | -0.002 | 0.001 | 0.671 | no | no |
| cold_new | mixture_prior | 82 | -0.001 | -0.004 | 0.002 | 0.476 | no | no |
| cold_new | reference_vi | 82 | 0.002 | -0.003 | 0.009 | 0.524 | no | no |
| cold_new | v1 | 82 | -0.013 | -0.022 | -0.005 | 0.585 | yes | no |
| cold_new | v2 | 82 | -0.009 | -0.014 | -0.005 | 0.732 | yes | no |
| cold_new | seasonal_naive_adjusted | 82 | -0.101 | -0.125 | -0.078 | 0.902 | yes | no |
| cold_new | seasonal_naive | 82 | -0.120 | -0.140 | -0.099 | 0.927 | yes | no |

## Simulation-based checks

| amortizer | k | max calibration error | contraction: log demand at origin | contraction: log scale | contraction: level at origin | contraction: availability floor |
| --- | --- | --- | --- | --- | --- | --- |
| final | 7 | 0.025 | 0.979 | 0.726 | 0.551 | 0.061 |
| final | 14 | 0.027 | 0.983 | 0.774 | 0.573 | 0.037 |
| final | 28 | 0.022 | 0.986 | 0.781 | 0.600 | 0.029 |
| final_r0 | 7 | 0.023 | 0.979 | 0.725 | 0.561 | 0.061 |
| final_r0 | 14 | 0.024 | 0.982 | 0.776 | 0.578 | 0.041 |
| final_r0 | 28 | 0.026 | 0.986 | 0.779 | 0.604 | 0.052 |
| final_r1 | 7 | 0.017 | 0.980 | 0.730 | 0.550 | 0.078 |
| final_r1 | 14 | 0.026 | 0.983 | 0.771 | 0.567 | 0.044 |
| final_r1 | 28 | 0.023 | 0.986 | 0.783 | 0.600 | 0.026 |
| mixture_prior | 7 | 0.029 | 0.983 | 0.896 | 0.593 | 0.122 |
| mixture_prior | 14 | 0.031 | 0.989 | 0.936 | 0.679 | 0.256 |
| mixture_prior | 28 | 0.023 | 0.989 | 0.944 | 0.720 | 0.364 |

## Amortizer training

| amortizer | simulated windows | parameters | simulate (s) | train (s) | epochs | final loss | final validation loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hierarchical_r0 | 49152 | 284082 | 4.082 | 540.449 | 25 | 22.139 | 22.087 |
| hierarchical_r1 | 49152 | 284082 | 3.852 | 431.761 | 25 | 22.129 | 22.095 |
| mixture_r0 | 49152 | 284082 | 5.393 | 458.412 | 25 | 20.682 | 20.643 |

## Prior predictive check

| source | statistic | q05 | q25 | q50 | q75 | q95 |
| --- | --- | --- | --- | --- | --- | --- |
| panel_last_window | coefficient_of_variation | 0.232 | 0.298 | 0.366 | 0.450 | 0.670 |
| hierarchical | coefficient_of_variation | 0.194 | 0.314 | 0.431 | 0.614 | 1.071 |
| mixture | coefficient_of_variation | 0.206 | 0.305 | 0.393 | 0.544 | 1.081 |
| panel_last_window | mean_daily_sales | 0.655 | 4.082 | 6.493 | 10.091 | 17.395 |
| hierarchical | mean_daily_sales | 1.630 | 3.670 | 6.029 | 9.870 | 18.885 |
| mixture | mean_daily_sales | 0.682 | 3.382 | 5.778 | 9.385 | 17.177 |
| panel_last_window | share_zero_days | 0.000 | 0.000 | 0.036 | 0.071 | 0.500 |
| hierarchical | share_zero_days | 0.000 | 0.000 | 0.000 | 0.071 | 0.286 |
| mixture | share_zero_days | 0.000 | 0.000 | 0.000 | 0.036 | 0.357 |

## Recovery of the cold series at k = 14

| split | method | parameter | n | rank_correlation | slope | z_mean | z_sd | coverage_90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_known | final | b_activity_flag_units | 207 | 0.353 | 0.167 | -0.088 | 0.975 | 0.879 |
| cold_known | final_r0 | b_activity_flag_units | 207 | 0.355 | 0.174 | -0.058 | 0.918 | 0.845 |
| cold_known | final_r1 | b_activity_flag_units | 207 | 0.335 | 0.161 | -0.152 | 1.041 | 0.884 |
| cold_known | mixture_prior | b_activity_flag_units | 207 | 0.345 | 0.156 | -0.123 | 1.141 | 0.836 |
| cold_known | reference_vi | b_activity_flag_units | 207 | 0.366 | 0.187 | -0.125 | 1.030 | 0.836 |
| cold_known | final | b_discount_magnitude_units | 207 | 0.352 | 0.254 | -0.264 | 0.869 | 0.884 |
| cold_known | final_r0 | b_discount_magnitude_units | 207 | 0.353 | 0.261 | -0.272 | 0.900 | 0.899 |
| cold_known | final_r1 | b_discount_magnitude_units | 207 | 0.358 | 0.261 | -0.286 | 0.871 | 0.894 |
| cold_known | mixture_prior | b_discount_magnitude_units | 207 | 0.340 | 0.306 | -0.206 | 1.212 | 0.821 |
| cold_known | reference_vi | b_discount_magnitude_units | 207 | 0.355 | 0.257 | -0.355 | 1.103 | 0.836 |
| cold_known | final | b_holiday_flag_units | 207 | 0.650 | 0.526 | -0.051 | 0.967 | 0.860 |
| cold_known | final_r0 | b_holiday_flag_units | 207 | 0.652 | 0.517 | -0.033 | 1.012 | 0.860 |
| cold_known | final_r1 | b_holiday_flag_units | 207 | 0.658 | 0.532 | -0.061 | 0.978 | 0.865 |
| cold_known | mixture_prior | b_holiday_flag_units | 207 | 0.653 | 0.523 | -0.026 | 1.145 | 0.807 |
| cold_known | reference_vi | b_holiday_flag_units | 207 | 0.633 | 0.542 | -0.059 | 1.163 | 0.812 |
| cold_known | final | log_demand_origin | 207 | 0.978 | 1.546 | -0.501 | 0.951 | 0.855 |
| cold_known | final_r0 | log_demand_origin | 207 | 0.977 | 1.559 | -0.472 | 1.007 | 0.845 |
| cold_known | final_r1 | log_demand_origin | 207 | 0.978 | 1.546 | -0.480 | 0.961 | 0.860 |
| cold_known | mixture_prior | log_demand_origin | 207 | 0.977 | 1.300 | -0.527 | 0.908 | 0.899 |
| cold_known | reference_vi | log_demand_origin | 207 | 0.977 | 1.318 | -0.567 | 1.006 | 0.831 |
| cold_known | final | phi_trend | 207 | 0.104 | 0.002 | -3.557 | 1.731 | 0.188 |
| cold_known | final_r0 | phi_trend | 207 | 0.108 | 0.003 | -3.529 | 1.756 | 0.193 |
| cold_known | final_r1 | phi_trend | 207 | 0.025 | 0.001 | -3.592 | 1.701 | 0.193 |
| cold_known | mixture_prior | phi_trend | 207 | 0.148 | 0.004 | -3.255 | 1.615 | 0.208 |
| cold_known | reference_vi | phi_trend | 207 | 0.024 | 0.001 | -3.565 | 1.686 | 0.198 |
| cold_known | final | seasonal_amplitude_units | 207 | 0.383 | 0.243 | -0.594 | 1.346 | 0.758 |
| cold_known | final_r0 | seasonal_amplitude_units | 207 | 0.382 | 0.252 | -0.556 | 1.377 | 0.754 |
| cold_known | final_r1 | seasonal_amplitude_units | 207 | 0.380 | 0.245 | -0.537 | 1.333 | 0.749 |
| cold_known | mixture_prior | seasonal_amplitude_units | 207 | 0.364 | 0.305 | -0.490 | 1.497 | 0.715 |
| cold_known | reference_vi | seasonal_amplitude_units | 207 | 0.369 | 0.245 | -0.867 | 1.736 | 0.623 |
| cold_new | final | b_activity_flag_units | 81 | 0.625 | 0.268 | 0.460 | 1.187 | 0.790 |
| cold_new | final_r0 | b_activity_flag_units | 81 | 0.614 | 0.273 | 0.476 | 1.246 | 0.802 |
| cold_new | final_r1 | b_activity_flag_units | 81 | 0.615 | 0.271 | 0.444 | 1.156 | 0.815 |
| cold_new | mixture_prior | b_activity_flag_units | 81 | 0.557 | 0.215 | 0.590 | 1.360 | 0.741 |
| cold_new | reference_vi | b_activity_flag_units | 81 | 0.601 | 0.300 | 0.506 | 1.150 | 0.790 |
| cold_new | final | b_discount_magnitude_units | 81 | 0.585 | 0.277 | -0.362 | 0.972 | 0.840 |
| cold_new | final_r0 | b_discount_magnitude_units | 81 | 0.587 | 0.281 | -0.398 | 0.932 | 0.852 |
| cold_new | final_r1 | b_discount_magnitude_units | 81 | 0.595 | 0.276 | -0.442 | 0.974 | 0.827 |
| cold_new | mixture_prior | b_discount_magnitude_units | 81 | 0.547 | 0.296 | -0.390 | 1.329 | 0.802 |
| cold_new | reference_vi | b_discount_magnitude_units | 81 | 0.564 | 0.294 | -0.511 | 1.178 | 0.815 |
| cold_new | final | b_holiday_flag_units | 81 | 0.642 | 0.616 | 0.170 | 1.058 | 0.827 |
| cold_new | final_r0 | b_holiday_flag_units | 81 | 0.623 | 0.592 | 0.165 | 1.114 | 0.827 |
| cold_new | final_r1 | b_holiday_flag_units | 81 | 0.644 | 0.629 | 0.083 | 1.093 | 0.802 |
| cold_new | mixture_prior | b_holiday_flag_units | 81 | 0.647 | 0.618 | 0.167 | 1.243 | 0.802 |
| cold_new | reference_vi | b_holiday_flag_units | 81 | 0.615 | 0.641 | 0.061 | 1.227 | 0.802 |
| cold_new | final | log_demand_origin | 81 | 0.976 | 1.063 | -0.456 | 0.907 | 0.901 |
| cold_new | final_r0 | log_demand_origin | 81 | 0.974 | 1.084 | -0.429 | 0.999 | 0.889 |
| cold_new | final_r1 | log_demand_origin | 81 | 0.975 | 1.075 | -0.576 | 0.963 | 0.864 |
| cold_new | mixture_prior | log_demand_origin | 81 | 0.972 | 0.975 | -0.426 | 0.971 | 0.901 |
| cold_new | reference_vi | log_demand_origin | 81 | 0.974 | 1.083 | -0.587 | 1.089 | 0.852 |
| cold_new | final | phi_trend | 81 | 0.052 | 0.002 | -2.849 | 1.761 | 0.272 |
| cold_new | final_r0 | phi_trend | 81 | 0.164 | 0.003 | -2.944 | 1.870 | 0.284 |
| cold_new | final_r1 | phi_trend | 81 | -0.064 | 0.000 | -2.918 | 1.778 | 0.284 |
| cold_new | mixture_prior | phi_trend | 81 | 0.233 | 0.004 | -2.743 | 1.638 | 0.296 |
| cold_new | reference_vi | phi_trend | 81 | 0.047 | 0.003 | -2.939 | 1.777 | 0.296 |
| cold_new | final | seasonal_amplitude_units | 81 | 0.571 | 0.313 | -0.491 | 1.247 | 0.765 |
| cold_new | final_r0 | seasonal_amplitude_units | 81 | 0.577 | 0.318 | -0.526 | 1.247 | 0.790 |
| cold_new | final_r1 | seasonal_amplitude_units | 81 | 0.577 | 0.306 | -0.525 | 1.280 | 0.753 |
| cold_new | mixture_prior | seasonal_amplitude_units | 81 | 0.568 | 0.377 | -0.357 | 1.499 | 0.716 |
| cold_new | reference_vi | seasonal_amplitude_units | 81 | 0.600 | 0.332 | -0.779 | 1.533 | 0.642 |
