# RetailIQ project overview and findings

**Canonical project reference for RetailIQ.** This document summarizes the
dataset, analysis, evaluation methods, and saved findings. For current scorecards,
schemas, date coverage, and forecasts, the connected project artifacts remain
the source of truth.

## Project at a glance

RetailIQ is a forecasting and analysis workspace for the FreshRetailNet-LT
fresh-retail dataset. It explores daily normalized sales, engineers features
that are available at a forecast origin, trains and compares seven-day
forecasts, saves evaluation results, and exposes them in a Streamlit dashboard
with a FastAPI backend. The dashboard presents saved results and can run local
forecasts when a model checkpoint is available.

The local project contains three notebooks: **Initial Data Assessment** checks
file structure, data validity, relationships, and the train/evaluation
boundary; **EDA** studies the observed sales, availability, and coverage
patterns; **Feature Engineering** turns those findings into gap-aware,
forecast-time-safe model inputs. The pipeline and generated artifacts are the
source for model-specific scores and saved predictions.

The work followed a deliberate sequence: understand and validate the data first;
describe demand and availability patterns second; define what information is
available at a forecast origin third; then build baselines and increasingly
flexible models, tune selected families on earlier rolling weeks, compare all
models on shared later-week targets, and expose the results through the API and
dashboard. `pipeline.py` coordinates model runs and artifact generation;
`src/data.py` provides the common panel and feature logic used by the models.

In practical terms, the analysis notebooks explain why the forecasting data
and inputs were treated as they were; `src/models/` contains the estimator and
tuning implementations; `pipeline.py` runs and evaluates them; `saved_models/`
contains checkpoints for fitted or pretrained models; `metrics/` contains
scores, predictions, and diagnostics; and `src/backend/` plus `src/frontend/`
make the artifacts explorable in the app. The app reads the saved work and can
run a supported new forecast locally, while model fitting remains a pipeline
task.

## Dataset provenance and meaning

The public [FreshRetailNet-LT dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT)
describes a large fresh-retail demand dataset with daily and hourly sales,
stockout annotations, and contextual fields such as discounts and weather. The
project's source files come from the dataset's published
[data directory](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT/tree/main/data).
The card identifies Dingdong-Inc as the data developer and lists a CC BY 4.0
license; users should review the [license terms](https://creativecommons.org/licenses/by/4.0/)
and provide attribution when redistributing derived material. The
[maintainer benchmark page](https://dingdong-inc-freshretailnet-lt-leaderboard.static.hf.space/index.html)
describes the July 14-20, 2025 forecasting task and its evaluation protocol.
These public descriptions provide context; RetailIQ answers about connected
rows from the local Parquet files.

### Why this dataset was selected

FreshRetailNet-LT fits the project's purpose because it combines a long
chronological panel of store-product sales with a clearly defined seven-day
evaluation week. It includes nested hourly sales and stock-status histories,
store and product hierarchy identifiers, and retail context such as discounts,
holidays, activity, and weather. That combination supports data-quality work,
retail-specific exploratory analysis, gap-aware multi-series forecasting, and
comparisons between simple seasonal rules, trained models, and a pretrained
zero-shot forecaster. The dataset is also publicly documented, so the data
definition and benchmark context can be traced to its maintainers.

The choice has limits: the target is globally normalized recorded sales, not
revenue or raw units; recorded sales can be constrained by stock availability;
and this public snapshot does not explain every missing product-date row. The
project can compare forecasts of recorded normalized sales, but it cannot infer
true unconstrained demand from these fields alone.

In the connected files, each row is one city-store-product-date record. The
series key is `city_id`, `store_id`, and `product_id`; `dt` is the date.
`sale_amount` is globally normalized daily recorded sales quantity. It is not
an unscaled unit count or revenue. A missing series-date row is unknown: it
must not be interpreted as zero sales. The files have 19 fields:

| Group | Fields |
| --- | --- |
| Identifiers and hierarchy | `city_id`, `store_id`, `management_group_id`, `first_category_id`, `second_category_id`, `third_category_id`, `product_id` |
| Date and daily target | `dt`, `sale_amount` |
| Hourly and availability | `hours_sale`, `hours_stock_status`, `stock_hour6_22_cnt` |
| Retail context | `activity_flag`, `discount`, `holiday_flag` |
| Weather | `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level` |

The card describes a broader benchmark population; local row counts and date
ranges below describe the project snapshot and should be checked against the
connected files for current coverage.

## Notebook 1: Initial Data Assessment

The assessed local snapshot has 7,869,549 training rows across 22,939
city-store-product series, dated June 5, 2023 through July 13, 2025. The held-out
evaluation file has 70,000 rows across 10,000 series, dated July 14-20, 2025.
Each evaluation series appears in training and has seven consecutive
evaluation dates. The evaluation week directly follows the training cutoff.

The assessment found no null cells, duplicate daily keys, exact duplicate rows,
invalid dates, or infinite numeric fields in that snapshot. Hourly arrays had
24 values, and the checked daily/hourly sales and stockout summaries agreed.
These are results of the assessed snapshot, not a guarantee about files later
connected to the app.

Training series have different lengths (42-770 observed rows). In the assessed
snapshot, 8,022 series (34.97%) had internal date gaps, totaling 1,449,312
absent daily records. Mean completeness by series was 87.82%; the least
complete series was 14.43%. EDA also reported 84.69% mean daily coverage across
the 770 calendar dates, a different denominator. Keep these denominators
distinct. The data does not identify why a row is missing, so do not fill gaps
with zero without an explicit, validated preprocessing decision.

Third-level category 161 appears under second-level categories 37 and 59.
Products remain distinct across those branches, so category analysis should
include both parent and child identifiers rather than merging the branches.
Positive sales occur in 4.09% of flagged stockout hours in training and 6.23%
in evaluation. The within-hour event order is unknown; keep both values and do
not treat the flag as proof of an error or as a direct measure of lost demand.

## Notebook 2: EDA findings and interpretation

- Recorded daily sales are right-skewed: the assessed mean was 1.686, median
  1.200, and skewness 8.936; 5.47% of rows recorded zero sales. These values
  are on the globally normalized scale.
- In the EDA snapshot, 64 products (11.1% of the product set) accounted for
  80% of recorded sales; the top 20% accounted for 90.8%. Product 99 had the
  highest total, while product 231 had the highest average per observed
  store-product day. Totals and averages answer different questions and also
  reflect coverage and product mix.
- Average recorded sales were 1.993 on weekend observations and 1.563 on
  weekday observations (about 27.6% higher). A within-series comparison also
  found a median weekend-minus-weekday difference of 0.314 normalized sales
  units. These descriptive patterns do not establish causation.
- The highest average hourly recorded sales occurred at 09:00 (about 0.190
  normalized sales units per observation), followed by 10:00 (about 0.172).
  Hourly comparisons are descriptive; within-hour stockout timing is unknown.
- Stockout, weather, discount, holiday, and activity patterns can guide
  analysis but do not prove demand lost, causal effects, or future feature
  value. Test candidate features on chronological validation data.

### Stockout comparisons use different populations

The EDA notebook reports two distinct sales comparisons that should not be
merged. By stockout duration, mean recorded sales peaked at 2.278 when two
daytime hours were flagged, above the zero-flag mean of 1.731. In a separate
within-series comparison restricted to 22,575 store-product series observed
both with and without daytime stockouts, the mean of the per-series averages
was 1.903 on no-stockout days and 1.451 on stockout days; the median paired
difference (stockout minus no stockout) was -0.200. These results use different
group definitions and estimands. State each population and comparison
separately; neither establishes that stockouts cause a change in demand.

These figures summarize the notebooks' assessed snapshot. For a current
connected-data summary, chat can calculate from the local Parquet files and cite
the source and filters used.

## Notebook 3: Feature Engineering and model approach

The feature-engineering notebook uses a seven-day forecast horizon and a fixed
forecast origin. It keeps exact calendar-date lags (1, 7, 14, and 28 days),
recent-week summaries with observed-day counts, cyclic weekday features, and
categorical identifiers as candidates. Missing lags remain missing rather
than being filled with zero. Lag 1 is unavailable for later days of a
multi-day forecast when those days are beyond the origin.

Target-day hourly data is not available at a forecast origin and must not be
used as an input. Historical hourly summaries can be used only when calculated
from dates before the origin. Weather associations are not causal; future
weather fields are usable only if they are known at forecast time. The notebook
uses one recent training week to inspect features and compare simple forecasts;
it does not use the held-out evaluation week to choose features.

In the notebook's chosen validation week, the prior-week mean had the strongest
rank association with the target (0.609), followed by the available one-day
lag (0.550, available for only 14.5% of forecast rows), seven-day lag (0.500),
14-day lag (0.405), 28-day lag (0.249), and recent stockout summary (0.076).
All targets in that example had exact 7-, 14-, and 28-day lags and a full
observed prior week. These are screening statistics from one week, not causal
effects or learned feature importance. Keep lag coverage visible and test
features on the same chronological model splits.

The project compares three simple baselines (`last_observed`,
`prior_week_mean`, and `seasonal_naive_7d`), LightGBM, tuned LightGBM, MLP,
tuned MLP, LSTM, tuned LSTM, and TimesFM 3.0. LightGBM uses categorical IDs
and safe calendar, lag, and history features. MLP uses learned ID embeddings
and fold-fitted scaling. LSTM combines daily features with a gap-aware 28-day
sequence and past-only hourly summaries. Learned regressors minimize L1 loss
(MAE). TimesFM 3.0 is evaluated as a frozen zero-shot model, not tuned. Its
self-hosted checkpoint is subject to Google's non-commercial, non-production
license terms; see the [official model card](https://huggingface.co/google/timesfm-3.0-pytorch).

### Modeling work in implementation order

The filenames below are under `src/models/` (the pipeline and shared data
logic are in the project root and `src/`). The score values are from the saved
comparison artifacts described later in this document.

| Stage | Implementation and role | Finding in the saved run |
| --- | --- | --- |
| `baselines.py` | Defines three transparent references: most recent observed sale, mean of available prior-week observations, and same weekday from the previous week. | `prior_week_mean` was the strongest baseline (MAE 0.6194 rolling, 0.5930 held-out). `seasonal_naive_7d` was next; `last_observed` was worst. Each learned model beat the strongest baseline on both saved splits. |
| `lightgbm_model.py` | Fits a gradient-boosted tree regressor over safe calendar, categorical hierarchy/series IDs, exact-date lags, and recent history summaries. | Untuned LightGBM reached MAE 0.5528 rolling and 0.5278 held-out. It was a strong, efficient learned reference and beat the MLP in this run. |
| `tune_lightgbm.py` | Searches LightGBM settings using earlier rolling weeks, confirms candidates on intermediate weeks, then reports the chosen setting on the later comparison weeks. | The tuned version was essentially tied on rolling MAE (0.5528) and slightly better on held-out MAE (0.5233). The tuning gain was modest; it did not overtake LSTM or TimesFM on held-out MAE. |
| `neural_common.py` | Shared neural-network utilities: deterministic seeds/device choice, categorical ID coding and unknown-ID handling, and numeric preprocessing fitted on training data only. Numeric missingness is represented explicitly. | This module is infrastructure rather than a separately scored model. Train-fold-only scaling/imputation helps keep validation information out of preprocessing. |
| `mlp_model.py` | A feed-forward neural regressor concatenates scaled numeric features with learned embeddings for categorical IDs. | MLP reached MAE 0.5553 rolling and 0.5456 held-out. It beat the simple baselines but trailed LightGBM, LSTM, and TimesFM on the held-out MAE ranking. |
| `tune_mlp.py` | Searches embedding/network and optimization settings on earlier weeks and selects among candidates using intermediate-week confirmation scores. | The saved tuned choice was the untuned defaults. Tuned and untuned MLP metrics were identical, so this run did not demonstrate a tuning gain. |
| `lstm_model.py` | Adds a 28-calendar-day daily history sequence with masks for missing dates, the shared tabular/calendar inputs, and summaries of historical hourly sales shares and stock flags. Target-day hourly values are excluded. | Untuned LSTM reached MAE 0.5379 rolling and 0.5189 held-out, the best untuned neural/boosted result on held-out MAE. |
| `tune_lstm.py` | Searches LSTM architecture/training settings on earlier rolling folds and confirms finalists before scoring the untouched comparison weeks. | Tuned LSTM was the overall saved leader for MAE, WAPE, and RMSE on both splits. It also led held-out series-average MAE and MASE. Its rolling series-average MAE was slightly higher than untuned LSTM's, showing that model rank depends on the metric. |
| `timesfm3_model.py` | Runs Google's pretrained TimesFM 3.0 as a frozen zero-shot model. RetailIQ does not fit or tune this checkpoint; it rebuilds each series' daily history while leaving missing dates unknown and supplies forecast-time covariates. | TimesFM was close to LSTM on held-out evaluation and had the second-lowest held-out MAE (0.5171), but did not lead the saved rolling or held-out leaderboard. |

Tuning scripts do not use the held-out `eval.parquet` week to choose a model.
For the default five-fold setup, the first validation week is the search week,
two intermediate weeks are used to confirm choices, and the latest two weeks
are reserved for comparison. Historical run notes remain important: aligning
saved predictions to shared rows fixes row-set mismatches but cannot remove
selection bias if an older tuning run used a comparison week to choose its
settings. Consult each model's `run_notes.json` and tuning report when the
provenance of a refreshed artifact matters.

### Artifact layout and reproducibility

- `saved_models/` holds fitted LightGBM (`.joblib`) and neural (`.pt`)
  checkpoints plus the optional TimesFM 3.0 checkpoint under `saved_models/timesfm3/`.
  The three baselines are rules and do not need fitted checkpoints.
- `metrics/<model>/` holds the model's score report, predictions, parameters,
  run notes, and applicable learning curves, hyperparameter search results,
  feature importance, and diagnostic charts. Validation and held-out forecasts
  are stored separately.
- `metrics/model_comparison/` contains the shared-row leaderboard, per-week
  and per-horizon score tables, metric leaders, and comparison plots.
- `metrics/metrics_guide.md` explains the scores and the model diagnostic
  images. The artifacts are generated locally and may not be committed to Git.

Model checkpoints are required for new local inference. Saved prediction
tables can still support historical comparison and saved forecast browsing
without loading those checkpoints. Training and tuning happen through
`pipeline.py`; starting the dashboard does not retrain models.

## Evaluation method and saved findings

The default rolling comparison uses two later untouched validation origins
(June 29 and July 6, 2025). Tuning searches earlier rolling weeks and selects
settings before these comparison weeks. The held-out July 14-20, 2025 week is
reported after model selection and must not be used for tuning. The comparison
pipeline aligns all model scores to shared target rows and actuals. A score
with incomplete prediction coverage should not be compared as if it used the
same rows.

### Apply the dashboard selection to answers

The frontend lets the user select any available model, including tuned and
untuned variants. For a question about "the selected model," "this model," or
its performance, use the model currently selected in the sidebar. Look up that
model's own row in the current scorecard for the requested evaluation period;
never substitute the model that leads the all-model table below. For example,
with LightGBM selected, report LightGBM's result; with LSTM (tuned) selected,
report LSTM (tuned)'s result. An explicit request to compare models, find the
lowest or highest score, or identify the best or worst model is a request to
rank all available models.

The selected evaluation period is the default split, and MAE is the default
metric when none is named. An explicitly named model, metric, or split
overrides the corresponding dashboard selection. The saved scorecard's MAE,
WAPE, RMSE, series-average MAE, MASE, and coverage describe each model over the
shared evaluation targets; they are overall comparison scores, not scores for
the currently selected product alone.

When a question asks about "this series," "the selected product," or its
actual-versus-predicted values, use the complete city-store-product selection
from Forecast explorer together with the selected model and split. Use those
saved rows for the requested dates, and use the same model and series for a
fresh forecast. A user can override the model by naming it, or override the
series by providing city, store, and product IDs. For a selected-series metric,
calculate from that model's saved prediction rows paired with actuals for the
same selected series, split, and forecast origin. When comparing models for a
selected series, align each model to the same target dates before ranking. If
the question says "overall," "all series," or "across the dataset," use the
shared-row scorecard instead of the selected series. If no complete series is
selected or named for a series-specific request, ask the user to select one;
do not invent IDs. Never describe an overall scorecard value as a
series-specific score.

Examples of the selection rule:

- With **LightGBM** selected, "How did the selected model perform in held-out
  evaluation?" uses the LightGBM held-out scorecard row.
- With **LSTM (tuned)** selected, the same question uses the LSTM (tuned)
  held-out row, even though the overview also records a model leaderboard.
- With a complete product selected in Forecast explorer, "Compare actual and
  predicted sales for this series" uses that product's rows for the selected
  model and split.
- "Which model had the lowest held-out MAE?" explicitly compares all models;
  when a series is attached, the comparison uses that series. Add "overall" or
  "across all series" to use the full shared-row leaderboard.

### Findings by model family

The full table below records scores for every baseline, untuned model, tuned
variant, and TimesFM 3.0 on both saved evaluation splits. In this snapshot:

- **Baselines:** Prior-week mean was the strongest of the three simple
  baselines in both splits (MAE 0.6194 rolling, 0.5930 held-out). Seasonal
  naive was next, and last observed had the largest MAE.
- **LightGBM:** The tuned and untuned versions were nearly tied on rolling MAE
  (0.5528 each); untuned LightGBM had slightly lower WAPE and RMSE there. On
  held-out evaluation, tuned LightGBM improved MAE from 0.5278 to 0.5233 and
  also had lower WAPE, RMSE, and MASE.
- **MLP:** Tuned and untuned MLP had identical saved metrics in both splits.
  This run shows no measured gain from the saved tuning result.
- **LSTM:** Tuned LSTM had the lowest row-level MAE, WAPE, and RMSE in both
  splits. Untuned LSTM had slightly lower rolling series-average MAE (0.5429
  versus 0.5438); tuned LSTM led series-average MAE on held-out evaluation.
- **TimesFM 3.0:** It was close to the LSTM models on held-out evaluation and
  had the second-lowest held-out MAE (0.5171). It did not lead the saved
  rolling or held-out MAE, WAPE, or RMSE comparisons.

These family notes summarize this saved run. For a question about a selected
model, use that model's row and current local artifacts; use the leaderboard
only when the user asks to compare models.

The following dated comparison snapshot records the project's findings across
all models. It is background context; it does not override the current
dashboard model selection or replace live scorecard values. It reports:

| Split | Best saved model by MAE | MAE | WAPE | RMSE | MASE | Scored rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rolling validation | LSTM (tuned) | 0.5366 | 30.63% | 0.8361 | 0.9413 | 142,924 |
| Held-out evaluation | LSTM (tuned) | 0.5133 | 28.12% | 0.7974 | 0.8818 | 70,000 |

Full model-comparison snapshot (all rows had 100% saved prediction coverage):

| Split | Model | MAE | WAPE | RMSE | Series-average MAE | MASE | Rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolling validation | Last observed | 0.8307 | 47.42% | 1.2682 | 0.8294 | 1.4667 | 142,924 |
| Rolling validation | LightGBM | 0.5528 | 31.55% | 0.8493 | 0.5631 | 0.9701 | 142,924 |
| Rolling validation | LightGBM (tuned) | 0.5528 | 31.55% | 0.8500 | 0.5633 | 0.9697 | 142,924 |
| Rolling validation | LSTM | 0.5379 | 30.70% | 0.8438 | 0.5429 | 0.9482 | 142,924 |
| Rolling validation | LSTM (tuned) | 0.5366 | 30.63% | 0.8361 | 0.5438 | 0.9413 | 142,924 |
| Rolling validation | MLP | 0.5553 | 31.69% | 0.8601 | 0.5649 | 0.9800 | 142,924 |
| Rolling validation | MLP (tuned) | 0.5553 | 31.69% | 0.8601 | 0.5649 | 0.9800 | 142,924 |
| Rolling validation | Prior-week mean | 0.6194 | 35.35% | 0.9392 | 0.6352 | 1.0917 | 142,924 |
| Rolling validation | Seasonal naive (7-day) | 0.6925 | 39.52% | 1.0764 | 0.7052 | 1.2099 | 142,924 |
| Rolling validation | TimesFM 3.0 | 0.5549 | 31.67% | 0.8610 | 0.5639 | 0.9871 | 142,924 |
| Held-out evaluation | Last observed | 0.7771 | 42.58% | 1.1601 | 0.7771 | 1.3571 | 70,000 |
| Held-out evaluation | LightGBM | 0.5278 | 28.92% | 0.8172 | 0.5278 | 0.9080 | 70,000 |
| Held-out evaluation | LightGBM (tuned) | 0.5233 | 28.67% | 0.8130 | 0.5233 | 0.8997 | 70,000 |
| Held-out evaluation | LSTM | 0.5189 | 28.43% | 0.8186 | 0.5189 | 0.8917 | 70,000 |
| Held-out evaluation | LSTM (tuned) | 0.5133 | 28.12% | 0.7974 | 0.5133 | 0.8818 | 70,000 |
| Held-out evaluation | MLP | 0.5456 | 29.89% | 0.8567 | 0.5456 | 0.9332 | 70,000 |
| Held-out evaluation | MLP (tuned) | 0.5456 | 29.89% | 0.8567 | 0.5456 | 0.9332 | 70,000 |
| Held-out evaluation | Prior-week mean | 0.5930 | 32.49% | 0.8953 | 0.5930 | 1.0217 | 70,000 |
| Held-out evaluation | Seasonal naive (7-day) | 0.6669 | 36.54% | 1.0452 | 0.6669 | 1.1425 | 70,000 |
| Held-out evaluation | TimesFM 3.0 | 0.5171 | 28.33% | 0.8125 | 0.5171 | 0.8924 | 70,000 |

In this snapshot, the tuned LSTM had the lowest MAE, WAPE, and RMSE in both
saved splits. The validation series-average MAE leader was the untuned LSTM
(0.5429 versus 0.5438); the tuned LSTM led that metric on held-out evaluation.
TimesFM 3.0 was close to the LSTM models on the held-out week but did not lead
these metrics. The tuned MLP matched the untuned MLP in this saved run. These
are observations about the snapshot's leaderboard, not the default answer for
a question about a different selected model and not claims of universal model
superiority.

The tuned LSTM's rolling-validation diagnostic by forecast day was:

| Forecast day | MAE | WAPE | Rows |
| ---: | ---: | ---: | ---: |
| 1 | 0.4789 | 31.37% | 20,817 |
| 2 | 0.5158 | 31.80% | 20,544 |
| 3 | 0.4765 | 31.12% | 20,413 |
| 4 | 0.4843 | 30.75% | 20,295 |
| 5 | 0.5253 | 30.59% | 20,295 |
| 6 | 0.6387 | 29.29% | 20,293 |
| 7 | 0.6392 | 30.13% | 20,267 |

MAE was higher on forecast days 6-7 than on days 1-5 in this validation
snapshot. WAPE does not rise in the same pattern because it weights errors by
the total observed sales on each day. The two rolling origins had MAE 0.5415
(June 29) and 0.5317 (July 6); differences across weeks are not a guarantee of
future stability.

These table values are a dated snapshot. Ask for a model ranking to read the
current `metrics/model_comparison/model_comparison.csv` scorecard; do not
restate snapshot values as current if the artifact has changed. The tuned LSTM
also improved on the prior-week-mean baseline in the saved comparison: held-
out MAE was 0.5133 versus 0.5930, and rolling MAE was 0.5366 versus 0.6194.
This is evidence on these saved periods, not a guarantee of future performance.

Metric guide:

- **MAE** is average absolute row-level error in normalized-sales units;
  lower is better.
- **WAPE** is total absolute error divided by total observed sales; lower is
  better and it remains defined when some actuals are zero.
- **RMSE** weights large errors more heavily; lower is better.
- **Series-average MAE** computes a mean within each series, then gives each
  series equal weight; lower is better.
- **MASE** scales errors against each series' historical week-to-week change;
  lower is better, with values below one indicating an error smaller than that
  historical scale.
- **Prediction coverage** is the share of expected rows with a usable
  prediction; comparisons should use complete shared rows.

Training error is a fit diagnostic, not a fair evaluation score. MAPE is not
used because zero and near-zero actual sales can make it undefined or
misleading. Stockout patterns do not establish lost demand, and one evaluation
setup cannot prove future performance.

## Backend architecture and what it provides

The backend lives in `src/backend/` and is a FastAPI service. The Streamlit
frontend calls it over HTTP, so UI code does not load model classes or read
Parquet files directly. The backend connects the project artifacts to a small
set of data and forecasting operations:

| Backend area | Main files | What it does / what the app can show |
| --- | --- | --- |
| API surface | `api.py`, `range_forecast.py` | Provides health and tool catalog endpoints; model scorecards and diagnostics; valid selection options; saved forecasts; inclusive date-range aggregations; fresh predictions; series history; and chat lifecycle routes. `/docs` exposes FastAPI's interactive API reference. |
| Saved result access | `results.py` | Reads shared comparison scores, model-level prediction CSVs, date coverage, and diagnostics from `metrics/`. It provides one consistent path for the dashboard and assistant to retrieve saved results. |
| Data coverage and summary | `insights.py`, `tools/project.py`, `tools/dataset.py` | Reads Parquet metadata and selected data for current schema, row counts, coverage, target meaning, and bounded descriptive summaries. Missing series-date observations stay missing. |
| New local inference | `inference.py`, `tools/forecasts.py` | Checks model/checkpoint availability, loads saved model artifacts as needed, prepares the history through the forecast origin, creates supported forecasts, and returns the data sources and assumptions. It does not retrain or tune. |
| Date-range forecast analysis | `tools/forecasts.py`, `range_forecast.py` | Aligns saved predictions and observed values for a requested series/range and returns aggregates only over matched rows. The response identifies normalized-sales values, not units or dollars. |
| Bounded assistant tools | `tools/registry.py` and `tools/` | Exposes a fixed allow-list for project overview, dataset catalog and summaries, saved model availability, score comparisons, evidence search, saved forecast lookups, and supported fresh inference. These are defined Python operations, not arbitrary code execution. |
| Chat routing and answer composition | `agents/scope.py`, `agents/forecast_agent.py`, `analyst.py` | Handles greetings/help and out-of-scope requests; resolves whether the question is about evidence, scores, a saved forecast, or a fresh forecast; applies selected model/split/series context; retrieves evidence; and checks citations or falls back to source passages. |
| Evidence retrieval | `analyst.py`, `rag.py` | Builds searchable cards from project overview, notebook content, and metric documentation; combines keyword retrieval with optional local semantic retrieval. The overview is the compact primary source; relevant notebook details can support deeper answers. |
| Conversation persistence | `api.py` | Stores private chat threads, turns, and compact recent forecast scope in SQLite under the writable `state/` area. A workspace recovery key identifies the owner; the raw token is hashed before it is stored. |
| Configuration | `config.py` | Locates the project root and reads local environment configuration. Groq is used for generated chat wording when configured; saved score/forecast data and evidence remain grounded in local project files. |

The assistant has dedicated operations such as `model_scores`,
`dataset_analysis`, `search_evidence`, `archive_forecast`, `series_history`,
and `run_forecast`. This separates computed facts from prose: score questions
come from the local shared-row scorecard; series forecasts come from saved
prediction rows or the local inference path; and general explanations come
from retrieved project evidence. If generated chat is unavailable, the API can
return evidence-based fallback text rather than fabricating a metric.

### API data flow

1. FastAPI receives a request from the dashboard or chat and validates its
   model, split, series IDs, dates, and other inputs.
2. For saved-result questions, it reads `metrics/` and joins actuals and
   forecasts by the appropriate series/date keys. For coverage questions it
   inspects the connected local Parquet files. For a fresh forecast it checks
   `saved_models/`, builds past-only features, and calls the chosen model.
3. For chat, the forecast agent uses the sidebar context unless the user names
   a different model, period, or series. Evidence and structured tool results
   are then used to write the answer and its source references.
4. The API returns data and assumptions to Streamlit, which renders the result
   and keeps chat history in the selected conversation.

The filesystem inputs (`datasets/`, `saved_models/`, and `metrics/`) are mounted
read-only in the supplied Docker Compose setup. The API's `state/` database,
retrieval index, and caches are writable persistent data. Docker Compose runs
FastAPI on port 8000 and Streamlit on port 8501; the frontend points to the API
service by its Compose service name.

## Frontend architecture and what it shows

The frontend is a Streamlit application rooted at `src/frontend/app.py`.
`client.py` is a small HTTP wrapper around the backend and caches read requests
for five minutes. `charts.py` contains shared theme-aware Plotly charts, while
`design.py` provides the page styling and reusable page headers. A sidebar
selects the workspace page, evaluation period, and model; those choices are
also passed to project chat as its default context. The default model is the
lowest-MAE available choice for the currently selected split.

| Page | Main content | How to read it |
| --- | --- | --- |
| **Overview** | Coverage and project KPIs, best saved model on the selected split, actual-versus-predicted totals over time, and the selected model's rolling-validation error by forecast day. | The top model card is the leaderboard leader for the selected split; it is not necessarily the selected model. Daily aggregate plots sum normalized values over matched rows and are not unit or revenue totals. |
| **Forecast explorer** | Filters a city, store, and product; shows observed history, optional in-sample fit, saved rolling-validation and held-out predictions, and a single saved forecast week. Where the selected model is available locally, the user can request a new forecast after the training cutoff and download its daily values. | In-sample fit uses training examples and is not an evaluation score. Saved predictions show only dates/series present in the saved artifact. Missing dates are not drawn as zero. A new forecast requires the local checkpoint and runtime dependencies. |
| **Model comparison** | Ranks all models by a selected metric, displays selected-model error by forecast day, supports an inclusive date range for aggregate actual/predicted totals, and exposes detailed score tables, fold results, settings, and downloads. | Compare models on the same evaluation split and common target rows. Lower error metrics are better; the selected model is highlighted. Forecast-day diagnostics are rolling validation diagnostics. |
| **Project chat** | Natural-language questions about the dataset, notebook findings, current scorecards, saved forecasts, or supported new forecasts. It displays evidence citations, forecast tables, and stated assumptions where relevant. | The sidebar's model and split apply unless overridden in the question. Include city, store, and product together for a series-specific question. Ask for an overall ranking explicitly when that is the intent. |

Plots use normalized-sales axes and keep actuals, fitted values, validation,
held-out, and fresh forecasts visually distinct. Tables and CSV downloads let
users inspect the rows behind the charts. The selected-model context matters
for questions like "How did this model do?"; a question such as "Which model
had the lowest held-out MAE?" explicitly requests a cross-model ranking.

## Scope and interpretation limits

- This is a forecasting and descriptive-analysis project. Weekend, weather,
  discount, activity, and stockout relationships are observational patterns;
  they do not establish causal effects or the amount of unmet demand.
- The target is normalized recorded sales. Neither a single-product forecast
  nor a sum across products should be labeled as raw units sold or revenue.
- Missing rows mean unknown observations. They are not zero-demand days, and
  the cause of gaps is not identified in the dataset.
- The saved held-out results cover one seven-day evaluation week and the
  rolling comparison covers two later weeks in this snapshot. They provide
  evidence for these periods, not a guarantee of performance on other stores,
  seasons, or future dates.
- TimesFM q10/q90 values are saved as an 80% interval, but the project does not
  claim that the interval is calibrated. The self-hosted TimesFM 3.0 checkpoint
  is restricted to non-commercial, non-production use under its upstream
  license; check the model card before any deployment decision.
- Category ID 161 appears beneath two second-level parents. Grouping by the
  lower category identifier alone can combine distinct branches; include its
  parent identifier in category-level summaries.

## Forecast availability

Saved forecasts are available for dates stored in the selected model's
validation or held-out files. The dashboard split is the default; ask for
rolling validation, held-out evaluation, or both to change it. Omitted model
and series use the dashboard selection when available. A complete series means
one city, store, and product ID. Without a selected series, saved results may
aggregate matching rows and must be labeled as normalized-sales totals.

Missing actuals remain missing; they are not zero.

## How project chat uses these findings

This overview is the primary source for general project explanations and the
summary findings from Initial Data Assessment, EDA, and feature engineering.
Chat retrieves relevant sections here first, then searches the corresponding
notebook when a question needs supporting detail or a result is not summarized
above. Exact model scores come from the saved shared-row scorecard; daily actuals
and predictions come from the selected model's saved prediction files. Forecast
questions use the selected dashboard model and evaluation period unless the
question names another model or period. If the requested dates are not saved,
chat reports that and displays the saved range available for the same selection.

## References and local evidence

- Public dataset: [FreshRetailNet-LT card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT), maintained by Dingdong-Inc; license listed as CC BY 4.0.
- Public evaluation context: [FreshRetailNet-LT benchmark page](https://dingdong-inc-freshretailnet-lt-leaderboard.static.hf.space/index.html).
- Local assessment: `notebooks/Initial Data Assessment.ipynb`.
- Local exploratory analysis: `notebooks/EDA.ipynb`.
- Local feature decisions: `notebooks/Feature Engineering.ipynb`.
- Current saved scores: `metrics/model_comparison/model_comparison.csv` and per-model `metrics/<model>/metrics.md`.
- Metric definitions: `metrics/metrics_guide.md`.

**Snapshot date:** 2026-12-02. Quantitative notebook findings above describe
the checked-in notebook run; live answers should use the connected local
artifacts where available.
