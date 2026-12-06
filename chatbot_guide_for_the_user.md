# RetailIQ chat guide

RetailIQ chat answers questions about the forecasting project, the connected
FreshRetailNet-LT data, notebook findings, saved model scores, and available
forecasts. It uses the files connected to the app and a bounded set of read-only
tools; it does not browse the web or run arbitrary code.

## What you can ask

### Project and notebook findings

Ask about the dataset, data quality, EDA, feature engineering, model methods,
evaluation setup, backend, frontend, or saved artifacts. Answers use retrieved
project documentation and notebook evidence. Factual explanations include
numbered citations; open **Sources** below a reply to inspect the supporting
passages.

- What does this project do, and how does a forecast reach the dashboard?
- What did Initial Data Assessment find about missing dates and category IDs?
- What did EDA find about sales by weekday, hour, or stockout status?
- Which features are used, and how does the project prevent future-data leakage?
- How does the chat backend decide between saved forecasts and new forecasts?

### Connected-data summaries

Chat can read the connected training and evaluation Parquet files and calculate
bounded descriptive summaries. It can group normalized sales by date, month,
weekday or weekend, hour, city, store, product, category level, management
group, activity, or holiday. It can calculate totals, means, distributions,
top/bottom groups, recorded stockout summaries, and Pearson correlation between
`sale_amount` and a supported field such as discount, weather, activity, holiday,
or stockout count.

- How many rows and columns are in the training and evaluation files?
- Compare weekday and weekend average sales in training.
- Which 10 products had the highest total normalized sales in 2024?
- Show average hourly sales and recorded stockout rates for evaluation data.
- What is the correlation between `avg_temperature` and `sale_amount` in training?

Use **training**, **evaluation/held-out**, or **both** to choose the file. If
you omit the dataset, summaries use training data. For date filters, use an ISO
date such as `2025-07-01` or a range such as `2025-06-01 to 2025-06-30`.
Optional city, store, and product IDs can narrow a summary. The available data
dimensions and columns depend on the connected Parquet schema.

### Model scores

Chat reads exact scores from the saved shared-row comparison or the selected
model's saved prediction rows. Supported metrics are MAE, WAPE, RMSE, MASE,
series-average MAE, and prediction coverage. MAE is used if you do not name a
metric. For example:

- What is the selected model's MAE in held-out evaluation?
- Which model had the lowest held-out WAPE across all shared rows?
- Compare all models by RMSE in rolling validation.
- What was the selected series' MASE for LSTM (tuned)?

### Saved predictions and new forecasts

Ask for saved actual-versus-predicted values, dates available for a model, or a
forecast. Chat can return daily rows and show a chart; open the reply's daily
table to inspect or download a CSV.

- Show actual versus predicted results for the selected model in held-out evaluation.
- What forecast dates are available for this model and period?
- What did the selected model predict on July 5, 2025?
- Forecast the seven days after the training cutoff for city 3, store 10, product 28.

Explicit dates after the training cutoff may trigger a **fresh local forecast**
when the request identifies one complete city-store-product series, the model
supports that horizon, and its local runtime is ready. The current forecasting
horizon is seven days. For saved validation or held-out results, select the
period in the sidebar and ask to show its results without requesting a new
future date range. Chat does not create predictions beyond the model's supported
horizon.

## Defaults and how to scope a question

- **Model:** the sidebar selection applies unless you name a model by its label
  (for example, `LightGBM (tuned)` or `LSTM`). The initial sidebar choice is the
  lowest-MAE model available for the selected period.
- **Evaluation period:** the sidebar selection applies unless you say `rolling
  validation`, `held-out evaluation`/`test set`, or ask for `both` periods.
- **Comparison:** ask “which model,” “compare models,” “rank all models,” or
  “across all series” when you want a leaderboard. Otherwise, a score question
  refers to the selected or named model.
- **Series:** a complete city-store-product selection in Forecast explorer is
  attached automatically. The chat header shows the active context. For a
  series-specific question without a selected series, provide all three IDs,
  such as `city 3, store 10, product 28`. A partial city/store/product filter
  can be used for an aggregate, but does not identify one series.
- **Dates:** date ranges are inclusive. Include a year (for example,
  `July 5, 2025` or `2025-07-01 to 2025-07-07`). A forecast question without
  dates uses the saved range for the selected model and period. A date-only
  follow-up can refer to the previous forecast; say “use that available range”
  to reuse dates the chat just suggested.
- **Overall score comparisons:** in a score question, say `overall`, `all
  series`, or `across the dataset` to use shared-row scorecard results instead
  of a selected product's rows. Forecast questions keep any attached series
  context. Aggregate forecast totals sum normalized product-level values over
  matching rows; they are not dollars or raw units sold.

Chat reports the assumptions it used, including the model, period, dates, and
series filters. If requested saved dates are unavailable, it says so and can
show the saved dates that are available for the same scope. Explicit future
dates may instead run a fresh forecast when the conditions above are met.

## Important interpretation notes

- `sale_amount` is globally normalized recorded daily sales, not revenue or an
  unscaled unit count.
- A missing product-date row or missing actual value is unknown, not zero.
- Stockout, weather, discount, holiday, activity, and weekday comparisons are
  descriptive. They do not prove a cause or estimate lost demand.
- In-sample training fit is not a fair evaluation score. Use rolling validation
  or held-out evaluation when comparing model accuracy.
- Saved scores describe the connected metric artifacts and evaluation dates.
  They do not guarantee performance on a different time period.
- Chat is limited to the project's connected files and supported operations.
  For the full time-series history and optional in-sample fit chart, use
  **Forecast explorer**; for interactive leaderboards and score downloads, use
  **Model comparison**.

## Chat workspace

- **New chat** starts a separate conversation. Choose an existing conversation
  to continue it, use **Load earlier history** for older turns, or **Delete
  history** to remove the selected conversation and its saved forecast follow-up
  memory.
- The app creates a private workspace recovery key. Save it somewhere private
  if you want to restore those conversations in another browser session.
- `/help` displays this guide. Greetings and help are handled locally. General
  evidence answers use Groq when configured; score and forecast facts are read
  from local project files. If answer generation is unavailable, chat can fall
  back to relevant local evidence rather than inventing a result.
