# RetailIQ

RetailIQ forecasts normalized daily sales from the [FreshRetailNet-LT dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT/tree/main/data). The project includes three analysis notebooks, forecasting and tuning pipelines, saved model/metric artifacts, a FastAPI backend, and a Streamlit dashboard with project chat.

This README covers setup and day-to-day commands. See [project_overview_and_findings.md](project_overview_and_findings.md) for the detailed data and model findings, [chatbot_guide_for_the_user.md](chatbot_guide_for_the_user.md) for chat behavior, and [docker_guide.md](docker_guide.md) for Docker Desktop troubleshooting.

## Project workflow

1. The three notebooks assess the data, explore patterns, and screen forecast-time-safe features.
2. `pipeline.py` trains or tunes the implemented models, evaluates TimesFM3, and compares saved predictions.
3. Model artifacts (when needed) are written to `saved_models/`; metrics, predictions, and reports are written to `metrics/`.
4. FastAPI reads those artifacts and runs supported forecasts. The Streamlit frontend calls the API for the dashboard and project chat; it does not load model files itself.

## Data and analysis

RetailIQ uses two Parquet files downloaded from the dataset's `data` directory:

```text
datasets/raw/train.parquet
datasets/raw/eval.parquet
```

### How to Download the dataset?

The [Initial Data Assessment notebook](notebooks/Initial%20Data%20Assessment.ipynb) can download the files for you. After installing the project requirements and selecting the RetailIQ kernel, open the notebook with its working directory set to `notebooks/` and run the **Make the dataset files available** cell in section 1. It creates `datasets/raw/`, reuses files already there, and downloads only missing files from the [FreshRetailNet-LT dataset on Hugging Face](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT/tree/main/data) using `huggingface_hub` (included in `requirements.txt`).

The resulting files are `datasets/raw/train.parquet` and `datasets/raw/eval.parquet`. If you download them manually from Hugging Face, place them at those same paths. A row is one city-store-product-date observation. The scalar daily loader requires `city_id`, `store_id`, `product_id`, category and management-group IDs, `dt`, `sale_amount`, and `stock_hour6_22_cnt`. LSTM and TimesFM3 have a separate training-history preprocessing path for past hourly summaries; target-period hourly values are not used as predictors. The loader checks required fields, finite nonnegative targets, unique city-store-product-date keys, and that evaluation starts the day after training and spans seven days. `sale_amount` is globally normalized recorded sales, not revenue or raw units. A missing product-date record is unknown, not zero.

The dataset was selected for its long retail time series, store/product hierarchies, hourly sales and stock-status histories, and retail/weather context, together with a contiguous seven-day evaluation period. It supports sparse-panel analysis and comparisons between simple forecasts, learned models, and a pretrained forecaster. It does not identify the cause of missing rows or measure unconstrained demand.

The assessed snapshot described in the project report contains 7,869,549 training rows across 22,939 series (2023-06-05 to 2025-07-13) and 70,000 evaluation rows across 10,000 series (2025-07-14 to 2025-07-20). These are snapshot values; check the files you connect:

```powershell
Get-Item .\datasets\raw\train.parquet, .\datasets\raw\eval.parquet | Select-Object Name, Length
python -c "import pyarrow.parquet as pq; [print(f'{name}: {pq.ParquetFile(path).metadata.num_rows:,} rows; {len(pq.ParquetFile(path).schema.names)} columns') for name, path in [('train', 'datasets/raw/train.parquet'), ('eval', 'datasets/raw/eval.parquet')]]"
```

The notebooks were used in this order:

| Notebook | Purpose and key finding from the assessed snapshot |
| --- | --- |
| `notebooks/Initial Data Assessment.ipynb` | Checked schema, dates, nested hourly arrays, keys, and missingness. It found no null cells, duplicate daily keys, exact duplicate rows, invalid dates, or infinite numeric values. There were internal date gaps in 8,022 training series; these were kept as unknowns. |
| `notebooks/EDA.ipynb` | Examined sales distributions, coverage, weekday/hour patterns, product concentration, and stockout comparisons. Sales were right-skewed and 5.47% of rows recorded zero sales. Weekend averages exceeded weekday averages. Stockout comparisons were descriptive and did not establish lost demand or causation. |
| `notebooks/Feature Engineering.ipynb` | Screened features at a seven-day forecast origin. Exact-date lags and observed-day counts matter for the sparse panel. Target-day hourly data is unavailable at forecast time and is excluded. One-week screening statistics are not causal or proof of general feature value. |

These notebook statistics describe the assessed snapshot. The detailed report explains the fields, denominators, category hierarchy caveats, and feature safeguards.

To use the project environment as a Jupyter kernel, register it once after installing the requirements:

```powershell
python -m ipykernel install --user --name retailiq --display-name "Python (RetailIQ)"
```

## Install on Windows

The local environment uses Python **3.12.10** and the single root `requirements.txt` for notebooks, training, API, and frontend. Run these commands from PowerShell at the project root:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If PowerShell blocks activation, allow it for the current process only and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Use the virtual environment in every new terminal. Without activation, invoke it directly, for example `.\.venv\Scripts\python.exe -m pip check`.

The pinned PyTorch package is the CUDA 13.2 build. MLP, LSTM, and TimesFM3 use CUDA when PyTorch can see a supported GPU; otherwise they run on CPU. Baselines and LightGBM use CPU. Check the local PyTorch device with:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

On an NVIDIA machine, `nvidia-smi` checks the Windows driver.

Optional project chat settings are read from the root `.env`. Create it once if you want Groq-generated chat wording, set `GROQ_API_KEY`, and restart the API after edits. `GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

## Train and compare models

Run the pipeline from the repository root. Use `models` to see implemented IDs and `--help` for the exact options:

```powershell
python pipeline.py --help
python pipeline.py models
python pipeline.py train --help
python pipeline.py tune --help
python pipeline.py evaluate --help
python pipeline.py compare --help
```

The main end-to-end workflow is:

```powershell
python pipeline.py train all
python pipeline.py compare
```

`train all` scores the baselines, trains the LightGBM/MLP/LSTM models and tuned variants, and evaluates TimesFM3. Completed runs are reused unless `--retrain` is set. `--reevaluate` rebuilds reports from saved predictions without fitting; it is only valid with `train all` and cannot be combined with `--retrain`.

Implemented IDs are `baselines`, `lightgbm`, `lightgbm_tuned`, `mlp`, `mlp_tuned`, `lstm`, `lstm_tuned`, and `timesfm3`. Tuning is implemented for LightGBM, MLP, and LSTM. Typical individual runs:

```powershell
python pipeline.py train baselines
python pipeline.py train lightgbm
python pipeline.py tune lightgbm
python pipeline.py train mlp
python pipeline.py tune mlp
python pipeline.py train lstm
python pipeline.py tune lstm
python pipeline.py evaluate timesfm3
```

The corresponding tuned IDs can also be passed to `train` directly. Default tuning budgets are 30 LightGBM trials, 20 MLP trials, and 24 LSTM trials. Default fit caps are 1,000,000 examples; MLP and LSTM have separate search/fit row and epoch options. The supported flags and defaults are shown by the help commands above. Examples:

```powershell
# Refit every model with the default five rolling folds, then compare saved predictions.
python pipeline.py train all --retrain --folds 5
python pipeline.py compare

# Change tuning budget or use the full eligible fit population.
python pipeline.py tune lstm --trials 24 --lstm-search-rows 100000
python pipeline.py train lightgbm --max-train-rows 0

# Regenerate reports from saved predictions without training.
python pipeline.py train all --reevaluate

# Write metrics to a separate folder (model checkpoints remain under saved_models/).
python pipeline.py train lightgbm --data-dir datasets/raw --metrics-dir metrics\experiment_a
python pipeline.py compare --metrics-dir metrics\experiment_a
```

Five rolling folds are the default. Tuning uses earlier weeks for search and selection and reserves the latest two origins for shared comparison. The separate `eval.parquet` period is the final seven-day holdout. For explicit TimesFM3 device selection, use `evaluate --device cuda|cpu` or, with `train`, `--timesfm-device cuda|cpu`; omit the flag to let it choose CUDA when available. MLP and LSTM use the available PyTorch device automatically.

```powershell
python pipeline.py evaluate timesfm3 --device cuda
python pipeline.py train all --timesfm-device cuda
```

TimesFM3 is evaluated as a frozen pretrained model, not fine-tuned. Its first run may download an approximately 1.32 GB checkpoint to `saved_models/timesfm3`. The upstream self-hosted weights are restricted from commercial and production use; review the [model card](https://huggingface.co/google/timesfm-3.0-pytorch).

### Saved model comparison

This is the current local saved comparison snapshot. Scores are calculated on common target rows; later runs can change them.

| Model | Validation MAE | Validation WAPE | Validation RMSE | Held-out MAE | Held-out WAPE | Held-out RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM (tuned) | 0.5366 | 30.63% | 0.8361 | 0.5133 | 28.12% | 0.7974 |
| LSTM | 0.5379 | 30.70% | 0.8438 | 0.5189 | 28.43% | 0.8186 |
| LightGBM (tuned) | 0.5528 | 31.55% | 0.8500 | 0.5233 | 28.67% | 0.8130 |
| LightGBM | 0.5528 | 31.55% | 0.8493 | 0.5278 | 28.92% | 0.8172 |
| TimesFM 3.0 | 0.5549 | 31.67% | 0.8610 | 0.5171 | 28.33% | 0.8125 |
| MLP (tuned) | 0.5553 | 31.69% | 0.8601 | 0.5456 | 29.89% | 0.8567 |
| MLP | 0.5553 | 31.69% | 0.8601 | 0.5456 | 29.89% | 0.8567 |
| Prior-week mean | 0.6194 | 35.35% | 0.9392 | 0.5930 | 32.49% | 0.8953 |
| Seasonal naive (7-day) | 0.6925 | 39.52% | 1.0764 | 0.6669 | 36.54% | 1.0452 |
| Last observed | 0.8307 | 47.42% | 1.2682 | 0.7771 | 42.58% | 1.1601 |

The saved comparison covers 142,924 rolling-validation targets across 10,555 series and 70,000 held-out targets across 10,000 series, with 100% shared-row prediction coverage. Lower error is better. MAE is average absolute error; WAPE is total absolute error relative to total actuals; RMSE gives larger misses more weight. LSTM (tuned) leads MAE, WAPE, and RMSE in both splits; Last observed has the largest errors. MLP tuning did not change its saved scores. These are snapshot results, not a performance guarantee. Older tuned runs may have used some comparison weeks during selection. `python pipeline.py compare` generates the full report, including MASE and series-average MAE, under `metrics/model_comparison/`.

## Run the app locally

Start the API and Streamlit in two PowerShell terminals, both at the project root with `.venv` active.

**Terminal 1 (API):**

```powershell
python -m uvicorn src.backend.api:app --host 127.0.0.1 --port 8000
```

**Terminal 2 (frontend):**

```powershell
python -m streamlit run src\frontend\app.py --server.port 8501
```

Open <http://localhost:8501>. The frontend defaults to `http://127.0.0.1:8000`. For backend reload during development, add `--reload` to the Uvicorn command. To use another API port, set `$env:API_BASE_URL` in the frontend terminal before starting Streamlit; to change the Streamlit port, pass another `--server.port` value.

For example, run the backend on port 8001, then point Streamlit to it:

```powershell
# Terminal 1
python -m uvicorn src.backend.api:app --host 127.0.0.1 --port 8001

# Terminal 2
$env:API_BASE_URL = "http://127.0.0.1:8001"
python -m streamlit run src\frontend\app.py --server.port 8501
```

The Streamlit sidebar has four pages:

- **Overview** summarizes dataset/model coverage and the selected evaluation period.
- **Forecast explorer** follows a city-store-product series through observed history, in-sample training fit, saved forecasts, and supported fresh forecasts.
- **Model comparison** ranks models on shared forecast rows and compares actual/predicted totals over a selected date range.
- **Project chat** answers project, dataset, notebook, saved-result, and forecast questions using local evidence and the selected dashboard scope.

Saved scorecards and predictions are separate from new inference: a fresh forecast needs training data and a ready model runtime/checkpoint. Training and tuning are run separately through `pipeline.py`.

## API checks and examples

FastAPI provides interactive docs at <http://127.0.0.1:8000/docs> (`/redoc` and `/openapi.json` are also available). With the API running:

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/models" | Select-Object -First 5
Invoke-RestMethod "$base/runtime/lstm_tuned"
Invoke-RestMethod "$base/tools"
```

Useful routes: `/summary/{model}`, `/models/{model}/diagnostics`, `/models/{model}/dates?split=validation|holdout`, `/options`, `/forecast`, `/forecast/range`, `/history`, `/series/options`, `/predict`, and the `/chats` routes. `/health` reports model count and PyTorch device; `/runtime/{model}` reports whether data and a checkpoint are ready.

Read an archived inclusive date range with `POST /forecast/range` (this reads saved predictions; it does not run a model):

```powershell
$body = @{ model = "lstm_tuned"; start = "2025-07-14"; end = "2025-07-20"; split = "holdout" } | ConvertTo-Json
Invoke-RestMethod -Uri "$base/forecast/range" -Method Post -ContentType "application/json" -Body $body
```

For a fresh forecast, `POST /predict` needs a ready model, dates after the training cutoff and within the seven-day horizon, and optional city/store/product filters. This example finds one valid training series and requests its first day after the cutoff:

```powershell
$runtime = Invoke-RestMethod "$base/runtime/lstm_tuned"
if (-not $runtime.ready) { throw $runtime.reason }
$cities = @(Invoke-RestMethod "$base/series/options?source=training")
$city = [int]$cities[0]
$stores = @(Invoke-RestMethod "$base/series/options?source=training&city=$city")
$store = [int]$stores[0]
$products = @(Invoke-RestMethod "$base/series/options?source=training&city=$city&store=$store")
$product = [int]$products[0]
$day = [datetime]::ParseExact($runtime.cutoff, "yyyy-MM-dd", [Globalization.CultureInfo]::InvariantCulture).AddDays(1).ToString("yyyy-MM-dd")
$body = @{ model = "lstm_tuned"; start = $day; end = $day; city = $city; store = $store; product = $product } | ConvertTo-Json
Invoke-RestMethod -Uri "$base/predict" -Method Post -ContentType "application/json" -Body $body
```

The UI exposes the same operation in Forecast explorer when its model is ready. Use `/docs` for other request parameters.

The chat UI manages its workspace key. Direct calls to `/chats` require an `Authorization: Bearer <64 lowercase hex characters>` recovery key; `/groq/check` is a `POST` that requires `GROQ_API_KEY`. The chat retrieves local project-overview sections, notebook markdown and captured text outputs, metrics reports, and the saved comparison CSV when present; its registered tools are bounded to project evidence, saved scores, dataset summaries, and supported forecasts. It does not execute arbitrary code or browse the web.

## Docker Compose

Compose runs the API and Streamlit in Python 3.12 Linux containers, with the frontend calling the API at `http://api:8000`. It serves the app; training remains host-side. The API mounts `datasets/`, `saved_models/`, and `metrics/` read-only and uses named volumes for chat state and caches. The API service requests one NVIDIA GPU; Windows GPU passthrough requires Docker Desktop's WSL 2 backend. A CPU-only Docker setup must remove the GPU reservation from `docker-compose.yml`. See [docker_guide.md](docker_guide.md) for engine and GPU troubleshooting.

From PowerShell at the project root:

```powershell
docker desktop start
docker context use desktop-linux
docker version
docker compose config --quiet
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

Open <http://localhost:8501> and <http://localhost:8000/docs>. If port 8501 is occupied, set a different host port in the same shell before `up`:

```powershell
$env:STREAMLIT_PORT = "8502"
docker compose up --build -d
```

Useful lifecycle commands:

```powershell
docker compose logs --tail 200 api
docker compose logs -f streamlit
docker compose exec api python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
docker compose stop
docker compose start
docker compose down
```

`docker compose down` retains chat/cache volumes. `docker compose down --volumes` deletes those volumes and their contents. The host API port is fixed at 8000 in Compose; to use another one, change the mapping `8000:8000` (for example, to `8001:8000`), then run `docker compose up -d --force-recreate api` and use that host port. The frontend still calls `http://api:8000` inside Compose. Because the model directories are read-only mounts, download TimesFM3 on the host with `python pipeline.py evaluate timesfm3` before using that checkpoint in Docker.

Both Dockerfiles install the root `requirements.txt`, including CUDA-enabled PyTorch.

## Artifacts and architecture

| Path | Purpose |
| --- | --- |
| `datasets/raw/` | Local `train.parquet` and `eval.parquet` inputs; ignored by Git. |
| `notebooks/` | Initial assessment, EDA, and feature engineering. |
| `src/data.py`, `src/models/`, `pipeline.py` | Shared data validation/features; baseline, LightGBM, MLP, LSTM, TimesFM3 models and tuners; train/evaluate/compare CLI. |
| `saved_models/` | LightGBM `.joblib`, MLP/LSTM `.pt`, and TimesFM3 checkpoint artifacts; ignored by Git. Baselines need no fitted checkpoint. |
| `metrics/` | Per-model reports/predictions and shared-row comparisons; generated locally and ignored by Git. |
| `src/backend/` | FastAPI routes, artifact readers, local inference, and allow-listed chat/evidence tools. It does not train models. |
| `src/frontend/` | Streamlit pages, charts, and HTTP API client; it does not load model files directly. |
| `state/` | Local chat history and retrieval state; Docker stores these in named volumes. |

The backend serves saved reports from `metrics/` and runs new forecasts from `datasets/raw/` plus `saved_models/`. MLP, LSTM, and TimesFM3 inference select CUDA when PyTorch supports it; baselines and LightGBM use CPU. The retrieval embedder is CPU by default and can be configured separately with `RETAILIQ_EMBEDDING_DEVICE=cuda`.

## Development checks

The repository includes `tests/test_chat_contract.py`. From the root with `.venv` active:

```powershell
python -m compileall -q src pipeline.py
python -m pytest -q
```

## Interpretation and licensing

Sales are normalized recorded values, not revenue, raw units, or unconstrained demand. Missing series-date records are unknown. Stockout, weather, holiday, activity, and discount patterns are descriptive and do not establish causation. The held-out score covers one seven-day period.

The dataset card reports CC BY 4.0; review its [license terms](https://creativecommons.org/licenses/by/4.0/) and provide required attribution when redistributing data or derived materials. The self-hosted TimesFM 3.0 weights have upstream non-commercial and non-production restrictions; consult the [model card](https://huggingface.co/google/timesfm-3.0-pytorch). These upstream terms are separate from RetailIQ.

