# Study notebooks — AI-Powered Commodity Price Predictor (Bitcoin, Gold, Silver)

This folder is a **teaching companion** to the finished project. It explains the code that actually exists, using the real files, functions,
column names and stored results. It does **not** change, retrain or re-download anything.

## Reading order

| # | Notebook | Level | What you learn |
|---|---|---|---|
| 00 | `00_Project_Overview.ipynb` | 🟢 | what the system predicts, the four outputs, the main finding |
| 01 | `01_Project_Architecture_and_Workflow.ipynb` | 🟢→🟡 | every folder and file, the import graph (parsed with `ast`), `config.py`, Makefile, artefacts, tests |
| 02 | `02_Python_and_Data_Handling.ipynb` | 🟢→🟡 | pandas/NumPy techniques used everywhere: `shift`, `rolling`, `ewm`, `reindex`, `searchsorted`, windows, masks, closures |
| 03 | `03_Data_Collection_and_Data_Sources.ipynb` | 🟢 | Yahoo / alternative.me / CBOE / Deribit sources, complete-bar rule, frozen vs live data, all-or-nothing sync |
| 04 | `04_Data_Exploration_and_Understanding.ipynb` | 🟢→🟡 | EDA on the frozen data: gaps, distributions, fat tails, ADF, ACF, volatility clustering |
| 05 | `05_Data_Preprocessing.ipynb` | 🟢→🟡 | `DataCleaner` re-run **in memory** and shown to reproduce the saved files and scaler |
| 06 | `06_Mathematical_and_Statistical_Foundations.ipynb` | 🟢→🔴 | every formula with a hand-worked example checked against `src/utils/metrics.py` |
| 07 | `07_Financial_Time_Series_and_Returns.ipynb` | 🟢→🔴 | log returns, stationarity, the random walk, annualisation, close-time rule |
| 08 | `08_Feature_Engineering.ipynb` | 🟡→🔴 | all 28–29 features, recomputed from raw data (match to ~1e-15), timing checks, importance, ablation |
| 09 | `09_Time_Series_Splitting_and_Data_Leakage.ipynb` | 🟡→🔴 ⭐ | frozen split, purge, walk-forward CV, 11 leak types and their guards, the archived same-day-macro leak |
| 10 | `10_Baseline_Models.ipynb` | 🟢→🟡 | Naive, Naive-Mean, ARIMA, MA-5, Mean-20d and their results |
| 11 | `11_Machine_Learning_Models.ipynb` | 🟡→🔴 | Ridge, RandomForest, LightGBM, CatBoost, GRU, LSTM; saved models reproduce stored predictions |
| 12 | `12_Model_Training_and_Hyperparameters.ipynb` | 🟡→🔴 | grids, walk-forward tuning (one score re-computed), two-phase training, loss curves, experiments E1–E6 |
| 13 | `13_Model_Evaluation_and_Metrics.ipynb` | 🟡→🔴 ⭐ | test, pooled walk-forward and fresh hold-out evidence; metrics recomputed from stored predictions |
| 14 | `14_Ensemble_and_Combined_Predictions.ipynb` | 🟡 | equal-weight Combined forecast, error correlation, stacking experiment |
| 15 | `15_Prediction_Pipeline.ipynb` | 🟡 ⭐ | one forecast traced by hand = `predict_for_date` = stored prediction |
| 16 | `16_Uncertainty_and_Prediction_Intervals.ipynb` | 🟡→🔴 | the 68 % band, k reproduced from out-of-fold errors, coverage, EWMA vs GARCH |
| 17 | `17_Volatility_Forecast_and_Risk_Warning.ipynb` | 🔴 ⭐ | 5-day volatility forecast (the positive result), risk warning and its honest test record |
| 18 | `18_Backend_and_FastAPI.ipynb` | 🟢→🟡 | every endpoint called in-process with `TestClient` |
| 19 | `19_Streamlit_Dashboard.ipynb` | 🟢→🟡 | dashboard structure read from source (the script is **not** executed) |
| 20 | `20_Complete_End_to_End_Project_Demonstration.ipynb` | 🟡 ⭐ | raw CSV → features → models → forecast → band → risk → API for Silver, each stage checked |
| 21 | `21_Project_Limitations_and_Research_Interpretation.ipynb` | 🟡 ⭐ | limitations with evidence, statistical power, documentation discrepancies, future work (theory) |
| 22 | `22_Viva_and_Technical_Revision.ipynb` | all ⭐ | compact revision sheet: live key numbers, formula sheet, 30 quick questions |
| 22 | `22_complete_fyp_viva_question_answer_defence.ipynb` | all ⭐ | the full viva defence resource (sections A–W, top-100, top-30 hardest, mock viva). Its file name was specified explicitly, so it shares the number 22 with the short revision sheet. |

Legend used inside the notebooks: 🟢 Beginner · 🟡 Intermediate · 🔴 Advanced · ⭐ Critical for viva · ✅ safe (read-only) ·
🧪 illustrative example (not project data) · 📊 actual project data/results · ⛔ do not run (would change project files).

## How to run

```bash
cd btc-forex-gold-silver-price-predictor
source venv/bin/activate          # the project's virtual environment (Python 3.10–3.12)
jupyter lab notebook/
```

Run the **setup cell** at the top of each notebook first: it finds the project root (the folder with `config.py`) from wherever Jupyter
was started, changes into it and adds it to `sys.path`. No absolute paths are hard-coded.

Requirements: everything in `requirements-lock.txt` (the notebooks also use `httpx`, `nbformat`/`ipykernel` from that lock file).
No new dependency was added. Seaborn is **not** used.

The notebooks read `data/processed/*.csv`. That folder is git-ignored; if it is missing, `make preprocess` rebuilds it — note that this
also rewrites `data/models/*_scaler.pkl` (identical values), so afterwards run `git checkout -- data/models/` to keep the committed copies
byte-identical (the CI does the same).

## Safety rules followed

* No notebook trains, tunes, re-evaluates or saves a model; trained models are only **loaded**.
* `DataCleaner.save_data()`, the `main()` functions of the pipeline scripts, `update_live_data()` and every download function are shown but
  **never called**. Cells that would change files are marked ⛔ and replaced by a read-only alternative.
* Small fits that do happen (a Ridge walk-forward score in 12, an ARIMA(1,0,1) in 10) live in memory only and are labelled.
* `predict_next_day` and the API read the live feature files already on disk (`data/processed/*_live_features.csv`); they do not download.
  Their printed dates and prices therefore depend on when the dashboard last refreshed the live data on your computer.
* The dashboard script is studied by parsing it; importing it would run the page and its automatic Yahoo sync.

## Documentation vs implementation (the notebooks follow the code)

* Bitcoin's 68 % band uses **GARCH(1,1), k = 0.749** (`model_status.json`, `data/models/btc_band_vol.json`); `FINAL_RESULTS.md`, the README
  band table and several docstrings/comments still describe the older EWMA band (k 0.825).
* The README says 55 tests; pytest collects **93**.
* `preprocessing.py`'s docstring says the target is created in `create_sequences`; it is built by `_task_target` in `build_dataset`.
* The README's "risk banner HIGH throughout Sept–Nov 2026" does not match the stored risk-warning record (NORMAL on 98–100 % of those
  days); the volatility regime was high.
* `docs/figures/final/dash_*.png` show an earlier dashboard layout.
* There is no automatic daily prediction log / hit-fail history in the current code; the "how did it do lately" scorecard is computed on
  demand and not stored.

## Coverage map (source file → notebook)

| Source | Notebooks |
|---|---|
| `config.py`, `Makefile`, `scripts/retrain.py`, `docs/build_technical_report.py`, `.github/workflows/ci.yml` | 01 |
| `src/data/data_collection.py`, `external_data.py`, `market_calendar.py`, `sync_live_data.py`, `src/volatility/implied_vol.py` | 03 |
| `src/data/eda.py` | 04 |
| `src/data/preprocessing.py` | 02, 05, 08, 09, 20 |
| `src/utils/metrics.py`, `inverse_transform.py`, `reproducibility.py`, `logging_config.py` | 02, 06, 07, 12, 13 |
| `src/models/registry.py`, `model_gru.py`, `model_lstm.py` | 10, 11 |
| `src/models/ensemble_model.py` | 14 |
| `src/training/tune_models.py`, `train_models.py`, `src/experiments/*` | 12, 13, 14 |
| `src/evaluation/cross_validation.py`, `backtesting.py`, `plots.py` | 09, 12, 13, 16 |
| `src/inference/prediction.py`, `risk_view.py` | 14, 15, 17, 20 |
| `src/volatility/band.py`, `models.py`, `forecast.py`, `evaluate.py` | 16, 17 |
| `src/risk/warning.py`, `evaluate_warnings.py` | 17, 20 |
| `src/api/app.py` | 18, 20 |
| `app/streamlit_app.py`, `.streamlit/config.toml` | 19 |
| `tests/*` | 01, 09 |
