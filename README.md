# Replication package for the Hong Kong funding–housing engine

This folder is a **self-contained replication package** with the minimal code and data needed to reproduce the simulations, backtests, and figures used in the paper. It is intended as the entry point for a replication archive (e.g. a ZIP or OSF deposit).

---

## 1. Software environment

- Python 
  - Version: **3.10 or newer** (the project uses `requires-python >= 3.10`).
- Python packages (installed via `pip install -e .` from this folder)
  - Core: `numpy`, `pandas`, `pyyaml`, `matplotlib`.

### Recommended setup (Windows / PowerShell)

From this folder (the directory containing `pyproject.toml`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

This installs the local `hk_finance` package and its dependencies in editable mode. All paths below are relative to this folder.

---

## 2. Raw data actually used in the analysis

The replication package relies on **local CSV files under `data/raw/`**. These are the inputs for calibration, backtests, and Appendix C.

### Core housing–funding–credit panel

Include the following files from `data/raw/`:

- `hk_housing_index.csv`  
  - Monthly private domestic housing index (RVD), with at least columns `period`, `price_index`, and optionally `volume`.
- `hkma_hibor.csv`  
  - HKMA 3‑month HIBOR (daily or monthly), with columns `Date`, `HIBOR_3M`.
- `hkma_res_mortgage_survey.csv`  
  - HKMA Residential Mortgage Survey aggregates (delinquency and LTV), with columns `month`, `delinquency_rate`, `avg_ltv`.
- `hk_transactions_domestic.csv`  
  - Domestic primary + secondary transactions (monthly counts and consideration), with columns `month`, `txn_count`, `txn_value`.

These four tables are the ones reproduced in Appendix C and used in calibration and backtests.

### Market series for pre‑model checks

For the HSI / USD‑HKD pre‑model check, include:

- `20260328_hsi_daily.csv`
- `20260328_usdhkd_daily.csv`
- (and any later date‑stamped HSI / USDHKD daily CSVs in `data/raw/` that were used to regenerate the figure).

These are fetched once using `scripts/fetch_data.py` and then cached locally; no network access is needed during replication.

If you are building a standalone replication ZIP, include the entire `data/raw/` directory to be safe.

---

## 3. Code actually used in the analysis

All model logic lives in `src/hk_finance/`. The core scripts that are **used directly in the paper’s pipeline** are:

- Calibration and configuration
  - `scripts/calibrate_from_data.py`
  - YAML configs under `configs/`:
    - `baseline.yaml`
    - `calibrated_baseline.yaml`
    - `calibrated_baseline_returns.yaml`
    - `stress_capital_flight.yaml`
    - `stress_fed_hike.yaml`
- Simulation and scenarios
  - `scripts/run_simulation.py`
  - `scripts/plot_run.py`
  - `scripts/plot_sensitivity.py`
- Historical backtests
  - `scripts/run_backtest.py`
  - `scripts/run_backtest_timeseries.py`
- Pre‑model checks
  - `scripts/pre_model_check_market.py`
  - `scripts/pre_model_check_housing_hibor.py`
- Appendix C generation
  - `scripts/generate_appendix_c_md.py`

For a clean replication archive, you can include:

- `src/hk_finance/` (entire package)
- the scripts listed above under `scripts/`
- all YAML files under `configs/`
- `data/raw/` (raw inputs) and `data/processed/` if you want intermediates
- `product/product_blind.tex`, `product/references.bib`, and `product/product.md` (for the paper build), if you choose to include the LaTeX sources alongside this replication package

---

## 4. Reproducing the main simulations and figures

All commands below assume you are in this folder (the replication package root) with the virtual environment activated.

### 4.1 Baseline simulation and Figure: baseline timeseries

1. Run the baseline scenario:

   ```powershell
   python scripts\run_simulation.py --config configs\baseline.yaml --out figures\run_baseline
   ```

2. Plot the baseline time series (price, HIBOR, stress, volume):

   ```powershell
   python scripts\plot_run.py --run-dir figures\run_baseline --out figures\baseline_timeseries.png
   ```

The PNG is used as the baseline diagnostics figure in the paper.

### 4.2 Stress scenarios (Fed hike and capital‑flight shocks)

1. Capital‑flight / risk‑off stress:

   ```powershell
   python scripts\run_simulation.py --config configs\stress_capital_flight.yaml --out figures\run_capital
   python scripts\plot_run.py --run-dir figures\run_capital --out figures\stress_capital.png
   ```

2. Fed‑hiking stress:

   ```powershell
   python scripts\run_simulation.py --config configs\stress_fed_hike.yaml --out figures\run_fed
   python scripts\plot_run.py --run-dir figures\run_fed --out figures\stress_fed.png
   ```

These runs and plots correspond to the stress‑scenario figures in the paper.

### 4.3 Monte Carlo and parameter‑sensitivity heatmap

1. Monte Carlo runs from the baseline config (e.g. 500 paths):

   ```powershell
   python scripts\run_simulation.py --config configs\baseline.yaml --mc 500 --mc-out figures\mc_baseline.csv
   ```

2. Parameter‑sensitivity heatmap for terminal price vs. funding and listings sensitivity (Figure: sensitivity heatmap):

   ```powershell
   python scripts\plot_sensitivity.py
   ```

This writes `figures/sensitivity_heatmap.png`.

---

## 5. Calibration and historical backtests

### 5.1 Calibrating funding and stress parameters

Starting from the structural baseline configuration in `configs/baseline.yaml`, the calibration script estimates funding and stress parameters from the housing–HIBOR panel and writes an updated YAML:

```powershell
python scripts\calibrate_from_data.py `
  --config configs\baseline.yaml `
  --housing-path data\raw\hk_housing_index.csv `
  --hibor-path data\raw\hkma_hibor.csv `
  --out-config configs\calibrated_baseline.yaml
```

For the richer returns‑focused configuration used in the backtests, the repository already includes `configs/calibrated_baseline_returns.yaml`, which extends the calibrated parameters with additional price and volume safeguards.

### 5.2 Backtest: model vs realised housing returns (scatter plot)

To reproduce the scatter plot and summary statistics comparing model‑implied and realised monthly housing returns over 2017–2026:

```powershell
python scripts\run_backtest.py `
  --config configs\calibrated_baseline_returns.yaml `
  --housing-path data\raw\hk_housing_index.csv `
  --hibor-path data\raw\hkma_hibor.csv `
  --start 2017-01 `
  --end 2026-02 `
  --out-prefix figures\backtest_housing_calibrated_returns_2017_2026
```

This writes:

- `figures/backtest_housing_calibrated_returns_2017_2026_summary.csv`
- `figures/backtest_housing_calibrated_returns_2017_2026_scatter.png`

The latter is the backtest scatter figure referenced in the paper.

### 5.3 Backtest: time‑series overlays (prices and volume)

To reproduce the time‑series overlays of model vs. RVD housing index and transaction volume:

1. 2017–2026 window (post‑2017 episode):

   ```powershell
   python scripts\run_backtest_timeseries.py `
     --config configs\calibrated_baseline_returns.yaml `
     --housing-path data\raw\hk_housing_index.csv `
     --hibor-path data\raw\hkma_hibor.csv `
     --txn-path data\raw\hk_transactions_domestic.csv `
     --start 2017-01 `
     --end 2026-02 `
     --out figures\backtest_housing_2017_2026.png
   ```

2. 2004–2012 window around the global financial crisis (adjust the dates to match the sample used in the paper):

   ```powershell
   python scripts\run_backtest_timeseries.py `
     --config configs\calibrated_baseline_returns.yaml `
     --housing-path data\raw\hk_housing_index.csv `
     --hibor-path data\raw\hkma_hibor.csv `
     --txn-path data\raw\hk_transactions_domestic.csv `
     --start 2004-01 `
     --end 2012-12 `
     --out figures\backtest_housing_2004_2012.png
   ```

These commands drive the housing block using the realised HIBOR path and produce the two backtest time‑series figures used in the paper.

---

## 6. Pre‑model checks

### 6.1 Market‑only check: HSI vs USD/HKD

Assuming the daily HSI and USD/HKD CSVs have already been cached under `data/raw/` (e.g. by running `scripts/fetch_data.py` once), you can regenerate the market pre‑check figure with:

```powershell
python -m scripts.pre_model_check_market --expected-corr -0.10
```

This prints sample statistics and writes:

- `figures/pre_model_check_hsi_usdhkd.png`

### 6.2 Funding–housing check: housing vs HIBOR

To reproduce the empirical funding–housing scatter used to discipline the sign and magnitude of the HIBOR effect:

```powershell
python -m scripts.pre_model_check_housing_hibor `
  --housing-path data/raw/hk_housing_index.csv `
  --housing-date-col period `
  --housing-price-col price_index `
  --housing-volume-col volume `
  --hibor-path data/raw/hkma_hibor.csv `
  --hibor-date-col Date `
  --hibor-rate-col HIBOR_3M
```

This writes a set of diagnostic plots under `figures/`, including the housing‑returns vs HIBOR scatter discussed in the text.

## 7. Summary: what is included in this replication archive

When constructing a single folder or ZIP for journal or thesis replication, include at least:

- Code
  - `src/hk_finance/` (full package)
  - the analysis scripts listed in Section 3 under `scripts/`
  - all YAML configs in `configs/`
- Data
  - all files under `data/raw/` (or, at minimum, the four core CSVs listed in Section 2)
- Outputs
  - `figures/` (or at least the regenerated PNGs referenced in the paper)

This replication README is designed so that an external reader can recreate the main simulations, backtests, and diagnostic plots starting from these files, without needing the rest of the development helpers or LaTeX sources in the original repository.
