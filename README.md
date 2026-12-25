# Barind-Compound-Drought-CMIP6 (Release v3.0)

Reproducible Python codebase, unified 26-grid ERA5 baseline, intermediate monthly drought index series, summary CSV tables, and publication figures for the manuscript:

> **Compound Hot-Dry Extremes and Multi-Scalar Drought Projections Under CMIP6 Scenarios in Northwestern Bangladesh: Multi-Criteria Model Screening and Explainable Machine Learning Attribution**  
> *Debbendu Saha (New Jersey Institute of Technology) and Anower Hossain Abid (Khulna University of Engineering & Technology)*

---

## Overview of the Analytical Pipeline (v3.0)

This repository evaluates baseline spatial hydroclimatic heterogeneity, multi-scalar meteorological drought projections (`SPEI`, `SPI`, and `RDI` at 3-, 6-, and 12-month scales), empirical vs. parametric compound hot-dry joint return periods with **Sklar warming-vs-dependence decomposition**, exploratory moving-block Markov state transitions, and purged cross-validation explainable machine learning across the 26 regular $0.25^\circ \times 0.25^\circ$ ERA5 grid cells of Rajshahi Division (official administrative area $\sim 18{,}189\text{ km}^2$; 26-cell lattice coverage $\sim 18{,}278\text{ km}^2$), northwestern Bangladesh:

1. **Unified 26-Grid Spatial Climatology & BMD Ground Validation (`code/spatial/extract_26grid_spatial.py`)**: Extracts all 26 ERA5 cells (`1986–2014`) from 348 monthly NetCDF archives to produce the unified daily domain baseline (`outputs/tables/era5_26grid_daily_1986_2014.csv`; annual rainfall $1{,}894.5\text{ mm yr}^{-1}$, exact arithmetic match to the 17 western Barind [$1{,}831.1\text{ mm yr}^{-1}$] and 9 eastern floodplain [$2{,}014.0\text{ mm yr}^{-1}$] cells) and validates nearest-grid ERA5 against three BMD stations (Rajshahi, Ishurdi, Bogura; 3-station averaged gauge rainfall $r = 0.893$).
2. **Pre-Correction Multi-Criteria GCM Screening (`code/drought_indices/topsis.py`)**: Screens 13 CMIP6 GCMs on raw `1986–2014` physical skill against unified ERA5 using six-criteria **Shannon Entropy-TOPSIS**, cross-checked against Equal-Weight TOPSIS (Spearman $\rho = 0.978$, $p = 7.76 \times 10^{-9}$) and calibration-only `1986–2000` screening ($\rho = 0.874$, $p = 9.53 \times 10^{-5}$), selecting `EC-Earth3-Veg`, `MPI-ESM1-2-LR`, `EC-Earth3`, `BCC-CSM2-MR`, and `NorESM2-MM`.
3. **Tail-Capped Sliding-Window Multivariate Bias Correction (`code/bias_correction/mbcn.py`)**: Applies daily N-dimensional Multivariate Bias Correction (MBCn; 30 orthogonal rotations + trend-preserving QDM with damped upper-tail precipitation ratio caps `max_delta = 2.0`, `tail_max_delta = 1.35` above $P_{95}$, denominator floor $1.0\text{ mm}$) across seven overlapping 29-year sliding future windows (`2015–2100`). Evaluated via `2001–2014` split-sample validation against held-out ERA5 (`P KGE: 0.505 -> 0.712`, `P95: 22.36 vs 22.49 mm`, `Rx1day: 84.8 vs 74.0 mm`, `CDD: 58.3 vs 58.3 days` [model range `41.0–88.7`], `MAM rho(P, Tmax): -0.371 -> -0.469 vs -0.501`).
4. **PET & Multi-Scalar Drought Indices (`code/drought_indices/calc_indices.py`)**: Computes Hargreaves–Samani vs. daylength-adjusted Thornthwaite PET, `SPEI`, `SPI`, and `RDI` at 3-, 6-, and 12-month scales (plus `SPEI-1`), logs an explicit SPEI log-logistic PWM/MLE/Gaussian fit audit (`194/216` PWM + `7/216` MLE = `93.1%`; `15/216` Gaussian fallback), tracks 4/5-model agreement on extreme drought (`SPEI-6 <= -2.0`), and quantifies ERA5-vs-BMD wet-bias sensitivity (`era5_vs_bmd_bias_sensitivity.csv`).
5. **GCM-Wise Bivariate Copulas, Sklar Decomposition & Exploratory Moving-Block Markov Chains (`code/copula_markov/`)**: Separates empirical event-count return periods (`3.18 -> 2.31 / 2.59 yr`) from parametric copula return periods (`3.32 -> 2.37 / 2.50 yr`) under the unified `1986–2014` ERA5 monthly-mean daily $T_{\max}$ 90th percentile ($33.95\,^\circ\mathrm{C}$), adds exact **Sklar warming-vs-dependence decomposition** (`copula_warming_vs_dependence_decomposition.csv`: `61.7%` marginal / `38.3%` dependence under SSP2-4.5; `39.0%` marginal / `61.0%` dependence under SSP5-8.5), reports 4-family independence-adjusted sensitivity, and runs exploratory 12-month circular moving-block Markov diagnostics (`L = 6, 12, 18` sensitivity).
6. **ERA5 + CMIP6 Purged CV ML Benchmark & Fold-Internal Calibration Check (`code/ml_shap/xgb_shap.py`)**: Enforces a strict 6-month purge buffer across 5-fold expanding-window CV on **both direct ERA5 reanalysis (`1986–2014`)** and all five CMIP6 GCMs, including a **strictly fold-internal SPEI-6 fitting check** (`Ridge R² = 0.588` vs. `Persistence 0.399`) eliminating target-distribution leakage, strict zero-overlap 6-month `SPEI-6` and 1-month `SPEI-1` horizon tests (`R² <= 0`), and separate Model A vs. Model B TreeSHAP and standardized Ridge predictive attribution.
7. **Publication Figures (`code/figures/plot_figures.py`)**: Generates 300-DPI publication figures (`Fig1`–`Fig6`) directly from the included CSV tables and monthly index series.

---

## Repository Structure

```text
Barind-Compound-Drought-CMIP6/
├── config.yaml                          # Central experiment, tail-capped MBCn, TOPSIS, copula, Markov, and ML config
├── requirements.txt                     # Python package dependencies
├── LICENSE                              # MIT License
├── code/
│   ├── run_all.py                       # Master orchestration script
│   ├── spatial/
│   │   └── extract_26grid_spatial.py    # Unified 26-grid ERA5 extraction, spatial contrast & BMD validation (Fig. 2)
│   ├── bias_correction/
│   │   ├── mbcn.py                      # Tail-capped sliding-window 29-yr MBCn & split-sample OOS validation
│   │   └── bmd_validation.py            # Domain-scale ERA5 vs. 3-station BMD rain-gauge diagnostics
│   ├── drought_indices/
│   │   ├── calc_indices.py              # Hargreaves-Samani / Thornthwaite PET, SPEI/SPI/RDI (3/6/12m) & fit audit
│   │   └── topsis.py                    # 6-criteria Raw-GCM Entropy-TOPSIS vs. Equal-Weight & Cal-Only checks
│   ├── copula_markov/
│   │   ├── copula.py                    # Empirical/parametric copulas, Sklar decomposition, 4-family & block CIs
│   │   └── markov.py                    # Exploratory WMO & USDM 12-month circular moving-block Markov chains
│   ├── ml_shap/
│   │   └── xgb_shap.py                  # ERA5 + Fold-Internal + CMIP6 purged 5-fold CV, zero-overlap & TreeSHAP
│   └── figures/
│       └── plot_figures.py              # Publication-grade 300-DPI figure generator (Fig. 3–6)
├── data/
│   ├── Rajshahi_grid_points.csv         # Coordinates of the 26 0.25-deg analysis grid cells
│   └── study_area_boundary_digitised.csv# Divisional boundary polygon
└── outputs/
    ├── indices/                         # Pre-computed monthly drought index series (ERA5 + 13 GCMs x 3 scenarios)
    ├── tables/                          # Pre-computed summary CSV tables for all analyses (30 tables)
    └── figures/                         # Publication-ready 300-DPI figures (Fig1–Fig6)
```

---

## Reproducing the Analysis

Install dependencies in a clean Python ($\ge 3.10$) environment:

```bash
pip install -r requirements.txt
```

### 1. Directly Re-run Downstream Analyses & Figures (No Raw ESGF/CDS Downloads Required)
Because `outputs/indices/` (all 40 monthly drought-index CSVs, including `ERA5_monthly_indices.csv`) and `outputs/tables/` (all 30 summary CSVs, including `era5_26grid_daily_1986_2014.csv`) are included in this release, reviewers can directly re-run the copula + Sklar decomposition, Markov, ERA5 + CMIP6 ML/SHAP, and figure scripts immediately after cloning:

```bash
python code/copula_markov/copula.py
python code/copula_markov/markov.py
python code/ml_shap/xgb_shap.py
python code/figures/plot_figures.py
```

### 2. Run the Full End-to-End Pipeline from Raw Datasets
Place raw monthly ERA5 NetCDF archives (`data/raw/era5_nc/era5_YYYY_MM.nc`), BMD station archives (`data/raw/station_observations/`), and ESGF CMIP6 daily workbooks (`data/raw/cmip6/`) according to `config.yaml`, then run:

```bash
python code/run_all.py
```

---

## Data Sources
* **CMIP6 Projections**: Earth System Grid Federation (ESGF; https://esgf-node.llnl.gov/)
* **ERA5 Reanalysis**: Copernicus Climate Change Service (C3S) Climate Data Store (https://cds.climate.copernicus.eu/)
* **Ground Station Records**: Bangladesh Meteorological Department (BMD) / BARC Climate Portal (http://climate.barcapps.gov.bd/)
* **Administrative Boundaries**: geoBoundaries ADM1 (Runfola et al., 2020)

## License
Released under the MIT License (see `LICENSE`).
