# Barind-Compound-Drought-CMIP6

Reproducible Python codebase, summary tables, and publication figures for the manuscript:

> **Compound Hot-Dry Extremes and Multi-Scalar Drought Projections Under CMIP6 Scenarios in Northwestern Bangladesh: Multi-Criteria Model Screening and Explainable Machine Learning Attribution**  
> *Debbendu Saha (New Jersey Institute of Technology) and Anower Hossain Abid (Khulna University of Engineering & Technology)*

---

## Overview of the Analytical Pipeline

This repository evaluates baseline spatial hydroclimatic heterogeneity, multi-scalar drought projections (`SPEI-3/6/12`, `SPI-6`, `RDI-6`), compound hot-dry joint return periods, Markov state transitions, and leakage-free explainable machine learning across the 26 regular $0.25^\circ \times 0.25^\circ$ grid cells of Rajshahi Division ($\sim 18{,}189\text{ km}^2$), northwestern Bangladesh:

1. **26-Grid Spatial Climatology & Ground Validation (`code/spatial/extract_26grid_spatial.py`)**: Extracts all 26 ERA5 cells (`1986–2014`) to quantify the west-to-east Barind terrace ($n=17$) vs. eastern floodplain ($n=9$) gradient (`Fig. 2`), and evaluates point-interpolated ERA5 against three BMD stations (Rajshahi, Ishurdi, Bogura) for both monthly temperature and monthly rainfall.
2. **Pre-Correction Multi-Criteria GCM Screening (`code/drought_indices/topsis.py`)**: Screens 13 CMIP6 GCMs on raw `1986–2014` physical skill against ERA5 using six-criteria **Shannon Entropy-TOPSIS** cross-checked against Equal-Weight TOPSIS (Spearman $\rho = 0.978$, $p = 7.76 \times 10^{-9}$), selecting `EC-Earth3-Veg`, `MPI-ESM1-2-LR`, `EC-Earth3`, `BCC-CSM2-MR`, and `NorESM2-MM`.
3. **Sliding-Window Multivariate Bias Correction (`code/bias_correction/mbcn.py`)**: Applies daily N-dimensional Multivariate Bias Correction (MBCn; 30 orthogonal rotations + trend-preserving QDM) calibrated on `1986–2014` and applied over seven overlapping sliding 29-year future windows (`2015–2100`), with independent `2001–2014` split-sample validation across monthly KGE, wet-day fraction, daily rainfall $P_{95}$, annual max consecutive dry days (CDD), $T_{\max}$ $P_{95}$, and all three pairwise intra-monthly Spearman correlations ($\rho(P, T_{\max})$, $\rho(P, T_{\min})$, $\rho(T_{\max}, T_{\min})$).
4. **PET & Multi-Scalar Drought Indices (`code/drought_indices/calc_indices.py`)**: Computes Hargreaves–Samani vs. daylength-adjusted Thornthwaite PET, `SPEI`, `SPI`, and `RDI` across all three scales (`3-, 6-, 12-month`, plus `SPEI-1`), logs an explicit SPEI log-logistic PWM/MLE/Gaussian fit audit (`spei_distribution_fit_audit.csv`), separates within-GCM interannual SD from inter-model spread, and runs an ERA5-vs-BMD wet-bias precipitation scaling sensitivity test (`era5_vs_bmd_bias_sensitivity.csv`).
5. **GCM-Wise Bivariate Copulas & Moving-Block Markov Chains (`code/copula_markov/`)**: Fits five bivariate copula families per GCM using a consistent fixed 1986–2014 ERA5 monthly-mean daily $T_{\max}$ 90th percentile ($33.49\,^\circ\mathrm{C}$) across empirical counts, parametric Eq. (6), and 12-month block-bootstrap CIs; reports 5-GCM median/IQR and 4-family independence-adjusted sensitivity as primary outputs (pooled copula as supplementary sensitivity); and estimates first-order WMO/USDM Markov transition CIs via a 12-month circular moving-block bootstrap (`L = 6, 12, 18` sensitivity).
6. **Purged CV Multi-Model ML Benchmark & Zero-Overlap Diagnostics (`code/ml_shap/xgb_shap.py`)**: Enforces a strict 6-month purge assertion across 5-fold expanding-window CV, benchmarking **Regularized Ridge**, **Regularized XGBoost**, **Random Forest**, and **Persistence** on operational 1-month-ahead `SPEI-6` (explicitly noting the 5-month operational overlap), strict **zero-overlap 6-month-ahead `SPEI-6` (`t-6..t-11 -> t`)**, and **zero-overlap 1-month `SPEI-1`**, while cross-checking out-of-sample XGBoost TreeSHAP (Global & Severe Tail) against standardized Ridge coefficients.
7. **Publication Figures (`code/figures/plot_figures.py`)**: Generates 300-DPI figures (`Fig1`–`Fig6`) directly from the processed CSV tables.

---

## Repository Structure

```text
Barind-Compound-Drought-CMIP6/
├── config.yaml                          # Central experiment, TOPSIS, copula, Markov, and ML configuration
├── requirements.txt                     # Python package dependencies
├── LICENSE                              # MIT License
├── code/
│   ├── run_all.py                       # Master orchestration script
│   ├── spatial/
│   │   └── extract_26grid_spatial.py    # 26-grid ERA5 spatial contrast & nearest-grid BMD rain/temp validation (Fig. 2)
│   ├── bias_correction/
│   │   ├── mbcn.py                      # Sliding-window 29-yr MBCn & split-sample validation
│   │   └── bmd_validation.py            # Domain-scale ERA5 vs. BMD rain-gauge diagnostics
│   ├── drought_indices/
│   │   ├── calc_indices.py              # Hargreaves-Samani / Thornthwaite PET, SPEI-3/6/12, SPI-6, RDI-6
│   │   └── topsis.py                    # 6-criteria Raw-GCM Shannon Entropy-TOPSIS vs. Equal-Weight TOPSIS
│   ├── copula_markov/
│   │   ├── copula.py                    # Bivariate copulas, AIC/N, N_eff, block-bootstrap return periods
│   │   └── markov.py                    # First-order WMO & USDM Markov state transition chains
│   ├── ml_shap/
│   │   └── xgb_shap.py                  # Purged 5-fold CV (Ridge, Reg-XGBoost, RF, Persistence) & TreeSHAP
│   └── figures/
│       └── plot_figures.py              # Publication-grade 300-DPI figure generator (Fig. 3–6)
├── data/
│   ├── Rajshahi_grid_points.csv         # Coordinates of the 26 0.25-deg analysis grid cells
│   └── study_area_boundary_digitised.csv# Divisional boundary polygon
└── outputs/
    ├── tables/                          # Pre-computed summary CSV tables for all analyses (26 tables)
    └── figures/                         # Publication-ready 300-DPI figures (Fig1–Fig6)
```

---

## Key Outputs Included

| Figure | File | Description |
| :--- | :--- | :--- |
| **Fig. 1** | `outputs/figures/Fig1_study_area.png` | Rajshahi Division 26-grid layout, BMD stations, and ERA5 monthly water balance |
| **Fig. 2** | `outputs/figures/Fig2_spatial_heterogeneity.png` | 26-grid baseline spatial contrast (Barind terrace vs. eastern floodplain) |
| **Fig. 3** | `outputs/figures/Fig3_bias_correction_skill.png` | Pre-correction Entropy-TOPSIS screening, MBCn KGE, and pre-monsoon $\rho_{\mathrm{MAM}}$ restoration |
| **Fig. 4** | `outputs/figures/Fig4_spei6_timeseries.png` | Sliding-window SPEI-6 trajectories (1986–2100), PET sensitivity, and MAM $>35\,^\circ\mathrm{C}$ hot days |
| **Fig. 5** | `outputs/figures/Fig5_copula_return_periods.png` | Unanimous 5/5 GCM compound hot-dry return periods, copula $\mathrm{AIC}/N$, and Markov transitions |
| **Fig. 6** | `outputs/figures/Fig6_ml_shap.png` | 5-fold purged CV multi-model benchmark (Ridge, Reg-XGBoost, RF, Persistence) and TreeSHAP attribution |

---

## Reproducing the Analysis

Install dependencies in a clean Python ($\ge 3.10$) environment:

```bash
pip install -r requirements.txt
```

### 1. Re-plot Figures from Included Summary Tables
Pre-computed CSV outputs are included under `outputs/tables/`. Note that regenerating `Fig4_spei6_timeseries.png` also reads the per-GCM monthly index series produced in `outputs/indices/` by `calc_indices.py`.

```bash
python code/figures/plot_figures.py
```

### 2. Run the Full End-to-End Pipeline from Raw Datasets
Place raw daily ERA5 (`data/raw/era5_matched_daily.csv`), monthly ERA5 NetCDF files (`data/raw/era5_nc/era5_YYYY_MM.nc`), BMD station archives (`data/raw/station_observations/`), and ESGF CMIP6 daily workbooks (`data/raw/cmip6/`) according to `config.yaml`, then run:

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
