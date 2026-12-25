from pathlib import Path
import sys
import yaml

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
for sub in ['spatial', 'bias_correction', 'drought_indices', 'copula_markov', 'ml_shap', 'figures']:
    sys.path.insert(0, str(CODE_DIR / sub))

import extract_26grid_spatial
import mbcn
import bmd_validation
import topsis
import calc_indices
import copula
import markov
import xgb_shap
import plot_figures

if __name__ == '__main__':
    with open(REPO_ROOT / 'config.yaml', 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    era5_nc_dir = REPO_ROOT / cfg['paths']['era5_nc_dir']
    if era5_nc_dir.exists() and any(era5_nc_dir.glob('era5_*.nc')):
        extract_26grid_spatial.main()
    else:
        print(f"Skipping extract_26grid_spatial (raw ERA5 NetCDF directory not found at {era5_nc_dir}).")

    mbcn.main()
    bmd_validation.main()
    topsis.main()
    calc_indices.main()
    copula.main()
    markov.main()
    xgb_shap.main()
    plot_figures.main()
