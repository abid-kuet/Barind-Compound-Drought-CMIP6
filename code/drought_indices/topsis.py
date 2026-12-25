from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import euclidean
from scipy.stats import spearmanr
import yaml

ROOT = Path(__file__).resolve().parents[2]


def run_topsis(matrix, weights, impacts):
    norms = np.max(np.abs(matrix), axis=0)
    norms[norms == 0] = 1.0
    weighted = (matrix / norms) * weights

    ideal_best = np.array([
        weighted[:, j].max() if s == '+' else weighted[:, j].min()
        for j, s in enumerate(impacts)
    ])
    ideal_worst = np.array([
        weighted[:, j].min() if s == '+' else weighted[:, j].max()
        for j, s in enumerate(impacts)
    ])

    d_best = np.array([euclidean(row, ideal_best) for row in weighted])
    d_worst = np.array([euclidean(row, ideal_worst) for row in weighted])
    return d_worst / (d_best + d_worst + 1e-12)


def shannon_entropy_weights(matrix, impacts):
    """Objective Shannon Entropy criteria weights on min-max scaled performance matrix."""
    m, _ = matrix.shape
    scaled = np.zeros_like(matrix, dtype=float)
    for j, sign in enumerate(impacts):
        col = matrix[:, j]
        cmin, cmax = col.min(), col.max()
        rng = cmax - cmin if cmax > cmin else 1.0
        scaled[:, j] = (col - cmin) / rng if sign == '+' else (cmax - col) / rng
    scaled = scaled + 1e-6
    p = scaled / scaled.sum(axis=0, keepdims=True)
    k = 1.0 / np.log(m)
    e = -k * np.sum(p * np.log(p), axis=0)
    d = 1.0 - e
    return d / d.sum()


def main():
    cfg = yaml.safe_load(open(ROOT / 'config.yaml', encoding='utf-8'))
    out_root = ROOT / cfg['paths']['output_dir']
    tab_dir = out_root / 'tables'
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate TOPSIS on RAW historical GCM skill (1986-2014) prior to bias correction
    # so model screening measures genuine physical fidelity rather than saturated in-sample BC residuals.
    val = pd.read_csv(tab_dir / 'bias_correction_validation.csv')
    obs_row = val[val['Stage'] == 'obs'].iloc[0]
    era5_mam_rho = float(obs_row['spearman_P_Tmax_mam'])
    era5_p_mo = float(obs_row['P_annual_mm']) / 12.0

    raw = val[val['Stage'] == 'raw'].copy().reset_index(drop=True)
    bc = val[val['Stage'] == 'MBCn'].set_index('GCM')
    spl = pd.read_csv(tab_dir / 'mbcn_split_sample_validation.csv')
    oos = spl[spl['Stage'] == 'MBCn_oos'].set_index('GCM')

    rows = []
    for _, r in raw.iterrows():
        gcm = r['GCM']
        b = bc.loc[gcm]
        o = oos.loc[gcm]
        rows.append({
            'Model': gcm,
            'Raw_P_KGE': float(r['Precipitation_KGE_monthly']),
            'Raw_P_Bias_mm_mo': float(r['Precipitation_bias_monthly']),
            'Raw_P_Bias_abs': abs(float(r['Precipitation_bias_monthly'])),
            'Raw_P_Bias_pct': (float(r['Precipitation_bias_monthly']) / era5_p_mo) * 100.0,
            'Raw_Tmax_KGE': float(r['Tmax_KGE_monthly']),
            'Raw_Tmin_KGE': float(r['Tmin_KGE_monthly']),
            'Raw_Tmax_Bias_C': float(r['Tmax_bias_monthly']),
            'Raw_Tmax_Bias_abs': abs(float(r['Tmax_bias_monthly'])),
            'Raw_MAM_rho': float(r['spearman_P_Tmax_mam']),
            'Raw_MAM_rho_err': abs(float(r['spearman_P_Tmax_mam']) - era5_mam_rho),
            'BC_P_KGE': float(b['Precipitation_KGE_monthly']),
            'BC_P_Bias_pct': (float(b['Precipitation_bias_monthly']) / era5_p_mo) * 100.0,
            'BC_Tmax_KGE': float(b['Tmax_KGE_monthly']),
            'BC_Tmin_KGE': float(b['Tmin_KGE_monthly']),
            'BC_MAM_rho': float(b['spearman_P_Tmax_mam']),
            'OOS_P_KGE': float(o['Precipitation_KGE_monthly']),
            'OOS_Tmax_KGE': float(o['Tmax_KGE_monthly']),
        })

    df_rk = pd.DataFrame(rows)
    crit = ['Raw_P_KGE', 'Raw_P_Bias_abs', 'Raw_Tmax_KGE', 'Raw_Tmin_KGE', 'Raw_Tmax_Bias_abs', 'Raw_MAM_rho_err']
    impacts = ['+', '-', '+', '+', '-', '-']
    eq_w = np.ones(len(crit)) / len(crit)
    ent_w = shannon_entropy_weights(df_rk[crit].values, impacts)

    df_rk['TOPSIS_Equal'] = run_topsis(df_rk[crit].values, eq_w, impacts)
    df_rk['TOPSIS_Entropy'] = run_topsis(df_rk[crit].values, ent_w, impacts)
    df_rk['Rank_Equal'] = df_rk['TOPSIS_Equal'].rank(ascending=False).astype(int)
    df_rk['Rank_Entropy'] = df_rk['TOPSIS_Entropy'].rank(ascending=False).astype(int)

    rho_s, p_s = spearmanr(df_rk['TOPSIS_Equal'], df_rk['TOPSIS_Entropy'])
    print(f"Raw-GCM 6-Criteria Shannon Entropy Weights ({crit}): {np.round(ent_w, 4)}")
    print(f"Rank Stability (Equal vs. Shannon Entropy TOPSIS): Spearman rho = {rho_s:.3f} (p = {p_s:.2e})")

    # Calibration-only (1986-2000) independence check (excludes 2001-2014 split-sample validation years)
    if 'raw_cal_split' in val['Stage'].values:
        obs_cs = val[val['Stage'] == 'obs_cal_split'].iloc[0]
        raw_cs = val[val['Stage'] == 'raw_cal_split'].set_index('GCM')
        cs_mat = np.array([
            [
                float(raw_cs.loc[m, 'Precipitation_KGE_monthly']),
                abs(float(raw_cs.loc[m, 'Precipitation_bias_monthly'])),
                float(raw_cs.loc[m, 'Tmax_KGE_monthly']),
                float(raw_cs.loc[m, 'Tmin_KGE_monthly']),
                abs(float(raw_cs.loc[m, 'Tmax_bias_monthly'])),
                abs(float(raw_cs.loc[m, 'spearman_P_Tmax_mam']) - float(obs_cs['spearman_P_Tmax_mam'])),
            ]
            for m in df_rk['Model']
        ])
        cs_w = shannon_entropy_weights(cs_mat, impacts)
        df_rk['TOPSIS_Cal1986_2000'] = run_topsis(cs_mat, cs_w, impacts)
        df_rk['Rank_Cal1986_2000'] = df_rk['TOPSIS_Cal1986_2000'].rank(ascending=False).astype(int)
        rho_cs, p_cs = spearmanr(df_rk['TOPSIS_Entropy'], df_rk['TOPSIS_Cal1986_2000'])
        print(f"Calibration-Only (1986-2000) vs Full-Baseline (1986-2014) TOPSIS Stability: Spearman rho = {rho_cs:.3f} (p = {p_cs:.2e})")

    df_rk = df_rk.sort_values('Rank_Entropy').reset_index(drop=True)
    df_rk.to_csv(tab_dir / 'gcm_topsis_ranking_complete.csv', index=False)

    # Save weights table for transparent reporting
    pd.DataFrame({
        'Criterion': crit,
        'Impact': impacts,
        'Equal_Weight': eq_w,
        'Entropy_Weight': ent_w,
    }).to_csv(tab_dir / 'topsis_criteria_weights.csv', index=False)

    print(df_rk[['Rank_Entropy', 'Rank_Equal', 'Model', 'TOPSIS_Entropy', 'TOPSIS_Equal', 'Raw_P_KGE', 'BC_P_KGE', 'OOS_P_KGE', 'Raw_MAM_rho', 'BC_MAM_rho']].to_string(index=False))


if __name__ == '__main__':
    main()
