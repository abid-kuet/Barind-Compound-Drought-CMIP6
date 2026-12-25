from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
VARS = ['Precipitation', 'Tmax', 'Tmin']
IS_MULT = {'Precipitation': True, 'Tmax': False, 'Tmin': False}
WET_THRESH = 0.1
RATIO_MAX_TRACE = 2.0
UPPER_CAP = None  # Pure trend-preserving multiplicative QDM above RATIO_MAX_TRACE; cap=3.0 tested in sensitivity
N_ROTATIONS = 30
RNG_SEED = 42


def inv_ecdf(sorted_x, tau):
    n = len(sorted_x)
    pp = (np.arange(1, n + 1) - 0.5) / n
    return np.interp(tau, pp, sorted_x)


def nonexceedance_prob(x):
    return (rankdata(x, method='average') - 0.5) / len(x)


def qdm_precip(obs_h, mod_h, mod_p, thresh=WET_THRESH, ratio_max_trace=RATIO_MAX_TRACE, upper_cap=UPPER_CAP, seed=RNG_SEED):
    """
    Trend-preserving Cannon (2015) Quantile Delta Mapping (QDM) for daily precipitation:
    - All days ranked jointly with uniform (1e-6, thresh) trace jitter below WET_THRESH,
      preserving wet-day frequency changes and total rainfall trends.
    - Multiplicative QDM where q_mh >= ratio_max_trace (uncapped by default, or bounded at upper_cap).
    - Additive safeguard where q_mh < ratio_max_trace to prevent near-zero denominator blow-ups.
    """
    if len(obs_h) < 5 or len(mod_h) < 5 or len(mod_p) == 0:
        return mod_p.copy()
    rng = np.random.default_rng(seed)
    oh = np.where(obs_h < thresh, rng.uniform(1e-6, thresh, len(obs_h)), obs_h)
    mh = np.where(mod_h < thresh, rng.uniform(1e-6, thresh, len(mod_h)), mod_h)
    mp = np.where(mod_p < thresh, rng.uniform(1e-6, thresh, len(mod_p)), mod_p)

    tau = nonexceedance_prob(mp)
    q_oh = inv_ecdf(np.sort(oh), tau)
    q_mh = inv_ecdf(np.sort(mh), tau)

    mult = q_mh >= ratio_max_trace
    out = np.empty_like(mp, dtype=float)
    delta = mp[mult] / q_mh[mult]
    if upper_cap is not None:
        delta = np.clip(delta, 0.0, upper_cap)
    out[mult] = q_oh[mult] * delta
    out[~mult] = np.clip(q_oh[~mult] + (mp[~mult] - q_mh[~mult]), 0.0, None)
    out[out < thresh] = 0.0
    return out


def qdm_1d(obs_h, mod_h, mod_p, multiplicative=False, upper_cap=UPPER_CAP, seed=RNG_SEED):
    obs_h = np.asarray(obs_h, float)
    mod_h = np.asarray(mod_h, float)
    mod_p = np.asarray(mod_p, float)
    if len(obs_h) < 5 or len(mod_h) < 5 or len(mod_p) == 0:
        return mod_p.copy()
    if multiplicative:
        return qdm_precip(obs_h, mod_h, mod_p, upper_cap=upper_cap, seed=seed)

    tau = nonexceedance_prob(mod_p)
    q_oh = inv_ecdf(np.sort(obs_h), tau)
    q_mh = inv_ecdf(np.sort(mod_h), tau)
    return q_oh + (mod_p - q_mh)


def random_rotation_matrix(k, rng):
    mat = rng.standard_normal((k, k))
    q, r = np.linalg.qr(mat)
    return q * np.sign(np.diag(r))


def mbcn_core(obs, mod_h, mod_p, n_iter=N_ROTATIONS, seed=RNG_SEED, upper_cap=UPPER_CAP):
    obs = np.asarray(obs, float)
    mod_h = np.asarray(mod_h, float)
    mod_p = np.asarray(mod_p, float)
    k = obs.shape[1]
    mult_flags = [IS_MULT[v] for v in VARS]

    qdm_h = np.column_stack([qdm_1d(obs[:, j], mod_h[:, j], mod_h[:, j], mult_flags[j], upper_cap=upper_cap, seed=seed + j) for j in range(k)])
    qdm_p = np.column_stack([qdm_1d(obs[:, j], mod_h[:, j], mod_p[:, j], mult_flags[j], upper_cap=upper_cap, seed=seed + 10 + j) for j in range(k)])
    if len(mod_p) < 10 or len(obs) < 10:
        return qdm_p

    mu = obs.mean(axis=0)
    sd = obs.std(axis=0)
    sd[sd == 0] = 1.0
    o_std = (obs - mu) / sd
    h_std = (qdm_h - mu) / sd
    p_std = (qdm_p - mu) / sd

    rng = np.random.default_rng(seed)
    for _ in range(n_iter):
        rot = random_rotation_matrix(k, rng)
        o_r, h_r, p_r = o_std @ rot, h_std @ rot, p_std @ rot
        h_next = np.empty_like(h_r)
        p_next = np.empty_like(p_r)
        for j in range(k):
            h_next[:, j] = qdm_1d(o_r[:, j], h_r[:, j], h_r[:, j], False)
            p_next[:, j] = qdm_1d(o_r[:, j], h_r[:, j], p_r[:, j], False)
        h_std = h_next @ rot.T
        p_std = p_next @ rot.T

    out = np.empty_like(qdm_p)
    for j in range(k):
        ranks = np.argsort(np.argsort(p_std[:, j]))
        out[:, j] = np.sort(qdm_p[:, j])[ranks]
    return out


def apply_mbcn_monthly(obs_df, mod_h_df, mod_p_df, upper_cap=UPPER_CAP):
    chunks = []
    for m in range(1, 13):
        o = obs_df[obs_df.index.month == m][VARS].values
        h = mod_h_df[mod_h_df.index.month == m][VARS].values
        p_idx = mod_p_df.index[mod_p_df.index.month == m]
        p = mod_p_df.loc[p_idx, VARS].values
        if len(p) == 0:
            continue
        if len(o) < 10 or len(h) < 10:
            chunks.append(pd.DataFrame(p, index=p_idx, columns=VARS))
            continue
        corr = mbcn_core(o, h, p, seed=RNG_SEED + m, upper_cap=upper_cap)
        chunks.append(pd.DataFrame(corr, index=p_idx, columns=VARS))

    out = pd.concat(chunks).sort_index()
    out['Precipitation'] = out['Precipitation'].clip(lower=0.0)
    return out


def apply_mbcn_sliding_future(obs_cal, mod_cal, mod_fut, upper_cap=UPPER_CAP):
    """
    Cannon (2018) sliding ~30-year window MBCn for non-stationary multi-decade projections.
    """
    schedule = [
        (2015, 2043, 2015, 2029),
        (2020, 2048, 2030, 2039),
        (2030, 2058, 2040, 2049),
        (2040, 2068, 2050, 2059),
        (2050, 2078, 2060, 2069),
        (2060, 2088, 2070, 2079),
        (2072, 2100, 2080, 2100),
    ]
    pieces = []
    for w0, w1, k0, k1 in schedule:
        sub = mod_fut[(mod_fut.index.year >= w0) & (mod_fut.index.year <= w1)]
        corr_sub = apply_mbcn_monthly(obs_cal, mod_cal, sub, upper_cap=upper_cap)
        keep = corr_sub[(corr_sub.index.year >= k0) & (corr_sub.index.year <= k1)]
        pieces.append(keep)
    return pd.concat(pieces).sort_index()


def calc_kge(sim, obs):
    sim = np.asarray(sim, float)
    obs = np.asarray(obs, float)
    r = np.corrcoef(sim, obs)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)


def calc_intraseasonal_spearman(df, col_x='Precipitation', col_y='Tmax', months=(3, 4, 5, 6, 7, 8, 9, 10)):
    """
    Mean within-calendar-month daily Spearman rank correlation rho(col_x, col_y) across
    selected months. Removes the seasonal cycle so correlations reflect true intra-monthly
    multivariate dependence.
    """
    rhos = []
    for m in months:
        sub = df[df.index.month == m]
        if len(sub) > 10 and sub[col_x].std() > 0 and sub[col_y].std() > 0:
            rhos.append(float(sub[col_x].corr(sub[col_y], method='spearman')))
    return float(np.mean(rhos)) if rhos else np.nan


def calc_annual_max_cdd(p_series, dry_thresh=1.0):
    """Mean annual maximum consecutive dry days (P < dry_thresh)."""
    cdds = []
    for _, grp in p_series.groupby(p_series.index.year):
        dry = (grp.values < dry_thresh).astype(int)
        if dry.sum() == 0:
            cdds.append(0.0)
            continue
        runs = np.diff(np.concatenate(([0], dry, [0])))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        cdds.append(float(np.max(ends - starts)))
    return float(np.mean(cdds)) if cdds else np.nan


def resample_monthly(df):
    return pd.DataFrame({
        'Precipitation': df['Precipitation'].resample('MS').sum(),
        'Tmax': df['Tmax'].resample('MS').mean(),
        'Tmin': df['Tmin'].resample('MS').mean(),
    })


def evaluate_skill(gcm, stage, mod_d, obs_d, obs_m, include_ks=False):
    common_d = mod_d.index.intersection(obs_d.index)
    md = mod_d.loc[common_d]
    mm = resample_monthly(md)
    common_m = mm.index.intersection(obs_m.index)
    mm, om = mm.loc[common_m], obs_m.loc[common_m]

    row = {'GCM': gcm, 'Stage': stage}
    for v in VARS:
        row[f'{v}_KGE_monthly'] = float(calc_kge(mm[v], om[v]))
        row[f'{v}_bias_monthly'] = float(mm[v].mean() - om[v].mean())
    row['P_annual_mm'] = float(mm['Precipitation'].groupby(mm.index.year).sum().mean())
    row['P_maxdaily_mm'] = float(md['Precipitation'].max())
    row['P_Rx1day_mm'] = float(md['Precipitation'].groupby(md.index.year).max().mean())
    row['P_P95_mm'] = float(md['Precipitation'].quantile(0.95))
    row['P_drydayfrac'] = float((md['Precipitation'] < WET_THRESH).mean())
    row['P_wetdayfrac'] = float((md['Precipitation'] >= WET_THRESH).mean())
    row['P_CDD_max_days'] = calc_annual_max_cdd(md['Precipitation'], dry_thresh=1.0)
    row['Tmax_P95_C'] = float(md['Tmax'].quantile(0.95))
    md_mam = md[md.index.month.isin([3, 4, 5])]
    row['Tmax_gt35_MAM_days'] = float((md_mam['Tmax'] > 35.0).groupby(md_mam.index.year).sum().mean())

    # Full 3-variable dependence diagnostics (all-year & intra-monthly)
    row['spearman_P_Tmax_allyear'] = float(pd.Series(md['Precipitation']).corr(md['Tmax'], method='spearman'))
    row['spearman_P_Tmax_warm_intra'] = calc_intraseasonal_spearman(md, 'Precipitation', 'Tmax', (3, 4, 5, 6, 7, 8, 9, 10))
    row['spearman_P_Tmax_mam'] = calc_intraseasonal_spearman(md, 'Precipitation', 'Tmax', (3, 4, 5))
    row['spearman_P_Tmax_jjas'] = calc_intraseasonal_spearman(md, 'Precipitation', 'Tmax', (6, 7, 8, 9))
    row['spearman_P_Tmin_mam'] = calc_intraseasonal_spearman(md, 'Precipitation', 'Tmin', (3, 4, 5))
    row['spearman_Tmax_Tmin_mam'] = calc_intraseasonal_spearman(md, 'Tmax', 'Tmin', (3, 4, 5))
    row['spearman_P_Tmin_warm_intra'] = calc_intraseasonal_spearman(md, 'Precipitation', 'Tmin', (3, 4, 5, 6, 7, 8, 9, 10))
    row['spearman_Tmax_Tmin_warm_intra'] = calc_intraseasonal_spearman(md, 'Tmax', 'Tmin', (3, 4, 5, 6, 7, 8, 9, 10))

    if include_ks:
        for v in VARS:
            ks_stat, _ = stats.ks_2samp(md[v].dropna(), obs_d.loc[common_d, v].dropna())
            row[f'{v}_KS_daily'] = float(ks_stat)
    return row


def load_era5_reference(path):
    df = pd.read_csv(path, parse_dates=['date'])
    df = df.rename(columns={'PrecipData': 'Precipitation', 'TMaxData': 'Tmax', 'TMinData': 'Tmin'})
    df = df.set_index('date').sort_index()
    return df[~df.index.duplicated()][VARS]


def load_gcm_sheet(gcm, sheet, cmip6_dir):
    f = Path(cmip6_dir) / f'{gcm}_Rajshahi.xlsx'
    df = pd.ExcelFile(f).parse(sheet)
    df['Date'] = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day))
    df = df.set_index('Date').sort_index()
    df = df.rename(columns={'PrecipData': 'Precipitation', 'TMaxData': 'Tmax', 'TMinData': 'Tmin'})
    return df[VARS]


def main():
    cfg = yaml.safe_load(open(ROOT / 'config.yaml', encoding='utf-8'))
    y_start, y_end = cfg['periods']['baseline']
    cal_s0, cal_s1 = cfg['periods']['split_cal']
    val_s0, val_s1 = cfg['periods']['split_val']

    out_root = ROOT / cfg['paths']['output_dir']
    bc_dir = out_root / 'bias_corrected'
    tab_dir = out_root / 'tables'
    bc_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    era5 = load_era5_reference(ROOT / cfg['paths']['era5_daily'])
    era5_cal = era5[(era5.index.year >= y_start) & (era5.index.year <= y_end)]
    era5_cal_m = resample_monthly(era5_cal)

    # Record ERA5 reference coupling benchmarks
    era5_ref_row = evaluate_skill('ERA5_Ref', 'obs', era5_cal, era5_cal, era5_cal_m)
    print(f"ERA5 Ref (1986-2014): P={era5_ref_row['P_annual_mm']:.1f} mm/yr | "
          f"All-yr rho={era5_ref_row['spearman_P_Tmax_allyear']:+.3f} | "
          f"Warm intra-mo rho={era5_ref_row['spearman_P_Tmax_warm_intra']:+.3f} | "
          f"MAM rho={era5_ref_row['spearman_P_Tmax_mam']:+.3f} | "
          f"JJAS rho={era5_ref_row['spearman_P_Tmax_jjas']:+.3f}")

    era5_split_cal = era5_cal[era5_cal.index.year <= cal_s1]
    era5_split_cal_m = resample_monthly(era5_split_cal)
    era5_split_val = era5_cal[era5_cal.index.year >= val_s0]
    era5_split_val_m = resample_monthly(era5_split_val)
    era5_oos_ref_row = evaluate_skill('ERA5_OOS_Ref', 'obs_oos', era5_split_val, era5_split_val, era5_split_val_m, include_ks=True)
    era5_scal_ref_row = evaluate_skill('ERA5_CalSplit_Ref', 'obs_cal_split', era5_split_cal, era5_split_cal, era5_split_cal_m)

    val_rows, split_rows, trend_rows = [era5_ref_row, era5_scal_ref_row], [era5_oos_ref_row], []

    for gcm in cfg['cmip6']['candidate_models']:
        raw_hist = load_gcm_sheet(gcm, 'historical', ROOT / cfg['paths']['cmip6_dir'])
        raw_cal = raw_hist[(raw_hist.index.year >= y_start) & (raw_hist.index.year <= y_end)]
        val_rows.append(evaluate_skill(gcm, 'raw', raw_cal, era5_cal, era5_cal_m))

        # 1. Split-sample out-of-sample validation (1986-2000 cal -> 2001-2014 val)
        r_scal = raw_hist[(raw_hist.index.year >= cal_s0) & (raw_hist.index.year <= cal_s1)]
        r_sval = raw_hist[(raw_hist.index.year >= val_s0) & (raw_hist.index.year <= val_s1)]
        val_rows.append(evaluate_skill(gcm, 'raw_cal_split', r_scal, era5_split_cal, era5_split_cal_m))
        bc_sval = apply_mbcn_monthly(era5_split_cal, r_scal, r_sval)
        split_rows.append(evaluate_skill(gcm, 'raw_oos', r_sval, era5_split_val, era5_split_val_m, include_ks=True))
        split_rows.append(evaluate_skill(gcm, 'MBCn_oos', bc_sval, era5_split_val, era5_split_val_m, include_ks=True))

        # 2. Direct 1986-2014 baseline MBCn (eliminates 64-yr 1951-2014 slice artifact!)
        bc_hist = apply_mbcn_monthly(era5_cal, raw_cal, raw_cal)
        bc_hist.to_csv(bc_dir / f'{gcm}_historical_BC.csv', index_label='Date')
        val_rows.append(evaluate_skill(gcm, 'MBCn', bc_hist, era5_cal, era5_cal_m))

        raw_cal_ann = float(raw_cal['Precipitation'].resample('YS').sum().mean())
        bc_cal_ann = float(bc_hist['Precipitation'].resample('YS').sum().mean())
        bc_cal_tmax = float(bc_hist['Tmax'].mean())

        # 3. Sliding 30-year windowed MBCn for SSP2-4.5 and SSP5-8.5 (2015-2100)
        for scen in ['ssp245', 'ssp585']:
            target = load_gcm_sheet(gcm, scen, ROOT / cfg['paths']['cmip6_dir'])
            corrected = apply_mbcn_sliding_future(era5_cal, raw_cal, target)
            corrected.to_csv(bc_dir / f'{gcm}_{scen}_BC.csv', index_label='Date')

            c_ann = float(corrected['Precipitation'].resample('YS').sum().mean())
            r_ann = float(target['Precipitation'].resample('YS').sum().mean())
            r_p95_cal = float(raw_cal['Precipitation'].quantile(0.95))
            c_p95_cal = float(bc_hist['Precipitation'].quantile(0.95))
            r_p95_fut = float(target['Precipitation'].quantile(0.95))
            c_p95_fut = float(corrected['Precipitation'].quantile(0.95))
            trend_rows.append({
                'GCM': gcm,
                'Scenario': scen,
                'P_ratio_raw': r_ann / raw_cal_ann,
                'P_ratio_corrected': c_ann / bc_cal_ann,
                'P_ratio_diff': (c_ann / bc_cal_ann) - (r_ann / raw_cal_ann),
                'P95_ratio_raw': r_p95_fut / r_p95_cal if r_p95_cal > 0 else np.nan,
                'P95_ratio_corrected': c_p95_fut / c_p95_cal if c_p95_cal > 0 else np.nan,
                'dTmax_raw': float(target['Tmax'].mean() - raw_cal['Tmax'].mean()),
                'dTmax_corrected': float(corrected['Tmax'].mean() - bc_cal_tmax),
                'dTmax_P95_raw': float(target['Tmax'].quantile(0.95) - raw_cal['Tmax'].quantile(0.95)),
                'dTmax_P95_corrected': float(corrected['Tmax'].quantile(0.95) - bc_hist['Tmax'].quantile(0.95)),
                'dCDD_raw': calc_annual_max_cdd(target['Precipitation']) - calc_annual_max_cdd(raw_cal['Precipitation']),
                'dCDD_corrected': calc_annual_max_cdd(corrected['Precipitation']) - calc_annual_max_cdd(bc_hist['Precipitation']),
                'MAM_rho_hist_BC': calc_intraseasonal_spearman(bc_hist, 'Precipitation', 'Tmax', (3, 4, 5)),
                'MAM_rho_fut_BC': calc_intraseasonal_spearman(corrected, 'Precipitation', 'Tmax', (3, 4, 5)),
                'P_hist_BC_mm': bc_cal_ann,
                'P_fut_BC_mm': c_ann,
                'N_days': len(corrected),
            })

    pd.DataFrame(val_rows).to_csv(tab_dir / 'bias_correction_validation.csv', index=False)
    pd.DataFrame(split_rows).to_csv(tab_dir / 'mbcn_split_sample_validation.csv', index=False)
    pd.DataFrame(trend_rows).to_csv(tab_dir / 'bias_correction_trend_check.csv', index=False)

    # Paired cap sensitivity check on Top-5 GCMs (uncapped vs cap=3.0 evaluated on 1986-2000 internal split)
    cap_rows = []
    o1a = era5_split_cal[era5_split_cal.index.year <= 1993]
    o1b = era5_split_cal[era5_split_cal.index.year >= 1994]
    for cap_val, cap_lbl in [(None, 'Uncapped'), (3.0, 'Cap_3.0')]:
        for gcm in cfg['cmip6']['selected_top5']:
            rh = load_gcm_sheet(gcm, 'historical', ROOT / cfg['paths']['cmip6_dir'])
            rc = rh[(rh.index.year >= y_start) & (rh.index.year <= y_end)]
            h1 = rc[rc.index.year <= cal_s1]
            h2 = rc[rc.index.year >= val_s0]
            # Internal 1986-2000 split (no peeking at 2001-2014)
            bc_int = apply_mbcn_monthly(o1a, h1[h1.index.year <= 1993], h1[h1.index.year >= 1994], upper_cap=cap_val)
            # Held-out 2001-2014 evaluation
            bc_val = apply_mbcn_monthly(era5_split_cal, h1, h2, upper_cap=cap_val)
            bc_h_c = apply_mbcn_monthly(era5_cal, rc, rc, upper_cap=cap_val)
            raw_ann_h = float(rc['Precipitation'].resample('YS').sum().mean())
            bc_ann_h = float(bc_h_c['Precipitation'].resample('YS').sum().mean())
            for sc in ['ssp245', 'ssp585']:
                tf = load_gcm_sheet(gcm, sc, ROOT / cfg['paths']['cmip6_dir'])
                bc_f = apply_mbcn_sliding_future(era5_cal, rc, tf, upper_cap=cap_val)
                cap_rows.append({
                    'GCM': gcm, 'Cap_Mode': cap_lbl, 'Scenario': sc,
                    'Raw_P_Change_pct': (float(tf['Precipitation'].resample('YS').sum().mean()) / raw_ann_h - 1.0) * 100.0,
                    'BC_P_Change_pct': (float(bc_f['Precipitation'].resample('YS').sum().mean()) / bc_ann_h - 1.0) * 100.0,
                    'Cal94_00_Rx1day_mm': float(bc_int['Precipitation'].groupby(bc_int.index.year).max().mean()),
                    'OOS_KGE': float(calc_kge(bc_val['Precipitation'].resample('MS').sum(), era5_split_val_m['Precipitation'])),
                    'OOS_P95_mm': float(bc_val['Precipitation'].quantile(0.95)),
                    'OOS_Rx1day_mm': float(bc_val['Precipitation'].groupby(bc_val.index.year).max().mean()),
                    'OOS_MaxDay_mm': float(bc_val['Precipitation'].max()),
                    'OOS_CDD_days': calc_annual_max_cdd(bc_val['Precipitation']),
                })
    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(tab_dir / 'mbcn_cap_sensitivity.csv', index=False)
    print("Cap sensitivity summary (Top-5 mean):")
    print(df_cap.groupby(['Cap_Mode', 'Scenario'])[['Raw_P_Change_pct', 'BC_P_Change_pct', 'Cal94_00_Rx1day_mm', 'OOS_KGE', 'OOS_P95_mm', 'OOS_Rx1day_mm', 'OOS_MaxDay_mm', 'OOS_CDD_days']].mean().round(2).to_string())
    print("Completed sliding-window MBCn bias correction, cap sensitivity, and split-sample validation.")


if __name__ == '__main__':
    main()
