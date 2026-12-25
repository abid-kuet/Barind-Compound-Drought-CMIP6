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
MAX_DELTA = 2.0
TAIL_MAX_DELTA = 1.35
N_ROTATIONS = 30
RNG_SEED = 42


def inv_ecdf(sorted_x, tau):
    n = len(sorted_x)
    pp = (np.arange(1, n + 1) - 0.5) / n
    return np.interp(tau, pp, sorted_x)


def nonexceedance_prob(x):
    return (rankdata(x, method='average') - 0.5) / len(x)


def qdm_precip(obs_h, mod_h, mod_p, thresh=WET_THRESH):
    o_wet = np.sort(obs_h[obs_h >= thresh])
    h_wet = np.sort(mod_h[mod_h >= thresh])
    if len(o_wet) < 5 or len(h_wet) < 5:
        return mod_p.copy()

    f_o = float((obs_h < thresh).mean())
    f_h = float((mod_h < thresh).mean())
    f_p = float((mod_p < thresh).mean())

    n = len(mod_p)
    wet = mod_p >= thresh
    n_wet_mod = int(wet.sum())

    f_target = float(np.clip(f_o * (f_p / f_h) if f_h > 0 else f_o, 0.0, 0.98))
    n_dry_target = int(round(f_target * n))
    n_wet_target = n - n_dry_target
    n_promote = max(0, n_wet_target - n_wet_mod)
    tau_lo = n_promote / n_wet_target if n_wet_target > 0 else 0.0

    out = np.zeros(n, dtype=float)
    if n_wet_mod > 0:
        tau_w = nonexceedance_prob(mod_p[wet])
        q_ow = inv_ecdf(o_wet, tau_lo + tau_w * (1.0 - tau_lo))
        q_hw = inv_ecdf(h_wet, tau_w)
        # Floor denominator at 1.0 mm and damp extreme upper-tail (>P95) ratios to Clausius-Clapeyron bounds
        denom = np.where(q_hw < 1.0, 1.0, q_hw)
        cap = np.where(tau_w > 0.95, TAIL_MAX_DELTA, MAX_DELTA)
        delta = np.clip(mod_p[wet] / denom, 0.0, cap)
        res = q_ow * delta
        light = (q_hw < 1.0) & (mod_p[wet] < 1.0)
        res[light] = np.clip(q_ow[light] + (mod_p[wet][light] - q_hw[light]), 0.0, None)
        out[wet] = np.clip(res, 0.0, None)

    if n_promote > 0:
        dry_idx = np.where(~wet)[0]
        n_promote = min(n_promote, len(dry_idx))
        order = dry_idx[np.argsort(-mod_p[dry_idx], kind='stable')][:n_promote]
        taus = (np.arange(1, n_promote + 1) - 0.5) / n_promote * tau_lo
        out[order] = inv_ecdf(o_wet, taus)[::-1]
    elif n_wet_target < n_wet_mod:
        n_drop = n_wet_mod - n_wet_target
        wet_idx = np.where(wet)[0]
        order = wet_idx[np.argsort(out[wet_idx], kind='stable')][:n_drop]
        out[order] = 0.0

    return out


def qdm_1d(obs_h, mod_h, mod_p, multiplicative=False):
    obs_h = np.asarray(obs_h, float)
    mod_h = np.asarray(mod_h, float)
    mod_p = np.asarray(mod_p, float)
    if len(obs_h) < 5 or len(mod_h) < 5 or len(mod_p) == 0:
        return mod_p.copy()
    if multiplicative:
        return qdm_precip(obs_h, mod_h, mod_p)

    tau = nonexceedance_prob(mod_p)
    q_oh = inv_ecdf(np.sort(obs_h), tau)
    q_mh = inv_ecdf(np.sort(mod_h), tau)
    return q_oh + (mod_p - q_mh)


def random_rotation_matrix(k, rng):
    mat = rng.standard_normal((k, k))
    q, r = np.linalg.qr(mat)
    return q * np.sign(np.diag(r))


def mbcn_core(obs, mod_h, mod_p, n_iter=N_ROTATIONS, seed=RNG_SEED):
    obs = np.asarray(obs, float)
    mod_h = np.asarray(mod_h, float)
    mod_p = np.asarray(mod_p, float)
    k = obs.shape[1]
    mult_flags = [IS_MULT[v] for v in VARS]

    qdm_h = np.column_stack([qdm_1d(obs[:, j], mod_h[:, j], mod_h[:, j], mult_flags[j]) for j in range(k)])
    qdm_p = np.column_stack([qdm_1d(obs[:, j], mod_h[:, j], mod_p[:, j], mult_flags[j]) for j in range(k)])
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


def apply_mbcn_monthly(obs_df, mod_h_df, mod_p_df):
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
        corr = mbcn_core(o, h, p, seed=RNG_SEED + m)
        chunks.append(pd.DataFrame(corr, index=p_idx, columns=VARS))

    out = pd.concat(chunks).sort_index()
    out['Precipitation'] = out['Precipitation'].clip(lower=0.0)
    return out


def apply_mbcn_sliding_future(obs_cal, mod_cal, mod_fut):
    """
    Cannon (2018) sliding ~30-year window MBCn for non-stationary multi-decade projections.
    Each target decade is corrected inside a ~29-30 year climatic window matching the
    1986-2014 baseline length (29 yrs), preventing century-long warming trends from
    redistributing wet ranks into cooler early decades and eliminating the 2014/2015 jump.
    """
    # (window_start, window_end, keep_start, keep_end)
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
        corr_sub = apply_mbcn_monthly(obs_cal, mod_cal, sub)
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
    print("Completed Sliding-Window MBCn bias correction, split-sample validation, and intra-seasonal coupling check!")


if __name__ == '__main__':
    main()
