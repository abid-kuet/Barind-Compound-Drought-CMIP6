import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import netCDF4
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import yaml
REPO_ROOT = Path(__file__).resolve().parents[2]
with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)
ERA5_NC_DIR = REPO_ROOT / CFG["paths"]["era5_nc_dir"]
BMD_STATION_DIR = REPO_ROOT / CFG["paths"]["bmd_station_dir"]
OUT_ROOT = REPO_ROOT / CFG["paths"]["output_dir"]
TAB_DIR = OUT_ROOT / "tables"
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def calc_fao56_ra(doy, lat_deg):
    lat_rad = np.deg2rad(lat_deg)
    dec = 0.409 * np.sin((2.0 * np.pi * doy / 365.0) - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(dec), -1.0, 1.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    ra_mj = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat_rad) * np.sin(dec) + np.cos(lat_rad) * np.cos(dec) * np.sin(ws)
    )
    return ra_mj / 2.45


def calc_kge(sim, obs):
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    r = np.corrcoef(sim, obs)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)


def main():
    gp = pd.read_csv(REPO_ROOT / CFG["domain"]["grid_points_file"])
    bnd = pd.read_csv(REPO_ROOT / CFG["domain"]["boundary_file"])
    pts_26 = gp[['latitude', 'longitude']].values  # (26, 2)

    stations = {
        'Rajshahi': (24.37, 88.70),
        'Ishurdi': (24.13, 89.05),
        'Bogura': (24.85, 89.37),
    }
    st_names = list(stations.keys())
    pts_st = np.array([stations[s] for s in st_names])  # (3, 2)
    all_pts = np.vstack([pts_26, pts_st])  # (29, 2)

    # Accumulators for 26 grid cells across 1986-2014 (29 years)
    n_years = 29
    p_sum_26 = np.zeros(26)
    jjas_p_26 = np.zeros(26)
    mam_p_26 = np.zeros(26)
    pet_sum_26 = np.zeros(26)
    tmax_sum_26 = np.zeros(26)
    tmin_sum_26 = np.zeros(26)
    hot35_mam_26 = np.zeros(26)
    hot35_ann_26 = np.zeros(26)
    n_days_total = 0

    # Monthly time series at exact 3 station locations (bilinearly interpolated from ERA5)
    st_monthly_records = []
    # Unified 26-grid domain-average daily series (1986-2014) -> single ERA5 baseline for entire pipeline
    daily_domain_records = []

    for yr in range(1986, 2015):
        for mo in range(1, 13):
            nc_file = ERA5_NC_DIR / f"era5_{yr}_{mo:02d}.nc"
            if not nc_file.exists():
                continue
            with zipfile.ZipFile(nc_file) as z:
                with netCDF4.Dataset('inst.nc', memory=z.read('data_stream-oper_stepType-instant.nc')) as ds_i:
                    lats = np.asarray(ds_i.variables['latitude'][:], dtype=float)
                    lons = np.asarray(ds_i.variables['longitude'][:], dtype=float)
                    t2m = np.asarray(ds_i.variables['t2m'][:], dtype=float) - 273.15
                with netCDF4.Dataset('acc.nc', memory=z.read('data_stream-oper_stepType-accum.nc')) as ds_a:
                    tp = np.asarray(ds_a.variables['tp'][:], dtype=float) * 1000.0

            # Ensure lats ascending for RegularGridInterpolator
            if lats[0] > lats[-1]:
                lats = lats[::-1]
                t2m = t2m[:, ::-1, :]
                tp = tp[:, ::-1, :]

            n_days = t2m.shape[0] // 24
            t2m_d = t2m[:n_days * 24].reshape(n_days, 24, len(lats), len(lons))
            tp_d = tp[:n_days * 24].reshape(n_days, 24, len(lats), len(lons))

            tmax_g = t2m_d.max(axis=1)
            tmin_g = t2m_d.min(axis=1)
            tmean_g = t2m_d.mean(axis=1)
            p_g = np.clip(tp_d.sum(axis=1), 0.0, None)

            # Interpolate all days at once onto the 29 target coordinates (26 grids + 3 stations)
            # Vectorized interpolation via RegularGridInterpolator per day
            day_p = np.zeros((n_days, 29))
            day_tx = np.zeros((n_days, 29))
            day_tn = np.zeros((n_days, 29))
            day_tm = np.zeros((n_days, 29))

            for d in range(n_days):
                day_p[d] = RegularGridInterpolator((lats, lons), p_g[d])(all_pts)
                day_tx[d] = RegularGridInterpolator((lats, lons), tmax_g[d])(all_pts)
                day_tn[d] = RegularGridInterpolator((lats, lons), tmin_g[d])(all_pts)
                day_tm[d] = RegularGridInterpolator((lats, lons), tmean_g[d])(all_pts)

            # Update 26-grid summaries
            p26, tx26, tn26 = day_p[:, :26], day_tx[:, :26], day_tn[:, :26]
            tm26 = 0.5 * (tx26 + tn26)
            p_sum_26 += p26.sum(axis=0)
            if mo in (6, 7, 8, 9):
                jjas_p_26 += p26.sum(axis=0)
            if mo in (3, 4, 5):
                mam_p_26 += p26.sum(axis=0)
                hot35_mam_26 += (tx26 > 35.0).sum(axis=0)
            hot35_ann_26 += (tx26 > 35.0).sum(axis=0)
            tmax_sum_26 += tx26.sum(axis=0)
            tmin_sum_26 += tn26.sum(axis=0)

            # Daily Hargreaves PET for each of 26 grids
            start_doy = pd.Timestamp(yr, mo, 1).dayofyear
            doys = np.arange(start_doy, start_doy + n_days)[:, None]
            ra = calc_fao56_ra(doys, gp['latitude'].values[None, :])
            dtr26 = np.maximum(tx26 - tn26, 0.1)
            pet26 = np.maximum(0.0023 * ra * (tm26 + 17.8) * np.sqrt(dtr26), 0.0)
            pet_sum_26 += pet26.sum(axis=0)
            n_days_total += n_days

            # Record unified 26-grid daily domain averages (exact match to 26-grid spatial mean!)
            for d_i in range(n_days):
                daily_domain_records.append({
                    'date': pd.Timestamp(yr, mo, d_i + 1).strftime('%Y-%m-%d'),
                    'year': yr,
                    'month': mo,
                    'day': d_i + 1,
                    'PrecipData': float(p26[d_i].mean()),
                    'TMaxData': float(tx26[d_i].mean()),
                    'TMinData': float(tn26[d_i].mean()),
                })

            # Store monthly station-point ERA5 values
            rec = {'Date': pd.Timestamp(yr, mo, 1)}
            for j, st in enumerate(st_names):
                rec[f'{st}_ERA5_P'] = float(day_p[:, 26 + j].sum())
                rec[f'{st}_ERA5_Tmean'] = float(day_tm[:, 26 + j].mean())
            st_monthly_records.append(rec)

    # Build 26-grid spatial summary table
    sp_df = gp.copy()
    sp_df['Zone'] = np.where(sp_df['longitude'] <= 89.125, 'Western/Central Barind (n=17)', 'Eastern Floodplain (n=9)')
    sp_df['P_annual_mm'] = p_sum_26 / n_years
    sp_df['JJAS_P_mm'] = jjas_p_26 / n_years
    sp_df['MAM_P_mm'] = mam_p_26 / n_years
    sp_df['PET_annual_mm'] = pet_sum_26 / n_years
    sp_df['WaterBalance_mm'] = sp_df['P_annual_mm'] - sp_df['PET_annual_mm']
    sp_df['Tmax_mean_C'] = tmax_sum_26 / n_days_total
    sp_df['Tmin_mean_C'] = tmin_sum_26 / n_days_total
    sp_df['HotDays35_MAM_yr'] = hot35_mam_26 / n_years
    sp_df['HotDays35_Ann_yr'] = hot35_ann_26 / n_years
    sp_df.to_csv(TAB_DIR / 'spatial_26grid_climatology_1986_2014.csv', index=False)

    df_daily_26 = pd.DataFrame(daily_domain_records)
    df_daily_26.to_csv(TAB_DIR / 'era5_26grid_daily_1986_2014.csv', index=False)
    print(f"Saved unified 26-grid daily ERA5 baseline ({len(df_daily_26)} days): "
          f"Annual P = {df_daily_26.groupby('year')['PrecipData'].sum().mean():.2f} mm/yr | "
          f"Tmax = {df_daily_26['TMaxData'].mean():.3f} C | Tmin = {df_daily_26['TMinData'].mean():.3f} C")

    print("=== 26-GRID SPATIAL CONTRAST: WESTERN BARIND (n=17) vs EASTERN FLOODPLAIN (n=9) ===")
    zone_sum = sp_df.groupby('Zone')[['P_annual_mm', 'PET_annual_mm', 'WaterBalance_mm', 'Tmax_mean_C', 'HotDays35_MAM_yr', 'HotDays35_Ann_yr']].agg(['mean', 'min', 'max'])
    print(zone_sum.round(2).to_string())

    # Nearest-grid BMD Rainfall AND Temperature validation
    st_e5 = pd.DataFrame(st_monthly_records).set_index('Date').sort_index()
    obs_xlsx = pd.ExcelFile(REPO_ROOT / CFG["paths"]["bmd_stations"]).parse('Daily_Combined')
    obs_xlsx['Date'] = pd.to_datetime(obs_xlsx['Date'])
    obs_xlsx = obs_xlsx.set_index('Date').sort_index()

    st_csv_map = {'Rajshahi': 'Rajshahi.csv', 'Ishurdi': 'Ishurdi.csv', 'Bogura': 'Bogra.csv'}
    val_rows = []
    for st in st_names:
        # 1. Rainfall from Observed_3_Stations.xlsx (1986-2012)
        col_r = f'{st}_mm'
        obs_m_r = obs_xlsx[col_r].resample('MS').agg(lambda x: x.sum() if x.notna().sum() >= 25 else np.nan).dropna()
        common_r = obs_m_r.index.intersection(st_e5.index)
        o_r = obs_m_r.loc[common_r].values
        s_r = st_e5.loc[common_r, f'{st}_ERA5_P'].values
        r_p = float(np.corrcoef(s_r, o_r)[0, 1])
        kge_p = float(calc_kge(s_r, o_r))
        pbias_p = float((s_r.mean() - o_r.mean()) / o_r.mean() * 100.0)
        rmse_p = float(np.sqrt(np.mean((s_r - o_r) ** 2)))

        # 2. Temperature from Station CSV (1986-2014)
        csv_df = pd.read_csv(BMD_STATION_DIR / st_csv_map[st])
        csv_df['Date'] = pd.to_datetime(dict(year=csv_df['Year'], month=csv_df['Month'], day=csv_df['Day']), errors='coerce')
        csv_df = csv_df.dropna(subset=['Date']).set_index('Date').sort_index()
        csv_df = csv_df[(csv_df.index.year >= 1986) & (csv_df.index.year <= 2014)]
        obs_m_t = csv_df['Temperature'].resample('MS').agg(lambda x: x.mean() if x.notna().sum() >= 20 else np.nan).dropna()
        common_t = obs_m_t.index.intersection(st_e5.index)
        o_t = obs_m_t.loc[common_t].values
        s_t = st_e5.loc[common_t, f'{st}_ERA5_Tmean'].values
        r_t = float(np.corrcoef(s_t, o_t)[0, 1])
        kge_t = float(calc_kge(s_t, o_t))
        bias_t = float(s_t.mean() - o_t.mean())
        rmse_t = float(np.sqrt(np.mean((s_t - o_t) ** 2)))

        val_rows.append({
            'Station': st,
            'N_Months_Rain': len(common_r),
            'Obs_P_ann_mm': float(o_r.mean() * 12.0),
            'ERA5_Point_P_ann_mm': float(s_r.mean() * 12.0),
            'Rain_r': r_p, 'Rain_KGE': kge_p, 'Rain_PBIAS_pct': pbias_p, 'Rain_RMSE_mm': rmse_p,
            'N_Months_Temp': len(common_t),
            'Obs_Tmean_C': float(o_t.mean()),
            'ERA5_Point_Tmean_C': float(s_t.mean()),
            'Temp_r': r_t, 'Temp_KGE': kge_t, 'Temp_Bias_C': bias_t, 'Temp_RMSE_C': rmse_t,
        })

    df_stval = pd.DataFrame(val_rows)
    df_stval.to_csv(TAB_DIR / 'bmd_nearest_grid_rain_temp_validation.csv', index=False)
    print("\n=== NEAREST-GRID BMD RAINFALL & TEMPERATURE VALIDATION ===")
    print(df_stval.round(3).to_string(index=False))

    # Plot Fig 6: 26-Grid Spatial Heterogeneity across Rajshahi Division
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.0), dpi=300)

    def plot_grid_panel(ax, col, cmap, title, cbar_label, norm=None):
        # Plot grid cells as squares of 0.25 deg
        sc = ax.scatter(sp_df['longitude'], sp_df['latitude'], c=sp_df[col], cmap=cmap, norm=norm,
                        s=680, marker='s', edgecolors='#222222', linewidths=0.7, zorder=3)
        if 'longitude' in bnd.columns and 'latitude' in bnd.columns:
            ax.plot(bnd['longitude'], bnd['latitude'], color='#111111', lw=1.4, zorder=4)
        elif 'lon' in bnd.columns and 'lat' in bnd.columns:
            ax.plot(bnd['lon'], bnd['lat'], color='#111111', lw=1.4, zorder=4)
        # Mark BMD stations
        for st, (la, lo) in stations.items():
            ax.scatter(lo, la, marker='^', s=85, color='white', edgecolors='black', linewidths=1.2, zorder=6)
            ax.text(lo + 0.04, la - 0.02, st, fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='gray', alpha=0.85), zorder=7)
        # Dividing line at 89.25E (West Barind vs East Floodplain)
        ax.axvline(89.25, color='#333333', ls='--', lw=1.0, alpha=0.7, zorder=5)
        ax.text(88.10, 25.30, 'Barind Terrace\n(n=17)', fontsize=8, color='#333333', fontweight='bold')
        ax.text(89.29, 25.30, 'Floodplain\n(n=9)', fontsize=8, color='#333333', fontweight='bold')
        ax.set_xlim(87.95, 89.90)
        ax.set_ylim(23.75, 25.45)
        ax.set_xlabel('Longitude (°E)')
        ax.set_ylabel('Latitude (°N)')
        ax.set_title(title, fontweight='bold', pad=8)
        ax.grid(True, ls=':', alpha=0.4, zorder=1)
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(cbar_label, fontsize=9)

    plot_grid_panel(axes[0, 0], 'P_annual_mm', 'YlGnBu',
                    '(a) Annual Precipitation Gradient (1986-2014)', 'Annual P (mm yr$^{-1}$)')
    plot_grid_panel(axes[0, 1], 'HotDays35_MAM_yr', 'YlOrRd',
                    '(b) Pre-Monsoon Boro Heat Stress (Mar-May $T_{max} > 35^\\circ$C)', 'Hot Days (days yr$^{-1}$)')
    plot_grid_panel(axes[1, 0], 'WaterBalance_mm', 'BrBG',
                    '(c) Annual Climatic Water Balance ($P - \\mathrm{PET}$)', '$P - \\mathrm{PET}$ (mm yr$^{-1}$)')

    # Panel (d): Sub-Regional Barind vs Floodplain Bar Comparison
    ax4 = axes[1, 1]
    west = sp_df[sp_df['longitude'] <= 89.125]
    east = sp_df[sp_df['longitude'] >= 89.375]
    metrics_lbl = ['Annual P\n(×100 mm)', 'Water Bal.\n(×100 mm)', 'MAM Hot Days\n($T_{max}>35^\\circ$C)', 'Annual Hot Days\n($T_{max}>35^\\circ$C)']
    w_vals = [west['P_annual_mm'].mean()/100, west['WaterBalance_mm'].mean()/100, west['HotDays35_MAM_yr'].mean(), west['HotDays35_Ann_yr'].mean()]
    e_vals = [east['P_annual_mm'].mean()/100, east['WaterBalance_mm'].mean()/100, east['HotDays35_MAM_yr'].mean(), east['HotDays35_Ann_yr'].mean()]
    w_sd = [west['P_annual_mm'].std()/100, west['WaterBalance_mm'].std()/100, west['HotDays35_MAM_yr'].std(), west['HotDays35_Ann_yr'].std()]
    e_sd = [east['P_annual_mm'].std()/100, east['WaterBalance_mm'].std()/100, east['HotDays35_MAM_yr'].std(), east['HotDays35_Ann_yr'].std()]

    x = np.arange(len(metrics_lbl))
    w_bar = 0.36
    b1 = ax4.bar(x - w_bar/2, w_vals, w_bar, yerr=w_sd, capsize=4, color='#C0392B', alpha=0.88, edgecolor='black', label='Western/Central Barind (n=17)')
    b2 = ax4.bar(x + w_bar/2, e_vals, w_bar, yerr=e_sd, capsize=4, color='#2980B9', alpha=0.88, edgecolor='black', label='Eastern Floodplain (n=9)')
    for bars, sds in [(b1, w_sd), (b2, e_sd)]:
        for bar, sd_v in zip(bars, sds):
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, h + sd_v + 0.9, f'{h:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics_lbl, fontsize=8.5)
    ax4.set_ylabel('Magnitude (see x-axis units)')
    ax4.set_title('(d) Sub-Regional Contrast: Barind Core vs. Eastern Floodplain', fontweight='bold', pad=8)
    ax4.legend(loc='upper left', fontsize=8.5, frameon=True)
    ax4.grid(axis='y', ls=':', alpha=0.5)
    ax4.set_ylim(0, max(w_vals + e_vals) * 1.32)

    plt.tight_layout()
    out_fig = FIG_DIR / 'Fig6_spatial_heterogeneity.png'
    plt.savefig(out_fig, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved spatial figure: {out_fig}")


if __name__ == '__main__':
    main()
