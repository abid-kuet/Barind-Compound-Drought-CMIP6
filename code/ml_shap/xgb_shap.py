from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import shap
import yaml

ROOT = Path(__file__).resolve().parents[2]


def make_lagged_features(df, target_col='SPEI_6', lag_start=1, lag_end=6, include_autoreg=True, pers_lag=1):
    """
    Build strictly lagged feature matrix predicting target_col at month t using
    predictors from lag_start through lag_end months prior to t.
    - Operational 1-month-ahead SPEI-6: target_col='SPEI_6', lag_start=1, lag_end=6, pers_lag=1
      (note: months t-1..t-5 overlap with the 6-month SPEI-6 accumulation window at forecast origin t-1).
    - Zero-overlap 6-month-ahead SPEI-6: target_col='SPEI_6', lag_start=6, lag_end=11, pers_lag=6
      (zero months overlap with target SPEI-6 accumulation window t-5..t).
    - Zero-overlap 1-month-ahead SPEI-1: target_col='SPEI_1', lag_start=1, lag_end=6, pers_lag=1
      (zero months overlap with single-month target SPEI-1 at month t).
    """
    df = df.copy()
    df['DTR'] = df['Tmax'] - df['Tmin']
    met_cols = ['Precipitation', 'Tmax', 'Tmin', 'DTR', 'PET']

    feats = {}
    for col in met_cols:
        for lag in range(lag_start, lag_end + 1):
            feats[f'{col}_lag{lag}'] = df[col].shift(lag)

    if include_autoreg:
        for lag in range(lag_start, lag_end + 1):
            feats[f'{target_col}_lag{lag}'] = df[target_col].shift(lag)

    feats['sin_month'] = np.sin(2.0 * np.pi * df.index.month / 12.0)
    feats['cos_month'] = np.cos(2.0 * np.pi * df.index.month / 12.0)

    X = pd.DataFrame(feats, index=df.index)
    y = df[target_col]
    y_pers = df[target_col].shift(pers_lag)
    valid = X.notna().all(axis=1) & y.notna() & y_pers.notna()
    return X[valid], y[valid], y_pers[valid]


def aggregate_by_variable(imp_series):
    def base_name(col):
        if col in ('sin_month', 'cos_month'):
            return 'AnnualCycle'
        return col.rsplit('_lag', 1)[0]

    grp = imp_series.groupby(imp_series.index.map(base_name)).sum()
    return grp / grp.sum() if grp.sum() > 0 else grp


def run_purged_cv(X, y, y_pers, xgb_params, n_splits=5, purge_months=6, seed=42, compute_shap=True):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = list(tscv.split(X))

    y_true_all, y_xgb_all, y_ridge_all, y_rf_all, y_pers_all = [], [], [], [], []
    shap_blocks, ridge_coef_blocks, va_idx_blocks, fold_records = [], [], [], []

    for k, (tr, va) in enumerate(splits, start=1):
        # Strictly enforce purge buffer (never silently disabled)
        assert len(tr) > purge_months + 24, (
            f"Fold {k} training block too short ({len(tr)}) to enforce {purge_months}-month purge!"
        )
        tr_clean = tr[:-purge_months]
        X_tr, y_tr = X.iloc[tr_clean], y.iloc[tr_clean]
        X_va, truth = X.iloc[va], y.iloc[va].values
        pers = y_pers.iloc[va].values

        # 1. Regularized XGBoost
        model_xgb = xgb.XGBRegressor(**xgb_params)
        model_xgb.fit(X_tr, y_tr)
        pred_xgb = model_xgb.predict(X_va)

        # 2. Regularized Ridge Regression (standardized linear baseline)
        model_ridge = Pipeline([
            ('scaler', StandardScaler()),
            ('ridge', Ridge(alpha=25.0)),
        ])
        model_ridge.fit(X_tr, y_tr)
        pred_ridge = model_ridge.predict(X_va)
        ridge_coef_blocks.append(np.abs(model_ridge.named_steps['ridge'].coef_))

        # 3. Regularized Random Forest
        model_rf = RandomForestRegressor(
            n_estimators=150, max_depth=6, min_samples_leaf=8,
            random_state=seed, n_jobs=-1
        )
        model_rf.fit(X_tr, y_tr)
        pred_rf = model_rf.predict(X_va)

        y_true_all.append(truth)
        y_xgb_all.append(pred_xgb)
        y_ridge_all.append(pred_ridge)
        y_rf_all.append(pred_rf)
        y_pers_all.append(pers)

        fold_records.append({
            'Fold': k,
            'Train_Start': str(X.index[tr_clean[0]].date()),
            'Train_End': str(X.index[tr_clean[-1]].date()),
            'Val_Start': str(X.index[va[0]].date()),
            'Val_End': str(X.index[va[-1]].date()),
            'Purge_Gap_Months': int(purge_months),
            'N_Train': len(tr_clean),
            'N_Val': len(va),
            'R2_XGB': float(r2_score(truth, pred_xgb)),
            'R2_Ridge': float(r2_score(truth, pred_ridge)),
            'R2_RF': float(r2_score(truth, pred_rf)),
            'R2_Persistence': float(r2_score(truth, pers)),
            'MAE_XGB': float(mean_absolute_error(truth, pred_xgb)),
            'MAE_Ridge': float(mean_absolute_error(truth, pred_ridge)),
            'MAE_Persistence': float(mean_absolute_error(truth, pers)),
        })

        if compute_shap:
            explainer = shap.TreeExplainer(model_xgb)
            shap_blocks.append(np.asarray(explainer.shap_values(X_va)))
        va_idx_blocks.append(va)

    yt = np.concatenate(y_true_all)
    yp_xgb = np.concatenate(y_xgb_all)
    yp_ridge = np.concatenate(y_ridge_all)
    yp_rf = np.concatenate(y_rf_all)
    y_p = np.concatenate(y_pers_all)
    y_oos = y.iloc[np.concatenate(va_idx_blocks)]

    n_oos = len(y_oos)
    m_mod = y_oos.values <= -1.0
    m_sev = y_oos.values <= -1.5
    n_mod = int(m_mod.sum())
    n_sev = int(m_sev.sum())

    ridge_imp = pd.Series(np.mean(ridge_coef_blocks, axis=0), index=X.columns)

    imp_glob, imp_t10, imp_t15 = None, None, None
    if compute_shap:
        sv_all = np.vstack(shap_blocks)
        imp_glob = pd.Series(np.abs(sv_all).mean(axis=0), index=X.columns)
        imp_t10 = pd.Series(np.abs(sv_all[m_mod]).mean(axis=0), index=X.columns) if n_mod >= 5 else imp_glob
        imp_t15 = pd.Series(np.abs(sv_all[m_sev]).mean(axis=0), index=X.columns) if n_sev >= 5 else imp_t10

    tr_last, _ = splits[-1]
    tr_last_clean = tr_last[:-purge_months]
    m_last = xgb.XGBRegressor(**xgb_params)
    m_last.fit(X.iloc[tr_last_clean], y.iloc[tr_last_clean])
    r2_tr = float(r2_score(y.iloc[tr_last_clean], m_last.predict(X.iloc[tr_last_clean])))

    metrics = {
        'N_OOS_Total': n_oos,
        'N_Tail_le_m1p0': n_mod,
        'N_Tail_le_m1p5': n_sev,
        'R2_cv_pooled': float(r2_score(yt, yp_xgb)),
        'RMSE_cv_pooled': float(np.sqrt(mean_squared_error(yt, yp_xgb))),
        'MAE_cv_pooled': float(mean_absolute_error(yt, yp_xgb)),
        'R2_cv_mean': float(np.mean([f['R2_XGB'] for f in fold_records])),
        'R2_cv_std': float(np.std([f['R2_XGB'] for f in fold_records])),
        'R2_ridge_pooled': float(r2_score(yt, yp_ridge)),
        'MAE_ridge_pooled': float(mean_absolute_error(yt, yp_ridge)),
        'R2_rf_pooled': float(r2_score(yt, yp_rf)),
        'MAE_rf_pooled': float(mean_absolute_error(yt, yp_rf)),
        'R2_persistence_pooled': float(r2_score(yt, y_p)),
        'MAE_persistence_pooled': float(mean_absolute_error(yt, y_p)),
        'R2_train_lastfold': r2_tr,
    }
    return metrics, fold_records, imp_glob, imp_t10, imp_t15, ridge_imp


def main():
    cfg = yaml.safe_load(open(ROOT / 'config.yaml', encoding='utf-8'))
    y0, y1 = cfg['periods']['baseline']
    f0, f1 = cfg['periods']['future_full']
    top5 = cfg['cmip6']['selected_top5']
    lags = cfg['xgboost']['lags']
    n_folds = cfg['xgboost']['cv_folds']
    purge = cfg['xgboost']['purge_months']
    seed = cfg['xgboost']['seed']

    out_root = ROOT / cfg['paths']['output_dir']
    idx_dir = out_root / 'indices'
    tab_dir = out_root / 'tables'
    tab_dir.mkdir(parents=True, exist_ok=True)

    params = dict(
        **cfg['xgboost']['params'],
        random_state=seed,
        n_jobs=4,
        objective='reg:squarederror',
        verbosity=0,
    )

    perf_rows, shap_rows, ridge_attr_rows, fold_rows = [], [], [], []
    zero6_rows, zero1_rows = [], []

    for gcm in top5:
        for scen in ['historical', 'ssp245', 'ssp585']:
            df = pd.read_csv(idx_dir / f'{gcm}_{scen}_drought_indices.csv', parse_dates=['Date']).set_index('Date').sort_index()
            df = df[(df.index.year >= y0) & (df.index.year <= y1)] if scen == 'historical' else df[(df.index.year >= f0) & (df.index.year <= f1)]

            # 1. Operational 1-month-ahead SPEI-6 (Model A: Autoreg+Met; Model B: Met-Only)
            Xa, ya, ypa = make_lagged_features(df, 'SPEI_6', lag_start=1, lag_end=lags, include_autoreg=True, pers_lag=1)
            ma, folds_a, ga, t10a, t15a, ra = run_purged_cv(Xa, ya, ypa, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=True)

            Xb, yb, ypb = make_lagged_features(df, 'SPEI_6', lag_start=1, lag_end=lags, include_autoreg=False, pers_lag=1)
            mb, _, gb, t10b, t15b, rb = run_purged_cv(Xb, yb, ypb, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=True)

            if gcm == top5[0]:
                for fr in folds_a:
                    fold_rows.append({'Scenario': scen, **fr})

            perf_rows.append({
                'GCM': gcm, 'Scenario': scen, 'N_Samples': len(Xa),
                'N_OOS_Total': ma['N_OOS_Total'],
                'N_Tail_le_m1p0': ma['N_Tail_le_m1p0'],
                'N_Tail_le_m1p5': ma['N_Tail_le_m1p5'],
                'ModelA_XGB_R2_cv': ma['R2_cv_pooled'],
                'ModelA_XGB_RMSE_cv': ma['RMSE_cv_pooled'],
                'ModelA_XGB_MAE_cv': ma['MAE_cv_pooled'],
                'ModelA_XGB_R2_mean': ma['R2_cv_mean'],
                'ModelA_XGB_R2_std': ma['R2_cv_std'],
                'ModelA_XGB_Train_R2': ma['R2_train_lastfold'],
                'ModelA_Ridge_R2_cv': ma['R2_ridge_pooled'],
                'ModelA_Ridge_MAE_cv': ma['MAE_ridge_pooled'],
                'ModelA_RF_R2_cv': ma['R2_rf_pooled'],
                'ModelA_RF_MAE_cv': ma['MAE_rf_pooled'],
                'Persistence_R2': ma['R2_persistence_pooled'],
                'Persistence_MAE': ma['MAE_persistence_pooled'],
                'ModelB_XGB_R2_cv': mb['R2_cv_pooled'],
                'ModelB_XGB_MAE_cv': mb['MAE_cv_pooled'],
                'ModelB_XGB_Train_R2': mb['R2_train_lastfold'],
                'ModelB_Ridge_R2_cv': mb['R2_ridge_pooled'],
                'ModelB_Ridge_MAE_cv': mb['MAE_ridge_pooled'],
                'ModelB_RF_R2_cv': mb['R2_rf_pooled'],
                'ModelB_RF_MAE_cv': mb['MAE_rf_pooled'],
            })

            for tag, ig, it10, it15, ir in [
                ('ModelA_Autoreg', ga, t10a, t15a, ra),
                ('ModelB_MetOnly', gb, t10b, t15b, rb),
            ]:
                sg, st10, st15, sr = (
                    aggregate_by_variable(ig),
                    aggregate_by_variable(it10),
                    aggregate_by_variable(it15),
                    aggregate_by_variable(ir),
                )
                for v in sg.index:
                    shap_rows.append({
                        'GCM': gcm, 'Scenario': scen, 'Model_Config': tag,
                        'Variable': v,
                        'SHAP_Share_Global': float(sg[v]),
                        'SHAP_Share_Tail_le_m1p0': float(st10[v]),
                        'SHAP_Share_Tail_le_m1p5': float(st15[v]),
                    })
                    ridge_attr_rows.append({
                        'GCM': gcm, 'Scenario': scen, 'Model_Config': tag,
                        'Variable': v,
                        'Ridge_StdCoef_Share': float(sr[v]),
                    })

            # 2. Strict Zero-Overlap 6-Month-Ahead SPEI-6 Forecast (predictors t-6..t-11 -> target SPEI-6 at t)
            Xz6, yz6, ypz6 = make_lagged_features(df, 'SPEI_6', lag_start=6, lag_end=11, include_autoreg=False, pers_lag=6)
            mz6, _, _, _, _, _ = run_purged_cv(Xz6, yz6, ypz6, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=False)
            zero6_rows.append({
                'GCM': gcm, 'Scenario': scen, 'N_Samples': len(Xz6),
                'Ridge_R2_cv': mz6['R2_ridge_pooled'], 'Ridge_MAE_cv': mz6['MAE_ridge_pooled'],
                'XGB_R2_cv': mz6['R2_cv_pooled'], 'XGB_MAE_cv': mz6['MAE_cv_pooled'],
                'RF_R2_cv': mz6['R2_rf_pooled'], 'RF_MAE_cv': mz6['MAE_rf_pooled'],
                'Persistence6mo_R2': mz6['R2_persistence_pooled'], 'Persistence6mo_MAE': mz6['MAE_persistence_pooled'],
            })

            # 3. Strict Zero-Overlap 1-Month-Ahead SPEI-1 Forecast (predictors t-1..t-6 -> single-month SPEI-1 at t)
            Xz1, yz1, ypz1 = make_lagged_features(df, 'SPEI_1', lag_start=1, lag_end=lags, include_autoreg=False, pers_lag=1)
            mz1, _, _, _, _, _ = run_purged_cv(Xz1, yz1, ypz1, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=False)
            zero1_rows.append({
                'GCM': gcm, 'Scenario': scen, 'N_Samples': len(Xz1),
                'Ridge_R2_cv': mz1['R2_ridge_pooled'], 'Ridge_MAE_cv': mz1['MAE_ridge_pooled'],
                'XGB_R2_cv': mz1['R2_cv_pooled'], 'XGB_MAE_cv': mz1['MAE_cv_pooled'],
                'RF_R2_cv': mz1['R2_rf_pooled'], 'RF_MAE_cv': mz1['MAE_rf_pooled'],
                'Persistence1mo_R2': mz1['R2_persistence_pooled'], 'Persistence1mo_MAE': mz1['MAE_persistence_pooled'],
            })

    df_perf = pd.DataFrame(perf_rows)
    df_shap = pd.DataFrame(shap_rows)
    df_ridge = pd.DataFrame(ridge_attr_rows)
    df_z6 = pd.DataFrame(zero6_rows)
    df_z1 = pd.DataFrame(zero1_rows)

    df_perf.to_csv(tab_dir / 'ml_purged_cv_and_persistence.csv', index=False)
    df_shap.to_csv(tab_dir / 'ml_shap_global_vs_tail.csv', index=False)
    df_ridge.to_csv(tab_dir / 'ml_ridge_attribution_shares.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(tab_dir / 'ml_purged_fold_schedule.csv', index=False)
    df_z6.to_csv(tab_dir / 'ml_zero_overlap_6mo_forecast.csv', index=False)
    df_z1.to_csv(tab_dir / 'ml_zero_overlap_spei1_forecast.csv', index=False)

    # Multi-model ensemble benchmark summary
    bm = df_perf.groupby('Scenario')[[
        'N_OOS_Total', 'N_Tail_le_m1p0', 'N_Tail_le_m1p5',
        'Persistence_R2', 'ModelA_Ridge_R2_cv', 'ModelA_RF_R2_cv', 'ModelA_XGB_R2_cv', 'ModelA_XGB_Train_R2',
        'ModelB_Ridge_R2_cv', 'ModelB_RF_R2_cv', 'ModelB_XGB_R2_cv', 'ModelB_XGB_Train_R2'
    ]].mean().round(4)
    bm.to_csv(tab_dir / 'ml_multimodel_benchmark_summary.csv')
    print("=== 1. OPERATIONAL 1-MONTH-AHEAD SPEI-6 BENCHMARK (Top-5 Mean) ===")
    print(bm.to_string())

    print("\n=== 2. ZERO-OVERLAP 6-MONTH-AHEAD SPEI-6 (t-6..t-11 -> t) ===")
    print(df_z6.groupby('Scenario')[['Ridge_R2_cv', 'XGB_R2_cv', 'RF_R2_cv', 'Persistence6mo_R2', 'Ridge_MAE_cv', 'XGB_MAE_cv', 'RF_MAE_cv', 'Persistence6mo_MAE']].mean().round(3).to_string())

    print("\n=== 3. ZERO-OVERLAP 1-MONTH-AHEAD SPEI-1 (t-1..t-6 -> SPEI-1_t) ===")
    print(df_z1.groupby('Scenario')[['Ridge_R2_cv', 'XGB_R2_cv', 'RF_R2_cv', 'Persistence1mo_R2', 'Ridge_MAE_cv', 'XGB_MAE_cv', 'RF_MAE_cv', 'Persistence1mo_MAE']].mean().round(3).to_string())

    # Grouped collinearity summary (XGBoost TreeSHAP + Ridge Standardized Coef Comparison)
    thermal_set = {'Tmax', 'Tmin', 'DTR', 'PET'}
    for frame in (df_shap, df_ridge):
        frame['Predictor_Group'] = frame['Variable'].map(
            lambda v: 'Thermal_Evaporative_Group (Tmax+Tmin+DTR+PET)' if v in thermal_set
            else ('Moisture_Supply_Group (Precipitation)' if v == 'Precipitation'
                  else ('Autoregressive_Memory_Group (SPEI_6_lags)' if v == 'SPEI_6' else 'Annual_Cycle_Group'))
        )
    grp = df_shap.groupby(['Model_Config', 'Scenario', 'GCM', 'Predictor_Group'])[['SHAP_Share_Global', 'SHAP_Share_Tail_le_m1p5']].sum().reset_index()
    grp_ens = grp.groupby(['Model_Config', 'Scenario', 'Predictor_Group'])[['SHAP_Share_Global', 'SHAP_Share_Tail_le_m1p5']].agg(['mean', 'std']).reset_index()
    grp_ens.columns = ['Model_Config', 'Scenario', 'Predictor_Group', 'Global_Mean', 'Global_SD', 'Tail_Mean', 'Tail_SD']
    grp_ens.to_csv(tab_dir / 'ml_shap_grouped_collinearity.csv', index=False)

    print("\n=== 4. MODEL B PREDICTIVE ATTRIBUTION: XGBoost TreeSHAP vs. RIDGE STD-COEF (%) ===")
    xgb_g = df_shap[df_shap['Model_Config'] == 'ModelB_MetOnly'].groupby(['Scenario', 'Predictor_Group'])[['SHAP_Share_Global', 'SHAP_Share_Tail_le_m1p5']].sum() / 5.0 * 100.0
    rdg_g = df_ridge[df_ridge['Model_Config'] == 'ModelB_MetOnly'].groupby(['Scenario', 'Predictor_Group'])[['Ridge_StdCoef_Share']].sum() / 5.0 * 100.0
    print(xgb_g.join(rdg_g).round(2).to_string())
    run_era5_benchmark(cfg, params, idx_dir, tab_dir)

def run_era5_benchmark(cfg, params, idx_dir, tab_dir):
    import sys
    sys.path.insert(0, str(ROOT / 'code' / 'drought_indices'))
    import calc_indices as ci

    y0, y1 = cfg['periods']['baseline']
    lags = cfg['xgboost']['lags']
    n_folds = cfg['xgboost']['cv_folds']
    purge = cfg['xgboost']['purge_months']
    seed = cfg['xgboost']['seed']

    era5_m = pd.read_csv(idx_dir / 'ERA5_monthly_indices.csv', parse_dates=['date']).set_index('date').sort_index()
    era5_m = era5_m[(era5_m.index.year >= y0) & (era5_m.index.year <= y1)].copy()

    # (a) Standard ERA5 benchmark across all 4 tasks
    eXa, eya, eypa = make_lagged_features(era5_m, 'SPEI_6', 1, lags, True, 1)
    ema, _, _, _, _, _ = run_purged_cv(eXa, eya, eypa, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=False)
    eXb, eyb, eypb = make_lagged_features(era5_m, 'SPEI_6', 1, lags, False, 1)
    emb, _, _, _, _, _ = run_purged_cv(eXb, eyb, eypb, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=False)
    ez6X, ez6y, ez6p = make_lagged_features(era5_m, 'SPEI_6', 6, 11, False, 6)
    emz6, _, _, _, _, _ = run_purged_cv(ez6X, ez6y, ez6p, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=False)
    ez1X, ez1y, ez1p = make_lagged_features(era5_m, 'SPEI_1', 1, lags, False, 1)
    emz1, _, _, _, _, _ = run_purged_cv(ez1X, ez1y, ez1p, params, n_splits=n_folds, purge_months=purge, seed=seed, compute_shap=False)

    # (b) Strictly fold-internal SPEI-6 fitting check on ERA5 (eliminates 1986-2014 distribution refit leakage)
    tscv_e = TimeSeriesSplit(n_splits=n_folds)
    fi_true, fi_ridge, fi_xgb, fi_pers = [], [], [], []
    wb6_e = era5_m['WaterBalance'].rolling(6).sum()
    for tr_i, va_i in tscv_e.split(eXa):
        tr_c = tr_i[:-purge]
        tr_dates = eXa.index[tr_c]
        va_dates = eXa.index[va_i]
        tr_end_dt = tr_dates[-1]
        spei_fi = pd.Series(index=era5_m.index, dtype=float)
        for mo in range(1, 13):
            cal_v = wb6_e[(wb6_e.index <= tr_end_dt) & (wb6_e.index.month == mo)].dropna()
            par_m = ci.fit_month_dist(cal_v, 'fisk')
            if par_m is None:
                par_m = {'dist': 'norm', 'mu': float(cal_v.mean()), 'sd': float(max(cal_v.std(ddof=1), 1e-3))}
            mask_m = era5_m.index.month == mo
            spei_fi.loc[mask_m] = ci.eval_standardized_index(wb6_e[mask_m], par_m)
        df_fi = era5_m.copy()
        df_fi['SPEI_6'] = spei_fi
        Xfi, yfi, pfi = make_lagged_features(df_fi, 'SPEI_6', 1, lags, True, 1)
        tr_d = tr_dates.intersection(Xfi.index)
        va_d = va_dates.intersection(Xfi.index)
        mr_fi = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=25.0))]).fit(Xfi.loc[tr_d], yfi.loc[tr_d])
        mx_fi = xgb.XGBRegressor(**params).fit(Xfi.loc[tr_d], yfi.loc[tr_d])
        fi_true.append(yfi.loc[va_d].values)
        fi_ridge.append(mr_fi.predict(Xfi.loc[va_d]))
        fi_xgb.append(mx_fi.predict(Xfi.loc[va_d]))
        fi_pers.append(pfi.loc[va_d].values)

    fi_t, fi_r, fi_x, fi_p = np.concatenate(fi_true), np.concatenate(fi_ridge), np.concatenate(fi_xgb), np.concatenate(fi_pers)
    era5_rows = [
        {'Task': 'ERA5_ModelA_1mo', 'Ridge_R2': ema['R2_ridge_pooled'], 'Ridge_MAE': ema['MAE_ridge_pooled'],
         'XGB_R2': ema['R2_cv_pooled'], 'XGB_MAE': ema['MAE_cv_pooled'], 'RF_R2': ema['R2_rf_pooled'],
         'Persistence_R2': ema['R2_persistence_pooled'], 'Persistence_MAE': ema['MAE_persistence_pooled']},
        {'Task': 'ERA5_ModelA_1mo_FoldInternalSPEI', 'Ridge_R2': float(r2_score(fi_t, fi_r)), 'Ridge_MAE': float(mean_absolute_error(fi_t, fi_r)),
         'XGB_R2': float(r2_score(fi_t, fi_x)), 'XGB_MAE': float(mean_absolute_error(fi_t, fi_x)), 'RF_R2': np.nan,
         'Persistence_R2': float(r2_score(fi_t, fi_p)), 'Persistence_MAE': float(mean_absolute_error(fi_t, fi_p))},
        {'Task': 'ERA5_ModelB_1mo', 'Ridge_R2': emb['R2_ridge_pooled'], 'Ridge_MAE': emb['MAE_ridge_pooled'],
         'XGB_R2': emb['R2_cv_pooled'], 'XGB_MAE': emb['MAE_cv_pooled'], 'RF_R2': emb['R2_rf_pooled'],
         'Persistence_R2': emb['R2_persistence_pooled'], 'Persistence_MAE': emb['MAE_persistence_pooled']},
        {'Task': 'ERA5_ZeroOverlap_6mo_SPEI6', 'Ridge_R2': emz6['R2_ridge_pooled'], 'Ridge_MAE': emz6['MAE_ridge_pooled'],
         'XGB_R2': emz6['R2_cv_pooled'], 'XGB_MAE': emz6['MAE_cv_pooled'], 'RF_R2': emz6['R2_rf_pooled'],
         'Persistence_R2': emz6['R2_persistence_pooled'], 'Persistence_MAE': emz6['MAE_persistence_pooled']},
        {'Task': 'ERA5_ZeroOverlap_1mo_SPEI1', 'Ridge_R2': emz1['R2_ridge_pooled'], 'Ridge_MAE': emz1['MAE_ridge_pooled'],
         'XGB_R2': emz1['R2_cv_pooled'], 'XGB_MAE': emz1['MAE_cv_pooled'], 'RF_R2': emz1['R2_rf_pooled'],
         'Persistence_R2': emz1['R2_persistence_pooled'], 'Persistence_MAE': emz1['MAE_persistence_pooled']},
    ]
    df_e5ml = pd.DataFrame(era5_rows)
    df_e5ml.to_csv(tab_dir / 'ml_era5_reanalysis_benchmark.csv', index=False)
    print("\n=== 5. DIRECT ERA5 REANALYSIS BENCHMARK (+ FOLD-INTERNAL SPEI-6 CHECK) ===")
    print(df_e5ml.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
