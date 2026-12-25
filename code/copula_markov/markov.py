from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def classify_state(val, thresholds):
    if val >= thresholds[0]:
        return 0
    if val >= thresholds[1]:
        return 1
    if val >= thresholds[2]:
        return 2
    return 3


def transition_matrix_from_states(states_arr, k):
    s0 = states_arr[:-1]
    s1 = states_arr[1:]
    counts = np.bincount(s0 * k + s1, minlength=k ** 2).reshape(k, k)
    row_totals = counts.sum(axis=1)
    probs = np.divide(
        counts.astype(float),
        row_totals[:, np.newaxis],
        out=np.zeros_like(counts, dtype=float),
        where=row_totals[:, np.newaxis] > 0,
    )
    return counts, probs


def estimate_chain_block_bootstrap(spei_series, thresholds, state_names, block_len=12, n_boot=1000, conf=0.95, rng=None):
    """
    First-order Markov transition matrix with circular moving-block bootstrap on the
    monthly SPEI sequence (preserving serial dependence across multi-month drought episodes).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    states = spei_series.apply(lambda x: classify_state(x, thresholds)).astype(int).values
    k = len(state_names)
    n = len(states)

    counts, probs = transition_matrix_from_states(states, k)
    counts_df = pd.DataFrame(counts, index=state_names, columns=state_names)
    probs_df = pd.DataFrame(probs, index=state_names, columns=state_names)

    # Circular moving-block bootstrap of the state sequence
    n_blocks = int(np.ceil(n / block_len))
    ext = np.concatenate([states, states[:block_len - 1]])
    boot_arr = np.zeros((n_boot, k, k))
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        samp = np.concatenate([ext[s:s + block_len] for s in starts])[:n]
        _, bp = transition_matrix_from_states(samp, k)
        boot_arr[b] = bp

    alpha = 0.5 * (1.0 - conf)
    ci_lo = pd.DataFrame(np.percentile(boot_arr, alpha * 100.0, axis=0), index=state_names, columns=state_names)
    ci_hi = pd.DataFrame(np.percentile(boot_arr, (1.0 - alpha) * 100.0, axis=0), index=state_names, columns=state_names)
    return counts_df, probs_df, ci_lo, ci_hi, int(counts.sum())


def main():
    cfg = yaml.safe_load(open(ROOT / 'config.yaml', encoding='utf-8'))
    seed = cfg['xgboost']['seed']
    rng = np.random.default_rng(seed)
    out_root = ROOT / cfg['paths']['output_dir']
    idx_dir = out_root / 'indices'
    tab_dir = out_root / 'tables'
    tab_dir.mkdir(parents=True, exist_ok=True)

    top5 = cfg['cmip6']['selected_top5']
    wmo_t = cfg['markov']['wmo_thresholds']
    usdm_t = cfg['markov']['usdm_thresholds']
    labels = cfg['markov']['state_names']
    n_boot = cfg['markov']['n_boot']
    conf = cfg['markov']['conf_level']
    block_len = cfg['copula'].get('block_bootstrap_len', 12)

    trans_rows, sum_rows, usdm_rows, sens_rows = [], [], [], []

    for gcm in top5:
        for scen in ['historical', 'ssp245', 'ssp585']:
            f = idx_dir / f'{gcm}_{scen}_drought_indices.csv'
            if not f.exists():
                continue
            df = pd.read_csv(f, parse_dates=['Date']).set_index('Date')
            spei = df['SPEI_6'].dropna()

            cnt, pr, clo, chi, n_tr = estimate_chain_block_bootstrap(
                spei, wmo_t, labels, block_len=block_len, n_boot=n_boot, conf=conf, rng=rng
            )
            for i, fs in enumerate(labels):
                for j, ts in enumerate(labels):
                    trans_rows.append({
                        'GCM': gcm, 'Scenario': scen,
                        'From_State': fs, 'To_State': ts,
                        'Count': int(cnt.iloc[i, j]),
                        'Probability': float(pr.iloc[i, j]),
                        'CI_Lower': float(clo.iloc[i, j]),
                        'CI_Upper': float(chi.iloc[i, j]),
                        'Bootstrap_Block_mo': block_len,
                    })

            sum_rows.append({
                'GCM': gcm, 'Scenario': scen, 'N_Transitions': n_tr,
                'Normal_to_Severe': float(pr.loc['Normal', 'Severe']),
                'Normal_to_Severe_CI_Lower': float(clo.loc['Normal', 'Severe']),
                'Normal_to_Severe_CI_Upper': float(chi.loc['Normal', 'Severe']),
                'Normal_to_ModOrSev': float(pr.loc['Normal', 'Moderate'] + pr.loc['Normal', 'Severe']),
                'Severe_to_Severe': float(pr.loc['Severe', 'Severe']),
                'Severe_to_Severe_CI_Lower': float(clo.loc['Severe', 'Severe']),
                'Severe_to_Severe_CI_Upper': float(chi.loc['Severe', 'Severe']),
                'Severe_to_Normal': float(pr.loc['Severe', 'Normal']),
                'Severe_to_Normal_CI_Lower': float(clo.loc['Severe', 'Normal']),
                'Severe_to_Normal_CI_Upper': float(chi.loc['Severe', 'Normal']),
                'N_Severe_Origin': int(cnt.loc['Severe'].sum()),
                'N_Normal_Origin': int(cnt.loc['Normal'].sum()),
            })

            # Block-length sensitivity (L = 6, 12, 18 months)
            for bl in [6, 12, 18]:
                _, _, b_lo, b_hi, _ = estimate_chain_block_bootstrap(
                    spei, wmo_t, labels, block_len=bl, n_boot=500, conf=conf, rng=rng
                )
                sens_rows.append({
                    'GCM': gcm, 'Scenario': scen, 'Block_Length_mo': bl,
                    'Normal_to_Severe_CI_Width': float(b_hi.loc['Normal', 'Severe'] - b_lo.loc['Normal', 'Severe']),
                    'Severe_to_Severe_CI_Width': float(b_hi.loc['Severe', 'Severe'] - b_lo.loc['Severe', 'Severe']),
                    'Normal_to_Severe_CI_Lo': float(b_lo.loc['Normal', 'Severe']),
                    'Normal_to_Severe_CI_Hi': float(b_hi.loc['Normal', 'Severe']),
                    'Severe_to_Severe_CI_Lo': float(b_lo.loc['Severe', 'Severe']),
                    'Severe_to_Severe_CI_Hi': float(b_hi.loc['Severe', 'Severe']),
                })

            _, pr_u, _, _, _ = estimate_chain_block_bootstrap(
                spei, usdm_t, labels, block_len=block_len, n_boot=200, conf=conf, rng=rng
            )
            usdm_rows.append({
                'GCM': gcm, 'Scenario': scen,
                'NonDrought_to_ModSev': float(pr_u.loc['Normal', 'Moderate'] + pr_u.loc['Normal', 'Severe']),
                'NonDrought_to_Severe': float(pr_u.loc['Normal', 'Severe']),
                'Mild_to_Severe': float(pr_u.loc['Mild', 'Severe']),
                'Moderate_to_Severe': float(pr_u.loc['Moderate', 'Severe']),
                'Severe_to_Severe': float(pr_u.loc['Severe', 'Severe']),
            })

    df_tr = pd.DataFrame(trans_rows)
    df_sum = pd.DataFrame(sum_rows)
    df_sens = pd.DataFrame(sens_rows)
    df_tr.to_csv(tab_dir / 'markov_transitions.csv', index=False)
    df_sum.to_csv(tab_dir / 'markov_summary.csv', index=False)
    df_sens.to_csv(tab_dir / 'markov_block_sensitivity.csv', index=False)
    pd.DataFrame(usdm_rows).to_csv(tab_dir / 'markov_usdm_sensitivity.csv', index=False)

    print("=== MARKOV ENSEMBLE SUMMARY (12-mo Circular Moving-Block Bootstrap 95% CIs) ===")
    print(df_sum.groupby('Scenario')[[
        'Normal_to_Severe', 'Normal_to_Severe_CI_Lower', 'Normal_to_Severe_CI_Upper',
        'Severe_to_Severe', 'Severe_to_Severe_CI_Lower', 'Severe_to_Severe_CI_Upper',
        'Severe_to_Normal'
    ]].mean().round(4).to_string())
    print("\n=== MARKOV BLOCK-LENGTH SENSITIVITY (Mean CI Width across Top-5) ===")
    print(df_sens.groupby(['Scenario', 'Block_Length_mo'])[['Normal_to_Severe_CI_Width', 'Severe_to_Severe_CI_Width']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
