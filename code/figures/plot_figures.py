from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

REPO_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.5,
    "axes.titlesize": 12.2,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})

SCEN_COLOR = {"historical": "#4a4a4a", "ssp245": "#1f77b4", "ssp585": "#d62728"}
SCEN_LABEL = {
    "historical": "Historical (1986-2014)",
    "ssp245": "SSP2-4.5 (2015-2100)",
    "ssp585": "SSP5-8.5 (2015-2100)",
}


def build_figure_1(idx_dir, fig_dir):
    """Preserve crisp satellite map panels (a)-(b) and redraw panel (c) from unified 26-grid ERA5."""
    src = fig_dir / "Fig1_study_area.png"
    dst = fig_dir / "Fig1_study_area.png"
    if not src.exists():
        print("Skipping Fig1 redraw (base Fig1_study_area.png not found).")
        return
    e5 = pd.read_csv(idx_dir / "ERA5_monthly_indices.csv", parse_dates=["date"]).set_index("date")
    e5 = e5[(e5.index.year >= 1986) & (e5.index.year <= 2014)]
    clim = e5.groupby(e5.index.month)[["Precipitation", "PET", "WaterBalance"]].mean()
    ann_p = float(e5["Precipitation"].groupby(e5.index.year).sum().mean())
    ann_pet = float(e5["PET"].groupby(e5.index.year).sum().mean())

    img = mpimg.imread(src)
    left_ab = img[:, :3560, :]

    fig, (ax_ab, ax_c) = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.8, 1.0]})
    ax_ab.imshow(left_ab)
    ax_ab.axis("off")

    months = np.arange(1, 13)
    ax_c.bar(months, clim["Precipitation"], width=0.68, color="#3182bd", alpha=0.85, edgecolor="k", lw=0.4, label="Precipitation (P)")
    ax_c.plot(months, clim["PET"], "o-", color="#d62728", lw=2.2, ms=6.0, label="Hargreaves-Samani PET")
    ax_c.plot(months, clim["WaterBalance"], "s--", color="#2ca02c", lw=1.9, ms=5.2, label="Water Balance (P - PET)")
    ax_c.axhline(0, color="k", lw=0.8)
    ax_c.set_xticks(months)
    ax_c.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax_c.set_xlabel("Month")
    ax_c.set_ylabel("Monthly Depth (mm mo$^{-1}$)")
    ax_c.set_title(
        f"(c) Unified 26-Grid ERA5 Climatology\nP = {ann_p:,.0f} mm yr$^{{-1}}$, PET = {ann_pet:,.0f} mm yr$^{{-1}}$",
        fontweight="bold", fontsize=11.5
    )
    ax_c.legend(loc="upper right", fontsize=9.5, framealpha=0.92)
    fig.savefig(dst, dpi=300)
    plt.close(fig)


def plot_figure_3(cfg, tab_dir, fig_dir):
    val = pd.read_csv(tab_dir / "bias_correction_validation.csv")
    spl = pd.read_csv(tab_dir / "mbcn_split_sample_validation.csv")
    rk = pd.read_csv(tab_dir / "gcm_topsis_ranking_complete.csv")
    top5 = set(cfg["cmip6"]["selected_top5"])
    obs_mam = float(val[val["Stage"] == "obs"]["spearman_P_Tmax_mam"].iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4))
    a1, a2, a3, a4 = axes.ravel()

    raw = val[val["Stage"] == "raw"].set_index("GCM")
    bc = val[val["Stage"] == "MBCn"].set_index("GCM")
    oos = spl[spl["Stage"] == "MBCn_oos"].set_index("GCM")
    models = rk["Model"].tolist()[::-1]
    y = np.arange(len(models))
    h = 0.27
    a1.barh(y - h, [raw.loc[m, "Precipitation_KGE_monthly"] for m in models], h, color="#bdbdbd", edgecolor="k", lw=0.4, label="Raw GCM (1986-2014)")
    a1.barh(y, [bc.loc[m, "Precipitation_KGE_monthly"] for m in models], h, color="#1f77b4", edgecolor="k", lw=0.4, label="Calibrated MBCn (1986-2014)")
    a1.barh(y + h, [oos.loc[m, "Precipitation_KGE_monthly"] for m in models], h, color="#2ca02c", edgecolor="k", lw=0.4, label="Held-Out ERA5 OOS (2001-2014)")
    a1.set_yticks(y)
    a1.set_yticklabels(models, fontsize=10.2)
    a1.set_xlabel("Monthly Precipitation KGE")
    a1.set_title("(a) Monthly Precipitation KGE (Raw vs. MBCn)", fontweight="bold")
    a1.legend(loc="lower right", fontsize=9.0, framealpha=0.92)
    a1.set_xlim(0, 0.98)

    raw_m = [raw.loc[m, "spearman_P_Tmax_mam"] for m in models]
    bc_m = [bc.loc[m, "spearman_P_Tmax_mam"] for m in models]
    oos_m = [oos.loc[m, "spearman_P_Tmax_mam"] for m in models]
    a2.barh(y - h, raw_m, h, color="#d95f02", alpha=0.85, edgecolor="k", lw=0.4, label="Raw GCM (Mar-May)")
    a2.barh(y, bc_m, h, color="#2b8cbe", edgecolor="k", lw=0.4, label="Calibrated MBCn (Mar-May)")
    a2.barh(y + h, oos_m, h, color="#66c2a5", edgecolor="k", lw=0.4, label="Held-Out ERA5 OOS (2001-2014)")
    a2.axvline(obs_mam, color="#d62728", ls="--", lw=1.8, label=f"ERA5 Reference ({obs_mam:.3f})")
    a2.axvline(0.0, color="k", lw=0.7)
    a2.set_yticks(y)
    a2.set_yticklabels(models, fontsize=10.2)
    a2.set_xlabel(r"Pre-Monsoon Daily Spearman $\rho_{\mathrm{MAM}}(P, T_{\max})$")
    a2.set_title("(b) Pre-Monsoon Coupling (MAM)", fontweight="bold")
    a2.legend(loc="lower left", fontsize=9.0, framealpha=0.92)
    a2.set_xlim(-0.68, 0.05)

    rk_plot = rk.iloc[::-1].reset_index(drop=True)
    y3 = np.arange(len(rk_plot))
    cols_c = ["#b30000" if m in top5 else "#969696" for m in rk_plot["Model"]]
    a3.barh(y3, rk_plot["TOPSIS_Entropy"], 0.62, color=cols_c, edgecolor="k", lw=0.45, label="Shannon Entropy")
    a3.scatter(rk_plot["TOPSIS_Equal"], y3, marker="D", s=40, color="#ffd92f", edgecolor="k", lw=0.65, zorder=5, label=r"Equal Weights ($\rho = 0.978$)")
    for yi, v in enumerate(rk_plot["TOPSIS_Entropy"]):
        a3.text(v + 0.015, yi, f"{v:.3f}", va="center", fontsize=9.6)
    a3.set_yticks(y3)
    a3.set_yticklabels(rk_plot["Model"], fontsize=10.2)
    a3.set_xlim(0, 1.06)
    a3.set_xlabel("Raw-GCM TOPSIS Closeness ($C_i$)")
    a3.set_title("(c) Pre-Correction Entropy-TOPSIS Ranking", fontweight="bold")
    a3.legend(loc="lower right", fontsize=9.2, framealpha=0.92)

    crit_cols = ["Raw_P_KGE", "Raw_P_Bias_abs", "Raw_Tmax_KGE", "Raw_Tmin_KGE", "Raw_Tmax_Bias_abs", "Raw_MAM_rho_err"]
    crit_lbls = ["Rain\nKGE+", "Rain\n|Bias|-", "Tmax\nKGE+", "Tmin\nKGE+", "Tmax\n|Bias|-", "MAM\n|Err|-"]
    impacts = ["+", "-", "+", "+", "-", "-"]
    mat_raw = rk_plot[crit_cols].values
    mat_norm = np.zeros_like(mat_raw, dtype=float)
    for j, sg in enumerate(impacts):
        c = mat_raw[:, j]
        mat_norm[:, j] = (c - c.min()) / (c.max() - c.min() + 1e-12)
        if sg == "-":
            mat_norm[:, j] = 1.0 - mat_norm[:, j]
    im = a4.imshow(mat_norm, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    a4.set_xticks(np.arange(len(crit_lbls)))
    a4.set_xticklabels(crit_lbls, fontsize=9.8)
    a4.set_yticks(y3)
    a4.set_yticklabels(rk_plot["Model"], fontsize=10.2)
    for r_i in range(mat_raw.shape[0]):
        for c_j in range(mat_raw.shape[1]):
            v = mat_raw[r_i, c_j]
            txt = f"{v:.1f}" if c_j == 1 else f"{v:.2f}"
            a4.text(c_j, r_i, txt, ha="center", va="center", fontsize=9.2, color="black")
    a4.set_title("(d) Raw-GCM Normalized Skill Matrix", fontweight="bold")
    cbar = fig.colorbar(im, ax=a4, shrink=0.82)
    cbar.set_label("Normalized Skill (1 = Best)", fontsize=10.5)

    fig.savefig(fig_dir / "Fig3_bias_correction_skill.png", dpi=300)
    plt.close(fig)


def plot_figure_4(cfg, tab_dir, idx_dir, fig_dir):
    top5 = cfg["cmip6"]["selected_top5"]
    comp_sum = pd.read_csv(tab_dir / "comprehensive_climate_drought_summary.csv")
    spei_means = comp_sum.groupby(["Scenario", "Window"])["SPEI6_le_m1p5"].mean()
    h_pct = spei_means.loc[("historical", "1986-2014")]

    fig = plt.figure(figsize=(12.6, 9.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05])
    ax_s1 = fig.add_subplot(gs[0, :])
    ax_s2 = fig.add_subplot(gs[1, :], sharey=ax_s1)
    ax_p1 = fig.add_subplot(gs[2, 0])
    ax_p2 = fig.add_subplot(gs[2, 1])

    ens = {}
    for sc in ["historical", "ssp245", "ssp585"]:
        ser = []
        for g in top5:
            d = pd.read_csv(idx_dir / f"{g}_{sc}_drought_indices.csv", parse_dates=["Date"]).set_index("Date")
            d = d[(d.index.year >= 1986) & (d.index.year <= 2014)] if sc == "historical" else d[(d.index.year >= 2015) & (d.index.year <= 2100)]
            ser.append(d["SPEI_6"].rename(g))
        ens[sc] = pd.concat(ser, axis=1)

    for ax, sc, panel_lbl in [(ax_s1, "ssp245", "(a)"), (ax_s2, "ssp585", "(b)")]:
        f_full = spei_means.loc[(sc, "2015-2100")]
        f_eoc = spei_means.loc[(sc, "2071-2100")]
        h = ens["historical"]
        for frame, colr, lbl in [
            (h, SCEN_COLOR["historical"], "Hist (1986-2014)"),
            (ens[sc], SCEN_COLOR[sc], SCEN_LABEL[sc]),
        ]:
            m = frame.mean(axis=1)
            ax.fill_between(frame.index, frame.min(axis=1), frame.max(axis=1), color=colr, alpha=0.22, linewidth=0, label=f"{lbl} Range")
            ax.plot(frame.index, m, color=colr, lw=1.05, label=f"{lbl} Mean")
        ax.axvline(pd.Timestamp("2015-01-01"), color="#333333", ls="-.", lw=1.2)
        ax.axvspan(pd.Timestamp("2071-01-01"), pd.Timestamp("2100-12-31"), color="#ffd92f", alpha=0.14, label="2071-2100")
        ax.axhline(-1.5, color="#d62728", ls="--", lw=1.1, label="Severe (-1.5)")
        ax.axhline(-2.0, color="#67000d", ls=":", lw=1.1, label="Extreme (-2.0)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(
            f"{panel_lbl} SPEI-6 Trajectories: Hist ({h_pct:.2f}% <= -1.5) vs. {SCEN_LABEL[sc]} "
            f"(Full: {f_full:.2f}%; 2071-2100: {f_eoc:.2f}%)",
            fontweight="bold", fontsize=11.4,
        )
        ax.set_ylabel("SPEI-6")
        ax.set_ylim(-3.8, 3.2)
        ax.legend(loc="lower left", ncol=4, fontsize=8.8, framealpha=0.92)
    ax_s2.set_xlabel("Year")

    ps = pd.read_csv(tab_dir / "pet_sensitivity_monthly.csv", index_col=0, parse_dates=True)
    ps = ps[(ps.index.year >= 1986) & (ps.index.year <= 2014)]
    d_pet = ps["PET_Hargreaves_minus_Thornthwaite"]
    clim_pet = d_pet.groupby(d_pet.index.month).agg(["mean", "std"])
    months = np.arange(1, 13)
    cols_p = ["#d62728" if v > 0 else "#1f77b4" for v in clim_pet["mean"]]
    ax_p1.bar(months, clim_pet["mean"], yerr=clim_pet["std"], color=cols_p, edgecolor="k", lw=0.45, capsize=2.8)
    ann_m = float(d_pet.mean())
    ndjfm_m = float(clim_pet.loc[[11, 12, 1, 2, 3], "mean"].mean())
    mar_m = float(clim_pet.loc[3, "mean"])
    mam_m = float(clim_pet.loc[[3, 4, 5], "mean"].mean())
    ax_p1.axhline(ann_m, color="k", ls="--", lw=1.1, label=f"Annual = {ann_m:+.2f} mm/mo")
    ax_p1.axhline(ndjfm_m, color="#d62728", ls="-.", lw=1.2, label=f"Nov-Mar = {ndjfm_m:+.2f} (Mar {mar_m:+.1f})")
    ax_p1.axhline(mam_m, color="#e6550d", ls=":", lw=1.3, label=f"Mar-May = {mam_m:+.2f} mm/mo")
    ax_p1.axhline(0, color="k", lw=0.6)
    ax_p1.set_xticks(months)
    ax_p1.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax_p1.set_ylabel(r"$\mathrm{PET}_{\mathrm{HS}} - \mathrm{PET}_{\mathrm{Th}}$ (mm mo$^{-1}$)")
    ax_p1.set_xlabel("Month")
    ax_p1.set_title("(c) Monthly PET Sensitivity (HS - Th)", fontweight="bold", fontsize=11.4)
    ax_p1.legend(fontsize=8.8, loc="lower left", framealpha=0.92)

    ens_w = comp_sum.groupby(["Scenario", "Window"])[["HotDays35_MAM_yr", "HotDays35_Ann_yr"]].mean()
    ens_w_sd = comp_sum.groupby(["Scenario", "Window"])[["HotDays35_MAM_yr", "HotDays35_Ann_yr"]].std()
    win_order = [
        ("historical", "1986-2014", "Hist\n86-14"),
        ("ssp245", "2015-2100", "SSP2\n15-00"),
        ("ssp245", "2071-2100", "SSP2\n71-00"),
        ("ssp585", "2015-2100", "SSP5\n15-00"),
        ("ssp585", "2071-2100", "SSP5\n71-00"),
    ]
    x_w = np.arange(len(win_order))
    mam_vals = [ens_w.loc[(s, w), "HotDays35_MAM_yr"] for s, w, _ in win_order]
    mam_sds = [ens_w_sd.loc[(s, w), "HotDays35_MAM_yr"] for s, w, _ in win_order]
    ann_vals = [ens_w.loc[(s, w), "HotDays35_Ann_yr"] for s, w, _ in win_order]
    ann_sds = [ens_w_sd.loc[(s, w), "HotDays35_Ann_yr"] for s, w, _ in win_order]

    ax_p2.bar(x_w - 0.18, mam_vals, 0.35, yerr=mam_sds, capsize=2.8, color="#fc8d59", edgecolor="k", lw=0.45, label="Pre-Monsoon (Mar-May)")
    ax_p2.bar(x_w + 0.18, ann_vals, 0.35, yerr=ann_sds, capsize=2.8, color="#b30000", edgecolor="k", lw=0.45, label=r"Annual ($T_{\max} > 35\,^\circ$C)")
    ax_p2.set_xticks(x_w)
    ax_p2.set_xticklabels([lbl for _, _, lbl in win_order], fontsize=10.0)
    ax_p2.set_ylabel(r"Days yr$^{-1}$ ($T_{\max} > 35\,^\circ$C)")
    ax_p2.set_title(r"(d) Heat Exposure ($T_{\max} > 35\,^\circ$C)", fontweight="bold", fontsize=11.4)
    ax_p2.legend(fontsize=9.2, loc="upper left")

    fig.savefig(fig_dir / "Fig4_spei6_timeseries.png", dpi=300)
    plt.close(fig)


def plot_figure_5(cfg, tab_dir, fig_dir):
    cop = pd.read_csv(tab_dir / "copula_enhanced_diagnostics.csv")
    ens_c = pd.read_csv(tab_dir / "copula_gcm_ensemble_summary.csv").set_index("Scenario")
    dec = pd.read_csv(tab_dir / "copula_warming_vs_dependence_decomposition.csv")
    mk_tr = pd.read_csv(tab_dir / "markov_transitions.csv")
    top5 = cfg["cmip6"]["selected_top5"]
    short_lbl = {
        "EC-Earth3-Veg": "EC-E3-Veg",
        "MPI-ESM1-2-LR": "MPI-LR",
        "EC-Earth3": "EC-Earth3",
        "BCC-CSM2-MR": "BCC-MR",
        "NorESM2-MM": "NorESM2",
    }
    t90 = float(cop["Tmax_P90_Threshold_C"].iloc[0])
    order = top5 + ["5-GCM Median", "Pooled"]
    order_disp = [short_lbl.get(m, m) for m in order]

    # 2x2 layout gives large, publication-grade readable text at full page width!
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    a1, a2, a3, a4 = axes.ravel()
    w = 0.26

    # (a) Empirical & Parametric Return Periods
    for i, sc in enumerate(["historical", "ssp245", "ssp585"]):
        s_gcm = cop[(cop["Scenario"] == sc) & (cop["GCM"].isin(top5))].set_index("GCM").reindex(top5)
        s_pool = cop[(cop["Scenario"] == sc) & (cop["GCM"] == "ENSEMBLE")].iloc[0]
        e_row = ens_c.loc[sc]

        vals = list(s_gcm["RP_Fixed_yr"].values) + [e_row["RP_Fixed_Median_5GCM"], s_pool["RP_Fixed_yr"]]
        lo_arr = list(np.clip(s_gcm["RP_Fixed_yr"] - s_gcm["CI_Block_Lo"], 0, None).values) + [
            max(e_row["RP_Fixed_Median_5GCM"] - e_row["RP_Fixed_Q25_5GCM"], 0),
            max(s_pool["RP_Fixed_yr"] - s_pool["CI_Block_Lo"], 0),
        ]
        hi_arr = list(np.clip(s_gcm["CI_Block_Hi"] - s_gcm["RP_Fixed_yr"], 0, None).values) + [
            max(e_row["RP_Fixed_Q75_5GCM"] - e_row["RP_Fixed_Median_5GCM"], 0),
            max(s_pool["CI_Block_Hi"] - s_pool["RP_Fixed_yr"], 0),
        ]
        par_vals = list(s_gcm["RP_Parametric_Copula_yr"].values) + [e_row["RP_Param_Median_5GCM"], s_pool["RP_Parametric_Copula_yr"]]
        cm_vals = list(s_gcm["RP_CalMonth_yr"].values) + [e_row["RP_CalMonth_Median_5GCM"], s_pool["RP_CalMonth_yr"]]

        x = np.arange(len(order)) + (i - 1) * w
        a1.bar(x, vals, w, yerr=[lo_arr, hi_arr], capsize=2.4, color=SCEN_COLOR[sc], edgecolor="k", lw=0.45,
               label=f"{SCEN_LABEL[sc]}")
        a1.scatter(x, par_vals, marker="o", s=34, color="#00ffff", edgecolor="k", lw=0.6, zorder=6,
                   label="Parametric Copula Eq. (6)" if i == 0 else None)
        a1.scatter(x, cm_vals, marker="D", s=30, color="#ffd92f", edgecolor="k", lw=0.6, zorder=5,
                   label="Deseasonalized $P_{90,m}$" if i == 0 else None)

    a1.axvline(4.5, color="#444444", ls=":", lw=1.1)
    a1.set_xticks(np.arange(len(order)))
    a1.set_xticklabels(order_disp, rotation=22, ha="right", fontsize=9.8)
    a1.set_yscale("log")
    a1.set_ylim(1.0, 48.0)
    a1.set_ylabel("Compound Return Period (yr, Log)")
    a1.set_title(f"(a) Empirical & Parametric Return Periods ($P_{{90}}$={t90:.2f}$^\\circ$C)", fontweight="bold")
    a1.legend(fontsize=8.6, loc="upper left", ncol=2, framealpha=0.93)

    # (b) & (c): Per-GCM Absolute Sklar Decomposition (percentage points of monthly joint probability)
    for ax_s, sc, plbl, stitle in [
        (a2, "ssp245", "(b)", "Sklar Decomposition: SSP2-4.5 (Per-GCM $\\Delta P$)"),
        (a3, "ssp585", "(c)", "Sklar Decomposition: SSP5-8.5 (Per-GCM $\\Delta P$)"),
    ]:
        sub = dec[dec["Scenario"] == sc].set_index("GCM").reindex(top5)
        dm_vals = list(sub["dP_Marginals"].values * 100.0) + [float(sub["dP_Marginals"].mean() * 100.0)]
        dd_vals = list(sub["dP_Dependence"].values * 100.0) + [float(sub["dP_Dependence"].mean() * 100.0)]
        dt_vals = list(sub["dP_Total"].values * 100.0) + [float(sub["dP_Total"].mean() * 100.0)]
        xl = [short_lbl[m] for m in top5] + ["5-GCM\nMean"]
        xx = np.arange(len(xl))
        ax_s.bar(xx - 0.19, dm_vals, 0.36, color="#3182bd", edgecolor="k", lw=0.45, label=r"Marginal Shift ($\Delta P_{\mathrm{marg}}$)")
        ax_s.bar(xx + 0.19, dd_vals, 0.36, color="#e6550d", edgecolor="k", lw=0.45, label=r"Dependence Shift ($\Delta P_{\mathrm{dep}}$)")
        ax_s.scatter(xx, dt_vals, marker="D", s=44, color="#111111", zorder=6, label=r"Net Total ($\Delta P_{\mathrm{tot}}$)")
        ax_s.axhline(0.0, color="k", lw=0.85)
        ax_s.axvline(4.5, color="#444444", ls=":", lw=1.1)
        ax_s.set_xticks(xx)
        ax_s.set_xticklabels(xl, rotation=18, ha="right", fontsize=9.8)
        ax_s.set_ylabel(r"$\Delta P_{\mathrm{joint}}$ (pp mo$^{-1}$)")
        ax_s.set_title(f"{plbl} {stitle}", fontweight="bold")
        ax_s.legend(fontsize=8.8, loc="upper left", framealpha=0.92)

    # Sync y-limits of (b) and (c) for direct visual comparison
    ylo = min(a2.get_ylim()[0], a3.get_ylim()[0])
    yhi = max(a2.get_ylim()[1], a3.get_ylim()[1])
    a2.set_ylim(ylo, yhi * 1.12)
    a3.set_ylim(ylo, yhi * 1.12)

    # (d) Exploratory First-Order Markov Transitions
    mk_piv = mk_tr.pivot_table(index=["Scenario", "From_State"], columns="To_State", values="Probability", aggfunc="mean")
    mk_lo = mk_tr.pivot_table(index=["Scenario", "From_State"], columns="To_State", values="CI_Lower", aggfunc="mean")
    mk_hi = mk_tr.pivot_table(index=["Scenario", "From_State"], columns="To_State", values="CI_Upper", aggfunc="mean")
    trans_types = [
        ("Normal", "Severe", "Normal->Sev\n(x10)"),
        ("Normal", "ModSev", "Normal->M/S\n(x5)"),
        ("Moderate", "Severe", "Mod->Sev\n(Escal.)"),
        ("Severe", "Severe", "Sev->Sev\n(Persist.)"),
    ]
    x_t = np.arange(len(trans_types))
    for i, sc in enumerate(["historical", "ssp245", "ssp585"]):
        vals_t, lo_t, hi_t = [], [], []
        for fr, to, _ in trans_types:
            if to == "ModSev":
                sub_g = mk_tr[(mk_tr["Scenario"] == sc) & (mk_tr["From_State"] == "Normal") & (mk_tr["To_State"].isin(["Moderate", "Severe"]))].groupby("GCM")[["Probability", "CI_Lower", "CI_Upper"]].sum()
                m_v = sub_g["Probability"].mean() * 5.0
                vals_t.append(m_v)
                lo_t.append(max(m_v - sub_g["CI_Lower"].mean() * 5.0, 0))
                hi_t.append(max(sub_g["CI_Upper"].mean() * 5.0 - m_v, 0))
            elif fr == "Normal" and to == "Severe":
                m_v = mk_piv.loc[(sc, fr), to] * 10.0
                vals_t.append(m_v)
                lo_t.append(max(m_v - mk_lo.loc[(sc, fr), to] * 10.0, 0))
                hi_t.append(max(mk_hi.loc[(sc, fr), to] * 10.0 - m_v, 0))
            else:
                m_v = mk_piv.loc[(sc, fr), to]
                vals_t.append(m_v)
                lo_t.append(max(m_v - mk_lo.loc[(sc, fr), to], 0))
                hi_t.append(max(mk_hi.loc[(sc, fr), to] - m_v, 0))
        a4.bar(x_t + (i - 1) * w, vals_t, w, yerr=[lo_t, hi_t], capsize=2.6, color=SCEN_COLOR[sc], edgecolor="k", lw=0.45, label=SCEN_LABEL[sc])

    a4.set_xticks(x_t)
    a4.set_xticklabels([lbl for _, _, lbl in trans_types], fontsize=9.8)
    a4.set_ylabel("Transition Probability (Mean Block CI)")
    a4.set_title("(d) Exploratory Markov SPEI-6 Transitions", fontweight="bold")
    a4.legend(fontsize=9.0, loc="upper left", framealpha=0.92)

    fig.savefig(fig_dir / "Fig5_copula_return_periods.png", dpi=300)
    plt.close(fig)


def plot_figure_6(cfg, tab_dir, fig_dir):
    ml_p = pd.read_csv(tab_dir / "ml_purged_cv_and_persistence.csv")
    sh_p = pd.read_csv(tab_dir / "ml_shap_global_vs_tail.csv")
    rdg_p = pd.read_csv(tab_dir / "ml_ridge_attribution_shares.csv")
    z6 = pd.read_csv(tab_dir / "ml_zero_overlap_6mo_forecast.csv")
    z1 = pd.read_csv(tab_dir / "ml_zero_overlap_spei1_forecast.csv")
    e5 = pd.read_csv(tab_dir / "ml_era5_reanalysis_benchmark.csv").set_index("Task")

    # 2-row layout (top full-width benchmark, bottom 2 attribution panels) for large readable text!
    fig = plt.figure(figsize=(12.6, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
    a1 = fig.add_subplot(gs[0, :])
    a2 = fig.add_subplot(gs[1, 0])
    a3 = fig.add_subplot(gs[1, 1])

    w = 0.24
    x_labels = ["ERA5\nMod-A", "Hist\nMod-A", "SSP5\nMod-A", "ERA5\nMod-B", "SSP5\nMod-B", "ERA5 6m\n(0-ovlp)", "SSP5 SPEI-1\n(0-ovlp)", "SSP5 6m\n(0-ovlp)"]
    ens_m = ml_p.groupby("Scenario").mean(numeric_only=True)
    z1_m = z1.groupby("Scenario").mean(numeric_only=True)
    z6_m = z6.groupby("Scenario").mean(numeric_only=True)

    ridge_v = [e5.loc["ERA5_ModelA_1mo", "Ridge_R2"], ens_m.loc["historical", "ModelA_Ridge_R2_cv"], ens_m.loc["ssp585", "ModelA_Ridge_R2_cv"],
               e5.loc["ERA5_ModelB_1mo", "Ridge_R2"], ens_m.loc["ssp585", "ModelB_Ridge_R2_cv"],
               e5.loc["ERA5_ZeroOverlap_6mo_SPEI6", "Ridge_R2"], z1_m.loc["ssp585", "Ridge_R2_cv"], z6_m.loc["ssp585", "Ridge_R2_cv"]]
    xgb_v = [e5.loc["ERA5_ModelA_1mo", "XGB_R2"], ens_m.loc["historical", "ModelA_XGB_R2_cv"], ens_m.loc["ssp585", "ModelA_XGB_R2_cv"],
             e5.loc["ERA5_ModelB_1mo", "XGB_R2"], ens_m.loc["ssp585", "ModelB_XGB_R2_cv"],
             e5.loc["ERA5_ZeroOverlap_6mo_SPEI6", "XGB_R2"], z1_m.loc["ssp585", "XGB_R2_cv"], z6_m.loc["ssp585", "XGB_R2_cv"]]
    rf_v = [e5.loc["ERA5_ModelA_1mo", "RF_R2"], ens_m.loc["historical", "ModelA_RF_R2_cv"], ens_m.loc["ssp585", "ModelA_RF_R2_cv"],
            e5.loc["ERA5_ModelB_1mo", "RF_R2"], ens_m.loc["ssp585", "ModelB_RF_R2_cv"],
            e5.loc["ERA5_ZeroOverlap_6mo_SPEI6", "RF_R2"], z1_m.loc["ssp585", "RF_R2_cv"], z6_m.loc["ssp585", "RF_R2_cv"]]
    pers_v = [e5.loc["ERA5_ModelA_1mo", "Persistence_R2"], ens_m.loc["historical", "Persistence_R2"], ens_m.loc["ssp585", "Persistence_R2"],
              np.nan, np.nan, e5.loc["ERA5_ZeroOverlap_6mo_SPEI6", "Persistence_R2"], z1_m.loc["ssp585", "Persistence1mo_R2"], z6_m.loc["ssp585", "Persistence6mo_R2"]]

    x_a = np.arange(len(x_labels))
    a1.bar(x_a - w, ridge_v, w, color="#1f77b4", edgecolor="k", lw=0.45, label="Regularized Ridge")
    a1.bar(x_a, xgb_v, w, color="#ff7f0e", edgecolor="k", lw=0.45, label="Regularized XGBoost")
    a1.bar(x_a + w, rf_v, w, color="#984ea3", edgecolor="k", lw=0.45, label="Random Forest")
    a1.scatter(x_a, pers_v, marker="o", s=46, color="#ffd92f", edgecolor="k", lw=0.7, zorder=6, label="Persistence Baseline")
    a1.axhline(0.0, color="k", lw=0.8)
    a1.axvline(2.5, color="#555555", ls=":", lw=1.0)
    a1.axvline(4.5, color="#555555", ls="--", lw=1.1)
    a1.set_xticks(x_a)
    a1.set_xticklabels(x_labels, fontsize=10.2)
    a1.set_ylabel("Pooled Out-of-Sample $R^2$ (5-Fold Purged CV)")
    a1.set_ylim(-1.05, 0.90)
    a1.set_title("(a) ERA5 & CMIP6 Forecast Skill: 1-Month Operational vs. Zero-Overlap Horizons", fontweight="bold")
    a1.legend(fontsize=9.4, loc="lower left", ncol=4, framealpha=0.93)

    piv_ma = sh_p[sh_p["Model_Config"] == "ModelA_Autoreg"].pivot_table(
        index="Variable", columns="Scenario", values="SHAP_Share_Global", aggfunc="mean"
    )[["historical", "ssp245", "ssp585"]].sort_values("historical") * 100.0
    y_ma = np.arange(len(piv_ma))
    for i, sc in enumerate(["historical", "ssp245", "ssp585"]):
        a2.barh(y_ma + (i - 1) * w, piv_ma[sc], w, color=SCEN_COLOR[sc], edgecolor="k", lw=0.45, label=SCEN_LABEL[sc])
    a2.set_yticks(y_ma)
    a2.set_yticklabels(piv_ma.index, fontsize=10.5)
    a2.set_xlabel("Share of Out-of-Sample Mean $|$SHAP$|$ (%)")
    a2.set_title("(b) Model A TreeSHAP Attribution", fontweight="bold")
    a2.legend(fontsize=9.2, loc="lower right", framealpha=0.92)

    mb_all = sh_p[sh_p["Model_Config"] == "ModelB_MetOnly"]
    sub_mb = mb_all.groupby("Variable")[["SHAP_Share_Global", "SHAP_Share_Tail_le_m1p5"]].mean().sort_values("SHAP_Share_Global") * 100.0
    rdg_mb = rdg_p[rdg_p["Model_Config"] == "ModelB_MetOnly"].groupby("Variable")["Ridge_StdCoef_Share"].mean().reindex(sub_mb.index) * 100.0
    y_mb = np.arange(len(sub_mb))
    h_mb = 0.25
    a3.barh(y_mb - h_mb, sub_mb["SHAP_Share_Global"], h_mb, color="#3182bd", edgecolor="k", lw=0.45, label="XGB TreeSHAP Global")
    a3.barh(y_mb, sub_mb["SHAP_Share_Tail_le_m1p5"], h_mb, color="#d62728", edgecolor="k", lw=0.45, label=r"XGB TreeSHAP Tail ($\leq -1.5$)")
    a3.barh(y_mb + h_mb, rdg_mb, h_mb, color="#2ca02c", edgecolor="k", lw=0.45, label="Ridge Std-Coef Share")
    for yi, var_name in enumerate(sub_mb.index):
        if var_name in ("Precipitation", "Tmax", "PET"):
            vg = sub_mb.loc[var_name, "SHAP_Share_Global"]
            vt = sub_mb.loc[var_name, "SHAP_Share_Tail_le_m1p5"]
            a3.text(vg + 0.6, yi - h_mb, f"{vg:.1f}%", va="center", fontsize=9.2, color="#1f4e78", fontweight="bold")
            a3.text(vt + 0.6, yi, f"{vt:.1f}%", va="center", fontsize=9.2, color="#99000d", fontweight="bold")
    a3.set_xlim(0, 60.0)
    a3.set_yticks(y_mb)
    a3.set_yticklabels(sub_mb.index, fontsize=10.5)
    a3.set_xlabel("Meteorological Predictive Attribution Share (%)")
    a3.set_title("(c) Model B Attribution: TreeSHAP vs. Ridge", fontweight="bold")
    a3.legend(fontsize=9.0, loc="lower right", framealpha=0.93)

    fig.savefig(fig_dir / "Fig6_ml_shap.png", dpi=300)
    plt.close(fig)


def main():
    with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = REPO_ROOT / cfg["paths"]["output_dir"]
    tab_dir, idx_dir, fig_dir = out_dir / "tables", out_dir / "indices", out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    build_figure_1(idx_dir, fig_dir)
    plot_figure_3(cfg, tab_dir, fig_dir)
    plot_figure_4(cfg, tab_dir, idx_dir, fig_dir)
    plot_figure_5(cfg, tab_dir, fig_dir)
    plot_figure_6(cfg, tab_dir, fig_dir)
    print(f"Regenerated enlarged-font publication figures (Fig1, Fig3-Fig6) in {fig_dir}")


if __name__ == "__main__":
    main()
