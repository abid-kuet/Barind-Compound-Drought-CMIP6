import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})

SCEN_COLOR = {
    "historical": "#4a4a4a",
    "ssp245": "#1f77b4",
    "ssp585": "#d62728",
}

SCEN_LABEL = {
    "historical": "Historical (1986-2014)",
    "ssp245": "SSP2-4.5 (2015-2100)",
    "ssp585": "SSP5-8.5 (2015-2100)",
}


def ensure_figure_1(fig_dir):
    dst = fig_dir / "Fig1_study_area.png"
    if not dst.exists():
        print(f"Note: {dst.name} is archived directly in {fig_dir}.")


def plot_figure_2(cfg, tab_dir, fig_dir):
    val = pd.read_csv(tab_dir / "bias_correction_validation.csv")
    obs_row = val[val["Stage"] == "obs"].iloc[0]
    val_m = val[val["Stage"].isin(["raw", "MBCn"])].copy()
    spl = pd.read_csv(tab_dir / "mbcn_split_sample_validation.csv")
    rk = pd.read_csv(tab_dir / "gcm_topsis_ranking_complete.csv").sort_values("TOPSIS_Entropy")
    top5 = cfg["cmip6"]["selected_top5"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    a1, a2, a3, a4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    piv_p = val_m.pivot(index="GCM", columns="Stage", values="Precipitation_KGE_monthly").sort_values("MBCn")
    piv_oos = spl.pivot(index="GCM", columns="Stage", values="Precipitation_KGE_monthly")
    y = np.arange(len(piv_p))
    h = 0.27

    a1.barh(y - h, piv_p["raw"], h, color="#bdbdbd", edgecolor="k", lw=0.4, label="Raw GCM (1986-2014)")
    a1.barh(y, piv_p["MBCn"], h, color="#3182bd", edgecolor="k", lw=0.4, label="MBCn Full (1986-2014)")
    a1.barh(y + h, piv_oos.loc[piv_p.index, "MBCn_oos"], h, color="#2ca02c", edgecolor="k", lw=0.4, label="MBCn Split-Sample Val (2001-2014)")
    a1.set_yticks(y)
    a1.set_yticklabels(piv_p.index, fontsize=7.8)
    a1.set_xlabel("Monthly Precipitation KGE")
    a1.set_title("(a) Precipitation Monthly KGE: Raw vs. MBCn\n(29-Yr Baseline & Out-of-Sample Split Validation)", fontweight="bold")
    a1.set_xlim(0.25, 0.92)
    a1.legend(fontsize=7.2, loc="lower right")

    # Panel (b): True Pre-Monsoon (Mar-May) Negative Hot-Dry Coupling Restoration!
    era5_mam = float(obs_row["spearman_P_Tmax_mam"])
    piv_rho = val_m.pivot(index="GCM", columns="Stage", values="spearman_P_Tmax_mam").loc[piv_p.index]
    a2.barh(y - 0.18, piv_rho["raw"], 0.36, color="#bdbdbd", edgecolor="k", lw=0.4, label="Raw GCM (Mar-May)")
    a2.barh(y + 0.18, piv_rho["MBCn"], 0.36, color="#3182bd", edgecolor="k", lw=0.4, label="After MBCn (Mar-May)")
    a2.axvline(era5_mam, color="#d62728", ls="--", lw=1.4, label=f"ERA5 Reference ({era5_mam:+.3f})")
    a2.set_yticks(y)
    a2.set_yticklabels(piv_p.index, fontsize=7.8)
    a2.set_xlabel(r"Pre-Monsoon Intra-Monthly Daily Spearman $\rho_{\mathrm{MAM}}(P,\,T_{\max})$")
    a2.set_title("(b) Pre-Monsoon Hot-Dry Coupling Restoration\n(True Intra-Monthly Negative Dependence vs. ERA5)", fontweight="bold")
    a2.set_xlim(-0.62, 0.0)
    a2.legend(fontsize=7.2, loc="lower left")

    # Panel (c): Raw-GCM Shannon Entropy-TOPSIS vs Equal-Weight TOPSIS
    top5_set = set(top5)
    cols_c = ["#d62728" if m in top5_set else "#9ecae1" for m in rk["Model"]]
    y_rk = np.arange(len(rk))
    a3.barh(y_rk, rk["TOPSIS_Entropy"], color=cols_c, edgecolor="k", lw=0.45, label="Shannon Entropy Weights")
    a3.scatter(rk["TOPSIS_Equal"], y_rk, marker="D", s=26, color="#ffd92f", edgecolor="k", lw=0.6, zorder=5, label=r"Equal Weights ($\rho = 0.978$)")
    a3.set_yticks(y_rk)
    a3.set_yticklabels(rk["Model"], fontsize=7.8)
    a3.set_xlabel("Raw-GCM TOPSIS Relative Closeness ($C_i$)")
    a3.set_title("(c) Six-Criteria Raw-GCM Shannon Entropy-TOPSIS\n(Red = Top-5 Ensemble; Diamonds = Equal-Weight Check)", fontweight="bold")
    for yi, v in zip(y_rk, rk["TOPSIS_Entropy"]):
        a3.text(max(v, rk.iloc[yi]["TOPSIS_Equal"]) + 0.018, yi, f"{v:.3f}", va="center", fontsize=7.2)
    a3.set_xlim(0, 1.05)
    a3.legend(fontsize=7.2, loc="lower right")

    # Panel (d): Raw 6-Criteria Physical Screening Matrix
    crit = ["Raw_P_KGE", "Raw_P_Bias_abs", "Raw_Tmax_KGE", "Raw_Tmin_KGE", "Raw_Tmax_Bias_abs", "Raw_MAM_rho_err"]
    crit_labels = ["Raw Rain\nKGE (+)", "|Raw Rain\nBias| (-)", "Raw Tmax\nKGE (+)", "Raw Tmin\nKGE (+)", "|Raw Tmax\nBias| (-)", r"|MAM $\rho$" + "\nErr| (-)"]
    sub = rk.set_index("Model")[crit].copy()
    disp = sub.copy()
    for col, imp in zip(crit, ["+", "-", "+", "+", "-", "-"]):
        cmin, cmax = sub[col].min(), sub[col].max()
        disp[col] = (sub[col] - cmin) / (cmax - cmin + 1e-12) if imp == "+" else (cmax - sub[col]) / (cmax - cmin + 1e-12)

    im = a4.imshow(disp.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    a4.set_xticks(range(len(crit)))
    a4.set_xticklabels(crit_labels, fontsize=7.3)
    a4.set_yticks(range(len(sub)))
    a4.set_yticklabels(sub.index, fontsize=7.8)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            val_ij = sub.values[i, j]
            txt = f"{val_ij:.1f}" if crit[j] == "Raw_P_Bias_abs" else f"{val_ij:.3f}"
            a4.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="black")
    a4.grid(False)
    a4.set_title("(d) Pre-Correction Physical Screening Matrix (13 CMIP6 Models)\n(Shaded by Normalized Skill; (+) Benefit, (-) Cost)", fontweight="bold")
    fig.colorbar(im, ax=a4, shrink=0.82, label="Normalized Skill (1 = Ideal Best)")

    fig.savefig(fig_dir / "Fig3_bias_correction_skill.png", dpi=300)
    plt.close(fig)


def plot_figure_3(cfg, tab_dir, idx_dir, fig_dir):
    top5 = cfg["cmip6"]["selected_top5"]
    comp_sum = pd.read_csv(tab_dir / "comprehensive_climate_drought_summary.csv")
    spei_means = comp_sum.groupby(["Scenario", "Window"])["SPEI6_le_m1p5"].mean()
    h_pct = spei_means.loc[("historical", "1986-2014")]

    fig = plt.figure(figsize=(13.2, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.95])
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
            (h, SCEN_COLOR["historical"], "Historical (1986-2014)"),
            (ens[sc], SCEN_COLOR[sc], SCEN_LABEL[sc]),
        ]:
            m = frame.mean(axis=1)
            ax.fill_between(frame.index, frame.min(axis=1), frame.max(axis=1), color=colr, alpha=0.22, linewidth=0, label=f"{lbl} Top-5 Range")
            ax.plot(frame.index, m, color=colr, lw=0.85, label=f"{lbl} Ensemble Mean")
        ax.axvline(pd.Timestamp("2015-01-01"), color="#333333", ls="-.", lw=1.1)
        ax.axvspan(pd.Timestamp("2071-01-01"), pd.Timestamp("2100-12-31"), color="#ffd92f", alpha=0.14, label="Late-Century Window (2071-2100)")
        ax.axhline(-1.5, color="#d62728", ls="--", lw=1.0, label="Severe Drought Threshold (-1.5)")
        ax.axhline(-1.0, color="#ff7f0e", ls=":", lw=0.9)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(
            f"{panel_lbl} Sliding-Window MBCn SPEI-6: Historical ({h_pct:.2f}% ≤ -1.5) vs. {SCEN_LABEL[sc]} "
            f"(Full 2015-2100: {f_full:.2f}%; Late-Century 2071-2100: {f_eoc:.2f}%)",
            fontweight="bold", fontsize=9.1,
        )
        ax.set_ylabel("SPEI-6")
        ax.set_ylim(-3.8, 3.2)
        ax.legend(loc="lower left", ncol=4, fontsize=7.0, framealpha=0.92)
    ax_s2.set_xlabel("Year")

    ps = pd.read_csv(tab_dir / "pet_sensitivity_monthly.csv", index_col=0, parse_dates=True)
    ps = ps[(ps.index.year >= 1986) & (ps.index.year <= 2014)]
    d_pet = ps["PET_Hargreaves_minus_Thornthwaite"]
    clim_pet = d_pet.groupby(d_pet.index.month).agg(["mean", "std"])
    months = np.arange(1, 13)
    cols_p = ["#d62728" if v > 0 else "#1f77b4" for v in clim_pet["mean"]]
    ax_p1.bar(months, clim_pet["mean"], yerr=clim_pet["std"], color=cols_p, edgecolor="k", lw=0.4, capsize=2.2)
    ann_m = float(d_pet.mean())
    ndjfm_m = float(clim_pet.loc[[11, 12, 1, 2, 3], "mean"].mean())
    mam_m = float(clim_pet.loc[[3, 4, 5], "mean"].mean())
    ax_p1.axhline(ann_m, color="k", ls="--", lw=1.0, label=f"Annual Mean (1986-2014) = {ann_m:+.2f} mm mo$^{{-1}}$")
    ax_p1.axhline(ndjfm_m, color="#d62728", ls="-.", lw=1.1, label=f"Dry Season (Nov-Mar) = {ndjfm_m:+.2f} mm mo$^{{-1}}$ (Mar: +31.83)")
    ax_p1.axhline(mam_m, color="#e6550d", ls=":", lw=1.2, label=f"Pre-Monsoon (Mar-May) = {mam_m:+.2f} mm mo$^{{-1}}$")
    ax_p1.axhline(0, color="k", lw=0.6)
    ax_p1.set_xticks(months)
    ax_p1.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax_p1.set_ylabel(r"$\mathrm{PET}_{\mathrm{HS}} - \mathrm{PET}_{\mathrm{Th}}$ (mm mo$^{-1}$)")
    ax_p1.set_xlabel("Month")
    ax_p1.set_title("(c) Monthly Evapotranspiration Formulation Sensitivity\n(Hargreaves-Samani vs. Daylength-Adjusted Thornthwaite)", fontweight="bold", fontsize=8.9)
    ax_p1.legend(fontsize=6.6, loc="lower left", framealpha=0.92)

    ens_w = comp_sum.groupby(["Scenario", "Window"])[["HotDays35_MAM_yr", "HotDays35_Ann_yr"]].mean()
    ens_w_sd = comp_sum.groupby(["Scenario", "Window"])[["HotDays35_MAM_yr", "HotDays35_Ann_yr"]].std()
    win_order = [
        ("historical", "1986-2014", "Hist\n(1986-2014)"),
        ("ssp245", "2015-2100", "SSP2-4.5\n(2015-2100)"),
        ("ssp245", "2071-2100", "SSP2-4.5\n(2071-2100)"),
        ("ssp585", "2015-2100", "SSP5-8.5\n(2015-2100)"),
        ("ssp585", "2071-2100", "SSP5-8.5\n(2071-2100)"),
    ]
    x_w = np.arange(len(win_order))
    mam_vals = [ens_w.loc[(s, w), "HotDays35_MAM_yr"] for s, w, _ in win_order]
    mam_sds = [ens_w_sd.loc[(s, w), "HotDays35_MAM_yr"] for s, w, _ in win_order]
    ann_vals = [ens_w.loc[(s, w), "HotDays35_Ann_yr"] for s, w, _ in win_order]
    ann_sds = [ens_w_sd.loc[(s, w), "HotDays35_Ann_yr"] for s, w, _ in win_order]

    ax_p2.bar(x_w - 0.18, mam_vals, 0.35, yerr=mam_sds, capsize=2.5, color="#fc8d59", edgecolor="k", lw=0.4, label="Pre-Monsoon Boro Window (Mar-May)")
    ax_p2.bar(x_w + 0.18, ann_vals, 0.35, yerr=ann_sds, capsize=2.5, color="#b30000", edgecolor="k", lw=0.4, label=r"Annual Total ($T_{\max} > 35\,^\circ$C Days)")
    ax_p2.set_xticks(x_w)
    ax_p2.set_xticklabels([lbl for _, _, lbl in win_order], fontsize=7.6)
    ax_p2.set_ylabel(r"Days yr$^{-1}$ with $T_{\max} > 35\,^\circ$C")
    ax_p2.set_title(r"(d) Pre-Monsoon Heat-Exposure Exceedance ($T_{\max} > 35\,^\circ$C)" + "\nMar-May Boro Window vs. Annual Total (Domain-Mean Daily Series)", fontweight="bold", fontsize=8.8)
    ax_p2.legend(fontsize=7.2, loc="upper left")

    fig.savefig(fig_dir / "Fig4_spei6_timeseries.png", dpi=300)
    plt.close(fig)


def plot_figure_4(cfg, tab_dir, fig_dir):
    cop = pd.read_csv(tab_dir / "copula_enhanced_diagnostics.csv")
    ens_c = pd.read_csv(tab_dir / "copula_gcm_ensemble_summary.csv").set_index("Scenario")
    sel = pd.read_csv(tab_dir / "copula_family_selection.csv")
    mk_tr = pd.read_csv(tab_dir / "markov_transitions.csv")
    top5 = cfg["cmip6"]["selected_top5"]
    order = top5 + ["5-GCM Median", "Pooled (Sens.)"]

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.6, 5.0), gridspec_kw={"width_ratios": [1.4, 0.9, 1.1]})
    w = 0.26
    for i, sc in enumerate(["historical", "ssp245", "ssp585"]):
        s_gcm = cop[(cop["Scenario"] == sc) & (cop["GCM"].isin(top5))].set_index("GCM").reindex(top5)
        s_pool = cop[(cop["Scenario"] == sc) & (cop["GCM"] == "ENSEMBLE")].iloc[0]
        e_row = ens_c.loc[sc]

        vals = list(s_gcm["RP_Fixed_yr"].values) + [e_row["RP_Fixed_Median_5GCM"], s_pool["RP_Fixed_yr"]]
        lo_arr = list(np.clip(s_gcm["RP_Fixed_yr"] - s_gcm["CI_Block_Lo"], 0, None).values) + [
            max(e_row["RP_Fixed_Median_5GCM"] - e_row["RP_Fixed_Q25_5GCM"], 0),
            max(s_pool["RP_Fixed_yr"] - s_pool["CI_Block_Lo"], 0),
        ]
        hi_arr = list(np.clip(s_gcm["RP_Fixed_yr"] * 0 + s_gcm["CI_Block_Hi"] - s_gcm["RP_Fixed_yr"], 0, None).values) + [
            max(e_row["RP_Fixed_Q75_5GCM"] - e_row["RP_Fixed_Median_5GCM"], 0),
            max(s_pool["CI_Block_Hi"] - s_pool["RP_Fixed_yr"], 0),
        ]
        par_vals = list(s_gcm["RP_Parametric_Copula_yr"].values) + [e_row["RP_Param_Median_5GCM"], s_pool["RP_Parametric_Copula_yr"]]
        cm_vals = list(s_gcm["RP_CalMonth_yr"].values) + [e_row["RP_CalMonth_Median_5GCM"], s_pool["RP_CalMonth_yr"]]

        x = np.arange(len(order)) + (i - 1) * w
        a1.bar(x, vals, w, yerr=[lo_arr, hi_arr], capsize=2.0, color=SCEN_COLOR[sc], edgecolor="k", lw=0.4,
               label=f"{SCEN_LABEL[sc]} (Fixed $P_{{90}}$ = 33.49$^\\circ$C)")
        a1.scatter(x, par_vals, marker="o", s=20, color="#00ffff", edgecolor="k", lw=0.5, zorder=6,
                   label="Parametric Copula Eq. (6)" if i == 0 else None)
        a1.scatter(x, cm_vals, marker="D", s=20, color="#ffd92f", edgecolor="k", lw=0.5, zorder=5,
                   label="Deseasonalized $P_{90,m}$" if i == 0 else None)

    a1.axvline(4.5, color="#444444", ls=":", lw=0.9)
    a1.set_xticks(np.arange(len(order)))
    a1.set_xticklabels(order, rotation=24, ha="right", fontsize=7.5)
    a1.set_yscale("log")
    a1.set_ylim(1.0, 38.0)
    a1.set_ylabel("Compound Hot-Dry Return Period (Years, Log Scale)")
    a1.set_title("(a) Compound Return Periods (Unanimous 5/5 GCM Shortening)\nGCM 12-Mo Block 95% CI; Median Shows IQR; Pooled = Sensitivity", fontweight="bold", fontsize=8.4)
    a1.legend(fontsize=6.3, loc="upper left", framealpha=0.93)

    sel_gcm = sel[sel["GCM"] != "ENSEMBLE"].copy()
    sel_gcm["N"] = sel_gcm["Scenario"].map({"historical": 343, "ssp245": 1027, "ssp585": 1027})
    sel_gcm["AIC_per_N"] = sel_gcm["AIC"] / sel_gcm["N"]
    piv_aic = sel_gcm.pivot_table(index="Family", columns="Scenario", values="AIC_per_N", aggfunc="mean").reindex(cfg["copula"]["families"])
    piv_aic[["historical", "ssp245", "ssp585"]].plot(
        kind="bar", ax=a2, color=[SCEN_COLOR[c] for c in ["historical", "ssp245", "ssp585"]],
        edgecolor="k", lw=0.4, legend=False
    )
    a2.set_ylabel("Sample-Normalized Mean AIC / $N$ (Lower = Better Fit)")
    a2.set_xlabel("Parametric Copula Family")
    a2.tick_params(axis="x", rotation=18)
    a2.set_title("(b) Sample-Normalized Copula Fit (AIC / $N$)\nUpper-Tail Gumbel & Joe Lead Across GCMs", fontweight="bold", fontsize=8.6)

    mk_piv = mk_tr.pivot_table(index=["Scenario", "From_State"], columns="To_State", values="Probability", aggfunc="mean")
    mk_lo = mk_tr.pivot_table(index=["Scenario", "From_State"], columns="To_State", values="CI_Lower", aggfunc="mean")
    mk_hi = mk_tr.pivot_table(index=["Scenario", "From_State"], columns="To_State", values="CI_Upper", aggfunc="mean")
    trans_types = [
        ("Normal", "Severe", "Normal -> Severe\n(x10 Scaled)"),
        ("Normal", "ModSev", "Normal -> Mod/Sev\n(x5 Scaled)"),
        ("Moderate", "Severe", "Moderate -> Severe\n(Escalation)"),
        ("Severe", "Severe", "Severe -> Severe\n(Persistence)"),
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
        a3.bar(x_t + (i - 1) * w, vals_t, w, yerr=[lo_t, hi_t], capsize=2.0, color=SCEN_COLOR[sc], edgecolor="k", lw=0.4, label=SCEN_LABEL[sc])

    a3.set_xticks(x_t)
    a3.set_xticklabels([lbl for _, _, lbl in trans_types], fontsize=6.9)
    a3.set_ylabel("Transition Probability (12-Mo Block 95% CI)")
    a3.set_title("(c) First-Order Markov SPEI-6 Transitions\n(Circular Moving-Block Bootstrap 95% CIs)", fontweight="bold", fontsize=8.6)
    a3.legend(fontsize=7.0, loc="upper left")

    fig.savefig(fig_dir / "Fig5_copula_return_periods.png", dpi=300)
    plt.close(fig)


def plot_figure_5(cfg, tab_dir, fig_dir):
    ml_p = pd.read_csv(tab_dir / "ml_purged_cv_and_persistence.csv")
    sh_p = pd.read_csv(tab_dir / "ml_shap_global_vs_tail.csv")
    rdg_p = pd.read_csv(tab_dir / "ml_ridge_attribution_shares.csv")
    z6 = pd.read_csv(tab_dir / "ml_zero_overlap_6mo_forecast.csv")
    z1 = pd.read_csv(tab_dir / "ml_zero_overlap_spei1_forecast.csv")
    top5 = cfg["cmip6"]["selected_top5"]

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.3, 0.95, 1.08]})
    w = 0.25
    # Panel (a): Operational 1-mo Model A across 5 GCMs + Ensemble summary of Model B & Zero-Overlap SPEI-1/6mo
    x_labels = ["Hist\nMod-A", "SSP2\nMod-A", "SSP5\nMod-A", "Hist\nMod-B", "SSP2\nMod-B", "SSP5\nMod-B", "SSP5\nSPEI-1\n(0-ovlp)", "SSP5\n6-mo\n(0-ovlp)"]
    ens_m = ml_p.groupby("Scenario").mean(numeric_only=True)
    z1_m = z1.groupby("Scenario").mean(numeric_only=True)
    z6_m = z6.groupby("Scenario").mean(numeric_only=True)

    ridge_v = [ens_m.loc["historical", "ModelA_Ridge_R2_cv"], ens_m.loc["ssp245", "ModelA_Ridge_R2_cv"], ens_m.loc["ssp585", "ModelA_Ridge_R2_cv"],
               ens_m.loc["historical", "ModelB_Ridge_R2_cv"], ens_m.loc["ssp245", "ModelB_Ridge_R2_cv"], ens_m.loc["ssp585", "ModelB_Ridge_R2_cv"],
               z1_m.loc["ssp585", "Ridge_R2_cv"], z6_m.loc["ssp585", "Ridge_R2_cv"]]
    xgb_v = [ens_m.loc["historical", "ModelA_XGB_R2_cv"], ens_m.loc["ssp245", "ModelA_XGB_R2_cv"], ens_m.loc["ssp585", "ModelA_XGB_R2_cv"],
             ens_m.loc["historical", "ModelB_XGB_R2_cv"], ens_m.loc["ssp245", "ModelB_XGB_R2_cv"], ens_m.loc["ssp585", "ModelB_XGB_R2_cv"],
             z1_m.loc["ssp585", "XGB_R2_cv"], z6_m.loc["ssp585", "XGB_R2_cv"]]
    rf_v = [ens_m.loc["historical", "ModelA_RF_R2_cv"], ens_m.loc["ssp245", "ModelA_RF_R2_cv"], ens_m.loc["ssp585", "ModelA_RF_R2_cv"],
            ens_m.loc["historical", "ModelB_RF_R2_cv"], ens_m.loc["ssp245", "ModelB_RF_R2_cv"], ens_m.loc["ssp585", "ModelB_RF_R2_cv"],
            z1_m.loc["ssp585", "RF_R2_cv"], z6_m.loc["ssp585", "RF_R2_cv"]]
    pers_v = [ens_m.loc["historical", "Persistence_R2"], ens_m.loc["ssp245", "Persistence_R2"], ens_m.loc["ssp585", "Persistence_R2"],
              np.nan, np.nan, np.nan, z1_m.loc["ssp585", "Persistence1mo_R2"], z6_m.loc["ssp585", "Persistence6mo_R2"]]

    x_a = np.arange(len(x_labels))
    a1.bar(x_a - w, ridge_v, w, color="#1f77b4", edgecolor="k", lw=0.4, label="Regularized Ridge")
    a1.bar(x_a, xgb_v, w, color="#ff7f0e", edgecolor="k", lw=0.4, label="Regularized XGBoost")
    a1.bar(x_a + w, rf_v, w, color="#984ea3", edgecolor="k", lw=0.4, label="Random Forest")
    a1.scatter(x_a, pers_v, marker="o", s=30, color="#ffd92f", edgecolor="k", lw=0.6, zorder=6, label="Persistence Baseline")
    a1.axhline(0.0, color="k", lw=0.7)
    a1.axvline(2.5, color="#555555", ls=":", lw=0.9)
    a1.axvline(5.5, color="#555555", ls="--", lw=0.9)
    a1.set_xticks(x_a)
    a1.set_xticklabels(x_labels, fontsize=6.9)
    a1.set_ylabel("Pooled Out-of-Sample $R^2$ (5-Fold Purged CV)")
    a1.set_ylim(-0.98, 0.92)
    a1.set_title("(a) Operational 1-Mo (Mod-A/B) vs. Zero-Overlap Skill\n(5-Mo Memory Overlap vs. Strict 0-Overlap SPEI-1 & 6-Mo)", fontweight="bold", fontsize=8.4)
    a1.legend(fontsize=6.5, loc="lower left", ncol=2, framealpha=0.93)

    piv_ma = sh_p[sh_p["Model_Config"] == "ModelA_Autoreg"].pivot_table(
        index="Variable", columns="Scenario", values="SHAP_Share_Global", aggfunc="mean"
    )[["historical", "ssp245", "ssp585"]].sort_values("historical") * 100.0
    y_ma = np.arange(len(piv_ma))
    for i, sc in enumerate(["historical", "ssp245", "ssp585"]):
        a2.barh(y_ma + (i - 1) * w, piv_ma[sc], w, color=SCEN_COLOR[sc], edgecolor="k", lw=0.4, label=SCEN_LABEL[sc])
    a2.set_yticks(y_ma)
    a2.set_yticklabels(piv_ma.index, fontsize=8.0)
    a2.set_xlabel("Share of Out-of-Sample Mean $|$SHAP$|$ (%)")
    a2.set_title("(b) Model A Predictive Attribution\nAntecedent SPEI-6 Memory vs. Met Lags", fontweight="bold", fontsize=8.6)
    a2.legend(fontsize=6.8, loc="lower right")

    mb_all = sh_p[sh_p["Model_Config"] == "ModelB_MetOnly"]
    sub_mb = mb_all.groupby("Variable")[["SHAP_Share_Global", "SHAP_Share_Tail_le_m1p5"]].mean().sort_values("SHAP_Share_Global") * 100.0
    rdg_mb = rdg_p[rdg_p["Model_Config"] == "ModelB_MetOnly"].groupby("Variable")["Ridge_StdCoef_Share"].mean().reindex(sub_mb.index) * 100.0
    y_mb = np.arange(len(sub_mb))
    h_mb = 0.25
    a3.barh(y_mb - h_mb, sub_mb["SHAP_Share_Global"], h_mb, color="#3182bd", edgecolor="k", lw=0.4, label="XGB TreeSHAP Global")
    a3.barh(y_mb, sub_mb["SHAP_Share_Tail_le_m1p5"], h_mb, color="#d62728", edgecolor="k", lw=0.4, label=r"XGB TreeSHAP Tail ($\leq -1.5$)")
    a3.barh(y_mb + h_mb, rdg_mb, h_mb, color="#2ca02c", edgecolor="k", lw=0.4, label="Ridge Std-Coef Share")
    for yi, var_name in enumerate(sub_mb.index):
        if var_name in ("Precipitation", "Tmax", "PET"):
            vg = sub_mb.loc[var_name, "SHAP_Share_Global"]
            vt = sub_mb.loc[var_name, "SHAP_Share_Tail_le_m1p5"]
            a3.text(vg + 0.6, yi - h_mb, f"{vg:.1f}%", va="center", fontsize=6.4, color="#1f4e78", fontweight="bold")
            a3.text(vt + 0.6, yi, f"{vt:.1f}%", va="center", fontsize=6.4, color="#99000d", fontweight="bold")
    a3.set_xlim(0, 56.0)
    a3.set_yticks(y_mb)
    a3.set_yticklabels(sub_mb.index, fontsize=8.0)
    a3.set_xlabel("Meteorological Predictive Attribution Share (%)")
    a3.set_title("(c) Model B Predictive Attribution Robustness\nXGBoost TreeSHAP (Global/Tail) vs. Ridge Weights", fontweight="bold", fontsize=8.6)
    a3.legend(fontsize=6.5, loc="lower right", framealpha=0.93)

    fig.savefig(fig_dir / "Fig6_ml_shap.png", dpi=300)
    plt.close(fig)


def main():
    with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = REPO_ROOT / cfg["paths"]["output_dir"]
    tab_dir, idx_dir, fig_dir = out_dir / "tables", out_dir / "indices", out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ensure_figure_1(fig_dir)
    plot_figure_2(cfg, tab_dir, fig_dir)
    if (idx_dir / "ERA5_monthly_indices.csv").exists():
        plot_figure_3(cfg, tab_dir, idx_dir, fig_dir)
    else:
        print("Skipping Fig4_spei6_timeseries (run calc_indices.py first to populate outputs/indices/).")
    plot_figure_4(cfg, tab_dir, fig_dir)
    plot_figure_5(cfg, tab_dir, fig_dir)
    print(f"Regenerated clean publication figures in {fig_dir}")


if __name__ == "__main__":
    main()
