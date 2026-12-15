"""Figures. Plain matplotlib, DejaVu Sans (ships with matplotlib), sized for a 7.2 in page width."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "axes.titlelocation": "left", "axes.titleweight": "normal", "savefig.dpi": 400,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8,
}
DARK, MID, LIGHT, GREY = "#08306B", "#4292C6", "#9ECAE1", "#6B6B6B"


def apply_style():
    matplotlib.rcParams.update(STYLE)


def panel_letter(ax, letter, dx=-0.16):
    ax.text(dx, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig_data_overview(long, form, tg, cov, var, assoc, unit_per):
    """Stage 2 overview: curves, target coverage, selection, within-study variation, confounding, time unit."""
    apply_style()
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 5.0), gridspec_kw=dict(wspace=0.62, hspace=0.85))
    (a, b, c), (d, e, f) = axs

    # a: all curves on a log time axis
    for _, s in long[long["t_day"] > 0].groupby("fid"):
        a.plot(s["t_day"], 100 * s["F"], color=MID, lw=0.35, alpha=0.25)
    for day in (1, 7, 30):
        a.axvline(day, color=GREY, lw=0.6, ls=":")
        a.text(day, 1.01, str(day), transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=GREY)
    a.set_xscale("log"); a.set_xlim(3e-4, 400); a.set_ylim(0, 112)
    a.set_xlabel("Time (days)"); a.set_ylabel("Released (% of drug load)")
    a.set_title("321 curves, 113 studies", pad=14)

    # b: coverage of each target
    labels = ["1 d", "7 d", "30 d", "t50"]
    x = np.arange(4)
    b.bar(x - 0.2, cov["n_formulations"], 0.4, color=MID, label="formulations")
    b.bar(x + 0.2, cov["n_DOIs"], 0.4, color=DARK, label="studies (DOIs)")
    for xi, n in zip(x - 0.2, cov["n_formulations"]):
        b.text(xi, n + 6, str(n), ha="center", fontsize=6.5, color=GREY)
    b.set_xticks(x, labels); b.set_ylabel("Count with target measured"); b.set_ylim(0, 470)
    b.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
    b.set_title("Target coverage", pad=14)

    # c: selection bias of the day-30 subset
    has30 = tg["F_day30"].notna()
    rng = np.random.default_rng(1)
    for i, (mask, col, lab) in enumerate([(~has30, LIGHT, "no day-30 point"), (has30, DARK, "day-30 point")]):
        v = tg.loc[mask, "t50_day"]
        c.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color=col, alpha=0.6, lw=0)
        c.plot([i - 0.28, i + 0.28], [v.median()] * 2, color="black", lw=1.4)
        c.text(i, 300, f"n = {len(v)}", ha="center", fontsize=6.5, color=GREY)
    c.set_yscale("log"); c.set_ylim(0.08, 500)
    c.set_xticks([0, 1], ["ends\nbefore\nday 30", "reaches\nday 30"]); c.set_xlim(-0.6, 1.6)
    c.set_ylabel("t50 (days)"); c.set_title("Day-30 subset is slow", pad=14)

    # d: within-study variation
    order = ["LA_GA", "method", "SE_pct", "drug", "polymer_MW_kDa", "DP_ratio", "size_um", "DLC_pct", "EE_pct"]
    names = {"LA_GA": "LA:GA ratio", "method": "emulsion method", "SE_pct": "solubility enhancer", "drug": "drug",
             "polymer_MW_kDa": "polymer MW", "DP_ratio": "drug:polymer ratio", "size_um": "particle size",
             "DLC_pct": "drug loading", "EE_pct": "encapsulation eff."}
    vals = var.loc[order, "n_DOIs_where_it_varies"].to_numpy()
    nmulti = int(var["n_multi_formulation_DOIs"].iloc[0])
    d.barh(np.arange(len(order)), vals, color=[DARK if v < 20 else LIGHT for v in vals])
    for yi, v in enumerate(vals):
        d.text(v + 1, yi, str(v), va="center", fontsize=6.5, color=GREY)
    d.set_yticks(np.arange(len(order)), [names[o] for o in order]); d.set_xlim(0, nmulti + 8)
    d.axvline(nmulti, color=GREY, lw=0.6, ls=":")
    d.set_xlabel(f"Studies where it varies\n(of {nmulti} multi-formulation)"); d.set_title("Within-study variation", pad=14)

    # e: pooled vs within-study association with day-1 release
    feats = ["polymer_MW_kDa", "LA_GA", "DP_ratio", "size_um", "DLC_pct", "EE_pct"]
    fn = {"polymer_MW_kDa": "polymer MW", "LA_GA": "LA:GA ratio", "DP_ratio": "drug:polymer", "size_um": "particle size",
          "DLC_pct": "drug loading", "EE_pct": "encaps. eff."}
    sub = assoc[assoc["target"] == "F_day1"].set_index("feature").loc[feats]
    y = np.arange(len(feats))
    e.axvline(0, color=GREY, lw=0.6)
    e.scatter(sub["rho_pooled"], y + 0.12, marker="o", color=LIGHT, edgecolor=DARK, lw=0.6, s=22, label="pooled", zorder=3)
    e.scatter(sub["rho_within_study"], y - 0.12, marker="D", color=DARK, s=18, label="within study", zorder=3)
    e.set_yticks(y, [fn[x] for x in feats]); e.set_xlim(-0.55, 0.55); e.set_ylim(-0.6, len(feats) - 0.4)
    e.set_xlabel("Spearman ρ with day-1 release")
    e.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8)
    e.set_title("Pooled vs within study", pad=18)

    # f: time-unit check
    bins = np.linspace(0, 1.1, 23)
    f.hist(unit_per["F_24h"], bins=bins, color=MID, alpha=0.9, label="at 24 h (day 1)")
    f.hist(unit_per["F_t24_held"], bins=bins, histtype="step", color=DARK, lw=1.2, label="at day 24 (end value held)")
    f.axvline(0.2, color=GREY, lw=0.6, ls=":")
    f.set_xlabel("Fraction released"); f.set_ylabel("Formulations")
    f.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
    f.set_ylim(0, 175)
    f.set_title("24 h vs t = 24 days", pad=14)

    for ax, l in zip([a, b, c, d, e, f], "abcdef"):
        panel_letter(ax, l, dx=-0.42 if l in "de" else -0.2)
    return fig


TARGET_LABELS = {"F_day1": "Release at day 1", "F_day7": "Release at day 7", "log10_t50_day": "log10 t50"}
MODEL_ORDER = ["mean", "median", "linear", "ridge", "random forest", "XGBoost"]
SET_STYLE = {  # feature set: (marker, face colour, label)
    "design": ("o", "#C6DBEF", "design"),
    "design+drug": ("s", "#6BAED6", "design + drug"),
    "design+char": ("^", "#2171B5", "design + characterisation"),
    "design+char+drug": ("D", "#08306B", "design + char. + drug"),
}


def fig_crossstudy(summary, schemes, controls, cond):
    """Q1: grouped cross-validation R² by model and feature set; validation schemes; controls; drug seen or not."""
    apply_style()
    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(2, 3, wspace=0.5, hspace=0.8)
    axes_top = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, t in zip(axes_top, TARGET_LABELS):
        s = summary[summary["target"] == t]
        x = np.arange(len(MODEL_ORDER))
        for k, (fs, (mk, col, lab)) in enumerate(SET_STYLE.items()):
            r = s[s["feature_set"] == fs].set_index("model").loc[MODEL_ORDER]
            off = (k - 1.5) * 0.17
            ax.errorbar(x + off, r["R2_mean"], yerr=r["R2_sd"], fmt=mk, color=col, mec=DARK, mew=0.5, ms=4,
                        elinewidth=0.7, capsize=0, label=lab, zorder=3)
        ax.axhline(0, color=GREY, lw=0.7)
        ax.set_xticks(x, ["mean", "median", "linear", "ridge", "RF", "XGB"], rotation=45, ha="right")
        ax.set_ylim(-0.62, 0.45)
        ax.set_title(TARGET_LABELS[t], pad=6)
    axes_top[0].set_ylabel("R² (grouped by study)")
    axes_top[0].legend(loc="lower left", bbox_to_anchor=(-0.05, 1.13), ncol=4, columnspacing=0.8, handletextpad=0.2)
    for ax, l in zip(axes_top, "abc"):
        panel_letter(ax, l, dx=-0.3)

    cols_t = {"F_day1": LIGHT, "F_day7": MID, "log10_t50_day": DARK}
    short = {"F_day1": "day 1", "F_day7": "day 7", "log10_t50_day": "t50"}

    # d: validation schemes, random forest, full feature set
    d = fig.add_subplot(gs[1, 0])
    sch_order = ["random 5-fold (leaky)", "grouped 5-fold", "leave one study out"]
    sch_lab = {"random 5-fold (leaky)": "random\n(leaky)", "grouped 5-fold": "grouped\n5-fold",
               "leave one study out": "leave one\nstudy out"}
    sub = schemes[schemes["model"] == "random forest"]
    for k, t in enumerate(TARGET_LABELS):
        vals = [sub[(sub["target"] == t) & (sub["scheme"] == sc)]["R2_mean"].iloc[0] for sc in sch_order]
        d.plot(np.arange(3), vals, ["-o", "-s", "-D"][k], color=cols_t[t], mec=DARK, mew=0.5, ms=4, lw=1,
               label=short[t])
    d.axhline(0, color=GREY, lw=0.7)
    d.set_xticks(np.arange(3), [sch_lab[s] for s in sch_order])
    d.set_xlim(-0.4, 2.4); d.set_ylim(-0.05, 0.5)
    d.set_ylabel("R² (random forest)")
    d.legend(loc="upper right")
    d.set_title("Leaky split inflates R²", pad=6)

    # e: synthetic controls
    e = fig.add_subplot(gs[1, 1])
    c = controls[controls["model"] == "random forest"]
    labs = ["synthetic linear signal", "synthetic study offset only"]
    for k, sc in enumerate(["random 5-fold (leaky)", "grouped 5-fold"]):
        vals = [c[(c["control"] == lb) & (c["scheme"] == sc)]["R2_mean"].iloc[0] for lb in labs]
        e.bar(np.arange(2) + (k - 0.5) * 0.36, vals, 0.36, color=[LIGHT, DARK][k], edgecolor=DARK, lw=0.5,
              label=["random (leaky)", "grouped"][k])
    e.axhline(0, color=GREY, lw=0.7)
    e.set_xticks(np.arange(2), ["signal in\nfeatures", "study offset\nonly"])
    e.set_ylim(-0.3, 0.9)
    e.set_ylabel("R² (random forest)")
    e.legend(loc="upper right")
    e.set_title("Known-answer controls", pad=6)

    # f: drug seen in other (training) studies or not, random forest, all features, one fold assignment
    f = fig.add_subplot(gs[1, 2])
    cc = cond[(cond["model"] == "random forest") & (cond["condition"] == "drug_seen_in_training")]
    for k, seen in enumerate([True, False]):
        vals = [cc[(cc["target"] == t) & (cc["level"].astype(str) == str(seen))]["R2"].iloc[0] for t in TARGET_LABELS]
        xs = np.arange(3) + (k - 0.5) * 0.3
        f.vlines(xs, 0, vals, color=[DARK, LIGHT][k], lw=1.2)  # lollipops: a value of zero stays visible
        f.plot(xs, vals, ["D", "o"][k], color=[DARK, LIGHT][k], mec=DARK, mew=0.5, ms=5,
               label=["yes", "no"][k])
    f.axhline(0, color=GREY, lw=0.7)
    f.set_xticks(np.arange(3), [short[t] for t in TARGET_LABELS])
    f.set_xlim(-0.5, 2.5); f.set_ylim(-0.1, 0.62)
    f.set_ylabel("R² (random forest)")
    f.legend(loc="upper right", title="drug in another study", title_fontsize=6.5, ncol=2, columnspacing=0.8)
    f.set_title("Signal only for known drugs", pad=6)
    for ax, l in zip([d, e, f], "def"):
        panel_letter(ax, l, dx=-0.3)
    return fig


def _plain_log_ticks(axis, values):
    """Major ticks at the given values on a log axis, printed as plain numbers, no minor labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def fig_within(slopes, pair_summary, within_pred, pairs, tg, form):
    """Q2: pooled vs within-study slopes; matched-pair directions; within-study ranking."""
    apply_style()
    fig = plt.figure(figsize=(7.0, 5.8))
    gs = fig.add_gridspec(2, 3, wspace=0.75, hspace=0.95)

    # a, b: pooled vs within slopes for day 7 and log10 t50
    var_order = ["polymer MW", "particle size", "LA:GA ratio", "drug:polymer ratio", "drug loading (measured)"]
    var_lab = {"polymer MW": "polymer MW\n(per decade)", "particle size": "particle size\n(per decade)",
               "LA:GA ratio": "LA:GA ratio\n(per unit)", "drug:polymer ratio": "drug:polymer\n(per decade)",
               "drug loading (measured)": "drug loading\n(per 10 %)"}
    for k, t in enumerate(["F_day7", "log10_t50_day"]):
        ax = fig.add_subplot(gs[0, k])
        s = slopes[slopes["target"] == t].set_index("variable").loc[var_order]
        scale = np.where(s.index == "drug loading (measured)", 10.0, 1.0)
        y = np.arange(len(var_order))[::-1]
        ax.axvline(0, color=GREY, lw=0.7)
        ax.errorbar(s["pooled_slope"] * scale, y + 0.15,
                    xerr=[(s["pooled_slope"] - s["pooled_lo"]) * scale, (s["pooled_hi"] - s["pooled_slope"]) * scale],
                    fmt="o", color=LIGHT, mec=DARK, mew=0.5, ms=4, elinewidth=0.7, label="pooled")
        ax.errorbar(s["within_slope"] * scale, y - 0.15,
                    xerr=[(s["within_slope"] - s["within_lo"]) * scale, (s["within_hi"] - s["within_slope"]) * scale],
                    fmt="D", color=DARK, ms=3.5, elinewidth=0.7, label="within study")
        for yi, n in zip(y, s["studies_within"]):
            ax.text(1.02, yi - 0.15, f"{n}", transform=ax.get_yaxis_transform(), fontsize=6.5, color=GREY, va="center")
        ax.set_yticks(y, [var_lab[v] for v in var_order] if k == 0 else [])
        ax.set_xlabel("Slope of " + ("day-7 release" if t == "F_day7" else "log10 t50"))
        ax.set_title(TARGET_LABELS[t], pad=6)
        if k == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.1), ncol=2, handletextpad=0.2)
        panel_letter(ax, "ab"[k], dx=-0.12 if k else -0.62)

    # c: matched pairs, studies slower vs faster (strict set), day 7
    c = fig.add_subplot(gs[0, 2])
    ps = pair_summary[(pair_summary["pair_set"] == "strict") & (pair_summary["target"] == "F_day7")].set_index("variable")
    vorder = ["polymer MW", "particle size", "drug:polymer ratio", "LA:GA ratio"]
    ps = ps.reindex(vorder)
    y = np.arange(len(vorder))[::-1]
    c.barh(y + 0.18, ps["studies_slower_with_higher_value"], 0.36, color=DARK, label="slower")
    c.barh(y - 0.18, ps["studies_faster_with_higher_value"], 0.36, color=LIGHT, label="faster")
    c.set_yticks(y, ["polymer MW", "particle size", "drug:polymer", "LA:GA"])
    c.set_xlabel("Studies (matched pairs, day 7)")
    c.set_xlim(0, 40)
    c.legend(loc="lower right", title="higher value →", title_fontsize=6.5, fontsize=6.5)
    c.set_title("Direction per study", pad=6)
    panel_letter(c, "c", dx=-0.45)

    # d, e: matched comparisons, one point per study: median ratio of the compared variable (higher / lower) and
    # median change of the target over the study's pairs, coloured by the median direction of its pairs
    # (the rule used for the counts in panel c)
    def per_study(ax, var, target, to_y):
        sub = pairs[(pairs["variable"] == var) & pairs[f"d_{target}"].notna()]
        n_slow = n_fast = n_tie = 0
        for doi, g in sub.groupby("DOI"):
            ratio = np.median(g["value_high"] / g["value_low"])
            change = np.median(g[f"d_{target}"])
            slower = np.median(np.sign(g[f"d_{target}"])) * (1 if target == "log10_t50_day" else -1)
            c_ = DARK if slower > 0 else (LIGHT if slower < 0 else GREY)
            n_slow += slower > 0; n_fast += slower < 0; n_tie += slower == 0
            ax.plot(ratio, to_y(change), "o", color=c_, mec=DARK, mew=0.5, ms=4.5, zorder=3)
        ax.set_xscale("log"); ax.margins(0.08)
        _plain_log_ticks(ax.xaxis, [1, 2, 5, 10, 20, 50])
        return n_slow, n_fast, n_tie, sub["DOI"].nunique()

    d = fig.add_subplot(gs[1, 0])
    ns, nf, nt, n = per_study(d, "polymer MW", "log10_t50_day", lambda v: 10 ** v)
    d.set_yscale("log"); d.axhline(1, color=GREY, lw=0.7)
    _plain_log_ticks(d.yaxis, [0.25, 0.5, 1, 2, 4, 8])
    d.set_xlabel("MW ratio (higher / lower)"); d.set_ylabel("t50 ratio")
    d.set_title(f"Higher MW: longer t50\nin {ns} of {n} studies", pad=6)
    panel_letter(d, "d", dx=-0.5)

    e = fig.add_subplot(gs[1, 1])
    ns, nf, nt, n = per_study(e, "particle size", "F_day7", lambda v: 100 * v)
    e.axhline(0, color=GREY, lw=0.7)
    e.set_xlabel("Size ratio (larger / smaller)"); e.set_ylabel("Δ day-7 release (points)")
    e.set_title(f"Larger particles: slower\nin {ns} of {n} studies", pad=6)
    panel_letter(e, "e", dx=-0.5)
    d.legend(handles=[Line2D([], [], ls="", color=DARK, marker="o", ms=4.5, label="slower"),
                      Line2D([], [], ls="", color=LIGHT, marker="o", mec=DARK, ms=4.5, label="faster"),
                      Line2D([], [], ls="", color=GREY, marker="o", mec=DARK, ms=4.5, label="tied")],
             loc="lower left", bbox_to_anchor=(-0.05, 1.3), ncol=3, columnspacing=0.8, handletextpad=0.1,
             title="one point per study (median of its matched pairs); release at the higher value is",
             title_fontsize=6.5, fontsize=6.5)

    # f: within-study ranking accuracy
    f = fig.add_subplot(gs[1, 2])
    wp = within_pred.reset_index() if "target" not in within_pred.columns else within_pred
    for k, m in enumerate(["ridge", "random forest"]):
        r = wp[wp["model"] == m].set_index("target").loc[list(TARGET_LABELS)]
        f.errorbar(np.arange(3) + (k - 0.5) * 0.3, 100 * r["pair_order_correct_mean"],
                   yerr=100 * r["pair_order_correct_std"], fmt=["o", "s"][k], color=[MID, DARK][k], mec=DARK,
                   mew=0.5, ms=5, elinewidth=0.8, capsize=0, label=m)
    f.axhline(50, color=GREY, lw=0.7, ls="--")
    f.text(2.95, 50.8, "chance", fontsize=6.5, color=GREY, ha="right", va="bottom")
    f.set_xlim(-0.5, 3.0)
    f.set_xticks(np.arange(3), ["day 1", "day 7", "t50"])
    f.set_ylim(40, 72); f.set_ylabel("Pairs ordered right (%)")
    f.legend(loc="upper left", fontsize=6.5)
    f.set_title("Ranking in held-out studies", pad=6)
    panel_letter(f, "f", dx=-0.5)
    return fig


def fig_timeunit(per, day1, reported):
    """Q3: the published 'burst' and Peppas K against the same quantities computed with time in days or hours."""
    apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw=dict(wspace=0.45))
    bins = np.linspace(0, 1.1, 23)
    a.hist(day1, bins=bins, color=MID, alpha=0.9, label="24 h = day 1")
    a.hist(per["burst_t24_days"], bins=bins, histtype="step", color=DARK, lw=1.2, label="t = 24 read in days")
    a.axvline(reported["burst mean"], color="black", lw=1.0, ls="--")
    a.text(reported["burst mean"], 1.02, "reported\nmean", transform=a.get_xaxis_transform(), ha="center",
           va="bottom", fontsize=6.5)
    a.set_xlabel("Release fraction"); a.set_ylabel("Formulations"); a.set_ylim(0, 175)
    a.legend(loc="upper left", fontsize=6.5)
    a.set_title("'24 h burst'", pad=22)

    k = np.log10(per[["K_days", "K_hours"]].dropna())
    kb = np.linspace(-4.5, 0.5, 26)
    b.hist(k["K_hours"], bins=kb, color=MID, alpha=0.9, label="time in hours")
    b.hist(k["K_days"], bins=kb, histtype="step", color=DARK, lw=1.2, label="time in days")
    for col, ls in [("K_days", "-"), ("K_hours", ":")]:
        b.axvline(np.log10(per[col].mean()), color=GREY, lw=0.8, ls=ls)
    b.axvline(np.log10(reported["Peppas K mean"]), color="black", lw=1.0, ls="--")
    b.text(np.log10(reported["Peppas K mean"]), 1.02, "reported\nmean", transform=b.get_xaxis_transform(),
           ha="center", va="bottom", fontsize=6.5)
    b.set_xlabel("log10 Peppas K"); b.set_ylabel("Formulations")
    b.legend(loc="upper left", fontsize=6.5)
    b.set_title("Peppas K", pad=22)
    for ax, l in zip([a, b], "ab"):
        panel_letter(ax, l, dx=-0.22)
    return fig


def fig_summary(schemes, pair_summary, mult):
    """One-page summary: leaky vs grouped validation; within-study direction for polymer MW and particle size."""
    apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.1), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1.15]))
    short = {"F_day1": "day 1", "F_day7": "day 7", "log10_t50_day": "t50"}
    rf = schemes[schemes["model"] == "random forest"]
    for k, (sc, lab, col) in enumerate([("random 5-fold (leaky)", "random split (studies mixed)", LIGHT),
                                        ("grouped 5-fold", "whole studies held out", DARK)]):
        vals = [rf[(rf["target"] == t) & (rf["scheme"] == sc)]["R2_mean"].iloc[0] for t in short]
        a.bar(np.arange(3) + (k - 0.5) * 0.36, vals, 0.36, color=col, edgecolor=DARK, lw=0.5, label=lab)
    a.axhline(0, color=GREY, lw=0.7)
    a.set_xticks(np.arange(3), list(short.values())); a.set_ylim(0, 0.6)
    a.set_ylabel("R² (random forest)")
    a.legend(loc="upper right", fontsize=6.5)
    a.set_title("Held-out studies: little skill", pad=6)
    panel_letter(a, "a", dx=-0.3)

    ps = pair_summary[(pair_summary["pair_set"] == "strict") & (pair_summary["target"] == "F_day7")].set_index("variable")
    m = mult[mult["family"].str.startswith("A.")].set_index("test")
    rows = [("polymer MW", "polymer MW vs release at day 7", "Holm p"), ("particle size", "particle size vs release at day 7", "FDR q")]
    y = np.arange(len(rows))[::-1]
    for yi, (v, test, lab) in zip(y, rows):
        b.barh(yi + 0.18, ps.at[v, "studies_slower_with_higher_value"], 0.36, color=DARK)
        b.barh(yi - 0.18, ps.at[v, "studies_faster_with_higher_value"], 0.36, color=LIGHT)
        val = m.at[test, "p_holm"] if lab == "Holm p" else m.at[test, "q_bh"]
        b.text(ps.at[v, "studies_slower_with_higher_value"] + 0.6, yi + 0.18, f"{lab} = {val:.2f}", va="center",
               fontsize=6.5, color=GREY)
    b.set_yticks(y, ["higher\npolymer MW", "larger\nparticles"])
    b.set_xlim(0, 30); b.set_xlabel("Studies (matched pairs, release at day 7)")
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=DARK), plt.Rectangle((0, 0), 1, 1, color=LIGHT)],
             labels=["slower release", "faster release"], loc="lower right", fontsize=6.5)
    b.set_title("Within studies: mostly slower release", pad=6)
    panel_letter(b, "b", dx=-0.42)
    return fig
