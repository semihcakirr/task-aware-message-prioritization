"""Static figures and summary tables (matplotlib -> PNG, Markdown).

Usage: python -m taskq.plots phase2

Style: one measure per panel (no dual axes), mean over seeds with 95 %
confidence intervals (Student t), fixed policy colours that never change
between figures, marker shapes as a second cue (print / colour-blind),
policy names written at the line ends, plus a numeric table next to every
figure.
"""
from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from .experiments import RESULTS  # noqa: E402

# Policy identity is fixed across every figure (validated categorical slots 1-4).
POLICY_STYLE = {
    "FIFO": {"color": "#257de0", "marker": "o"},
    "EDF": {"color": "#f47230", "marker": "s"},
    "Rule-based": {"color": "#00b894", "marker": "^"},
    "ML-assisted": {"color": "#f2a600", "marker": "D"},
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def mean_ci(x: pd.Series) -> tuple[float, float]:
    x = x.dropna()
    n = len(x)
    if n == 0:
        return math.nan, math.nan
    if n == 1:
        return float(x.mean()), 0.0
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(half)


def agg(df: pd.DataFrame, metric: str, by=("policy", "load")) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by)):
        m, h = mean_ci(g[metric])
        rows.append({**dict(zip(by, key)), "mean": m, "ci95": h, "n": len(g)})
    return pd.DataFrame(rows)


PANELS = [
    ("critical_miss_rate", "Critical (high) deadline-miss rate", True),
    ("p95_delay_s", "p95 message delay, all classes (s)", False),
    ("goodput_mbps", "Goodput: on-time payload (Mbit/s)", False),
    ("max_wait_low_s", "Longest wait of a low-priority message (s)", False),
]


def policy_panels(df: pd.DataFrame, title: str, path_png):
    policies = [p for p in POLICY_STYLE if p in set(df["policy"])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for ax, (metric, label, pct) in zip(axes.flat, PANELS):
        a = agg(df, metric)
        for pol in policies:
            s = a[a["policy"] == pol].sort_values("load")
            st = POLICY_STYLE[pol]
            k = 100 if pct else 1
            ax.errorbar(s["load"], s["mean"] * k, yerr=s["ci95"] * k, color=st["color"],
                        marker=st["marker"], markersize=6, linewidth=2, capsize=3,
                        markeredgecolor="white", markeredgewidth=0.8, label=pol)
        ax.set_title(label + (" (%)" if pct else ""), fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Offered load (mean arrival rate / mean link capacity)")
        ax.set_xticks(sorted(df["load"].unique()))
        ax.set_ylim(bottom=0)
    # direct labels at the line ends of the first panel (identity not by colour alone)
    a = agg(df, PANELS[0][0])
    ax0 = axes.flat[0]
    xmax = df["load"].max()
    ends = sorted(((a[(a.policy == p) & (a.load == xmax)]["mean"].iloc[0] * 100, p) for p in policies))
    last_y = -1e9
    ylim = ax0.get_ylim()[1]
    for y, pol in ends:  # nudge apart so labels never collide
        y_lab = max(y, last_y + 0.06 * ylim)
        ax0.annotate(pol, (xmax, y), xytext=(xmax + 0.03, y_lab), color=TEXT, fontsize=9,
                     va="center", annotation_clip=False)
        last_y = y_lab
    ax0.set_xlim(right=xmax + 0.17)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(policies), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.04, fontsize=12, color=TEXT)
    fig.text(0.5, -0.02, "Mean over seeds; error bars = 95 % confidence interval.",
             ha="center", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path_png)
    plt.close(fig)


def summary_table(df: pd.DataFrame, path_md):
    lines = []
    for metric, label, pct in PANELS + [("miss_rate_low", "Low-priority deadline-miss rate", True),
                                         ("throughput_mbps", "Throughput, all delivered payload (Mbit/s)", False)]:
        a = agg(df, metric)
        k = 100 if pct else 1
        loads = sorted(df["load"].unique())
        lines.append(f"### {label}{' (%)' if pct else ''}\n")
        lines.append("| Policy | " + " | ".join(f"load {l}" for l in loads) + " |")
        lines.append("|---|" + "---:|" * len(loads))
        for pol in [p for p in POLICY_STYLE if p in set(df["policy"])]:
            cells = []
            for l in loads:
                r = a[(a.policy == pol) & (a.load == l)].iloc[0]
                cells.append(f"{r['mean']*k:.2f} ± {r['ci95']*k:.2f}")
            lines.append(f"| {pol} | " + " | ".join(cells) + " |")
        lines.append("")
    n = df.groupby(["policy", "load"]).size().iloc[0]
    path_md.write_text(f"Mean ± 95 % CI half-width over {n} seeds.\n\n" + "\n".join(lines), encoding="utf-8")


def aging_tradeoff(df: pd.DataFrame, path_png):
    """x = longest low-priority wait, y = critical miss rate; one line per load."""
    loads = [0.5, 0.7, 0.9]
    shades = {0.5: "#9ec5f0", 0.7: "#4f97e6", 0.9: "#1a5aa6"}  # one hue, light -> dark = load
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for load in loads:
        d = df[df.load == load]
        cm = agg(d, "critical_miss_rate", by=("w_aging",)).sort_values("w_aging")
        mw = agg(d, "max_wait_low_s", by=("w_aging",)).sort_values("w_aging")
        ax.plot(mw["mean"], cm["mean"] * 100, color=shades[load], marker="o", markersize=6,
                linewidth=2, markeredgecolor="white", label=f"load {load}")
        if load == 0.9:  # annotate the weights once, on the most loaded curve
            for x, y, w in zip(mw["mean"], cm["mean"] * 100, cm["w_aging"]):
                ax.annotate(f"w={w:g}", (x, y), xytext=(5, 4), textcoords="offset points",
                            fontsize=8, color=TEXT2)
        ax.annotate(f"load {load}", (mw["mean"].iloc[0], cm["mean"].iloc[0] * 100),
                    xytext=(6, -10), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("Longest wait of a low-priority message (s)  ← less starvation")
    ax.set_ylabel("Critical deadline-miss rate (%)")
    ax.set_title("Rule-based scheduler: effect of the aging weight w (validation seeds)",
                 loc="left", fontsize=11, color=TEXT)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path_png)
    plt.close(fig)


def phase2():
    out = RESULTS / "phase2"
    base = pd.read_csv(out / "baselines_val.csv")
    policy_panels(base, "Baselines on validation seeds (FIFO, EDF, rule-based)", out / "fig_baselines_val.png")
    summary_table(base, out / "baselines_val_summary.md")
    aging_tradeoff(pd.read_csv(out / "aging_sweep_val.csv"), out / "fig_aging_tradeoff_val.png")
    print("written:", *sorted(p.name for p in out.iterdir()), sep="\n  ")


REF_STYLE = {  # reference policy of the model -> same colour as that policy elsewhere
    "rule": {"label": "trained under rule-based", **POLICY_STYLE["Rule-based"]},
    "fifo": {"label": "trained under FIFO", **POLICY_STYLE["FIFO"]},
}


def phase3():
    import json

    import joblib
    from sklearn.tree import plot_tree

    from .features import FEATURE_NAMES

    out = RESULTS / "phase3"
    refs = [r for r in REF_STYLE if (out / r / "metrics.json").exists()]

    # 1) reliability diagram (calibration) on validation seeds
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle="--")
    ax.annotate("perfect calibration", (0.62, 0.55), color=TEXT2, fontsize=8.5, rotation=38)
    for r in refs:
        c = pd.read_csv(out / r / "calibration_val.csv")
        st = REF_STYLE[r]
        ax.plot(c["mean_pred"], c["observed"], color=st["color"], marker=st["marker"],
                markersize=6, linewidth=2, markeredgecolor="white", label=st["label"])
    ax.set_xlabel("Predicted deadline-miss risk")
    ax.set_ylabel("Observed miss fraction")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_title("Decision tree calibration (validation seeds)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_calibration_val.png")
    plt.close(fig)

    # 2) ROC-AUC: tree vs slack heuristic, all candidates vs still-savable ones
    rows = []
    for r in refs:
        v = json.loads((out / r / "metrics.json").read_text())["validation"]
        rows += [
            (r, "all candidates", "slack heuristic", v["roc_auc_slack_heuristic"]),
            (r, "all candidates", "decision tree", v["roc_auc"]),
            (r, "est. slack ≥ 0 (still savable)", "slack heuristic", v["savable_subset"]["roc_auc_slack_heuristic"]),
            (r, "est. slack ≥ 0 (still savable)", "decision tree", v["savable_subset"]["roc_auc_tree"]),
        ]
    auc = pd.DataFrame(rows, columns=["ref", "subset", "predictor", "auc"])
    auc.to_csv(out / "auc_summary_val.csv", index=False)
    fig, axes = plt.subplots(1, len(refs), figsize=(4.6 * len(refs), 3.8), sharey=True, squeeze=False)
    for ax, r in zip(axes.flat, refs):
        d = auc[auc.ref == r]
        subsets = list(dict.fromkeys(d["subset"]))
        x = np.arange(len(subsets))
        for j, (pred, shade) in enumerate([("slack heuristic", "#b8b8b8"), ("decision tree", REF_STYLE[r]["color"])]):
            vals = [d[(d.subset == s) & (d.predictor == pred)]["auc"].iloc[0] for s in subsets]
            bars = ax.bar(x + (j - 0.5) * 0.36, vals, width=0.34, color=shade, label=pred,
                          edgecolor="white", linewidth=2)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=TEXT)
        ax.axhline(0.5, color=TEXT2, linewidth=1, linestyle="--")
        ax.text(x[-1] + 0.45, 0.51, "random", fontsize=8, color=TEXT2, ha="right")
        ax.set_xticks(x, subsets, fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_title(REF_STYLE[r]["label"], loc="left", fontsize=10, color=TEXT)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    axes.flat[0].set_ylabel("ROC-AUC (validation seeds)")
    fig.suptitle("Does the tree know more than 'estimated slack < 0'?", x=0.02, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "fig_auc_vs_slack_val.png")
    plt.close(fig)

    # 3) feature importance + top of the tree, deployed-reference model
    for r in refs:
        imp = pd.read_csv(out / r / "feature_importance.csv", index_col=0)["importance"].sort_values()
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.barh(imp.index, imp.values, color=REF_STYLE[r]["color"], height=0.6)
        for i, v in enumerate(imp.values):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlabel("Gini importance")
        ax.set_xlim(0, 1.05)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Feature importance ({REF_STYLE[r]['label']})", loc="left", fontsize=11, color=TEXT)
        fig.tight_layout()
        fig.savefig(out / r / "fig_feature_importance.png")
        plt.close(fig)

        model = joblib.load(out / r / "model.joblib")
        fig, ax = plt.subplots(figsize=(13, 5.5))
        plot_tree(model, max_depth=2, feature_names=list(FEATURE_NAMES), class_names=["on time", "miss"],
                  filled=False, impurity=False, proportion=True, rounded=True, precision=2, fontsize=9, ax=ax)
        ax.set_title(f"Top 3 levels of the decision tree ({REF_STYLE[r]['label']}; full depth "
                     f"{model.get_depth()}, {model.get_n_leaves()} leaves)", loc="left", fontsize=11, color=TEXT)
        fig.savefig(out / r / "fig_tree_top.png")
        plt.close(fig)
    print("written phase3 figures for:", refs)


DIFF_PANELS = [
    ("critical_miss_rate", "Critical miss rate (pp)", 100),
    ("miss_rate_low", "Low-priority miss rate (pp)", 100),
    ("goodput_mbps", "Goodput (Mbit/s)", 1),
    ("max_wait_low_s", "Longest low-priority wait (s)", 1),
]


def paired_diff_figure(pr: pd.DataFrame, title: str, path_png):
    """ML-assisted minus rule-based, per load: mean paired difference and 95 % CI."""
    d = pr[pr.comparison == "ML-assisted - Rule-based"]
    color = POLICY_STYLE["ML-assisted"]["color"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (metric, label, k) in zip(axes, DIFF_PANELS):
        s = d[d.metric == metric].sort_values("load")
        y = np.arange(len(s))
        lo, hi = s["ci95_low"] * k, s["ci95_high"] * k
        m = s["mean_diff"] * k
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.hlines(y, lo, hi, color=color, linewidth=2)
        ax.plot(m, y, "D", color=color, markersize=7, markeredgecolor="white")
        for yi, (mi, p) in enumerate(zip(m, s["wilcoxon_p"])):
            ax.annotate(f"{mi:+.2f}{' *' if p < 0.05 else ''}", (mi, yi), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(y, [f"load {l}" for l in s["load"]])
        ax.set_ylim(-0.6, len(s) - 0.3)
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
        ax.grid(axis="y", visible=False)
        span = max(abs(lo).max(), abs(hi).max()) * 1.25
        ax.set_xlim(-span, span)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.text(0.5, -0.04, "Paired difference over the same 20 test traces (ML-assisted − rule-based); bar = 95 % CI; "
             "* = Wilcoxon p < 0.05 (uncorrected). Negative = ML better for miss rates and wait; positive = ML better "
             "for goodput.", ha="center", fontsize=8.5, color=TEXT2, wrap=True)
    fig.tight_layout()
    fig.savefig(path_png)
    plt.close(fig)


def phase4():
    out = RESULTS / "phase4"
    for tag, title in [("test", "Final comparison on TEST seeds (20 per load)"),
                       ("test_shifted_link", "Unseen harsher link conditions, TEST seeds (20 per load)")]:
        d = out / tag
        df = pd.read_csv(d / "test_metrics.csv")
        policy_panels(df, title, d / "fig_four_policies.png")
        summary_table(df, d / "summary.md")
        paired_diff_figure(pd.read_csv(d / "paired_tests.csv"),
                           f"ML-assisted vs rule-based: {title.split(',')[0].split('(')[0].strip()}",
                           d / "fig_ml_vs_rule_paired.png")
    print("written phase4 figures")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["phase2", "phase3", "phase4"])
    a = p.parse_args(argv)
    {"phase2": phase2, "phase3": phase3, "phase4": phase4}[a.which]()


if __name__ == "__main__":
    main()
