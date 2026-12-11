"""
analysis.py
===========
6COM2012 - Social and Collective Artificial Intelligence
Project: Collective and Social Intelligence in the Sugarscape Model

Reads the CSV files written by run_simulations.py, then
  1. builds the summary table (mean +- SD over repeated runs),
  2. runs Welch t-tests between neighbouring configurations,
  3. draws the figures used in the report (saved in ./figures).

Usage:   python analysis.py       (run AFTER run_simulations.py)
"""

import os

import matplotlib
matplotlib.use("Agg")                       # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from sugarscape_model import make_landscape, Config

DATA_DIR, FIG_DIR = "data", "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# (file code, short label, colour) - colours chosen to be colour-blind safe
CONFIGS = [
    ("A_base",        "A: Base",                 "#0072B2"),
    ("B_repro_death", "B: Repro + death",        "#E69F00"),
    ("C_inheritance", "C: B + inheritance",      "#009E73"),
    ("D_spice",       "D: C + spice, no trade",  "#666666"),
    ("E_trade",       "E: D + trade",            "#CC79A7"),
]

LATE_FROM = 200      # "late" window = ticks 200-300, after the initial transient

# Serif font so figure text matches the Times-style report
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# 1. Summary table and statistical tests
# ---------------------------------------------------------------------------
def late_means(multi: dict) -> pd.DataFrame:
    """
    Per-run averages over the late window (ticks 200-300).  Averaging over 100
    ticks removes the dependence on the exact phase of the population cycle
    that a single last-tick value would have.
    """
    cols = ["population", "gini", "top10_share", "mean_wealth", "median_wealth",
            "mean_vision", "mean_metabolism"]
    frames = []
    for code, _, _ in CONFIGS:
        d = multi[code]
        late = d[d.step >= LATE_FROM].groupby("seed")[cols].mean().reset_index()
        late.insert(0, "config", code)
        frames.append(late)
    return pd.concat(frames, ignore_index=True)


def summary_table(late: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Mean +- SD (over repeated runs) of the late-window statistics."""
    fmt = {"population": "{:.0f} ± {:.0f}", "gini": "{:.2f} ± {:.2f}",
           "top10_share": "{:.2f} ± {:.2f}", "mean_wealth": "{:.1f} ± {:.1f}",
           "median_wealth": "{:.1f} ± {:.1f}",
           "mean_vision": "{:.2f} ± {:.2f}", "mean_metabolism": "{:.2f} ± {:.2f}"}
    rows = []
    for code, label, _ in CONFIGS:
        d = late[late.config == code]
        row = {"config": label, "runs": len(d)}
        for c, f in fmt.items():
            row[c] = f.format(d[c].mean(), d[c].std())
        t = summary[summary.config == code].total_trades
        row["total_trades"] = f"{t.mean():.0f} ± {t.std():.0f}"
        rows.append(row)
    return pd.DataFrame(rows)


def welch_tests(late: pd.DataFrame) -> str:
    """Welch t-tests (unequal variances) between neighbouring configurations."""
    lines = []
    for (c1, l1, _), (c2, l2, _) in zip(CONFIGS[:-1], CONFIGS[1:]):
        for metric in ("gini", "top10_share", "population", "mean_wealth"):
            a = late[late.config == c1][metric].dropna()
            b = late[late.config == c2][metric].dropna()
            t, p = ttest_ind(a, b, equal_var=False)
            lines.append(f"{metric:12s} {l1:24s} vs {l2:24s} t = {t:7.2f}  p = {p:.4g}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Figure 1: time series averaged over the repeated runs
# ---------------------------------------------------------------------------
def figure_time_series(multi: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.3))
    panels = [("population", "Population size"),
              ("gini", "Gini coefficient of wealth"),
              ("mean_metabolism", "Mean metabolism"),
              ("mean_vision", "Mean vision")]
    for ax, (col, title) in zip(axes.ravel(), panels):
        for code, label, colour in CONFIGS:
            g = multi[code].groupby("step")[col]
            mean, sd = g.mean(), g.std()
            ax.plot(mean.index, mean.values, color=colour, lw=1.4, label=label)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=colour, alpha=0.15, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Tick")
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(f"{FIG_DIR}/fig1_time_series.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Figure 2: Lorenz curves, spatial pattern, final-Gini box plot
# ---------------------------------------------------------------------------
def lorenz(values):
    """Return the Lorenz curve points (cumulative population share vs wealth share)."""
    x = np.sort(np.asarray(values, float))
    cum = np.insert(np.cumsum(x) / x.sum(), 0, 0.0)
    return np.linspace(0, 1, len(cum)), cum


def figure_distribution(late: pd.DataFrame, agents: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35))

    # (a) Lorenz curves of the final main-run population
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--", label="Equality")
    for code, label, colour in CONFIGS:
        df = agents[code]
        final = df[df.step == df.step.max()]
        px, py = lorenz(final.wealth)
        ax.plot(px, py, color=colour, lw=1.3, label=label[0])
    ax.set_title("(a) Lorenz curves, tick 300")
    ax.set_xlabel("Cumulative share of agents")
    ax.set_ylabel("Cumulative share of wealth")
    ax.legend(frameon=False, loc="upper left")

    # (b) where the surviving agents of the base run live and how rich they are
    ax = axes[1]
    cfg = Config()
    sugar = make_landscape(cfg.grid_size, [(12, 38), (38, 12)], cfg.terrace_radii)
    ax.imshow(sugar.T, origin="lower", cmap="Oranges", alpha=0.55, vmin=0, vmax=5)
    df = agents["A_base"]
    final = df[df.step == df.step.max()]
    sc = ax.scatter(final.x, final.y, c=final.wealth, s=14, cmap="viridis",
                    edgecolors="k", linewidths=0.3)
    ax.set_title("(b) Config. A: wealth by location")
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6)

    # (c) late-window Gini of every repeated run
    ax = axes[2]
    data = [late[late.config == c].gini.values for c, _, _ in CONFIGS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops=dict(color="black", lw=1))
    for patch, (_, _, colour) in zip(bp["boxes"], CONFIGS):
        patch.set_facecolor(colour); patch.set_alpha(0.6)
    ax.set_xticklabels(["A", "B", "C", "D", "E"])
    ax.set_title("(c) Gini, ticks 200-300")
    ax.set_ylabel("Gini coefficient")
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig2_distribution.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main() -> None:
    summary = pd.read_csv(f"{DATA_DIR}/summary_final_state.csv")
    multi = {c: pd.read_csv(f"{DATA_DIR}/{c}_metrics_multiseed.csv") for c, _, _ in CONFIGS}
    agents = {c: pd.read_csv(f"{DATA_DIR}/{c}_agents.csv") for c, _, _ in CONFIGS}

    late = late_means(multi)
    table = summary_table(late, summary)
    table.to_csv(f"{DATA_DIR}/summary_table.csv", index=False)
    late.to_csv(f"{DATA_DIR}/summary_late_window.csv", index=False)
    tests = welch_tests(late)

    # extra descriptive numbers quoted in the report (main run, final tick)
    extra = []
    for code, label, _ in CONFIGS:
        df = agents[code]
        final = df[df.step == df.step.max()]
        w = np.sort(final.wealth.values)
        bottom50 = w[: len(w) // 2].sum() / w.sum()
        extra.append(f"{label:22s} n={len(w):4d}  bottom-50% share={bottom50:.3f}  "
                     f"mean/median={w.mean() / np.median(w):.2f}")
    # peak population timing in the main runs
    for code, label, _ in CONFIGS:
        m = pd.read_csv(f"{DATA_DIR}/{code}_metrics.csv")
        extra.append(f"{label:22s} peak pop={m.population.max()} at tick {m.population.idxmax()}; "
                     f"mean price (trade ticks)={m.mean_price.mean():.2f}")

    with open(f"{DATA_DIR}/analysis_results.txt", "w") as f:
        f.write("SUMMARY (mean ± SD over repeated runs; ticks 200-300 averaged)\n")
        f.write(table.to_string(index=False) + "\n\nWELCH T-TESTS\n" + tests)
        f.write("\n\nMAIN-RUN DESCRIPTIVES\n" + "\n".join(extra) + "\n")
    print(open(f"{DATA_DIR}/analysis_results.txt").read())

    figure_time_series(multi)
    figure_distribution(late, agents)
    print("Figures saved in ./" + FIG_DIR)


if __name__ == "__main__":
    main()
