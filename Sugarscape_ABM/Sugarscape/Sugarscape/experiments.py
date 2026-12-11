"""
experiments.py  --  Simulations, observations and "breaking the model"
======================================================================
6COM2012 Social and Collective Artificial Intelligence - Assignment

Covers
------
Task 2  Baseline simulations with 100 and 500 agents (CSV output).
Task 3  "Breaking the model": three modified-rule scenarios
        * Scenario 1 - vary the sugar regrowth rate
        * Scenario 2 - a fixed number of sugar patches that never regrow
        * Scenario 3 - change the agents' vision radius
        Every scenario is run with 100 AND 500 agents and is compared with
        the original model (baseline).

What the script produces (inside <output>/ next to this file)
-------------------------------------------------------------
csv/<run>_<N>agents.csv        per-agent position and sugar level at every step
                               (step, agent_id, x, y, sugar) - one file per run
csv/summary_metrics.csv        steady-state statistics (mean +/- sd of 10 seeds)
csv/all_runs_timeseries.csv    per-step population statistics of every replicate
figures/*.png                  figures used in the report

Reproducibility
---------------
Each configuration is repeated with N_REPS different random seeds.  The seed-0
replicate is the one written to the per-agent CSV file; all replicates
contribute to the summary statistics, which makes the conclusions robust
against the luck of a single random start.

Usage:   python experiments.py            (about 10-15 minutes on one core)
"""

import os

import matplotlib
matplotlib.use("Agg")                    # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sugarscape import Sugarscape

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
STEPS = 200                              # length of every simulation
N_REPS = 10                              # replicates (random seeds) per run
POPULATIONS = (100, 500)                 # the two agent populations of Task 2
STEADY_WINDOW = 50                       # last 50 steps = "steady state"

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(HERE, "csv")
FIG_DIR = os.path.join(HERE, "figures")

# Each experiment = (label used in plots/tables, keyword arguments for the world)
# The baseline uses the default parameters of sugarscape.Sugarscape:
# regrowth 1 sugar/step, vision 1-6, metabolism 1-4, initial sugar 5-25.
EXPERIMENTS = {
    "baseline":         ("Baseline (regrowth 1, vision 1-6)", {}),
    # Scenario 1: different sugar regrowth rates
    "s1_regrowth_0.1":  ("S1 regrowth 0.1", dict(regrowth_rate=0.1)),
    "s1_regrowth_0.5":  ("S1 regrowth 0.5", dict(regrowth_rate=0.5)),
    "s1_regrowth_2.0":  ("S1 regrowth 2.0", dict(regrowth_rate=2.0)),
    # Scenario 2: a fixed number of sugar patches that do not regrow
    "s2_fixed_400":     ("S2 400 non-regrowing patches", dict(n_fixed_patches=400)),
    "s2_fixed_800":     ("S2 800 non-regrowing patches", dict(n_fixed_patches=800)),
    # Scenario 3: different vision radii (fixed for every agent)
    "s3_vision_1":      ("S3 vision 1", dict(vision_range=1)),
    "s3_vision_10":     ("S3 vision 10", dict(vision_range=10)),
}

METRICS = ["mean_sugar", "gini", "starving_frac", "landscape_frac",
           "mean_move", "frac_on_rich", "nn_dist"]


# ---------------------------------------------------------------------------
# Running the simulations
# ---------------------------------------------------------------------------
def run_one(name, n_agents, seed, save_csv):
    """Run one replicate of experiment `name`; return its per-step metrics."""
    _, kwargs = EXPERIMENTS[name]
    world = Sugarscape(n_agents=n_agents, seed=seed, **kwargs)
    csv_path = os.path.join(CSV_DIR, f"{name}_{n_agents}agents.csv") if save_csv else None
    df = world.run(STEPS, csv_path=csv_path)
    df["experiment"], df["n_agents"], df["seed"] = name, n_agents, seed
    return df


def run_all():
    """Run every experiment x population x seed and return one big DataFrame."""
    frames = []
    for n_agents in POPULATIONS:
        for name in EXPERIMENTS:
            for seed in range(N_REPS):
                # Only the first replicate is saved as a per-agent CSV file.
                frames.append(run_one(name, n_agents, seed, save_csv=(seed == 0)))
            print(f"finished {name:18s} N={n_agents}", flush=True)
    return pd.concat(frames, ignore_index=True)


def summarise(all_runs):
    """Steady-state statistics: mean and sd (over seeds) of the last 50 steps."""
    late = all_runs[all_runs["step"] > STEPS - STEADY_WINDOW]
    # 1) average over the steady-state window inside every replicate ...
    per_seed = late.groupby(["experiment", "n_agents", "seed"])[METRICS].mean()
    # 2) ... then summarise the replicates.
    grouped = per_seed.groupby(["experiment", "n_agents"])
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_sd"))
    # keep the experiments in the order in which they were defined
    order = {k: i for i, k in enumerate(EXPERIMENTS)}
    summary = summary.reset_index()
    summary["order"] = summary["experiment"].map(order)
    return summary.sort_values(["n_agents", "order"]).drop(columns="order")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def band(ax, runs, col, label, **kw):
    """Plot the replicate mean of `col` against step with a +/- 1 sd band."""
    g = runs.groupby("step")[col]
    mean, sd = g.mean(), g.std()
    ax.plot(mean.index, mean.values, label=label, lw=1.6, **kw)
    ax.fill_between(mean.index, mean - sd, mean + sd, alpha=0.15)


def fig_landscape_and_positions(positions):
    """Figure 1: sugar landscape with agent positions at t = 0 and t = 200."""
    capacity = Sugarscape(n_agents=1, seed=0).capacity
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.6))
    for r, n_agents in enumerate(POPULATIONS):
        df = positions[n_agents]
        for c, step in enumerate((0, STEPS)):
            ax = axes[r, c]
            im = ax.imshow(capacity.T, origin="lower", cmap="YlOrBr", vmin=0, vmax=4)
            now = df[df["step"] == step]
            ax.scatter(now["x"], now["y"], s=7, c="#1f4e9c", edgecolors="none")
            ax.set_title(f"{n_agents} agents, step {step}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label="sugar capacity of a patch")
    fig.savefig(os.path.join(FIG_DIR, "fig1_landscape_positions.png"), dpi=170,
                bbox_inches="tight")
    plt.close(fig)


def fig_baseline_timeseries(all_runs):
    """Figure 2: how the baseline simulations evolve (100 vs 500 agents)."""
    panels = [("mean_sugar", "Mean sugar per agent"),
              ("starving_frac", "Share of agents with zero sugar"),
              ("gini", "Gini coefficient of agent sugar"),
              ("landscape_frac", "Sugar left on the landscape (fraction)")]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
    for ax, (col, title) in zip(axes.ravel(), panels):
        for n_agents in POPULATIONS:
            runs = all_runs[(all_runs.experiment == "baseline") & (all_runs.n_agents == n_agents)]
            band(ax, runs, col, f"{n_agents} agents")
        ax.set_title(title, fontsize=10); ax.set_xlabel("step"); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_baseline_timeseries.png"), dpi=170)
    plt.close(fig)


def fig_scenario(all_runs, names, fname):
    """Scenario figure: rows = population size, columns = three key metrics."""
    cols = [("mean_sugar", "Mean sugar per agent"),
            ("starving_frac", "Share of agents with zero sugar"),
            ("landscape_frac", "Sugar left on landscape (fraction)")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for r, n_agents in enumerate(POPULATIONS):
        for c, (col, title) in enumerate(cols):
            ax = axes[r, c]
            for name in names:
                runs = all_runs[(all_runs.experiment == name) & (all_runs.n_agents == n_agents)]
                band(ax, runs, col, EXPERIMENTS[name][0])
            ax.set_title(f"{title} ({n_agents} agents)", fontsize=8.5)
            ax.set_xlabel("step", fontsize=8); ax.grid(alpha=0.3)
            ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=170)
    plt.close(fig)


def fig_vision_maps(positions_by_run):
    """Figure 6: final positions (100 agents) for vision 1, baseline and 10."""
    capacity = Sugarscape(n_agents=1, seed=0).capacity
    names = ["s3_vision_1", "baseline", "s3_vision_10"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7))
    for ax, name in zip(axes, names):
        df = positions_by_run[name]
        last = df[df["step"] == STEPS]
        ax.imshow(capacity.T, origin="lower", cmap="YlOrBr", vmin=0, vmax=4)
        ax.scatter(last["x"], last["y"], s=9, c="#1f4e9c", edgecolors="none")
        ax.set_title(EXPERIMENTS[name][0] + ", step 200", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_vision_maps.png"), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    all_runs = run_all()
    all_runs.to_csv(os.path.join(CSV_DIR, "all_runs_timeseries.csv"), index=False,
                    float_format="%.4f")

    summary = summarise(all_runs)
    summary.to_csv(os.path.join(CSV_DIR, "summary_metrics.csv"), index=False,
                   float_format="%.4f")
    print(summary.round(3).to_string(index=False))

    # Re-load the saved per-agent CSV files to draw the position maps
    # (this also proves that the CSV files contain what the report claims).
    positions = {n: pd.read_csv(os.path.join(CSV_DIR, f"baseline_{n}agents.csv"))
                 for n in POPULATIONS}
    fig_landscape_and_positions(positions)
    fig_baseline_timeseries(all_runs)
    fig_scenario(all_runs, ["s1_regrowth_0.1", "s1_regrowth_0.5", "baseline",
                            "s1_regrowth_2.0"], "fig3_scenario1_regrowth.png")
    fig_scenario(all_runs, ["baseline", "s2_fixed_400", "s2_fixed_800"],
                 "fig4_scenario2_fixed_patches.png")
    fig_scenario(all_runs, ["s3_vision_1", "baseline", "s3_vision_10"],
                 "fig5_scenario3_vision.png")
    maps = {n: pd.read_csv(os.path.join(CSV_DIR, f"{n}_100agents.csv"))
            for n in ("s3_vision_1", "baseline", "s3_vision_10")}
    fig_vision_maps(maps)
    print("done")


if __name__ == "__main__":
    main()
