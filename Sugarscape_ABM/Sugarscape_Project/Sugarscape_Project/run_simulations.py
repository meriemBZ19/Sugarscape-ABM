"""
run_simulations.py
==================
6COM2012 - Social and Collective Artificial Intelligence
Project: Collective and Social Intelligence in the Sugarscape Model

Runs every experimental configuration and saves the results to CSV files in
the ./data folder.

Five configurations are run, each one adding exactly ONE mechanism to the
previous one so that the effect of every mechanism can be isolated:

    A_base          100 agents, sugar only, death by starvation only
                    (no reproduction, no old-age death, no trade)
    B_repro_death   A + old-age death + reproduction (with mutation)
    C_inheritance   B + inheritance of wealth by children
    D_spice         C + a second resource (spice): agents need sugar AND spice,
                    but cannot exchange them (control for the trade experiment)
    E_trade         D + sugar<->spice bargaining (trade)

For every configuration two kinds of run are made:
    * ONE detailed "main" run (seed 42): every agent's position, sugar, spice,
      vision, metabolism and age is saved every 10 ticks, together with the
      per-tick aggregate metrics.
    * N_SEEDS repeated runs (seeds 0..N_SEEDS-1): per-tick metrics for every
      seed plus a final-state summary, so that results can be tested
      statistically rather than judged from a single random run.

Usage:   python run_simulations.py            (default: 10 seeds)
         python run_simulations.py --seeds 5
"""

import argparse
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sugarscape_model import Config, SugarscapeModel

DATA_DIR = "data"
MAIN_SEED = 42

# ---------------------------------------------------------------------------
# The experimental design: each configuration adds ONE mechanism to the last
# ---------------------------------------------------------------------------
CONFIGS = [
    Config(name="A_base", label="A: Base"),
    Config(name="B_repro_death", label="B: Reproduction + death",
           enable_age_death=True, enable_reproduction=True),
    Config(name="C_inheritance", label="C: B + inheritance",
           enable_age_death=True, enable_reproduction=True,
           enable_inheritance=True),
    Config(name="D_spice", label="D: C + spice, no trade",
           enable_age_death=True, enable_reproduction=True,
           enable_inheritance=True, enable_spice=True),
    Config(name="E_trade", label="E: D + trade",
           enable_age_death=True, enable_reproduction=True,
           enable_inheritance=True, enable_trade=True),
]


def final_summary(model: SugarscapeModel, seed: int) -> dict:
    """
    Collect the end-of-run statistics of one simulation (one row of the
    summary CSV).  Includes the rank correlation between each agent's traits
    (vision, metabolism) and its wealth, which shows WHAT drives inequality.
    """
    last = model.metrics[-1]
    agents = list(model.agents.values())
    row = {
        "config": model.cfg.name, "seed": seed,
        "final_population": last["population"],
        "peak_population": max(m["population"] for m in model.metrics),
        "gini": last["gini"], "top10_share": last["top10_share"],
        "mean_wealth": last["mean_wealth"], "median_wealth": last["median_wealth"],
        "mean_vision": last["mean_vision"], "mean_metabolism": last["mean_metabolism"],
        "total_births": sum(m["births"] for m in model.metrics),
        "total_starvation_deaths": sum(m["deaths_starvation"] for m in model.metrics),
        "total_old_age_deaths": sum(m["deaths_old_age"] for m in model.metrics),
        "total_trades": sum(m["n_trades"] for m in model.metrics),
        "vision_wealth_rho": np.nan, "metabolism_wealth_rho": np.nan,
    }
    if len(agents) > 5:                    # correlations need a few agents
        wealth = [a.wealth for a in agents]
        row["vision_wealth_rho"] = spearmanr([a.vision for a in agents], wealth)[0]
        row["metabolism_wealth_rho"] = spearmanr([a.ms for a in agents], wealth)[0]
    return row


def main(n_seeds: int) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    summaries = []

    for cfg in CONFIGS:
        # ---------------- 1. detailed main run (seed 42) -------------------
        t0 = time.time()
        model = SugarscapeModel(replace(cfg, seed=MAIN_SEED)).run()
        pd.DataFrame(model.snapshots).to_csv(
            f"{DATA_DIR}/{cfg.name}_agents.csv", index=False)        # positions + sugar
        pd.DataFrame(model.metrics).to_csv(
            f"{DATA_DIR}/{cfg.name}_metrics.csv", index=False)       # per-tick aggregates
        print(f"[{cfg.name}] main run (seed {MAIN_SEED}) done in {time.time() - t0:.1f}s "
              f"- final population {model.metrics[-1]['population']}", flush=True)

        # ---------------- 2. repeated runs over several seeds ---------------
        all_metrics = []
        for seed in range(n_seeds):
            t0 = time.time()
            m = SugarscapeModel(replace(cfg, seed=seed, snapshot_every=10 ** 9)).run()
            df = pd.DataFrame(m.metrics)
            df.insert(0, "seed", seed)
            all_metrics.append(df)
            summaries.append(final_summary(m, seed))
            print(f"[{cfg.name}] seed {seed:2d} done in {time.time() - t0:5.1f}s "
                  f"- population {m.metrics[-1]['population']:4d}, "
                  f"Gini {m.metrics[-1]['gini']:.3f}", flush=True)
        pd.concat(all_metrics).to_csv(
            f"{DATA_DIR}/{cfg.name}_metrics_multiseed.csv", index=False)

    pd.DataFrame(summaries).to_csv(f"{DATA_DIR}/summary_final_state.csv", index=False)
    print("All simulations finished.  CSV files are in ./" + DATA_DIR, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Sugarscape experiments.")
    parser.add_argument("--seeds", type=int, default=10,
                        help="number of repeated runs per configuration (default 10)")
    args = parser.parse_args()
    main(args.seeds)
