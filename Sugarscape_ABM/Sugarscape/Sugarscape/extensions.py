"""
extensions.py  --  Modification exploration: social and economic behaviour
=========================================================================
6COM2012 Social and Collective Artificial Intelligence - Assignment (Task 4)

The original Sugarscape (sugarscape.py) is extended - by sub-classing, never by
copying - with three social / economic mechanisms:

  M1  AGENT LIFESPAN   every agent receives a maximum age (60-100 steps) and
                       dies when it reaches it OR when its sugar runs out.
  M2  REPRODUCTION     an agent that has accumulated enough sugar (and is old
                       enough) gives birth to a child on a neighbouring free
                       patch, paying the child's starting sugar.  The child
                       inherits the parent's vision and metabolism with a small
                       chance of mutation, so natural selection can act.
  M3  TRADE            a second resource, "spice", is added.  Agents need both
                       sugar and spice, and neighbouring agents bargain with
                       each other (Epstein & Axtell, 1996, chapter 4) whenever
                       a swap makes both of them better off.

Classes
-------
ExtendedAgent      agent with an age and a maximum age            (M1, M2)
MortalSugarscape   world with death and optional births           (M1, M2)
TradeAgent         agent that needs sugar AND spice and can trade  (M3)
TradeSugarscape    two-resource world with a bargaining mechanism  (M3)

Runs (each repeated with N_REPS seeds, seed 0 saved to csv/<run>.csv)
----------------------------------------------------------------------
mod_lifespan                 M1 only, 100 agents, no births
mod_lifespan_reproduction    M1 + M2, 100 agents
mod_trade_off                spice model, 400 agents, trading switched OFF (control)
mod_trade_on                 spice model, 400 agents, trading switched ON  (M3)

Usage:   python extensions.py   (run experiments.py first so that the baseline
                                 time series exist for the comparison plots)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sugarscape import Agent, Sugarscape, gini

STEPS = 300                  # modified simulations run longer: births, deaths
N_REPS = 10                  # and trade need time to reach a steady state
STEADY_WINDOW = 50

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(HERE, "csv")
FIG_DIR = os.path.join(HERE, "figures")


# ===========================================================================
# M1 + M2 : lifespan, starvation death and reproduction
# ===========================================================================
class ExtendedAgent(Agent):
    """Agent with an age and a maximum lifespan (M1) and a parent (M2)."""

    def __init__(self, agent_id, x, y, vision, metabolism, sugar,
                 max_age, parent_id=-1):
        super().__init__(agent_id, x, y, vision, metabolism, sugar)
        self.age = 0                       # steps lived so far
        self.max_age = int(max_age)        # death by old age at this age
        self.parent_id = parent_id         # -1 = member of the first generation

    def step(self, world):
        """Normal Sugarscape activation, followed by getting one step older."""
        super().step(world)
        self.age += 1


class MortalSugarscape(Sugarscape):
    """Sugarscape in which agents are mortal and (optionally) reproduce.

    Extra parameters
    ----------------
    max_age_range   : (low, high) inclusive range of the random maximum age
    reproduction    : switch M2 on/off
    fertile_age     : minimum age needed to reproduce
    repro_threshold : sugar an agent must own before it can reproduce
    child_endowment : sugar handed from the parent to the child at birth
    mutation_prob   : chance that vision / metabolism change by +-1 at birth
    """

    def __init__(self, max_age_range=(60, 100), reproduction=False,
                 fertile_age=15, repro_threshold=30, child_endowment=10,
                 mutation_prob=0.2, **kwargs):
        # These attributes are needed by create_agent(), which the parent
        # constructor calls, so they must be set BEFORE super().__init__().
        self.max_age_range = max_age_range
        self.reproduction = reproduction
        self.fertile_age = fertile_age
        self.repro_threshold = repro_threshold
        self.child_endowment = child_endowment
        self.mutation_prob = mutation_prob
        super().__init__(**kwargs)
        # per-step event counters (reset every step in after_step)
        self.births = self.deaths_starved = self.deaths_age = 0

    # -- agent creation ------------------------------------------------------
    def create_agent(self, x, y):
        """Create a first-generation agent with a random maximum age."""
        agent = ExtendedAgent(self.next_id, x, y,
                              vision=self.draw(self.vision_range),
                              metabolism=self.draw(self.metabolism_range),
                              sugar=self.draw(self.initial_sugar),
                              max_age=self.draw(self.max_age_range))
        self.next_id += 1
        return agent

    # -- life and death ------------------------------------------------------
    def after_step(self):
        """End of step: remove the dead, then let eligible agents reproduce."""
        self.births = self.deaths_starved = self.deaths_age = 0
        # --- M1: death ------------------------------------------------------
        for agent in list(self.agents):            # copy: we modify the list
            if agent.sugar <= 0:                   # ran out of sugar
                self.deaths_starved += 1
                self.remove_agent(agent)
            elif agent.age >= agent.max_age:       # reached maximum lifespan
                self.deaths_age += 1
                self.remove_agent(agent)
        # --- M2: reproduction -----------------------------------------------
        if self.reproduction:
            order = self.rng.permutation(len(self.agents))
            parents = list(self.agents)            # newborns will not breed now
            for i in order:
                self.try_reproduce(parents[i])

    def free_neighbours(self, x, y):
        """Free patches in the 8-neighbourhood of (x, y)."""
        cells = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if (dx or dy) and 0 <= nx < self.width and 0 <= ny < self.height \
                        and not self.occupied[nx, ny]:
                    cells.append((nx, ny))
        return cells

    def mutate(self, value, low, high):
        """With probability `mutation_prob` change a trait by +-1 (clipped)."""
        if self.rng.random() < self.mutation_prob:
            value += int(self.rng.choice((-1, 1)))
        return int(min(max(value, low), high))

    def try_reproduce(self, parent):
        """REPRODUCTION rule: wealthy, mature agents with room nearby give birth."""
        if parent.sugar < self.repro_threshold or parent.age < self.fertile_age:
            return
        spots = self.free_neighbours(parent.x, parent.y)
        if not spots:                              # nowhere to put the child
            return
        x, y = spots[self.rng.integers(len(spots))]
        child = ExtendedAgent(
            self.next_id, x, y,
            vision=self.mutate(parent.vision, 1, 10),        # inherited traits
            metabolism=self.mutate(int(parent.metabolism), 1, 4),
            sugar=self.child_endowment,
            max_age=self.draw(self.max_age_range),
            parent_id=parent.id)
        self.next_id += 1
        parent.sugar -= self.child_endowment       # the parent pays the endowment
        self.add_agent(child)
        self.births += 1

    # -- recording -----------------------------------------------------------
    @staticmethod
    def csv_header():
        return ["step", "agent_id", "x", "y", "sugar", "age", "vision",
                "metabolism", "parent_id"]

    def snapshot_rows(self):
        return [[self.t, a.id, a.x, a.y, round(a.sugar, 3), a.age, a.vision,
                 int(a.metabolism), a.parent_id] for a in self.agents]

    def extra_metrics(self):
        n = len(self.agents)
        return {
            "births": self.births,
            "deaths_starved": self.deaths_starved,
            "deaths_age": self.deaths_age,
            "mean_vision": float(np.mean([a.vision for a in self.agents])) if n else np.nan,
            "mean_metabolism": float(np.mean([a.metabolism for a in self.agents])) if n else np.nan,
            "mean_age": float(np.mean([a.age for a in self.agents])) if n else np.nan,
        }


# ===========================================================================
# M3 : two resources (sugar + spice) and trade
# ===========================================================================
class TradeAgent(Agent):
    """Agent that must collect BOTH sugar and spice to survive.

    The agent's satisfaction ("welfare") is the Cobb-Douglas function
        W(sugar, spice) = sugar^(m_s/m_t) * spice^(m_p/m_t),   m_t = m_s + m_p
    so an agent that burns spice faster than sugar values spice more.
    """

    def __init__(self, agent_id, x, y, vision, metabolism, sugar,
                 spice_metabolism, spice):
        super().__init__(agent_id, x, y, vision, metabolism, sugar)
        self.spice_metabolism = float(spice_metabolism)
        self.spice = float(spice)
        self.n_trades = 0                  # trades made over the agent's life

    def welfare(self, sugar, spice):
        """Welfare of holding `sugar` and `spice` (works for numpy arrays too)."""
        total = self.metabolism + self.spice_metabolism
        return (sugar ** (self.metabolism / total)) * \
               (spice ** (self.spice_metabolism / total))

    def mrs(self):
        """Marginal rate of substitution: how many units of spice the agent is
        willing to give for one unit of sugar.  A high value = the agent is
        short of sugar relative to its needs (it will BUY sugar)."""
        return (self.spice / self.spice_metabolism) / (self.sugar / self.metabolism)

    # -- overridden behaviour --------------------------------------------------
    def patch_values(self, world, x0, x1, y0, y1):
        """A patch is worth the welfare the agent would have AFTER eating there."""
        return self.welfare(self.sugar + world.sugar[x0:x1, y0:y1],
                            self.spice + world.spice[x0:x1, y0:y1])

    def nothing_to_gain(self, values, candidate, best):
        """No reason to move when every visible patch gives the same welfare."""
        return float(np.ptp(values[candidate])) == 0.0

    def harvest(self, world):
        """Eat both the sugar and the spice on the current patch."""
        super().harvest(world)
        self.spice += world.spice[self.x, self.y]
        world.spice[self.x, self.y] = 0.0

    def metabolise(self):
        """Burn sugar and spice (never below zero)."""
        super().metabolise()
        self.spice = max(0.0, self.spice - self.spice_metabolism)

    def step(self, world):
        """look -> move -> eat -> trade with neighbours -> metabolise."""
        new_x, new_y = self.look(world)
        self.move(world, new_x, new_y)
        self.harvest(world)
        if world.trade_enabled:
            world.trade_with_neighbours(self)
        self.metabolise()


class TradeSugarscape(Sugarscape):
    """Sugarscape with a second resource (spice) and a bargaining mechanism.

    The spice mountains are the mirror image of the sugar mountains, so sugar
    and spice are found in different regions and agents benefit from swapping.

    Extra parameters
    ----------------
    trade_enabled          : switch M3 on/off (off = control experiment)
    spice_metabolism_range : range of spice burned per step
    initial_spice          : range of the starting spice
    """

    MAX_TRADES_PER_PAIR = 25         # safety limit on repeated deals

    def __init__(self, trade_enabled=True, spice_metabolism_range=(1, 4),
                 initial_spice=(50, 100), **kwargs):
        self.trade_enabled = trade_enabled
        self.spice_metabolism_range = spice_metabolism_range
        self.initial_spice = initial_spice
        kwargs.setdefault("initial_sugar", (50, 100))
        super().__init__(**kwargs)
        # Spice landscape = sugar landscape mirrored in y (peaks move to the
        # opposite corners of the grid) and starts full.
        self.spice_capacity = np.fliplr(self.capacity).copy()
        self.spice = self.spice_capacity.copy()
        self.n0 = len(self.agents)                  # initial population size
        self.step_prices = []                       # trade prices in this step
        self.step_trades = 0

    def create_agent(self, x, y):
        agent = TradeAgent(self.next_id, x, y,
                           vision=self.draw(self.vision_range),
                           metabolism=self.draw(self.metabolism_range),
                           sugar=self.draw(self.initial_sugar),
                           spice_metabolism=self.draw(self.spice_metabolism_range),
                           spice=self.draw(self.initial_spice))
        self.next_id += 1
        return agent

    def regrow(self):
        """Sugar regrows as before; spice regrows at the same rate."""
        super().regrow()
        self.spice = np.minimum(self.spice_capacity, self.spice + self.regrowth_rate)

    # -- trade ---------------------------------------------------------------------
    def trade_with_neighbours(self, agent):
        """Let `agent` bargain with each agent on the four adjacent patches."""
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = agent.x + dx, agent.y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                other = self.agent_grid[nx, ny]
                if other is not None:
                    self.bargain(agent, other)

    def bargain(self, a, b):
        """Repeated trades between two agents, following Epstein & Axtell.

        1. Compare the two MRS values; if they are equal there is nothing to gain.
        2. The agent with the HIGHER MRS buys sugar (pays spice).  The price
           (spice per sugar) is the geometric mean of the two MRS values.
        3. If price > 1 one sugar is swapped for `price` spice, otherwise
           1/price sugar is swapped for one spice.
        4. The deal happens only if BOTH agents' welfare increases, both can
           afford it, and the MRS values do not cross over.
        The deal is repeated until one of those conditions fails.
        """
        for _ in range(self.MAX_TRADES_PER_PAIR):
            if min(a.sugar, a.spice, b.sugar, b.spice) <= 0:
                return
            mrs_a, mrs_b = a.mrs(), b.mrs()
            if mrs_a == mrs_b:
                return
            buyer, seller = (a, b) if mrs_a > mrs_b else (b, a)   # buyer of sugar
            price = float(np.sqrt(mrs_a * mrs_b))                 # spice per sugar
            if price > 1.0:
                sugar_q, spice_q = 1.0, price
            else:
                sugar_q, spice_q = 1.0 / price, 1.0
            # affordability: nobody may be left with nothing of a resource
            if seller.sugar <= sugar_q or buyer.spice <= spice_q:
                return
            # welfare of the two agents before and after the proposed deal
            b_new = buyer.welfare(buyer.sugar + sugar_q, buyer.spice - spice_q)
            s_new = seller.welfare(seller.sugar - sugar_q, seller.spice + spice_q)
            if b_new <= buyer.welfare(buyer.sugar, buyer.spice) or \
               s_new <= seller.welfare(seller.sugar, seller.spice):
                return
            # MRS must not cross over after the swap
            buyer_mrs_new = ((buyer.spice - spice_q) / buyer.spice_metabolism) / \
                            ((buyer.sugar + sugar_q) / buyer.metabolism)
            seller_mrs_new = ((seller.spice + spice_q) / seller.spice_metabolism) / \
                             ((seller.sugar - sugar_q) / seller.metabolism)
            if buyer_mrs_new < seller_mrs_new:
                return
            # --- carry out the exchange -----------------------------------------
            buyer.sugar += sugar_q
            buyer.spice -= spice_q
            seller.sugar -= sugar_q
            seller.spice += spice_q
            buyer.n_trades += 1
            seller.n_trades += 1
            self.step_trades += 1
            self.step_prices.append(price)

    # -- death -----------------------------------------------------------------------
    def after_step(self):
        """An agent dies as soon as it runs out of sugar OR spice."""
        for agent in list(self.agents):
            if agent.sugar <= 0 or agent.spice <= 0:
                self.remove_agent(agent)

    def step(self):
        self.step_prices, self.step_trades = [], 0     # reset per-step counters
        super().step()

    # -- recording ---------------------------------------------------------------------
    @staticmethod
    def csv_header():
        return ["step", "agent_id", "x", "y", "sugar", "spice", "vision",
                "sugar_metabolism", "spice_metabolism", "welfare", "n_trades"]

    def snapshot_rows(self):
        return [[self.t, a.id, a.x, a.y, round(a.sugar, 3), round(a.spice, 3),
                 a.vision, int(a.metabolism), int(a.spice_metabolism),
                 round(float(a.welfare(a.sugar, a.spice)), 3), a.n_trades]
                for a in self.agents]

    def extra_metrics(self):
        n = len(self.agents)
        prices = np.array(self.step_prices)
        wealth = [a.sugar + a.spice for a in self.agents]
        return {
            "survival": n / self.n0,
            "mean_spice": float(np.mean([a.spice for a in self.agents])) if n else np.nan,
            "mean_welfare": float(np.mean([a.welfare(a.sugar, a.spice)
                                           for a in self.agents])) if n else np.nan,
            "gini_wealth": gini(wealth),         # inequality of sugar + spice
            "n_trades": self.step_trades,
            "price": float(np.exp(np.mean(np.log(prices)))) if prices.size else np.nan,
            # coefficient of variation of the prices: falls as a market price emerges
            "price_cv": float(prices.std() / prices.mean()) if prices.size > 1 else np.nan,
        }


# ===========================================================================
# Experiments
# ===========================================================================
EXTENSION_RUNS = {
    "mod_lifespan": ("M1 lifespan only",
                     lambda seed: MortalSugarscape(n_agents=100, seed=seed,
                                                   reproduction=False)),
    "mod_lifespan_reproduction": ("M1 + M2 lifespan and reproduction",
                                  lambda seed: MortalSugarscape(n_agents=100, seed=seed,
                                                                reproduction=True)),
    "mod_trade_off": ("Two resources, no trade (control)",
                      lambda seed: TradeSugarscape(n_agents=400, seed=seed,
                                                   trade_enabled=False)),
    "mod_trade_on": ("M3 two resources with trade",
                     lambda seed: TradeSugarscape(n_agents=400, seed=seed,
                                                  trade_enabled=True)),
}


def run_all(n_reps=N_REPS, steps=STEPS):
    """Run all extension experiments; seed 0 of each is saved as a CSV file."""
    frames = []
    for name, (_, factory) in EXTENSION_RUNS.items():
        for seed in range(n_reps):
            world = factory(seed)
            path = os.path.join(CSV_DIR, f"{name}.csv") if seed == 0 else None
            df = world.run(steps, csv_path=path)
            df["experiment"], df["seed"] = name, seed
            frames.append(df)
        print("finished", name, flush=True)
    return pd.concat(frames, ignore_index=True)


def summarise(all_runs, cols):
    """Mean and sd over seeds of each metric averaged over the last 50 steps."""
    late = all_runs[all_runs["step"] > STEPS - STEADY_WINDOW]
    per_seed = late.groupby(["experiment", "seed"])[cols].mean()
    g = per_seed.groupby("experiment")
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    order = {k: i for i, k in enumerate(EXTENSION_RUNS)}
    out = out.reset_index()
    out["order"] = out["experiment"].map(order)
    return out.sort_values("order").drop(columns="order")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def band(ax, runs, col, label, **kw):
    """Replicate mean with a +/- 1 sd band."""
    g = runs.groupby("step")[col]
    mean, sd = g.mean(), g.std()
    ax.plot(mean.index, mean.values, label=label, lw=1.6, **kw)
    ax.fill_between(mean.index, mean - sd, mean + sd, alpha=0.15)


def fig_lifespan_reproduction(all_runs):
    """Figure 7: population, inequality and evolving traits for M1 and M2."""
    baseline_path = os.path.join(CSV_DIR, "all_runs_timeseries.csv")
    base = None
    if os.path.exists(baseline_path):               # produced by experiments.py
        b = pd.read_csv(baseline_path)
        base = b[(b.experiment == "baseline") & (b.n_agents == 100)]
    panels = [("population", "Population size"),
              ("gini", "Gini coefficient of agent sugar"),
              ("mean_vision", "Mean vision of living agents"),
              ("mean_metabolism", "Mean metabolism of living agents")]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2))
    for ax, (col, title) in zip(axes.ravel(), panels):
        for name in ("mod_lifespan", "mod_lifespan_reproduction"):
            band(ax, all_runs[all_runs.experiment == name], col, EXTENSION_RUNS[name][0])
        if base is not None and col in ("population", "gini"):
            band(ax, base, col, "Original model (100 agents)", color="gray", ls="--")
        ax.set_title(title, fontsize=10); ax.set_xlabel("step"); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig7_lifespan_reproduction.png"), dpi=170)
    plt.close(fig)


def fig_trade(all_runs):
    """Figure 9: effect of trade on survival, welfare, inequality and prices."""
    panels = [("survival", "Share of initial agents alive"),
              ("mean_welfare", "Mean welfare of living agents"),
              ("gini_wealth", "Gini of sugar + spice"),
              ("n_trades", "Trades per step"),
              ("price", "Mean trade price (spice per sugar)"),
              ("price_cv", "Price dispersion (coefficient of variation)")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8))
    for ax, (col, title) in zip(axes.ravel(), panels):
        for name in ("mod_trade_off", "mod_trade_on"):
            runs = all_runs[all_runs.experiment == name]
            if col in ("n_trades", "price", "price_cv") and name == "mod_trade_off":
                continue                              # no trades without trade
            band(ax, runs, col, EXTENSION_RUNS[name][0])
        ax.set_title(title, fontsize=9); ax.set_xlabel("step", fontsize=8)
        ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig9_trade.png"), dpi=170)
    plt.close(fig)


def fig_maps():
    """Figure 8: spatial structure at the end of the lifespan+reproduction run
    and of the trade run (positions loaded from the saved CSV files)."""
    sugar_cap = Sugarscape(n_agents=1, seed=0).capacity
    repro = pd.read_csv(os.path.join(CSV_DIR, "mod_lifespan_reproduction.csv"))
    trade = pd.read_csv(os.path.join(CSV_DIR, "mod_trade_on.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    last = repro[repro.step == repro.step.max()]
    axes[0].imshow(sugar_cap.T, origin="lower", cmap="YlOrBr", vmin=0, vmax=4)
    axes[0].scatter(last.x, last.y, s=8, c="#1f4e9c", edgecolors="none")
    axes[0].set_title(f"Lifespan + reproduction, step {int(last.step.iloc[0])}", fontsize=9)
    # Trade map: sugar capacity in orange, spice capacity contours in green.
    mid = trade[trade.step == 100]
    axes[1].imshow(sugar_cap.T, origin="lower", cmap="YlOrBr", vmin=0, vmax=4)
    axes[1].contour(np.fliplr(sugar_cap).T, levels=[1, 3], colors=["#7fbf7b", "#1b7837"],
                    linewidths=1.0)
    axes[1].scatter(mid.x, mid.y, s=9, c="#1f4e9c", edgecolors="none")
    axes[1].set_title("Trade ON, step 100 (orange = sugar, green lines = spice)", fontsize=9)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig8_modified_maps.png"), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    all_runs = run_all()
    all_runs.to_csv(os.path.join(CSV_DIR, "extensions_timeseries.csv"), index=False,
                    float_format="%.4f")

    cols = ["population", "mean_sugar", "gini", "births", "deaths_starved", "deaths_age",
            "mean_vision", "mean_metabolism", "mean_age", "frac_on_rich", "nn_dist",
            "survival", "mean_spice", "mean_welfare", "gini_wealth", "n_trades",
            "price", "price_cv"]
    cols = [c for c in cols if c in all_runs.columns]
    summary = summarise(all_runs, cols)
    summary.to_csv(os.path.join(CSV_DIR, "extensions_summary.csv"), index=False,
                   float_format="%.4f")
    print(summary.round(3).T.to_string())

    fig_lifespan_reproduction(all_runs)
    fig_trade(all_runs)
    fig_maps()
    print("done")


if __name__ == "__main__":
    main()
