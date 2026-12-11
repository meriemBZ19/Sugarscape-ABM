"""
sugarscape.py  --  Core Sugarscape model (Task 1: model implementation)
=======================================================================
6COM2012 Social and Collective Artificial Intelligence - Assignment

This module contains the *original* Sugarscape model that all other files
build upon.  It follows the spirit of Epstein & Axtell (1996):

    * a 2-D grid ("the Sugarscape") whose patches hold sugar,
    * agents with a position, a vision radius and a metabolism,
    * every time-step each agent (1) LOOKS for the richest visible patch,
      (2) MOVES there, (3) EATS all the sugar on it and (4) METABOLISES
      (loses a fixed amount of sugar),
    * sugar on every patch REGROWS at a fixed rate up to the patch capacity.

Design decisions (also explained in the report)
-----------------------------------------------
* Only ONE agent may occupy a patch at a time (as in the original model).
* Agents are activated in a RANDOM order every step so that no agent gets a
  permanent first-mover advantage.
* In this baseline model agents never die: when sugar reaches zero the agent
  simply stays at zero ("starving") and keeps moving.  Death, lifespan and
  reproduction are introduced later, in extensions.py (Task 4).
* Grid arrays are indexed [x, y].
* All randomness comes from one numpy Generator that is seeded, so every run
  is exactly reproducible.

The classes expose small "hook" methods (patch_values, create_agent,
snapshot_rows, ...) so that extensions.py can add new behaviour by
sub-classing instead of copying code.

Run `python sugarscape.py` for a quick self-test (100 agents, 50 steps).
"""

import csv
import os

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------
def gini(values):
    """Return the Gini coefficient of a set of non-negative values.

    0 = perfect equality (everybody owns the same), 1 = maximal inequality
    (one agent owns everything).  Used to measure wealth distribution.
    """
    v = np.sort(np.asarray(values, dtype=float))   # ascending order is required
    n = v.size
    if n == 0 or v.sum() == 0:                     # avoid division by zero
        return 0.0
    ranks = np.arange(1, n + 1)                    # 1..n
    # Standard rank-based formula for the Gini coefficient.
    return float((2.0 * np.sum(ranks * v)) / (n * v.sum()) - (n + 1.0) / n)


def build_sugar_landscape(width, height, peaks, max_capacity=4, sigma=7.0):
    """Create the sugar-capacity map: two smooth "sugar mountains".

    Each patch gets a capacity between 0 and `max_capacity`.  The capacity
    falls off with the distance to the nearest peak (Gaussian profile) and is
    rounded to whole sugar units, which gives the familiar concentric rings
    of the classic Sugarscape.

    Returns an array of shape (width, height).
    """
    xs = np.arange(width)[:, None]                 # column vector of x values
    ys = np.arange(height)[None, :]                # row vector of y values
    strength = np.zeros((width, height))
    for (px, py) in peaks:
        d2 = (xs - px) ** 2 + (ys - py) ** 2       # squared distance to the peak
        # np.maximum keeps the value of whichever peak is closest to the patch
        strength = np.maximum(strength, np.exp(-d2 / (2.0 * sigma ** 2)))
    return np.rint(max_capacity * strength).astype(float)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class Agent:
    """A single Sugarscape agent.

    Attributes
    ----------
    id         : unique integer identifier
    x, y       : current position on the grid
    vision     : how many patches away the agent can see (radius, in patches)
    metabolism : amount of sugar burned at the end of every step
    sugar      : sugar currently owned by the agent (its "wealth")
    last_move  : distance travelled in the most recent step (for statistics)
    """

    def __init__(self, agent_id, x, y, vision, metabolism, sugar):
        self.id = agent_id
        self.x = int(x)
        self.y = int(y)
        self.vision = int(vision)
        self.metabolism = float(metabolism)
        self.sugar = float(sugar)
        self.last_move = 0.0

    # -- perception ---------------------------------------------------------
    def patch_values(self, world, x0, x1, y0, y1):
        """Value the agent assigns to every patch of the window [x0:x1, y0:y1].

        In the original model the value of a patch is simply the sugar on it.
        Sub-classes (e.g. the trading agent) override this method.
        """
        return world.sugar[x0:x1, y0:y1]

    def nothing_to_gain(self, values, candidate, best):
        """True when no visible patch is worth moving to.

        In the original model this means "there is no sugar in sight".
        Sub-classes may redefine it (the trading agent compares welfare).
        """
        return best <= 0.0

    def look(self, world):
        """VISION rule: return the (x, y) of the best patch within vision.

        Candidate patches are all patches whose Euclidean distance from the
        agent is <= vision and that are not occupied by another agent (the
        agent's own patch is always a candidate, i.e. it may stay put).
        The best candidate has the highest value; ties are broken by choosing
        the closest patch, and remaining ties are broken at random.
        """
        v = self.vision
        # Clip the square window [x-v, x+v] x [y-v, y+v] to the grid borders.
        x0, x1 = max(0, self.x - v), min(world.width, self.x + v + 1)
        y0, y1 = max(0, self.y - v), min(world.height, self.y + v + 1)

        # Euclidean distance from the agent to every patch of the window.
        dx = np.arange(x0, x1)[:, None] - self.x
        dy = np.arange(y0, y1)[None, :] - self.y
        dist = np.hypot(dx, dy)

        # A patch is a candidate if it is inside the vision circle and free.
        free = ~world.occupied[x0:x1, y0:y1]       # '~' returns a copy, safe to edit
        free[self.x - x0, self.y - y0] = True      # the agent may stay where it is
        candidate = (dist <= v) & free

        # Rank candidate patches by value (non-candidates get -inf).
        values = np.where(candidate,
                          self.patch_values(world, x0, x1, y0, y1),
                          -np.inf)
        best = values.max()

        # EXPLORATION (design decision): if there is nothing to eat anywhere in
        # sight, staying put would doom the agent for ever (e.g. when it starts
        # in the empty "desert").  It therefore wanders one step to a random
        # free neighbouring patch (8-neighbourhood) to look for sugar.
        if self.nothing_to_gain(values, candidate, best):
            near = candidate & (dist <= 1.5)       # 8 neighbours + own patch
            near[self.x - x0, self.y - y0] = False # must actually move
            options = np.argwhere(near)
            if len(options) == 0:                  # completely boxed in: stay
                return self.x, self.y
            pick = options[world.rng.integers(len(options))]
            return x0 + int(pick[0]), y0 + int(pick[1])

        is_best = values == best                   # all patches tied for best value
        nearest = dist[is_best].min()              # tie-break 1: shortest distance
        is_best &= (dist == nearest)
        choices = np.argwhere(is_best)             # tie-break 2: random choice
        pick = choices[world.rng.integers(len(choices))]
        return x0 + int(pick[0]), y0 + int(pick[1])

    # -- action -------------------------------------------------------------
    def move(self, world, new_x, new_y):
        """MOVEMENT rule: relocate the agent to the chosen patch."""
        self.last_move = float(np.hypot(new_x - self.x, new_y - self.y))
        world.relocate(self, new_x, new_y)

    def harvest(self, world):
        """EAT: collect all sugar on the current patch (the patch becomes 0)."""
        self.sugar += world.sugar[self.x, self.y]
        world.sugar[self.x, self.y] = 0.0

    def metabolise(self):
        """METABOLISM rule: burn `metabolism` units of sugar (never below 0)."""
        self.sugar = max(0.0, self.sugar - self.metabolism)

    def step(self, world):
        """One full agent activation: look -> move -> eat -> metabolise."""
        new_x, new_y = self.look(world)
        self.move(world, new_x, new_y)
        self.harvest(world)
        self.metabolise()


# ---------------------------------------------------------------------------
# Sugarscape (the world)
# ---------------------------------------------------------------------------
class Sugarscape:
    """The 2-D grid world that holds the sugar and the agents.

    Parameters
    ----------
    width, height     : grid size (default 50 x 50 patches)
    n_agents          : number of agents created at t = 0
    regrowth_rate     : sugar units a patch regrows per step (up to capacity)
    vision_range      : int (all agents identical) or (low, high) inclusive
    metabolism_range  : int or (low, high) inclusive, sugar burned per step
    initial_sugar     : int or (low, high) inclusive, starting wealth
    n_fixed_patches   : number of sugar patches that NEVER regrow (Scenario 2)
    peaks             : coordinates of the two sugar mountains
    seed              : seed of the random number generator
    """

    def __init__(self, width=50, height=50, n_agents=100, regrowth_rate=1.0,
                 vision_range=(1, 6), metabolism_range=(1, 4),
                 initial_sugar=(5, 25), n_fixed_patches=0,
                 peaks=((15, 35), (35, 15)), max_capacity=4, seed=0):
        self.width, self.height = width, height
        self.regrowth_rate = float(regrowth_rate)
        self.vision_range = vision_range
        self.metabolism_range = metabolism_range
        self.initial_sugar = initial_sugar
        self.rng = np.random.default_rng(seed)     # single source of randomness
        self.t = 0                                 # current time-step

        # ---- landscape ----------------------------------------------------
        self.capacity = build_sugar_landscape(width, height, peaks, max_capacity)
        self.sugar = self.capacity.copy()          # every patch starts full

        # Scenario 2: choose a fixed number of sugar-bearing patches that do
        # not regrow once they have been eaten.
        self.no_regrow = np.zeros((width, height), dtype=bool)
        if n_fixed_patches > 0:
            rich = np.flatnonzero(self.capacity.ravel() > 0)   # flat indices
            chosen = self.rng.choice(rich, size=min(n_fixed_patches, rich.size),
                                     replace=False)
            self.no_regrow.ravel()[chosen] = True

        # ---- agents -------------------------------------------------------
        self.occupied = np.zeros((width, height), dtype=bool)   # fast lookup
        self.agent_grid = np.full((width, height), None, dtype=object)
        self.agents = []
        self.next_id = 0
        self.metrics = []                          # one dict per recorded step
        self._populate(n_agents)

    # -- helpers for drawing random attributes -------------------------------
    def draw(self, spec):
        """Draw an integer from `spec` (a fixed int or an inclusive range)."""
        if isinstance(spec, (tuple, list)):
            return int(self.rng.integers(spec[0], spec[1] + 1))
        return int(spec)

    def create_agent(self, x, y):
        """Factory method: build one agent with random attributes.

        Sub-classes override this to create richer agents.
        """
        agent = Agent(self.next_id, x, y,
                      vision=self.draw(self.vision_range),
                      metabolism=self.draw(self.metabolism_range),
                      sugar=self.draw(self.initial_sugar))
        self.next_id += 1
        return agent

    def _populate(self, n_agents):
        """Place `n_agents` agents on distinct random patches."""
        cells = self.rng.choice(self.width * self.height, size=n_agents,
                                replace=False)     # distinct => one agent / patch
        for c in cells:
            self.add_agent(self.create_agent(int(c // self.height),
                                             int(c % self.height)))

    # -- bookkeeping of agent positions -----------------------------------------
    def add_agent(self, agent):
        """Register an agent and mark its patch as occupied."""
        self.agents.append(agent)
        self.occupied[agent.x, agent.y] = True
        self.agent_grid[agent.x, agent.y] = agent

    def remove_agent(self, agent):
        """Remove an agent from the world (used by the extensions)."""
        self.occupied[agent.x, agent.y] = False
        self.agent_grid[agent.x, agent.y] = None
        self.agents.remove(agent)

    def relocate(self, agent, new_x, new_y):
        """Move an agent on the occupancy grids."""
        self.occupied[agent.x, agent.y] = False
        self.agent_grid[agent.x, agent.y] = None
        agent.x, agent.y = new_x, new_y
        self.occupied[new_x, new_y] = True
        self.agent_grid[new_x, new_y] = agent

    # -- sugar dynamics ------------------------------------------------------------
    def regrow(self):
        """REGROWTH rule: every patch regains `regrowth_rate` sugar up to its
        capacity, except the patches flagged as non-regrowing (Scenario 2)."""
        grown = np.minimum(self.capacity, self.sugar + self.regrowth_rate)
        self.sugar = np.where(self.no_regrow, self.sugar, grown)

    # -- simulation loop -------------------------------------------------------------
    def step(self):
        """Advance the whole world by one time-step."""
        self.t += 1
        # Random activation order: shuffle a copy of the agent list.
        order = self.rng.permutation(len(self.agents))
        snapshot = list(self.agents)               # agents list may change later
        for i in order:
            snapshot[i].step(self)
        self.regrow()                              # sugar regrows after all moves
        self.after_step()                          # hook for extensions

    def after_step(self):
        """Hook executed at the end of every step (empty in the base model)."""

    # -- data recording ----------------------------------------------------------------
    @staticmethod
    def csv_header():
        """Column names of the per-agent CSV file."""
        return ["step", "agent_id", "x", "y", "sugar"]

    def snapshot_rows(self):
        """One CSV row per living agent: step, id, position and sugar level."""
        return [[self.t, a.id, a.x, a.y, round(a.sugar, 3)] for a in self.agents]

    def record_metrics(self):
        """Compute population-level statistics for the current step."""
        sugars = np.array([a.sugar for a in self.agents])
        pos = np.array([[a.x, a.y] for a in self.agents], dtype=float)
        n = len(self.agents)
        m = {
            "step": self.t,
            "population": n,
            "mean_sugar": sugars.mean() if n else 0.0,        # average wealth
            "gini": gini(sugars),                             # wealth inequality
            "starving_frac": float((sugars <= 0).mean()) if n else 0.0,
            # share of the landscape's sugar that is currently standing
            "landscape_frac": float(self.sugar.sum() / self.capacity.sum()),
            "mean_move": float(np.mean([a.last_move for a in self.agents])) if n else 0.0,
        }
        if n:
            # share of agents standing on "rich" patches (capacity >= 3)
            m["frac_on_rich"] = float(
                (self.capacity[pos[:, 0].astype(int), pos[:, 1].astype(int)] >= 3).mean())
        else:
            m["frac_on_rich"] = 0.0
        # mean nearest-neighbour distance: small values = clustered population
        if n > 1:
            d = np.hypot(pos[:, None, 0] - pos[None, :, 0],
                         pos[:, None, 1] - pos[None, :, 1])
            np.fill_diagonal(d, np.inf)            # ignore distance to oneself
            m["nn_dist"] = float(d.min(axis=1).mean())
        else:
            m["nn_dist"] = float("nan")
        m.update(self.extra_metrics())             # extensions add their own
        self.metrics.append(m)

    def extra_metrics(self):
        """Hook for additional statistics (empty in the base model)."""
        return {}

    def run(self, n_steps, csv_path=None):
        """Run the simulation for `n_steps` and optionally save a CSV file.

        The CSV holds, for every step (0 = initial state), the position and
        sugar level of every agent.  Returns a DataFrame of per-step metrics.
        """
        self.metrics = []
        handle = writer = None
        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            handle = open(csv_path, "w", newline="")
            writer = csv.writer(handle)
            writer.writerow(self.csv_header())
        try:
            self.record_metrics()                  # state at t = 0
            if writer:
                writer.writerows(self.snapshot_rows())
            for _ in range(n_steps):
                self.step()
                self.record_metrics()
                if writer:
                    writer.writerows(self.snapshot_rows())
        finally:
            if handle:
                handle.close()
        return pd.DataFrame(self.metrics)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    world = Sugarscape(n_agents=100, seed=0)
    df = world.run(50, csv_path="selftest_output.csv")
    print(df[["step", "population", "mean_sugar", "gini", "starving_frac"]]
          .iloc[[0, 10, 25, 50]].round(3).to_string(index=False))
