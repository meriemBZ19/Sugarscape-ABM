"""
sugarscape_model.py
===================
6COM2012 - Social and Collective Artificial Intelligence
Project: Collective and Social Intelligence in the Sugarscape Model

A from-scratch, pure-Python / NumPy implementation of the Sugarscape
agent-based model (Epstein & Axtell, 1996, "Growing Artificial Societies").

This file contains ONLY the model (environment, agents and rules).  The
experiments are in run_simulations.py and the analysis / figures are in
analysis.py.

Model components
----------------
1. ENVIRONMENT   : a bounded 50 x 50 grid.  Each cell has a sugar capacity
                   (two "sugar mountains") and, when trade is switched on,
                   a spice capacity (two further mountains) when the
                   two-good economy is switched on.  Resources are
                   eaten by agents and grow back by `growback` units per tick
                   up to the cell capacity.
2. AGENTS        : each agent has VISION (how far it can see along the four
                   compass directions), METABOLISM (how much it must eat per
                   tick), a WEALTH store (sugar, and spice if trade is on),
                   an AGE and a maximum lifespan.
3. RULES         : movement + harvesting (rule M), metabolism and starvation,
                   old-age death, reproduction with mutation, inheritance of
                   wealth, and sugar-spice trade based on the marginal rate
                   of substitution (MRS).

Every behaviour is controlled by a flag in `Config`, so the very same code
produces all of the experimental configurations used in the report.
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """All the parameters of one simulation run (one 'experimental condition')."""

    # --- identification ---------------------------------------------------
    name: str = "A_base"            # short code used for file names
    label: str = "Base"             # human-readable label used in plots
    seed: int = 42                  # random seed -> reproducible runs

    # --- environment ------------------------------------------------------
    grid_size: int = 50             # grid is grid_size x grid_size
    growback: int = 1               # resource units regrown per tick per cell
    terrace_radii: Tuple[int, ...] = (7, 13, 19, 25)  # radii of the capacity-4/3/2/1 terraces

    # --- population -------------------------------------------------------
    n_agents: int = 100             # initial number of agents (brief: 100)
    n_steps: int = 300              # number of simulation ticks

    # --- agent attribute ranges (inclusive) -------------------------------
    vision_range: Tuple[int, int] = (1, 6)
    metabolism_range: Tuple[int, int] = (1, 4)
    endowment_range: Tuple[int, int] = (5, 25)       # initial wealth
    max_age_range: Tuple[int, int] = (60, 100)       # lifespan
    initial_age_range: Tuple[int, int] = (0, 30)     # initial ages desynchronise cohorts

    # --- optional social / economic behaviours (switches) -----------------
    enable_age_death: bool = False      # agents die when age >= their max age
    enable_reproduction: bool = False   # fertile, wealthy agents have children
    enable_inheritance: bool = False    # dead agents' wealth passes to children
    enable_spice: bool = False          # adds a 2nd resource (spice) that agents must eat
    enable_trade: bool = False          # sugar<->spice bargaining (implies spice)

    # --- reproduction parameters -----------------------------------------
    fertility_start_range: Tuple[int, int] = (12, 15)
    fertility_end_range: Tuple[int, int] = (40, 50)
    repro_wealth_factor: float = 2.0    # parent needs >= factor * its endowment
    repro_probability: float = 0.15     # chance per tick that an eligible agent breeds
    mutation_rate: float = 0.10         # chance that vision / metabolism mutates by +-1

    # --- data recording ---------------------------------------------------
    snapshot_every: int = 10            # save every agent's state every N ticks


# ---------------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def make_landscape(size: int, peaks: List[Tuple[int, int]],
                   radii: Tuple[int, ...] = (7, 13, 19, 25)) -> np.ndarray:
    """
    Build a resource-capacity map with 'mountains' around the given peaks.

    The capacity is 4 within radii[0] of a peak, 3 within radii[1], 2 within
    radii[2], 1 within radii[3] and 0 elsewhere (concentric terraces, as in the
    original Sugarscape).  Cells near several peaks take the higher value.
    (Smaller mountains were tried during development but starved the two-resource
    trade model to extinction, so the original-sized terraces are kept.)
    """
    cap = np.zeros((size, size), dtype=np.int64)
    xs, ys = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    for (px, py) in peaks:
        dist = np.sqrt((xs - px) ** 2 + (ys - py) ** 2)        # Euclidean distance
        level = np.zeros_like(cap)
        for lvl, r in zip((4, 3, 2, 1), radii):
            level[(dist <= r) & (level == 0)] = lvl            # first (inner) ring wins
        cap = np.maximum(cap, level)
    return cap


def gini(values) -> float:
    """
    Gini coefficient of a wealth distribution (0 = perfect equality,
    1 = one agent owns everything).  Uses the sorted-cumulative-sum formula.
    """
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2.0 * cum.sum() / cum[-1]) / n)


def top_share(values, fraction: float = 0.10) -> float:
    """Share of total wealth owned by the richest `fraction` of agents."""
    x = np.sort(np.asarray(values, dtype=float))[::-1]
    if len(x) == 0 or x.sum() <= 0:
        return 0.0
    k = max(1, int(math.ceil(fraction * len(x))))
    return float(x[:k].sum() / x.sum())


# ---------------------------------------------------------------------------
# 3. THE AGENT
# ---------------------------------------------------------------------------
class Agent:
    """A single Sugarscape citizen.  __slots__ keeps memory use small."""

    __slots__ = ("uid", "x", "y", "sugar", "spice", "vision", "ms", "mp",
                 "age", "max_age", "fert_start", "fert_end",
                 "endow_sugar", "endow_spice", "parent", "children")

    def __init__(self, uid, x, y, sugar, spice, vision, ms, mp,
                 age, max_age, fert_start, fert_end, parent=None):
        self.uid = uid                  # unique identifier
        self.x, self.y = x, y           # position on the grid
        self.sugar, self.spice = sugar, spice   # wealth stores
        self.vision = vision            # how many cells it can see (N,S,E,W)
        self.ms, self.mp = ms, mp       # sugar / spice metabolism per tick
        self.age = age                  # current age in ticks
        self.max_age = max_age          # dies of old age at this age (if enabled)
        self.fert_start = fert_start    # fertile window [fert_start, fert_end]
        self.fert_end = fert_end
        self.endow_sugar = sugar        # wealth at birth (used as breeding threshold)
        self.endow_spice = spice
        self.parent = parent            # uid of the parent (None for founders)
        self.children: List[int] = []   # uids of offspring (for inheritance)

    @property
    def wealth(self) -> float:
        """Total wealth.  Sugar and spice are weighted equally."""
        return self.sugar + self.spice

    def welfare(self, sugar: float, spice: float) -> float:
        """
        Cobb-Douglas welfare W = sugar^(ms/mt) * spice^(mp/mt) with
        mt = ms + mp (Epstein & Axtell).  It rewards a BALANCED stock of the two
        goods in proportion to the agent's needs, which is what drives trade.
        """
        mt = self.ms + self.mp
        return (max(sugar, 1e-9) ** (self.ms / mt)) * (max(spice, 1e-9) ** (self.mp / mt))

    def mrs(self) -> float:
        """
        Marginal rate of substitution of sugar for spice:
        (spice / spice-metabolism) / (sugar / sugar-metabolism).
        A HIGH MRS means the agent is short of sugar relative to its needs
        and so values sugar highly.
        """
        return (self.spice / self.mp) / (self.sugar / self.ms)


# ---------------------------------------------------------------------------
# 4. THE MODEL (environment + scheduler)
# ---------------------------------------------------------------------------
class SugarscapeModel:
    """Holds the grid, the agents, the update rules and the data recorders."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)         # single RNG => reproducibility
        self.t = 0                                 # current tick
        n = cfg.grid_size

        # --- environment ---------------------------------------------------
        # Sugar mountains in the north-east and south-west corners.
        self.sugar_cap = make_landscape(n, [(12, 38), (38, 12)], cfg.terrace_radii)
        self.sugar = self.sugar_cap.copy()
        # Two-good economy: agents need BOTH sugar and spice.  Trading implies it.
        self.two_goods = cfg.enable_spice or cfg.enable_trade
        # Spice mountains in the other two corners (only used in a two-good economy).
        if self.two_goods:
            self.spice_cap = make_landscape(n, [(12, 12), (38, 38)], cfg.terrace_radii)
        else:
            self.spice_cap = np.zeros((n, n), dtype=np.int64)
        self.spice = self.spice_cap.copy()

        # grid[x, y] = uid of the occupant or -1 when the cell is empty
        # (at most ONE agent per cell, as in the original model)
        self.grid = np.full((n, n), -1, dtype=np.int64)
        self.agents: Dict[int, Agent] = {}
        self.next_uid = 0

        # --- per-tick counters and data recorders ---------------------------
        self.births = self.deaths_starve = self.deaths_age = 0
        self.n_trades = 0
        self.price_sum = 0.0
        self.metrics: List[dict] = []              # one row per tick
        self.snapshots: List[dict] = []            # one row per agent per snapshot

        # --- create the founder population ---------------------------------
        free = [(x, y) for x in range(n) for y in range(n)]
        self.rng.shuffle(free)
        for _ in range(cfg.n_agents):
            x, y = free.pop()
            self._spawn_founder(x, y)

        self._record()                             # tick 0 data

    # ----------------------------------------------------------- creation
    def _spawn_founder(self, x: int, y: int) -> None:
        """Create one first-generation agent with random attributes."""
        c, r = self.cfg, self.rng
        a = Agent(
            uid=self.next_uid, x=x, y=y,
            sugar=r.randint(*c.endowment_range),
            spice=r.randint(*c.endowment_range) if self.two_goods else 0,
            vision=r.randint(*c.vision_range),
            ms=r.randint(*c.metabolism_range),
            mp=r.randint(*c.metabolism_range) if self.two_goods else 0,
            age=r.randint(*c.initial_age_range),
            max_age=r.randint(*c.max_age_range),
            fert_start=r.randint(*c.fertility_start_range),
            fert_end=r.randint(*c.fertility_end_range),
        )
        self.next_uid += 1
        self.agents[a.uid] = a
        self.grid[x, y] = a.uid

    # ------------------------------------------------------------ one tick
    def step(self) -> None:
        """Advance the whole model by one tick."""
        cfg = self.cfg
        self.births = self.deaths_starve = self.deaths_age = 0
        self.n_trades, self.price_sum = 0, 0.0

        # 1. The landscape regrows: +growback per cell, capped at the capacity.
        self.sugar = np.minimum(self.sugar_cap, self.sugar + cfg.growback)
        if self.two_goods:
            self.spice = np.minimum(self.spice_cap, self.spice + cfg.growback)

        # 2. Agents act one at a time in a fresh RANDOM order each tick
        #    (asynchronous update avoids ordering artefacts).
        order = list(self.agents.keys())
        self.rng.shuffle(order)
        for uid in order:
            a = self.agents.get(uid)
            if a is None:                  # may have been removed already
                continue
            self._move_and_harvest(a)      # rule M: look, move, eat
            if cfg.enable_trade:
                self._trade(a)             # bargain with the 4 neighbours
            a.sugar -= a.ms                # metabolism burns resources
            a.spice -= a.mp
            a.age += 1
            if self._check_death(a):       # starvation / old age
                continue
            if cfg.enable_reproduction:
                self._reproduce(a)         # new agents act from the NEXT tick

        self.t += 1
        self._record()

    def run(self) -> "SugarscapeModel":
        """Run the model for cfg.n_steps ticks and return itself."""
        for _ in range(self.cfg.n_steps):
            if not self.agents:            # whole population is extinct
                self._record_extinct_tail()
                break
            self.step()
        return self

    # ---------------------------------------------------- movement (rule M)
    def _move_and_harvest(self, a: Agent) -> None:
        """
        Sugarscape movement rule M:
          1. collect all UNOCCUPIED cells within `vision` along the 4 compass
             directions (plus the agent's own cell),
          2. pick the best one - most sugar (or highest welfare when trading),
          3. break ties by choosing the nearest cell, then at random,
          4. move there and eat everything on the cell.
        """
        n = self.cfg.grid_size
        two = self.two_goods
        candidates = [(a.x, a.y, 0)]                       # staying put is allowed
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for d in range(1, a.vision + 1):
                cx, cy = a.x + dx * d, a.y + dy * d
                if not (0 <= cx < n and 0 <= cy < n):      # bounded world: stop at edge
                    break
                if self.grid[cx, cy] == -1:                # cell must be empty
                    candidates.append((cx, cy, d))

        best_key, ties = None, []
        for cx, cy, d in candidates:
            if two:     # value of the cell = welfare after eating both resources
                score = a.welfare(a.sugar + self.sugar[cx, cy], a.spice + self.spice[cx, cy])
            else:       # value of the cell = amount of sugar on it
                score = int(self.sugar[cx, cy])
            key = (score, -d)                              # high score first, then near
            if best_key is None or key > best_key:
                best_key, ties = key, [(cx, cy)]
            elif key == best_key:
                ties.append((cx, cy))
        nx, ny = self.rng.choice(ties)                     # random tie-break

        # physically move the agent and update the occupancy grid
        self.grid[a.x, a.y] = -1
        a.x, a.y = nx, ny
        self.grid[nx, ny] = a.uid

        # harvest: the agent eats ALL resources on its new cell
        a.sugar += int(self.sugar[nx, ny])
        self.sugar[nx, ny] = 0
        if two:
            a.spice += int(self.spice[nx, ny])
            self.spice[nx, ny] = 0

    # ------------------------------------------------------------- trading
    def _neighbours(self, a: Agent) -> List[Agent]:
        """Agents standing on the four von-Neumann neighbour cells of `a`."""
        n = self.cfg.grid_size
        out = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cx, cy = a.x + dx, a.y + dy
            if 0 <= cx < n and 0 <= cy < n and self.grid[cx, cy] != -1:
                out.append(self.agents[int(self.grid[cx, cy])])
        return out

    def _trade(self, a: Agent) -> None:
        """Agent `a` bargains once with each neighbour (in random order)."""
        partners = self._neighbours(a)
        self.rng.shuffle(partners)
        for b in partners:
            self._bargain(a, b)

    def _bargain(self, a: Agent, b: Agent) -> None:
        """
        Epstein-Axtell bilateral sugar<->spice trade.

        * If the two MRS values differ, the agent with the HIGHER MRS values
          sugar more, so it BUYS sugar (pays spice); the other buys spice.
        * The price p (spice per sugar) is the geometric mean of the two MRS.
        * One round of trade moves a small bundle at price p.  It only happens
          if (i) both agents have enough to give, (ii) both agents' welfare
          strictly increases and (iii) the trade does not reverse the MRS
          ordering (otherwise the pair would oscillate forever).
        * Trading repeats until one of those conditions fails.
        """
        for _ in range(50):                                # safety cap on rounds
            ma, mb = a.mrs(), b.mrs()
            if abs(ma - mb) < 1e-12:                       # same valuation: nothing to gain
                return
            buyer, seller = (a, b) if ma > mb else (b, a)  # buyer wants sugar
            p = math.sqrt(ma * mb)                         # bargained price
            if p >= 1:                                     # p spice for 1 sugar
                sugar_amt, spice_amt = 1, int(round(p))
            else:                                          # 1 spice for 1/p sugar
                sugar_amt, spice_amt = int(round(1.0 / p)), 1
            # (i) feasibility: neither side may be left with nothing
            if seller.sugar - sugar_amt < 1 or buyer.spice - spice_amt < 1:
                return
            # (ii) welfare must rise for BOTH sides
            w_buyer_new = buyer.welfare(buyer.sugar + sugar_amt, buyer.spice - spice_amt)
            w_seller_new = seller.welfare(seller.sugar - sugar_amt, seller.spice + spice_amt)
            if w_buyer_new <= buyer.welfare(buyer.sugar, buyer.spice):
                return
            if w_seller_new <= seller.welfare(seller.sugar, seller.spice):
                return
            # (iii) MRS must not cross over after the exchange
            new_mb = ((buyer.spice - spice_amt) / buyer.mp) / ((buyer.sugar + sugar_amt) / buyer.ms)
            new_ms = ((seller.spice + spice_amt) / seller.mp) / ((seller.sugar - sugar_amt) / seller.ms)
            if new_mb < new_ms:
                return
            # execute the exchange and log it
            buyer.sugar += sugar_amt
            buyer.spice -= spice_amt
            seller.sugar -= sugar_amt
            seller.spice += spice_amt
            self.n_trades += 1
            self.price_sum += p

    # --------------------------------------------------------------- death
    def _check_death(self, a: Agent) -> bool:
        """Remove the agent if it starved or reached its maximum age."""
        cfg = self.cfg
        starved = a.sugar <= 0 or (self.two_goods and a.spice <= 0)
        too_old = cfg.enable_age_death and a.age >= a.max_age
        if not (starved or too_old):
            return False
        if starved:
            self.deaths_starve += 1
        else:
            self.deaths_age += 1
        if cfg.enable_inheritance:
            self._inherit(a)
        self.grid[a.x, a.y] = -1                           # free the cell
        del self.agents[a.uid]
        return True

    def _inherit(self, a: Agent) -> None:
        """Divide the dead agent's remaining wealth equally among living children."""
        heirs = [self.agents[c] for c in a.children if c in self.agents]
        if not heirs or (a.sugar <= 0 and a.spice <= 0):
            return                                         # no heirs: wealth vanishes
        share_sugar = max(a.sugar, 0) // len(heirs)
        share_spice = max(a.spice, 0) // len(heirs)
        for h in heirs:
            h.sugar += share_sugar
            h.spice += share_spice

    # -------------------------------------------------------- reproduction
    def _reproduce(self, a: Agent) -> None:
        """
        Asexual reproduction ('budding') with mutation.

        An agent breeds if it is inside its fertile age window, is wealthy
        (>= repro_wealth_factor x its birth endowment), wins a random
        probability test (so that births are spread out in time) and has an
        empty cell next to it.  The child receives a birth gift equal to the
        parent's own birth endowment, taken out of the parent's wealth, and
        inherits the parent's vision and metabolism - each mutating by +-1
        with probability `mutation_rate`.  This lets natural selection act.
        """
        c, r = self.cfg, self.rng
        if not (a.fert_start <= a.age <= a.fert_end):
            return
        need_sugar = c.repro_wealth_factor * a.endow_sugar
        need_spice = c.repro_wealth_factor * a.endow_spice
        if a.sugar < need_sugar or (self.two_goods and a.spice < need_spice):
            return
        if r.random() > c.repro_probability:
            return
        # find empty cells in the 8-cell Moore neighbourhood
        n = c.grid_size
        free = [(a.x + dx, a.y + dy)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if (dx or dy) and 0 <= a.x + dx < n and 0 <= a.y + dy < n
                and self.grid[a.x + dx, a.y + dy] == -1]
        if not free:
            return
        cx, cy = r.choice(free)

        def mutate(value, lo, hi):                         # +-1 with small probability
            if r.random() < c.mutation_rate:
                value += r.choice((-1, 1))
            return min(hi, max(lo, value))

        child = Agent(
            uid=self.next_uid, x=cx, y=cy,
            sugar=a.endow_sugar,                           # birth gift ...
            spice=a.endow_spice,
            vision=mutate(a.vision, *c.vision_range),      # ... and inherited genes
            ms=mutate(a.ms, *c.metabolism_range),
            mp=mutate(a.mp, *c.metabolism_range) if self.two_goods else 0,
            age=0,
            max_age=r.randint(*c.max_age_range),
            fert_start=r.randint(*c.fertility_start_range),
            fert_end=r.randint(*c.fertility_end_range),
            parent=a.uid,
        )
        a.sugar -= child.sugar                             # the gift is paid by the parent
        a.spice -= child.spice
        a.children.append(child.uid)
        self.next_uid += 1
        self.agents[child.uid] = child
        self.grid[cx, cy] = child.uid
        self.births += 1

    # ------------------------------------------------------ data recording
    def _record(self) -> None:
        """Store one row of aggregate statistics and (periodically) agent snapshots."""
        ags = list(self.agents.values())
        wealth = [a.wealth for a in ags]
        pop = len(ags)
        self.metrics.append({
            "step": self.t,
            "population": pop,
            "births": self.births,
            "deaths_starvation": self.deaths_starve,
            "deaths_old_age": self.deaths_age,
            "mean_wealth": float(np.mean(wealth)) if pop else 0.0,
            "median_wealth": float(np.median(wealth)) if pop else 0.0,
            "gini": gini(wealth) if pop > 1 else 0.0,
            "top10_share": top_share(wealth, 0.10) if pop else 0.0,
            "mean_vision": float(np.mean([a.vision for a in ags])) if pop else 0.0,
            "mean_metabolism": float(np.mean([a.ms for a in ags])) if pop else 0.0,
            "mean_age": float(np.mean([a.age for a in ags])) if pop else 0.0,
            "grid_sugar": int(self.sugar.sum()),
            "n_trades": self.n_trades,
            "mean_price": (self.price_sum / self.n_trades) if self.n_trades else float("nan"),
        })
        if self.t % self.cfg.snapshot_every == 0 or self.t == self.cfg.n_steps:
            for a in ags:
                self.snapshots.append({
                    "step": self.t, "agent_id": a.uid, "x": a.x, "y": a.y,
                    "sugar": a.sugar, "spice": a.spice, "wealth": a.wealth,
                    "vision": a.vision, "metabolism": a.ms,
                    "metabolism_spice": a.mp, "age": a.age,
                    "parent_id": -1 if a.parent is None else a.parent,
                })

    def _record_extinct_tail(self) -> None:
        """If everyone died early, pad the metrics with zero-population rows."""
        while self.t < self.cfg.n_steps:
            self.t += 1
            self.births = self.deaths_starve = self.deaths_age = 0
            self.n_trades, self.price_sum = 0, 0.0
            self._record()
