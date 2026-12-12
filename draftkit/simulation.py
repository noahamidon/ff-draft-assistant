"""Monte Carlo over the rest of the draft -- the strong recommendation engine.

For each candidate you could take right now:
  * simulate the remaining draft many times
  * opponents pick by sampling from ADP (softmax with temperature + noise),
    with a temperature that grows through the draft the way real drafts
    spread out around ADP
  * you fill your future picks greedily by marginal starting-lineup value
    (gain over replacement-level stand-ins), never stranding a starting slot
  * score the sim by your final optimal starting-lineup value
Every candidate is played through the SAME simulated drafts (common random
numbers: the noise is keyed by sim, pick and player), so the gap between two
candidates is a paired comparison and most Monte Carlo noise cancels.
Recommend the candidate with the best mean outcome; pick_probabilities and
pick_verdict turn the paired outcomes into a confidence read.

This naturally captures snake dynamics, positional runs, and scarcity without
hand-tuned heuristics -- it's "draft context" done properly.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import LeagueConfig
from .draft_state import DraftState
from .valuation import (_open_demand, lineup_thresholds, marginal_lineup_value,  # noqa: F401
                        optimal_lineup_value, replacement_levels, standins, survival_prob)

# Opponents: softmax over ADP with a temperature (in draft slots) that grows
# with the number of players already off the board, sampling from the first
# max(opp_pool, mult * T) players by ADP. Calibrated so whole simulated drafts
# spread around ADP like valuation.adp_spread: slot SD 2.2/5.8/12.5/20.1/24.6
# for ADP 0-12/12-36/36-72/72-120/120-180 (a fixed temp 5 gave 4.1/4.9/5.0/
# 5.1/5.1 -- too random in round 1, far too tight late).
OPP_T_BASE = 1.0
OPP_T_SLOPE = 0.22
OPP_T_MAX = 25.0
OPP_WINDOW_MULT = 3.0

FUTURE_HORIZON = 30   # future-you looks this deep on the ADP board
DEPTH_W = 0.15        # share of a player's points over replacement that counts as depth

# Confidence: P(best) adds this much independent model error (season points)
# to each candidate's EV on top of the paired Monte Carlo noise -- future-you
# and the rivals are approximations, so a 2-3 point edge is not "clear".
MODEL_SD = 8.0
MATERIALITY = 10.0    # season points: gaps below this are practically ties

LATE = ("K", "DST", "IDP")
_NO_ADP = 999.0


@dataclass
class SimResult:
    player_id: str
    name: str
    pos: str
    mean_value: float
    std_value: float
    n_sims: int


# ---------------------------------------------------------------------------
# Confidence from paired outcomes
# ---------------------------------------------------------------------------
def _values_matrix(sim_df: pd.DataFrame) -> Optional[np.ndarray]:
    """The (n_sims x n_candidates) paired outcomes simulate_candidates keeps in
    attrs, columns in sim_df's row order; None if they're not there."""
    attrs = getattr(sim_df, "attrs", {}) or {}
    vals, order = attrs.get("values"), attrs.get("order")
    if vals is None or order is None:
        return None
    col = {str(p): j for j, p in enumerate(order)}
    try:
        idx = [col[str(p)] for p in sim_df["player_id"]]
    except KeyError:
        return None
    # stored as nested lists; reshape so zero sims still gives (0, n) columns
    return np.asarray(vals, dtype=float).reshape(-1, len(order))[:, idx]


def _p_best(vals: np.ndarray, n_draws: int = 4000, seed: int = 0,
            model_sd: float = MODEL_SD) -> np.ndarray:
    """Share of draws in which each column has the highest EV. Each draw
    resamples the simulated drafts (rows, so candidates stay paired) and adds
    independent model error per candidate; exact ties split evenly."""
    n, c = vals.shape
    if c == 0:
        return np.zeros(0)
    if n == 0:
        return np.full(c, 1.0 / c)
    rng = np.random.default_rng(seed)
    draws = int(min(max(n_draws, 1), 5000))
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    means = (w @ vals) / n
    if model_sd > 0:
        means = means + rng.normal(0.0, model_sd, size=means.shape)
    top = means.max(axis=1, keepdims=True)
    tie = np.abs(means - top) <= 1e-9 * np.maximum(1.0, np.abs(top))
    return (tie / tie.sum(axis=1, keepdims=True)).mean(axis=0)


def pick_probabilities(sim_df: pd.DataFrame, n_samples: int = 20000, seed: int = 0) -> dict:
    """P(each candidate is the best pick), from the sim's paired outcomes.

    Resamples the simulated drafts (every candidate was scored on the same
    ones) and adds MODEL_SD of model error per candidate, then counts how
    often each has the highest expected final lineup. Big, clear gaps -> the
    top pick approaches ~100%; candidates within a few points of each other
    split it, which is exactly the confidence signal we want to surface.
    Without the paired outcomes it falls back to each mean's standard error.
    """
    if sim_df is None or sim_df.empty:
        return {}
    pids = [str(p) for p in sim_df["player_id"]]
    vals = _values_matrix(sim_df)
    if vals is not None:
        probs = _p_best(vals, n_samples, seed)
    else:
        rng = np.random.default_rng(seed)
        means = sim_df["mean_value"].to_numpy(dtype=float)
        n = sim_df["n_sims"].to_numpy(dtype=float) if "n_sims" in sim_df else np.ones(len(means))
        se = sim_df["std_value"].to_numpy(dtype=float) / np.sqrt(np.maximum(n, 1.0))
        sd = np.sqrt(se ** 2 + MODEL_SD ** 2)
        draws = rng.normal(means, sd, size=(min(n_samples, 20000), len(means)))
        probs = np.bincount(draws.argmax(axis=1), minlength=len(means)) / float(len(draws))
    return {pid: float(p) for pid, p in zip(pids, probs)}


def pick_verdict(sim_df: pd.DataFrame, materiality: float = MATERIALITY) -> dict:
    """The top pick's edge over the runner-up in season points, with the paired
    standard error, and a label: 'clear' when the gap is both material and
    well outside the noise, 'toss-up' when it's inside the noise or only a few
    points, otherwise 'lean'. `near` lists every candidate that close."""
    if sim_df is None or sim_df.empty:
        return {}
    df = sim_df.reset_index(drop=True)
    means = df["mean_value"].to_numpy(dtype=float)
    order = np.argsort(-means, kind="stable")
    top = int(order[0])
    out = {"top": str(df.loc[top, "player_id"]), "runner_up": None, "gap": float("inf"),
           "se": 0.0, "label": "clear", "near": [str(df.loc[top, "player_id"])]}
    if len(order) < 2:
        return out
    vals = _values_matrix(df)

    def gap_se(j: int):
        if vals is not None and len(vals) > 1:
            d = vals[:, top] - vals[:, j]
            return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
        n = df["n_sims"].to_numpy(dtype=float) if "n_sims" in df else np.ones(len(df))
        se = df["std_value"].to_numpy(dtype=float) / np.sqrt(np.maximum(n, 1.0))
        return float(means[top] - means[j]), float(math.hypot(se[top], se[j]))

    second = int(order[1])
    gap, se = gap_se(second)
    floor = max(2.0 * se, materiality / 3.0)
    label = ("toss-up" if gap < floor else
             "clear" if gap >= max(2.0 * se, materiality) else "lean")
    near = [str(df.loc[j, "player_id"]) for j in order
            if j == top or gap_se(int(j))[0] < max(2.0 * gap_se(int(j))[1], materiality / 3.0)]
    out.update(runner_up=str(df.loc[second, "player_id"]), gap=gap, se=se,
               label=label, near=near)
    return out


# ---------------------------------------------------------------------------
# Need + replacement helpers
# ---------------------------------------------------------------------------
def _make_need_ctx(config: LeagueConfig) -> dict:
    """Precompute the position requirements ONCE (recomputing the flex set on
    every need lookup was the main bottleneck)."""
    flex_elig = (
        set().union(*[e for _, e in config.flex_slots]) if config.flex_slots else set()
    )
    return {
        "starters": dict(config.starters),
        "flex_elig": flex_elig,
        "flex_count": config.flex_count,
    }


def _need_mult(ctx: dict, counts: dict, pos: str) -> float:
    """Positional-need multiplier using precomputed context. O(1), no allocs.
    0 for a position no lineup slot accepts (nobody drafts it)."""
    have = counts.get(pos, 0)
    req = ctx["starters"].get(pos, 0)
    if pos in LATE:
        if req == 0 and pos not in ctx["flex_elig"]:
            return 0.0
        return 0.5 if have < req else 0.10
    if req == 0 and pos not in ctx["flex_elig"]:
        return 0.0
    if have < req:
        return 3.0
    if pos in ctx["flex_elig"] and have < req + ctx["flex_count"]:
        return 1.3
    return 0.35


def _short(counts: Counter, config: LeagueConfig) -> bool:
    """True when these players can't fill every starting slot."""
    ded, caps, _ = _open_demand(config, [counts])
    return sum(ded.values()) + sum(caps) > 0


# ---------------------------------------------------------------------------
# The simulated draft board
# ---------------------------------------------------------------------------
class _Draft:
    """Board + pick schedule for simulating overall picks first..last.

    The board is a list of indices into ADP-sorted arrays, limited to players
    some lineup slot can use and capped to the realistically draftable pool
    (plus `extra_ids`, so every candidate/target is on it).
    """

    def __init__(self, state: DraftState, players: pd.DataFrame, config: LeagueConfig,
                 first: int, last: int, extra_ids=(), cap_min: int = 160, cap_pad: int = 40,
                 opp_temp: Optional[float] = None, opp_pool: int = 12):
        self.state, self.config = state, config
        self.ctx = _make_need_ctx(config)
        usable = {p for p, c in config.starters.items() if c > 0} | self.ctx["flex_elig"]
        avail = state.available(players)
        avail = avail[avail["pos"].isin(usable)].copy()
        avail["adp"] = pd.to_numeric(avail["adp"], errors="coerce").fillna(_NO_ADP)
        avail = avail.sort_values("adp", kind="stable")
        cap = min(len(avail), max(cap_min, (last - first + 1) + cap_pad))
        board = avail.head(cap)
        extra = {str(e) for e in extra_ids if e is not None} - set(board["player_id"].astype(str))
        if extra:
            more = avail[avail["player_id"].astype(str).isin(extra)]
            board = pd.concat([board, more]).sort_values("adp", kind="stable")
        self.frame = board
        self.pid = board["player_id"].astype(str).tolist()
        self.pos = board["pos"].tolist()
        self.proj = board["proj"].astype(float).tolist()
        self.name = board["name"].tolist()
        self.index = {p: i for i, p in enumerate(self.pid)}
        self.positions = sorted(set(self.pos))
        self.supply = Counter(self.pos)

        self.first, self.last = first, last
        self.reserved = state.reserved_overalls
        overs = np.arange(first, last + 1)
        self.clock = {int(o): state.team_on_clock(int(o)) for o in overs}
        res = np.array(sorted(self.reserved), dtype=float)
        ahead = (len(res) - np.searchsorted(res, overs, side="left")) if len(res) else 0
        n_gone = (overs - 1) + ahead
        if opp_temp is None:
            temp = np.minimum(OPP_T_MAX, OPP_T_BASE + OPP_T_SLOPE * n_gone)
            self.window = [max(opp_pool, int(OPP_WINDOW_MULT * t)) for t in temp]
        else:
            temp = np.full(len(overs), float(opp_temp))
            self.window = [opp_pool] * len(overs)
        adp = board["adp"].to_numpy(dtype=float)
        self._logit = -adp[None, :] / np.maximum(temp, 1e-6)[:, None]

        # log(need multiplier) by position and how many a team already has
        self._ln = {p: [math.log(m) if m > 0 else -math.inf
                        for m in (_need_mult(self.ctx, {p: h}, p) for h in range(26))]
                    for p in self.positions}

        self.repl, _ = replacement_levels(players, config)     # full pool: replacement floor
        self._tcache: Dict[int, Dict[str, float]] = {}
        self.meta: Dict[int, tuple] = {}
        self.phantoms: Dict[int, List[dict]] = {}

    def plan_me(self, me: int, now: int) -> None:
        """Per live pick of mine in the span: (picks I have left incl. this one,
        rival picks before my next one), and the stand-ins future-me measures
        gains against. A stand-in is replacement level, or less when the board
        is expected to run thin there: the expected best player at the
        position still on the board at my NEXT pick (survival_prob from ADP),
        so a position the market will strip (a 20-QB pool) isn't treated as
        always available."""
        state = self.state
        slots = list(state.live_picks_of(me, self.first))
        total = state.total_picks
        res = np.array(sorted(self.reserved), dtype=float)
        adp = self.frame["adp"].to_numpy(dtype=float)
        proj = np.asarray(self.proj, dtype=float)
        pos = np.asarray(self.pos)
        by_pos = {p: np.flatnonzero(pos == p)[np.argsort(-proj[pos == p], kind="stable")]
                  for p in self.positions}
        for k, o in enumerate(slots):
            if o > self.last:
                break
            nxt = slots[k + 1] if k + 1 < len(slots) else total + 1
            held = int(np.sum((res > o) & (res < nxt))) if len(res) else 0
            self.meta[o] = (len(slots) - k, (nxt - o - 1) - held)
            surv = survival_prob(adp, nxt, now)
            level = {}
            for p, idx in by_pos.items():
                sp = surv[idx]
                none_better = np.concatenate([[1.0], np.cumprod(1.0 - sp)[:-1]])
                level[p] = min(self.repl.get(p, 0.0), float(np.sum(proj[idx] * sp * none_better)))
            self.phantoms[o] = standins(self.config, level)

    # -- noise -------------------------------------------------------------
    def noise_rows(self, rng: np.random.Generator) -> List[List[float]]:
        """Per pick, each player's ADP logit plus Gumbel noise: the argmax of
        logit + log(need) over a window is one draw from the ADP x need
        softmax. The same rows serve every candidate (common random numbers)."""
        return (self._logit + rng.gumbel(size=self._logit.shape)).tolist()

    # -- opponents ---------------------------------------------------------
    def opp_pick(self, board: List[int], o: int, rows, counts: Counter) -> int:
        k = min(self.window[o - self.first], len(board))
        row = rows[o - self.first]
        ln = {p: tab[min(counts.get(p, 0), 25)] for p, tab in self._ln.items()}
        best, bj = -math.inf, -1
        pos = self.pos
        for j in range(k):
            i = board[j]
            v = row[i] + ln[pos[i]]
            if v > best:
                best, bj = v, j
        return bj if bj >= 0 else 0

    # -- future you --------------------------------------------------------
    def thresholds(self, key: int, o: int, my_rows: List[dict]) -> Dict[str, float]:
        """lineup_thresholds of my roster + pick o's stand-ins (cached by roster)."""
        ck = hash((key, o))
        t = self._tcache.get(ck)
        if t is None:
            t = lineup_thresholds(my_rows + self.phantoms[o], self.config, self.positions)
            self._tcache[ck] = t
        return t

    def my_pick(self, board: List[int], counts: Counter, t: Dict[str, float],
                picks_left: int, gap: int, supply: Counter,
                rivals: Optional[List[Counter]] = None) -> int:
        """Index (into board) of future-you's pick.

        Normally: the best gain in starting-lineup value over replacement-level
        stand-ins, plus a little depth (DEPTH_W of points over replacement),
        looking at the top projection per position in the next FUTURE_HORIZON
        by ADP. K/DST/IDP only while a slot is open. When the picks left only
        just cover the open starting slots, or an open position could run dry
        before your next turn (rivals' open slots there could take everyone
        left), take the best player who fills one (searching the whole board)."""
        cfg, ctx = self.config, self.ctx
        ded, caps, eligs = _open_demand(cfg, [counts])
        unmet = {p for p, n in ded.items() if n > 0}
        n_open = sum(ded.values()) + sum(caps)
        thin = set()
        for p in unmet:
            left = supply.get(p, 0)
            if left > gap:
                continue
            req = ctx["starters"].get(p, 0)
            if rivals is None or left <= sum(max(0, req - c.get(p, 0)) for c in rivals):
                thin.add(p)
        if thin:
            allowed = thin
        elif n_open and n_open >= picks_left:
            allowed = set(unmet)
            for c, e in zip(caps, eligs):
                if c > 0:
                    allowed |= e
        else:
            allowed = None

        pos, proj = self.pos, self.proj
        if allowed is not None:                  # fill a slot: the most points that start
            best, bj = -math.inf, -1
            for j, i in enumerate(board):
                if pos[i] in allowed and proj[i] > best:
                    best, bj = proj[i], j
            if bj >= 0:
                return bj

        st, flex = ctx["starters"], ctx["flex_elig"]
        repl = self.repl

        def ok(p: str) -> bool:
            if p in LATE:
                return p in unmet
            return st.get(p, 0) > 0 or p in flex

        for scan in (min(len(board), FUTURE_HORIZON), len(board)):
            top: Dict[str, int] = {}
            for j in range(scan):
                p = pos[board[j]]
                if ok(p) and (p not in top or proj[board[j]] > proj[board[top[p]]]):
                    top[p] = j
            if top:
                best, bj = -math.inf, -1
                for p, j in sorted(top.items(), key=lambda kv: kv[1]):
                    x = proj[board[j]]
                    sc = max(0.0, x - t.get(p, x)) + DEPTH_W * max(0.0, x - repl.get(p, 0.0))
                    if sc > best:
                        best, bj = sc, j
                return bj
        return 0


# ---------------------------------------------------------------------------
# "Will he be there at my next pick?"
# ---------------------------------------------------------------------------
def availability_until(
    state: DraftState,
    players: pd.DataFrame,
    config: LeagueConfig,
    until_overall: int,
    target_ids: list,
    n_sims: int = 300,
    seed: int = 0,
    take_now: Optional[str] = None,
) -> dict:
    """P(each target is still available at `until_overall`), with rivals
    drafting by the same ADP + need model as simulate_candidates.

    Simulates only the picks between now and `until_overall` (fast). Your own
    picks in that span are made: on your turn, `take_now` is the player you
    take now; without it, each target's odds assume you pass on HIM and take
    the first other target (so the first target's odds assume you take the
    second). Later picks of yours use the sim's future-you policy. Targets past
    the ADP-capped board are kept on it, so a deep target isn't reported as gone.
    """
    targets: List[str] = []
    for t in target_ids:
        if str(t) not in targets:
            targets.append(str(t))
    if not targets or until_overall <= state.next_overall:
        return {t: 1.0 for t in targets}

    first, last = state.next_overall, until_overall - 1
    d = _Draft(state, players, config, first, last,
               extra_ids=targets + ([str(take_now)] if take_now is not None else []),
               cap_min=80, cap_pad=60)
    me = state.my_team
    on_me = state.is_my_turn() and first not in d.reserved
    if on_me and take_now is not None:
        scenarios = [(str(take_now), None, targets)]
    elif on_me:
        alt = targets[1] if len(targets) > 1 else None
        scenarios = [(targets[0], None, targets[1:]), (alt, targets[0], [targets[0]])]
    else:
        scenarios = [(None, None, targets)]

    seed_counts = {tm: Counter() for tm in range(1, state.team_count + 1)}
    for tm, picks in state.rosters().items():
        seed_counts[tm] = Counter(pk.pos for pk in picks)
    proj_by_id = dict(zip(players["player_id"].astype(str), players["proj"].astype(float)))
    pos_by_id = dict(zip(players["player_id"].astype(str), players["pos"]))
    my_now = [{"pos": p.pos, "proj": proj_by_id.get(str(p.player_id), 0.0)} for p in state.my_roster()]
    d.plan_me(me, first)
    key0 = hash(tuple(sorted((r["pos"], r["proj"]) for r in my_now)))

    survived = Counter()
    for ss in np.random.SeedSequence(seed).spawn(n_sims):
        rows = d.noise_rows(np.random.default_rng(ss))   # shared by the scenarios
        for take, never, measure in scenarios:
            board = list(range(len(d.pid)))
            supply = Counter(d.supply)
            counts = {tm: Counter(c) for tm, c in seed_counts.items()}
            my_rows, key = list(my_now), key0
            for o in range(first, last + 1):
                if not board:
                    break
                if o in d.reserved:          # keeper already holds this slot
                    continue
                team = d.clock[o]
                if team == me:
                    i = None
                    if o == first and take is not None:
                        i = d.index.get(take)
                        if i is None:        # not draftable here: just count him
                            p = pos_by_id.get(take, "")
                            counts[me][p] += 1
                            my_rows.append({"pos": p, "proj": proj_by_id.get(take, 0.0)})
                            key = hash((key, p, proj_by_id.get(take, 0.0)))
                            continue
                        board.remove(i)
                    else:
                        view = [b for b in board if d.pid[b] != never] if (o == first and never) else board
                        if not view:
                            continue
                        pl, gap = d.meta[o]
                        bars = d.thresholds(key, o, my_rows)
                        rivals = [c for tm, c in counts.items() if tm != me]
                        i = view[d.my_pick(view, counts[me], bars, pl, gap, supply, rivals)]
                        board.remove(i)
                    counts[me][d.pos[i]] += 1
                    supply[d.pos[i]] -= 1
                    my_rows.append({"pos": d.pos[i], "proj": d.proj[i]})
                    key = hash((key, d.pos[i], d.proj[i]))
                else:
                    i = board.pop(d.opp_pick(board, o, rows, counts[team]))
                    counts[team][d.pos[i]] += 1
                    supply[d.pos[i]] -= 1
            left = {d.pid[b] for b in board}
            for t in measure:
                if t in left:
                    survived[t] += 1
    return {t: survived[t] / n_sims for t in targets}


# ---------------------------------------------------------------------------
# The candidate simulation
# ---------------------------------------------------------------------------
def simulate_candidates(
    state: DraftState,
    players: pd.DataFrame,
    config: LeagueConfig,
    candidates: Optional[pd.DataFrame] = None,
    n_sims: int = 150,
    opp_temp: Optional[float] = None,
    opp_pool: int = 12,
    max_candidates: int = 12,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Return a DataFrame of SimResult rows, best mean_value first.

    Extra columns: se (standard error of the mean), gap / gap_se (the paired
    shortfall to the best candidate and its standard error), p_best (see
    pick_probabilities) and p_short (share of sims whose final roster leaves
    a starting slot empty -- should be ~0). attrs["values"] holds the
    n_sims x n_candidates outcomes as nested lists (columns in
    attrs["order"]) and attrs["roster_mix"] the average final roster by
    position.

    `opp_temp` fixes the opponents' softmax temperature (with window
    `opp_pool`); by default it follows the calibrated schedule (OPP_T_*).
    """
    total_picks = state.total_picks
    start_overall = state.next_overall
    first = start_overall + 1
    d = _Draft(state, players, config, first, max(first, total_picks),
               cap_min=160, cap_pad=40, opp_temp=opp_temp, opp_pool=opp_pool)

    if candidates is None:
        candidates = d.frame.head(max_candidates)
    else:
        candidates = candidates.head(max_candidates)
    cands = [{"player_id": str(r["player_id"]), "name": r["name"], "pos": r["pos"],
              "proj": float(r["proj"])} for _, r in candidates.iterrows()]
    if not cands:
        return pd.DataFrame(columns=["player_id", "name", "pos", "mean_value", "std_value", "n_sims"])

    proj_by_id = dict(zip(players["player_id"].astype(str), players["proj"].astype(float)))
    my_current = [
        {"pos": p.pos, "proj": proj_by_id.get(str(p.player_id), 0.0)}
        for p in state.my_roster()
    ]
    me = state.my_team

    # seed each team's position COUNTS from the actual draft so far (O(1) need)
    seed_counts: Dict[int, Counter] = {t: Counter() for t in range(1, state.team_count + 1)}
    for t, picks in state.rosters().items():
        seed_counts[t] = Counter(pk.pos for pk in picks)

    d.plan_me(me, start_overall)
    key0 = hash(tuple(sorted((r["pos"], r["proj"]) for r in my_current)))
    base = list(range(len(d.pid)))
    cand_boards, cand_supply = [], []
    for c in cands:
        ci = d.index.get(c["player_id"])
        cand_boards.append([i for i in base if i != ci])
        sup = Counter(d.supply)
        if ci is not None:
            sup[c["pos"]] -= 1
        cand_supply.append(sup)

    n_c = len(cands)
    values = np.empty((n_sims, n_c), dtype=float)
    short = np.zeros(n_c)
    mix = [Counter() for _ in cands]
    rngs = np.random.SeedSequence(seed).spawn(n_sims)
    reserved = d.reserved
    for s in range(n_sims):
        rows = d.noise_rows(np.random.default_rng(rngs[s]))
        for ci, c in enumerate(cands):
            board = list(cand_boards[ci])
            supply = Counter(cand_supply[ci])
            counts = {t: Counter(v) for t, v in seed_counts.items()}
            counts[me][c["pos"]] += 1
            my_roster = my_current + [{"pos": c["pos"], "proj": c["proj"]}]
            key = hash((key0, c["pos"], c["proj"]))

            for o in range(first, total_picks + 1):
                if not board:
                    break
                if o in reserved:            # keeper already holds this slot
                    continue
                team = d.clock[o]
                if team == me:
                    pl, gap = d.meta[o]
                    bars = d.thresholds(key, o, my_roster)
                    rivals = [cc for tm, cc in counts.items() if tm != me]
                    i = board.pop(d.my_pick(board, counts[me], bars, pl, gap, supply, rivals))
                    my_roster.append({"pos": d.pos[i], "proj": d.proj[i]})
                    key = hash((key, d.pos[i], d.proj[i]))
                else:
                    i = board.pop(d.opp_pick(board, o, rows, counts[team]))
                counts[team][d.pos[i]] += 1
                supply[d.pos[i]] -= 1

            values[s, ci] = optimal_lineup_value(my_roster, config)
            short[ci] += _short(counts[me], config)
            mix[ci].update(counts[me])

    order = [c["player_id"] for c in cands]
    mean = values.mean(axis=0) if n_sims else np.zeros(n_c)
    std = values.std(axis=0) if n_sims else np.zeros(n_c)
    best = int(np.argmax(mean)) if n_c else 0
    diff = values[:, [best]] - values if n_sims else np.zeros((0, n_c))
    gap_se = (diff.std(axis=0, ddof=1) / math.sqrt(n_sims)) if n_sims > 1 else np.zeros(n_c)
    p_best = _p_best(values) if n_c else np.zeros(0)
    out = pd.DataFrame({
        "player_id": order,
        "name": [c["name"] for c in cands],
        "pos": [c["pos"] for c in cands],
        "mean_value": mean,
        "std_value": std,
        "n_sims": n_sims,
        "se": std / math.sqrt(max(n_sims, 1)),
        "gap": mean[best] - mean if n_c else mean,
        "gap_se": gap_se,
        "p_best": p_best,
        "p_short": short / max(n_sims, 1),
    })
    out = out.sort_values("mean_value", ascending=False, kind="stable").reset_index(drop=True)
    # Plain lists, not the ndarray: pandas compares attrs with == when it
    # merges, concats or prints a frame, and an array there raises.
    out.attrs["values"] = values.tolist()
    out.attrs["order"] = order
    out.attrs["roster_mix"] = {
        pid: {k: round(v / max(n_sims, 1), 2) for k, v in sorted(m.items())}
        for pid, m in zip(order, mix)
    }
    return out
