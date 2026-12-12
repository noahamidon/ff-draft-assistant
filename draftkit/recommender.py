"""Recommender -- fold every signal into one ranked board with reasoning.

Signals:
  vorp     value over replacement (league-rule baseline, against the starting
           slots still open league-wide)
  vona     value over what survives to your next pick (draft context)
  marginal lineup gain for this roster, over replacement-level stand-ins
  depth    bench insurance: points added when your players miss weeks
  need     do you still need a starter at this position?
  tier     projection-gap tiers within a position (cliff awareness)
  sim_ev   Monte Carlo expected season lineup value (the heavy gun)

The headline recommendation ranks by sim_ev when a simulation is supplied,
otherwise by a blended VORP/VONA/need score.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import LeagueConfig
from .draft_state import DraftState
from .valuation import (DEPTH_MISS, add_vona, add_vorp, lineup_thresholds, replacement_levels,
                        standins, waiver_levels)

# Sim EVs this close (season points) are the same outcome; the board breaks
# the tie instead of Monte Carlo noise.
SIM_TIE_PTS = 1.0

# Absence patterns sampled for the depth term (on top of the ones enumerated
# outright), with a fixed seed so the board is the same on every rerun.
DEPTH_PATTERNS = 1000


def assign_tiers(players: pd.DataFrame, gap_mult: float = 1.0,
                 config: Optional[LeagueConfig] = None, rel: float = 0.03) -> pd.DataFrame:
    """Tier players within each position by projection cliffs.

    A new tier starts when the drop to the next player is a real cliff: more
    than twice the position's typical gap AND more than `rel` of his
    projection (both scaled by gap_mult). The typical gap is the median among
    the draftable players there -- about 1.5x the league's starters at the
    position (from `config`), at least 12 -- not the whole pool, whose long
    tail shrinks it to a point or so and splits nearly every top player into
    his own tier. Adds `tier`, `tier_size` (players sharing it) and
    `tier_drop` (points down to the next tier; 0 for the last).
    """
    out = players.copy()
    out["tier"] = 0
    out["tier_size"] = 0
    out["tier_drop"] = 0.0
    sbp = replacement_levels(players, config)[1] if config is not None else {}
    for pos, grp in out.groupby("pos"):
        grp = grp.sort_values("proj", ascending=False)
        projs = grp["proj"].to_numpy(dtype=float)
        if len(projs) <= 1:
            out.loc[grp.index, "tier"] = 1
            out.loc[grp.index, "tier_size"] = len(projs)
            continue
        gaps = -np.diff(projs)
        n = min(max(int(1.5 * sbp.get(pos, 0)), 12), len(projs))
        typical = float(np.median(gaps[: max(n - 1, 1)]))
        thresh = np.maximum(gap_mult * np.maximum(2.0 * typical, rel * np.abs(projs[:-1])), 1e-9)
        breaks = gaps > thresh
        tiers = np.concatenate([[1], 1 + np.cumsum(breaks)])
        sizes = np.bincount(tiers)
        drop = np.zeros(tiers.max() + 1)
        drop[tiers[:-1][breaks]] = gaps[breaks]
        out.loc[grp.index, "tier"] = tiers
        out.loc[grp.index, "tier_size"] = sizes[tiers]
        out.loc[grp.index, "tier_drop"] = drop[tiers]
    return out


def positional_need(state: DraftState, config: LeagueConfig, team: Optional[int] = None) -> Dict[str, float]:
    """0..1 need score per position: unmet starting demand for a team's roster.

    K / DST / IDP are deliberately excluded (returned 0): they should never
    create early-round urgency. When to actually draft them is handled by the
    late-round gate, not by a need spike.
    """
    team = team if team is not None else state.my_team
    counts = defaultdict(int)
    for p in state.roster_of(team):
        counts[p.pos] += 1

    LATE = {"K", "DST", "IDP"}
    need: Dict[str, float] = {}
    flex_elig = set().union(*[e for _, e in config.flex_slots]) if config.flex_slots else set()
    flex_slots = config.flex_count
    surplus = 0
    for pos, dem in config.starters.items():
        have = counts.get(pos, 0)
        need[pos] = max(0.0, dem - have)
        if pos in flex_elig and have > dem:
            surplus += have - dem
    remaining_flex = max(0, flex_slots - surplus)

    out: Dict[str, float] = {}
    for pos in config.positions:
        if pos in LATE:
            out[pos] = 0.0
            continue
        base = need.get(pos, 0.0)
        if pos in flex_elig and remaining_flex > 0:
            base += 0.5 * remaining_flex / max(1, len(flex_elig))
        dem = config.starters.get(pos, 0) + (remaining_flex if pos in flex_elig else 0)
        out[pos] = min(1.0, base / max(1.0, dem)) if dem else 0.0
    return out


def suppressed_positions(state: DraftState, config: LeagueConfig, team: Optional[int] = None) -> set:
    """Positions that should NOT be recommended/simulated yet for a team.

    K / DST / IDP are near-streamable, so they're deferred until within a few
    rounds of the end AND still short a starter. Positions the league doesn't
    start at all are always suppressed.
    """
    import math
    team = team if team is not None else state.my_team
    counts = defaultdict(int)
    for p in state.roster_of(team):
        counts[p.pos] += 1
    picks_left = state.total_picks - state.next_overall + 1
    rounds_left = math.ceil(picks_left / max(1, config.team_count))
    within = {"K": 2, "DST": 2, "IDP": 5}
    supp = set()
    for pos in ("K", "DST", "IDP"):
        req = config.starters.get(pos, 0)
        if req == 0:
            supp.add(pos)
            continue
        still_need = counts.get(pos, 0) < req
        if not (still_need and rounds_left <= within[pos]):
            supp.add(pos)
    return supp


def team_position_counts(state: DraftState) -> List[Counter]:
    """Each team's players by position (keepers included), every team."""
    rosters = state.rosters()
    return [Counter(p.pos for p in rosters.get(t, [])) for t in range(1, state.team_count + 1)]


def live_vorp(state: DraftState, players: pd.DataFrame, config: LeagueConfig) -> pd.DataFrame:
    """VORP of the players still on the board, against the starting slots the
    league still has to fill. Charging every team's full starter demand
    against a thinning board sank replacement as the draft went (QB 295 -> 177
    after 12 rounds in a 1-QB league), so backup QBs read +100 over
    replacement. At pick 1 this is the full-pool baseline."""
    return add_vorp(state.available(players), config, rosters=team_position_counts(state))


def candidate_pool(
    state: DraftState, players: pd.DataFrame, config: LeagueConfig, n: int,
    team: Optional[int] = None, defense: float = 0.0,
) -> pd.DataFrame:
    """Candidates to simulate: the board's best for this team's roster (the
    blended score: lineup gain over replacement, VORP while a slot is open,
    bench depth once it isn't), EXCLUDING deferred positions, and guaranteeing
    the best option at each unmet-need position is included (so e.g. WR is
    considered when you still need WRs). Raw VORP alone isn't roster-aware:
    late in a draft it spent most of the budget on players who could never
    start for you (six backup QBs for a team that had its QB)."""
    team = team if team is not None else state.my_team
    av = _score_board(state, players, config, team, defense)
    if av.empty:
        return av
    cand = av.sort_values("blended", ascending=False, kind="stable").head(n)

    supp = suppressed_positions(state, config, team)
    counts = defaultdict(int)
    for p in state.roster_of(team):
        counts[p.pos] += 1
    flex_elig = set().union(*[e for _, e in config.flex_slots]) if config.flex_slots else set()
    for pos, req in config.starters.items():
        if pos in supp or req == 0:
            continue
        if counts.get(pos, 0) < req or pos in flex_elig:
            best = av[av["pos"] == pos].sort_values("vorp", ascending=False).head(1)
            cand = pd.concat([cand, best])
    return cand.drop_duplicates("player_id").reset_index(drop=True)


def _vona_target(state: DraftState, team: int) -> int:
    """The pick VONA compares against: the team's next live pick after the one
    it's deciding now (its first live pick from the clock on). On your turn
    that's your pick after this one, not this one; past your last pick it's
    the end of the draft (nothing comes back)."""
    deciding = next(state.live_picks_of(team), None)
    nxt = state.next_live_pick_after(team, deciding) if deciding is not None else None
    return nxt if nxt is not None else state.total_picks + 1


def _depth_values(my_rows: List[dict], avail: pd.DataFrame, config: LeagueConfig,
                  floor: Dict[str, float], n_patterns: int = DEPTH_PATTERNS,
                  seed: int = 0) -> np.ndarray:
    """Insurance value of each available player: the extra starting points he
    adds over a season in which each of your players independently misses
    DEPTH_MISS of the weeks, with waiver-level stand-ins as the alternative
    (so a 4th RB, who only plays when two of your backs are down, is worth a
    little, and a 5th TE next to nothing).

    The expectation runs over how many of your players are out at once. With
    12-16 rostered that's about 3 a week, so three or more out matters as
    much as one or two. None, one or two out (and any count with fewer
    patterns than its share of the budget) are enumerated; the other counts
    get n_patterns * P(count) sampled patterns, fixed seed. Counts rarer than
    that budget can resolve (well under 0.1% of weeks) are left out. Lineup
    gains are max(0, x - bar), so one set of bars per absence pattern covers
    the whole board."""
    positions = sorted(set(avail["pos"]))
    ph = standins(config, floor)
    x = avail["proj"].to_numpy(dtype=float)
    pos = avail["pos"].to_numpy()
    n = len(my_rows)
    cache: Dict[tuple, np.ndarray] = {}

    def gain(out) -> np.ndarray:
        key = tuple(sorted(int(k) for k in out))
        g = cache.get(key)
        if g is None:
            skip = set(key)
            rows = [r for k, r in enumerate(my_rows) if k not in skip]
            bars = lineup_thresholds(rows + ph, config, positions)
            g = cache[key] = np.maximum(0.0, x - np.array([bars[p] for p in pos]))
        return g

    g0 = gain(())
    q = DEPTH_MISS
    rng = np.random.default_rng(seed)
    out = np.zeros(len(avail))
    for k in range(1, n + 1):
        p_k = math.comb(n, k) * q ** k * (1.0 - q) ** (n - k)
        m = int(round(n_patterns * p_k))
        if k <= 2 or math.comb(n, k) <= m:
            outs, cnt = itertools.combinations(range(n), k), math.comb(n, k)
        elif m > 0:
            outs, cnt = np.argsort(rng.random((m, n)), axis=1)[:, :k], m   # random k-subsets
        else:
            continue
        mean_k = sum((gain(o) for o in outs), np.zeros(len(avail))) / cnt
        out += p_k * (mean_k - g0)
    return out


def _score_board(state: DraftState, players: pd.DataFrame, config: LeagueConfig,
                 team: int, defense: float) -> pd.DataFrame:
    """Every available, non-deferred player scored for `team`: vorp, vona,
    tier, need, marginal, bench_only, depth and the blended score."""
    avail = state.available(players)
    if avail.empty:
        return avail

    avail = add_vorp(avail, config, rosters=team_position_counts(state))
    avail = add_vona(avail, _vona_target(state, team), config, now_pick_no=state.next_overall)
    avail = assign_tiers(avail, config=config)

    need = positional_need(state, config, team)
    avail["need"] = avail["pos"].map(need).fillna(0.0)

    # what's left at each position, for the stand-ins below (before deferral)
    second_best: Dict[str, float] = {}
    for p, g in avail.groupby("pos")["proj"]:
        v = np.sort(g.to_numpy(dtype=float))[::-1]
        second_best[p] = float(v[1]) if len(v) > 1 else 0.0

    # Drop positions the league doesn't start, and defer K/DST/IDP.
    supp = suppressed_positions(state, config, team)
    if supp:
        avail = avail[~avail["pos"].isin(supp)]
    if avail.empty:
        return avail

    # marginal starting-lineup value: how much this player improves the team's
    # optimal starting lineup, measured over replacement-level stand-ins in
    # every slot (capped at the 2nd-best player left there, for when the board
    # is running dry). An empty slot can always be filled at about that level
    # later, so a QB-less roster no longer sees a QB's whole projection as gain.
    # A 3rd RB when RB slots are full adds ~0; a WR when they have none adds a
    # lot. Makes the board roster-aware.
    proj_lookup = dict(zip(players["player_id"].astype(str), players["proj"].astype(float)))
    my_rows = [{"pos": p.pos, "proj": proj_lookup.get(str(p.player_id), 0.0)}
               for p in state.roster_of(team)]
    repl_full, _ = replacement_levels(players, config)
    level = {p: min(repl_full.get(p, 0.0), second_best.get(p, 0.0)) for p in config.positions}
    bars = lineup_thresholds(my_rows + standins(config, level), config, sorted(set(avail["pos"])))
    avail["marginal"] = np.maximum(
        0.0, avail["proj"].to_numpy(dtype=float) - avail["pos"].map(bars).to_numpy(dtype=float))

    def _z(s: pd.Series) -> pd.Series:
        sd = s.std()
        return (s - s.mean()) / sd if sd > 1e-9 else s * 0.0

    # "Startable headroom": positional value (VORP/VONA) should only count if
    # the player can still claim a starting or flex slot. Once a position's
    # dedicated + flex slots are full (e.g. a 3rd QB in a 2-QB superflex), extra
    # players there can only ride the bench, so their scarcity is what they're
    # worth as depth (insurance for your starters' missed weeks) plus the
    # `defense` share of VORP (denying rivals); only genuine upgrade value
    # (marginal) can lift them further.
    counts = defaultdict(int)
    for p in state.roster_of(team):
        counts[p.pos] += 1
    flex_elig = set().union(*[e for _, e in config.flex_slots]) if config.flex_slots else set()
    flex_surplus = sum(max(0, counts.get(p, 0) - config.starters.get(p, 0)) for p in flex_elig)
    flex_open = max(0, config.flex_count - flex_surplus)

    def _startable(pos: str) -> float:
        ded_open = config.starters.get(pos, 0) - counts.get(pos, 0) > 0
        return 1.0 if (ded_open or (pos in flex_elig and flex_open > 0)) else 0.0

    startable = avail["pos"].map(_startable)
    avail["bench_only"] = 1.0 - startable
    avail["depth"] = _depth_values(my_rows, avail, config,
                                   waiver_levels(players, config, state.total_picks))
    scarcity = startable * avail["vorp"] + (1.0 - startable) * (
        avail["depth"] + defense * avail["vorp"].clip(lower=0.0))
    # bench-only positions keep `defense` fraction of VONA urgency, startable
    # positions keep it all.
    mult = startable * (1.0 - defense) + defense

    avail["blended"] = (
        _z(avail["marginal"]) * 1.3
        + _z(scarcity) * 0.7
        + _z(avail["vona"]) * 0.4 * mult
        + avail["need"] * 0.5
        + _z(-avail["adp"].fillna(avail["adp"].max())) * 0.05   # tie-break: the market
    )
    return avail


def build_board(
    state: DraftState,
    players: pd.DataFrame,
    config: LeagueConfig,
    sim_results: Optional[pd.DataFrame] = None,
    team: Optional[int] = None,
    defense: float = 0.0,
) -> pd.DataFrame:
    """The recommendation table for a team's perspective (defaults to you).

    `defense` (0..~0.5) is the draft-defense dial: how much of a bench-only
    player's scarcity value still counts (insurance + denying rivals). 0 =
    pure starting-lineup optimization; higher = more willing to grab scarce
    depth. It's deliberately a fraction, so it never outweighs filling starters.
    With `sim_results` the simulated candidates lead, by sim EV; candidates
    within SIM_TIE_PTS of the best (practically the same outcome -- e.g. bench
    picks that don't move your final roster's value) are ordered among
    themselves by the blended score rather than by simulation noise.
    """
    team = team if team is not None else state.my_team
    avail = _score_board(state, players, config, team, defense)
    if avail.empty:
        if "sim_ev" not in avail:
            avail["sim_ev"] = []
        return avail

    if sim_results is not None and not sim_results.empty:
        sim_map = sim_results.set_index("player_id")["mean_value"].to_dict()
        std_map = sim_results.set_index("player_id")["std_value"].to_dict()
        avail["sim_ev"] = avail["player_id"].astype(str).map(sim_map)
        avail["sim_std"] = avail["player_id"].astype(str).map(std_map)
        top = avail["sim_ev"].max()
        tied = avail["sim_ev"] >= top - SIM_TIE_PTS
        avail["_rank_key"] = avail["sim_ev"].where(~tied, top).fillna(-1e18)
        avail = avail.sort_values(
            ["_rank_key", "blended"], ascending=[False, False], kind="stable"
        ).drop(columns="_rank_key")
    else:
        avail["sim_ev"] = np.nan
        avail["sim_std"] = np.nan
        avail = avail.sort_values("blended", ascending=False, kind="stable")

    return avail.reset_index(drop=True)


def reason_for(row: pd.Series, config: LeagueConfig) -> str:
    bits: List[str] = []
    if row.get("need", 0) >= 0.6:
        bits.append(f"fills a {row['pos']} starting need")
    surv = row.get("surv_next")
    if surv is not None and pd.notna(surv):
        if surv < 0.35 and row.get("vona", 0) >= 5:
            bits.append(f"unlikely to survive to your next pick ({surv:.0%} chance)")
    elif row.get("vona", 0) > 0 and row.get("vona") >= row.get("vorp", 0) * 0.5:
        bits.append("unlikely to survive to your next pick")
    if row.get("tier", 99) == 1:
        size = int(row.get("tier_size", 0) or 0)
        drop = float(row.get("tier_drop", 0) or 0)
        if size == 1 and drop > 0:
            bits.append(f"last of the top {row['pos']} tier (next is -{drop:.0f} pts)")
        elif size > 1:
            bits.append(f"top {row['pos']} tier ({size} left)")
        else:
            bits.append(f"top tier at {row['pos']}")
    if row.get("vorp", 0) > 0 and not row.get("bench_only", 0):
        bits.append(f"+{row['vorp']:.0f} pts over replacement")
    elif row.get("bench_only", 0) and row.get("depth", 0) >= 1:
        bits.append(f"bench depth (+{row['depth']:.0f} pts insurance)")
    if not bits:
        bits.append("best value on the board")
    return "; ".join(bits)
