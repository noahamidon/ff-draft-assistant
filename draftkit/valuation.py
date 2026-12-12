"""Valuation -- turning projections into league-aware value.

optimal_lineup_value : the objective. Points only count if they can START.
lineup_thresholds    : per position, the bar a new player must clear to start.
replacement_levels   : baseline per position, set by YOUR league rules (ROI).
vorp                 : proj - replacement (static value-based drafting).
vona                 : proj - best you'd expect at your NEXT pick (draft context).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .config import LeagueConfig

# How far real drafts stray from ADP: the SD (in draft slots) of where a
# player with a given ADP actually goes. FantasyFootballCalculator mocks fit
# 0.6 + 0.112*ADP; the user's ESPN home leagues spread more (robust SD
# 2/7/12/23/28 slots for ADP 0-12/12-36/36-72/72-120/120-180, 2025 drafts),
# so this sits on the home-league side, capped where the late rounds flatten.
ADP_SD_BASE = 1.0
ADP_SD_SLOPE = 0.2
ADP_SD_MAX = 24.0

# Share of fantasy weeks a starter is unavailable (bye + injuries/benchings):
# prior-season top QB/RB/WR/TE played 74-85% of games in 2023-24 (nflverse).
DEPTH_MISS = 0.2

# Stand-in for "a slot no roster player can fill": big enough to always start,
# small enough that float sums stay exact to well under a point.
_BIG = 1e6


# ---------------------------------------------------------------------------
# Flex slots: exact assignment when eligibility sets overlap without nesting
# ---------------------------------------------------------------------------
def _flex_groups(config: LeagueConfig) -> List[Tuple[int, frozenset]]:
    """(count, eligible) per flex slot type, most restrictive first."""
    groups = [(int(c), frozenset(e)) for c, e in config.flex_slots if c > 0 and e]
    return sorted(groups, key=lambda g: len(g[1]))


def _is_chain(groups: List[Tuple[int, frozenset]]) -> bool:
    """True when each flex set contains the previous one (FLEX inside OP, ...).
    Then filling the most restrictive slot first is optimal; otherwise (RB/WR
    plus WR/TE) it is not, and seating needs augmenting paths."""
    return all(groups[i][1] <= groups[i + 1][1] for i in range(len(groups) - 1))


def _seat_flex(pos: str, caps: List[int], eligs: List[frozenset],
               placed: List[Counter]) -> bool:
    """Seat one `pos` player in a flex slot type with room, moving players
    already seated between slot types when that frees a spot (an augmenting
    path, BFS over slot types). Players of one position are interchangeable,
    so the search only tracks counts. Seating best-first this way is the
    matroid greedy: optimal for any overlap of eligibility sets."""
    n = len(caps)
    room = [caps[i] - sum(placed[i].values()) for i in range(n)]
    start = [i for i in range(n) if pos in eligs[i]]
    for i in start:
        if room[i] > 0:
            placed[i][pos] += 1
            return True
    prev: Dict[int, Optional[Tuple[int, str]]] = {i: None for i in start}
    queue = list(start)
    while queue:
        a = queue.pop(0)
        for q, k in list(placed[a].items()):
            if k <= 0:
                continue
            for b in range(n):
                if b in prev or q not in eligs[b]:
                    continue
                prev[b] = (a, q)
                if room[b] > 0:
                    node = b
                    while prev[node] is not None:     # shift each mover one hop
                        a2, q2 = prev[node]
                        placed[a2][q2] -= 1
                        placed[node][q2] += 1
                        node = a2
                    placed[node][pos] += 1
                    return True
                queue.append(b)
    return False


# ---------------------------------------------------------------------------
# Optimal starting lineup value
# ---------------------------------------------------------------------------
def optimal_lineup_value(roster: List[dict], config: LeagueConfig) -> float:
    """Best achievable starting-lineup points from a roster.

    Fill dedicated slots with the top players at each position, then fill flex
    slots from the best remaining eligible players. When the flex sets nest
    (FLEX inside OP) the most-restrictive-first greedy fill is optimal; when
    they overlap without nesting (RB/WR + WR/TE) leftovers are seated
    best-first with augmenting paths instead, which is exact.
    """
    by_pos: Dict[str, List[float]] = defaultdict(list)
    for p in roster:
        by_pos[p["pos"]].append(float(p["proj"]))
    for pos in by_pos:
        by_pos[pos].sort(reverse=True)

    used = defaultdict(int)
    total = 0.0

    for pos, count in config.starters.items():
        avail = by_pos.get(pos, [])
        take = avail[:count]
        total += sum(take)
        used[pos] += len(take)

    leftovers: List[Tuple[float, str]] = []
    for pos, vals in by_pos.items():
        leftovers += [(v, pos) for v in vals[used[pos]:]]
    leftovers.sort(reverse=True)

    groups = _flex_groups(config)
    if not _is_chain(groups):
        caps = [c for c, _ in groups]
        eligs = [e for _, e in groups]
        placed = [Counter() for _ in groups]
        seats, dead = sum(caps), set()
        for v, pos in leftovers:
            if seats == 0:
                break
            if pos in dead:
                continue
            if _seat_flex(pos, caps, eligs, placed):
                total += v
                seats -= 1
            else:                       # every later player there fails too
                dead.add(pos)
        return total

    # Most restrictive flex first: with FLEX(RB/WR/TE) + OP(QB/RB/WR/TE), filling
    # OP first could spend an RB there and leave FLEX empty while a QB sits.
    for count, elig in groups:
        taken = 0
        remaining: List[Tuple[float, str]] = []
        for v, pos in leftovers:
            if taken < count and pos in elig:
                total += v
                taken += 1
            else:
                remaining.append((v, pos))
        leftovers = remaining

    return total


def marginal_lineup_value(roster: List[dict], candidate: dict, config: LeagueConfig) -> float:
    """How much `candidate` improves the optimal starting lineup."""
    base = optimal_lineup_value(roster, config)
    return optimal_lineup_value(roster + [candidate], config) - base


def standins(config: LeagueConfig, levels: Mapping[str, float]) -> List[dict]:
    """Placeholder players for every starting slot (dedicated + flex), each at
    `levels[pos]` (e.g. replacement level). optimal_lineup_value keeps a real
    player only where he beats the stand-in, so with these on a roster a gain
    is measured over a floor you could get anyway, never over an empty slot.
    A flex slot's stand-in takes its eligible position with the highest level."""
    ph = [{"pos": p, "proj": float(levels.get(p, 0.0))}
          for p, c in config.starters.items() for _ in range(c)]
    for c, elig in config.flex_slots:
        if c and elig:
            best = max(sorted(elig), key=lambda q: levels.get(q, 0.0))
            ph += [{"pos": best, "proj": float(levels.get(best, 0.0))} for _ in range(c)]
    return ph


def waiver_levels(players: pd.DataFrame, config: LeagueConfig, total_picks: int) -> Dict[str, float]:
    """Per position, the best projection outside the players a full draft
    takes (the top `total_picks` by ADP): what an in-season fill-in looks like."""
    by_adp = players.sort_values("adp", kind="stable")
    best = by_adp.iloc[total_picks:].groupby("pos")["proj"].max()
    return {p: float(best.get(p, 0.0)) for p in config.positions}


def lineup_thresholds(
    roster: List[dict], config: LeagueConfig, positions: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Per position, the projection a newcomer must beat to improve `roster`'s
    optimal lineup: adding a player worth x at pos gains max(0, x - t[pos]).

    Lineup filling is a matroid, so one probe per position (a huge value that
    is sure to start) gives the whole gain curve: whatever the probe pushes out
    is the bar. A position no slot accepts gets an unreachable bar. With
    replacement-level stand-ins in every slot this is the marginal value of a
    pick; on a bare roster an open slot gives t = 0 (the full projection).
    """
    positions = list(positions) if positions is not None else list(config.positions)
    groups = _flex_groups(config)
    out: Dict[str, float] = {}
    if not _is_chain(groups):
        base = optimal_lineup_value(roster, config)
        for pos in positions:
            with_probe = optimal_lineup_value(roster + [{"pos": pos, "proj": _BIG}], config)
            out[pos] = base + _BIG - with_probe
        return out

    # Nested flex (every real league here): one dedicated fill, then per probe
    # only the flex fill is redone. Same numbers as probing
    # optimal_lineup_value, a few times faster -- this runs inside the sim.
    by_pos: Dict[str, List[float]] = defaultdict(list)
    for p in roster:
        by_pos[p["pos"]].append(float(p["proj"]))
    ded_total = 0.0
    left: List[Tuple[float, str]] = []
    for pos, vals in by_pos.items():
        vals.sort(reverse=True)
        c = config.starters.get(pos, 0)
        ded_total += sum(vals[:c])
        left += [(v, pos) for v in vals[c:]]
    left.sort(reverse=True)

    def fill(cands: List[Tuple[float, str]]) -> float:
        room = [c for c, _ in groups]
        seats, got = sum(room), 0.0
        for v, pos in cands:
            if seats == 0:
                break
            for g, (_, elig) in enumerate(groups):     # most restrictive with room
                if room[g] and pos in elig:
                    room[g] -= 1
                    seats -= 1
                    got += v
                    break
        return got

    base = ded_total + fill(left)
    flex_any = set().union(*[e for _, e in groups]) if groups else set()
    for pos in positions:
        c = config.starters.get(pos, 0)
        vals = by_pos.get(pos, [])
        if c > 0 and len(vals) < c:            # open dedicated slot
            out[pos] = 0.0
            continue
        if c > 0:                              # probe starts; the weakest starter there moves down
            w = vals[c - 1]
            cands = left + [(w, pos)]
            cands.sort(reverse=True)
            total = ded_total - w + _BIG + fill(cands)
        elif pos in flex_any:
            total = ded_total + fill([(_BIG, pos)] + left)
        else:
            out[pos] = _BIG
            continue
        out[pos] = base + _BIG - total
    return out


# ---------------------------------------------------------------------------
# League-wide starters, replacement levels + VORP
# ---------------------------------------------------------------------------
def _open_demand(
    config: LeagueConfig, rosters: Optional[Iterable[Mapping[str, int]]] = None,
) -> Tuple[Dict[str, int], List[int], List[frozenset]]:
    """League-wide starting slots still to fill: dedicated per position, and
    per flex slot type. With `rosters` (one position-count map per team, every
    team included) each team's held players are seated first, so only its
    open slots count -- a team that already has its QB adds no QB demand."""
    groups = _flex_groups(config)
    eligs = [e for _, e in groups]
    if rosters is None:
        ded = {p: config.team_count * c for p, c in config.starters.items()}
        return ded, [config.team_count * c for c, _ in groups], eligs
    ded = {p: 0 for p in config.starters}
    caps = [0] * len(groups)
    for have in rosters:
        placed = [Counter() for _ in groups]
        own = [c for c, _ in groups]
        for pos, n in have.items():
            req = config.starters.get(pos, 0)
            for _ in range(max(0, int(n) - req)):
                if not _seat_flex(pos, own, eligs, placed):
                    break
        for pos, req in config.starters.items():
            ded[pos] += max(0, req - int(have.get(pos, 0)))
        for i, (c, _) in enumerate(groups):
            caps[i] += c - sum(placed[i].values())
    return ded, caps, eligs


def league_starter_counts(
    positions_best_first: Iterable[str], config: LeagueConfig,
    rosters: Optional[Iterable[Mapping[str, int]]] = None,
) -> Dict[str, int]:
    """How many of these players (their positions, best first) win a starting
    slot league-wide: dedicated slots first, then flex slots seated exactly
    (augmenting paths), so FLEX+OP counts 2 QBs per team, not more, and
    RB/WR + WR/TE splits the way a real lineup would. `rosters` restricts the
    demand to slots still open (see _open_demand)."""
    ded, caps, eligs = _open_demand(config, rosters)
    placed = [Counter() for _ in caps]
    filled: Dict[str, int] = defaultdict(int)
    starters: Dict[str, int] = defaultdict(int)
    left = sum(ded.values()) + sum(caps)
    dead = set()
    for pos in positions_best_first:
        if left <= 0:
            break
        if filled[pos] < ded.get(pos, 0):
            filled[pos] += 1
            starters[pos] += 1
            left -= 1
        elif pos not in dead:
            if _seat_flex(pos, caps, eligs, placed):
                starters[pos] += 1
                left -= 1
            else:
                dead.add(pos)
    return dict(starters)


def replacement_levels(
    players: pd.DataFrame, config: LeagueConfig,
    rosters: Optional[Iterable[Mapping[str, int]]] = None,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Replacement projection per position, given league-wide starter demand.

    Walk players best-first, filling each team's dedicated then flex starting
    demand across the whole league. Replacement level for a position is the
    projection of the best player who does NOT crack a starting slot.

    Pass `rosters` (each team's position counts, all teams) when `players` is
    only what is still on the board mid-draft: demand then shrinks with the
    slots already filled, instead of charging the full league's starters
    against a thinning pool (which sinks replacement and inflates VORP).
    """
    pos_arr = players["pos"].to_numpy()
    proj = players["proj"].to_numpy(dtype=float)
    order = np.argsort(-proj, kind="stable")
    starters_by_pos = league_starter_counts((pos_arr[i] for i in order), config, rosters)

    by_pos: Dict[str, List[float]] = defaultdict(list)
    for i in order:
        by_pos[pos_arr[i]].append(float(proj[i]))
    repl: Dict[str, float] = {}
    for pos in config.positions:
        pos_proj = by_pos.get(pos, [])
        if not pos_proj:
            repl[pos] = 0.0
            continue
        idx = min(starters_by_pos.get(pos, 0), len(pos_proj) - 1)
        repl[pos] = float(pos_proj[idx])
    return repl, dict(starters_by_pos)


def add_vorp(
    players: pd.DataFrame, config: LeagueConfig, repl: Optional[Dict[str, float]] = None,
    rosters: Optional[Iterable[Mapping[str, int]]] = None,
) -> pd.DataFrame:
    """VORP column. `repl` supplies fixed baselines; otherwise they come from
    replacement_levels(players, config, rosters)."""
    if repl is None:
        repl, _ = replacement_levels(players, config, rosters)
    out = players.copy()
    out["replacement"] = out["pos"].map(repl).fillna(0.0)
    out["vorp"] = out["proj"] - out["replacement"]
    return out


# ---------------------------------------------------------------------------
# VONA -- value over next available
# ---------------------------------------------------------------------------
def prob_available(adp: float, pick_no: int, scale: float = 8.0) -> float:
    """P(player still on the board at overall pick `pick_no`), from ADP.

    Logistic in (pick_no - adp): a player whose ADP is later than this pick is
    likely still available; earlier ADP means likely gone. (The draft board
    uses survival_prob, whose spread grows with ADP like real drafts.)
    """
    return 1.0 / (1.0 + math.exp((pick_no - adp) / max(scale, 1e-6)))


def adp_spread(adp):
    """SD, in draft slots, of where a player with this ADP actually goes."""
    return np.minimum(ADP_SD_MAX, ADP_SD_BASE + ADP_SD_SLOPE * np.maximum(adp, 0.0))


def _phi(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.array([math.erf(v / math.sqrt(2.0)) for v in np.ravel(z)]).reshape(np.shape(z)))


def survival_prob(adp, pick_no: int, now_pick_no: Optional[int] = None) -> np.ndarray:
    """P(still on the board at overall pick `pick_no`), with each player's
    draft slot ~ Normal(ADP, adp_spread(ADP)). Given `now_pick_no`, it is
    conditional on being available now, so a faller well past his ADP is
    expected to go soon. Missing ADP counts as never drafted (1.0)."""
    adp = np.asarray(adp, dtype=float)
    out = np.ones_like(adp)
    ok = np.isfinite(adp)
    if not ok.any():
        return out
    a = adp[ok]
    sd = adp_spread(a)
    s = _phi((a - pick_no + 0.5) / sd)
    if now_pick_no is not None:
        s = s / np.maximum(_phi((a - now_pick_no + 0.5) / sd), 1e-12)
    out[ok] = np.clip(s, 0.0, 1.0)
    return out


def add_vona(
    players: pd.DataFrame,
    next_pick_no: int,
    config: LeagueConfig,
    scale: Optional[float] = None,
    survive_threshold: Optional[float] = None,
    now_pick_no: Optional[int] = None,
) -> pd.DataFrame:
    """VORP-style comparison against the best player likely to survive to your
    next pick, per position. High VONA => grab now, it won't come back.

    The comparison point is the EXPECTED best player left at the position at
    `next_pick_no`: going down the position by projection, player i is the one
    you get if he survives and everyone better doesn't, so
        E = sum_i proj_i * P_i * prod_{j<i} (1 - P_j) + P(none) * worst left
    with P from survival_prob. Also adds `surv_next`, each player's own odds of
    lasting. `survive_threshold` restores the old rule (best player with
    prob_available(adp, next_pick, scale or 8) >= threshold).
    """
    out = players.copy()
    if survive_threshold is not None:
        sc = 8.0 if scale is None else scale
        p_all = np.array([prob_available(a, next_pick_no, sc) for a in out["adp"]])
    else:
        p_all = survival_prob(out["adp"].to_numpy(dtype=float), next_pick_no, now_pick_no)
    out["surv_next"] = p_all
    best_next: Dict[str, float] = {}
    for pos in config.positions:
        mask = (out["pos"] == pos).to_numpy()
        if not mask.any():
            best_next[pos] = 0.0
            continue
        proj = out["proj"].to_numpy(dtype=float)[mask]
        p = p_all[mask]
        if survive_threshold is not None:
            keep = p >= survive_threshold
            best_next[pos] = float(proj[keep].max()) if keep.any() else 0.0
            continue
        order = np.argsort(-proj, kind="stable")
        proj, p = proj[order], p[order]
        none_better = np.concatenate([[1.0], np.cumprod(1.0 - p)[:-1]])
        e = float(np.sum(proj * p * none_better)) + float(np.prod(1.0 - p)) * float(proj[-1])
        best_next[pos] = e
    out["best_avail_next"] = out["pos"].map(best_next)
    out["vona"] = out["proj"] - out["best_avail_next"]
    return out
