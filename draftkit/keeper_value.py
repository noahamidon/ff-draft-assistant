"""Next-season keeper value, for keeper leagues.

Rule modeled (the Keepers tab uses the same one): each team keeps up to K
players; the 1st keeper costs your round-1 pick, the 2nd round 2, the 3rd
round 3 -- regardless of who the player is.

Next-season points blend two independent reads (equal weight):
  * this season's blended ROS rate x next season's games -- the league's
    fantasy weeks less a bye, times the share of them a player at his
    position actually plays (the same availability basis as this season's
    lineup points) -- moved ONE year along a position age curve (calibrated
    on 2017-2025 per-game production, net of regression to the mean -- the
    current rate already reflects his age), and
  * FantasyPros dynasty consensus rank, rank-matched onto those points.
Replacement next season is the first player past league-wide starter demand,
counted by filling every team's lineup (so superflex leagues count ~2 QBs).
A pick's cost is the next-season value of the player typically taken there,
from the pool that's left once every team's likely keepers are removed (kept
players never reach the draft), solved as a fixed point: costs -> who's kept
-> remaining pool -> costs. A team's keeper surplus is the best total of
(keeper value - pick cost) over keeping 0..K players; a player's keeper value
to a team is how much he changes that total. His trade-chart keeper premium is
that value to a typical other team (the median over the teams that don't own
him), so it doesn't depend on who holds him.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List

from .sources import rank_to_points

# One-year log change in per-game production by age (2017-2025, players with
# 6+ PPR ppg and 8+ games both years, controlling for regression to the mean).
# (max age inclusive, change) per position.
AGE_STEP = {
    "QB": [(26, 0.02), (33, -0.03), (99, -0.08)],
    "RB": [(24, 0.05), (26, -0.04), (99, -0.12)],
    "WR": [(22, 0.10), (23, 0.04), (26, -0.03), (29, -0.12), (99, -0.18)],
    "TE": [(24, 0.05), (28, -0.08), (99, -0.15)],
}


def age_factor(pos: str, age) -> float:
    """Multiplier for next season's production at the player's current age."""
    if age is None or pos not in AGE_STEP:
        return 1.0
    for top, step in AGE_STEP[pos]:
        if age < top + 1:
            return math.exp(step)
    return 1.0


# Share of next season's games played by this season's top-12/24 at the
# position (nflverse 2017-2025, players with 8+ games; leaving the league
# counts as 0): QB .81/.73, RB .79/.77, WR .84/.84, TE .76/.74. Keeper-caliber
# RBs miss about as much as QBs, unlike the in-season MISS_HAZARD split, which
# is fit on all regulars. The age curve is fit on players who played both
# years, so it doesn't price this in.
NEXT_SEASON_AVAIL = {"QB": 0.77, "RB": 0.78, "WR": 0.84, "TE": 0.75}
_AVAIL_DEFAULT = 0.80

NEVER_KEEP = {"K", "DST", "IDP"}       # streamable; no keeper surplus worth a top-3 pick


def compute(snap) -> None:
    """Fill row['next_pts'], row['next_vor'], snap.keeper_cost and
    snap.keeper_premium (in place)."""
    rows = snap.all_rows()
    games = max(min(snap.final_week, 18) - 1, 1)     # fantasy weeks less his bye
    for r in rows:
        r["_next_aged"] = (r.get("rate", 0.0) * games * NEXT_SEASON_AVAIL.get(r["pos"], _AVAIL_DEFAULT)
                           * age_factor(r["pos"], r.get("age")))
    dyn = rank_to_points(rows, "fp_dyn", lambda r: r["_next_aged"]) \
        if "fantasypros" in snap.sources else {}
    for r in rows:
        vals = [r["_next_aged"]] + ([dyn[r["player_id"]]] if r["player_id"] in dyn else [])
        r["next_pts"] = sum(vals) / len(vals)

    # replacement next season: the first player past league-wide starter demand
    from .season import starter_counts           # local import: season imports us
    demand = starter_counts(rows, snap.config, "next_pts")
    repl: Dict[str, float] = {}
    for pos in {r["pos"] for r in rows}:
        vals = sorted((r["next_pts"] for r in rows if r["pos"] == pos), reverse=True)
        n = max(demand.get(pos, 0), 1)
        repl[pos] = vals[min(n, len(vals) - 1)] if vals else 0.0
    for r in rows:
        r["next_vor"] = 0.0 if r["pos"] in NEVER_KEEP else max(0.0, r["next_pts"] - repl[r["pos"]])

    snap.keeper_cost = _pick_costs(snap, rows)
    snap.keeper_premium = _premiums(snap, rows)


def _best_keep_count(vals: List[float], costs: List[float]) -> int:
    best = run = 0.0
    k = 0
    for i, c in enumerate(costs):
        if i >= len(vals):
            break
        run += vals[i] - c
        if run > best:
            best, k = run, i + 1
    return k


def _pick_costs(snap, rows: List[dict]) -> List[float]:
    """Value of the player a mid-seat team drafts in rounds 1..K, once every
    team's likely keepers are off the board (fixed point over who's kept)."""
    t, K = snap.config.team_count, max(snap.keepers, 0)
    if K == 0:
        return []
    board = sorted((r["next_vor"] for r in rows), reverse=True)
    if not board:
        return [0.0] * K
    costs = [board[min((rnd - 1) * t + (t + 1) // 2, len(board)) - 1] for rnd in range(1, K + 1)]
    for _ in range(8):
        kept, counts = set(), []
        for team_rows in snap.rosters.values():
            ranked = sorted(team_rows, key=lambda r: -r.get("next_vor", 0.0))
            k = _best_keep_count([r.get("next_vor", 0.0) for r in ranked], costs)
            counts.append(k)
            kept.update(r["player_id"] for r in ranked[:k])
        rem = sorted((r["next_vor"] for r in rows if r["player_id"] not in kept), reverse=True) or [0.0]
        new, before = [], 0
        for rnd in range(1, K + 1):
            live = max(sum(1 for c in counts if c < rnd), 1)   # teams still drafting this round
            new.append(rem[min(before + (live + 1) // 2, len(rem)) - 1])
            before += live
        if all(abs(a - b) < 0.5 for a, b in zip(new, costs)):
            return new
        costs = new
    return costs


def team_surplus(rows: List[dict], snap) -> float:
    """Best total (keeper value - pick cost) over keeping 0..K of `rows`."""
    if snap.keepers <= 0 or not snap.keeper_cost:
        return 0.0
    vals = sorted((r.get("next_vor", 0.0) for r in rows), reverse=True)
    best = run = 0.0
    for i, cost in enumerate(snap.keeper_cost):
        if i >= len(vals):
            break
        run += vals[i] - cost
        best = max(best, run)
    return best


def _premiums(snap, rows: List[dict]) -> Dict[str, float]:
    """player_id -> what he'd add to a typical other team's keeper surplus:
    the median over the teams that don't own him. Only players worth more
    than the cheapest slot's pick can add anything (that gap is the most any
    team gains), so the rest are left out."""
    if snap.keepers <= 0 or not snap.keeper_cost:
        return {}
    owner = {r["player_id"]: t for t, lst in snap.rosters.items() for r in lst}
    base = {t: team_surplus(lst, snap) for t, lst in snap.rosters.items()}
    out: Dict[str, float] = {}
    for r in rows:
        if r.get("next_vor", 0.0) <= snap.keeper_cost[-1]:
            continue
        gains = [team_surplus(lst + [r], snap) - base[t]
                 for t, lst in snap.rosters.items() if t != owner.get(r["player_id"])]
        if gains:
            out[r["player_id"]] = statistics.median(gains)
    return out


def premium(row: dict, snap) -> float:
    """How keeper-worthy a player is in trade-chart terms: his keeper value to
    a typical other team (0 if not worth keeping). It doesn't depend on who
    holds him or who'd receive him -- a receiving team's own keeper change is
    counted separately (trades.py adds it to their side of the deal)."""
    if snap.keepers <= 0 or not snap.keeper_cost:
        return 0.0
    cache = getattr(snap, "keeper_premium", None)
    if cache is None:                        # snapshot saved before it existed
        cache = snap.keeper_premium = _premiums(snap, snap.all_rows())
    return cache.get(row["player_id"], 0.0)
