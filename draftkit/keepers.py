"""Keeper analysis.

Decision rule for THIS league: keep up to 3 players; the 1st costs your round-1
pick, the 2nd your round-2 pick, the 3rd your round-3 pick.

Keeping is worth it only when the player is worth more than the pick you forfeit
to keep him. Concretely, keeping k players means giving up the picks you would
otherwise make in rounds 1..k. We draft each scenario out on the value board
over your first 3 rounds (every keeper leaguewide off the board, keeper slots
taking no player, players you don't keep back in the pool), so:

    net_surplus(keep k) = [your best k keepers + who you draft at your
                           remaining keeper-round picks]
                          - [who you draft at all of those picks keeping nobody]

The forfeited picks buy distinct players, and every scenario is scored over the
same picks. We evaluate k = 0,1,2,3 and recommend the k with the highest net
surplus, and show each keeper's surplus on top of the ones above him, next to
the pick it costs. "Value" is VORP (replacement-aware), so it already reflects
superflex + your scoring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from .config import LeagueConfig
from .valuation import add_vorp, prob_available


def pick_overall_numbers(my_slot: int, team_count: int, rounds: int, linear_rounds: int = 0) -> List[int]:
    """Overall pick numbers for a draft slot. The first `linear_rounds` run in
    set order (keeper rounds); snaking begins the round after."""
    picks = []
    for r in range(rounds):                      # 0-indexed round
        base = r * team_count
        if r < linear_rounds or (r - linear_rounds) % 2 == 0:
            picks.append(base + my_slot)          # forward
        else:
            picks.append(base + (team_count - my_slot + 1))  # reverse
    return picks


def best_available_value(
    players: pd.DataFrame,
    gone_ids: set,
    overall_pick: int,
    value_col: str = "vorp",
    survive_threshold: float = 0.5,
    adp_scale: float = 10.0,
) -> Optional[pd.Series]:
    """The player you'd realistically draft at `overall_pick` — i.e. the
    opportunity cost of spending that pick on a keeper.

    In a value-based draft, roughly (overall_pick - 1) players are gone by the
    time you pick (whether taken live or held as keepers), so the best player
    still available is about the (overall_pick)-th best by value. We therefore
    walk the value board from that slot and return the first player not already
    kept/taken. This is ADP-independent, which matters in superflex leagues
    where ADP badly lags true QB value and would otherwise invent a phantom
    "someone just as good is still there" alternative.
    """
    board = players.sort_values(value_col, ascending=False).reset_index(drop=True)
    n = len(board)
    if n == 0:
        return None
    gone = {str(g) for g in gone_ids}
    start = min(max(overall_pick - 1, 0), n - 1)
    for j in range(start, n):
        if str(board.iloc[j]["player_id"]) not in gone:
            return board.iloc[j]
    for j in range(n):                     # fallback: best non-gone anywhere
        if str(board.iloc[j]["player_id"]) not in gone:
            return board.iloc[j]
    return board.iloc[-1]


@dataclass
class KeeperResult:
    recommended_keep: int
    per_keeper: pd.DataFrame       # each candidate vs the pick it would cost
    by_count: pd.DataFrame         # net surplus for keeping k = 0..3
    seats_estimated: bool = False  # rival keeper slots inferred, not known


def _expected_keepers_before(overall: int, team_count: int, counts: List[int]) -> float:
    """Rival keeper slots expected before `overall` when only each rival's
    keeper COUNT is known: a rival keeping c holds his round-1..c picks, so
    every rival keeping >= r fills a slot in each earlier round r, and in this
    round the ones keeping that deep sit before you in (your position - 1) of
    the other team_count - 1 seats."""
    rnd = (overall - 1) // team_count + 1
    pos = overall - (rnd - 1) * team_count            # 1..team_count, snake rounds too
    n_r = lambda r: sum(1 for c in counts if c >= r)  # noqa: E731
    return (sum(n_r(r) for r in range(1, rnd))
            + n_r(rnd) * (pos - 1) / max(1, team_count - 1))


def evaluate_keepers(
    candidate_names: List[str],
    players: pd.DataFrame,
    config: LeagueConfig,
    my_slot: int,
    other_keeper_ids: Optional[set] = None,
    max_keep: Optional[int] = None,
    value_col: str = "vorp",
    candidate_ids: Optional[List[str]] = None,
    other_keeper_overalls: Optional[List[int]] = None,
    other_keeper_counts: Optional[List[int]] = None,
) -> KeeperResult:
    """Rank your keeper candidates and recommend how many to keep.

    candidate_names       : your keeper options (matched against players["name"])
    candidate_ids         : optional player_ids (matched first; more robust)
    other_keeper_ids      : player_ids kept by OTHER teams (removed from pool)
    other_keeper_overalls : the overall pick slots those rivals' keepers occupy.
                            Keepers burn picks, so FEWER live picks happen before
                            your slot -- meaning better players fall to you, which
                            raises your draft alternative and lowers keeper value.
                            Pass [] (not None) when seats are known and no rival keeps.
    other_keeper_counts   : how many each rival keeps, for rivals whose seats are
                            NOT in other_keeper_overalls; their slots are then
                            estimated (KeeperResult.seats_estimated). With neither
                            seats nor counts, the kept players are spread evenly
                            over the rivals.
    my_slot               : your draft slot, 1..team_count

    Each keep-k scenario is drafted out on the value board over the same picks
    (your first max_keep rounds): keeper slots take no player, every live slot
    takes the next player by value, and the candidates you don't keep go back
    in the pool. net_surplus(k) is scenario k's value minus scenario 0's, so
    the alternatives are distinct players and keeping one also shows its
    knock-on effect on your later keeper-round picks. A row's surplus is what
    keeping that candidate adds on top of the ones above him:
    keeper_value - pick_value + knock_on.
    """
    if max_keep is None:
        max_keep = int(getattr(config, "keeper_rounds", 0) or 3)
    players = add_vorp(players, config) if value_col == "vorp" and "vorp" not in players else players.copy()
    if value_col not in players:
        players = add_vorp(players, config)

    T = config.team_count
    other_keeper_ids = set(str(x) for x in (other_keeper_ids or set()))
    okos = sorted(other_keeper_overalls) if other_keeper_overalls is not None else []
    counts = [int(c) for c in (other_keeper_counts or []) if int(c) > 0]
    estimated = bool(counts)
    if other_keeper_overalls is None and other_keeper_counts is None and other_keeper_ids:
        q, rem = divmod(len(other_keeper_ids), max(1, T - 1))   # spread evenly
        counts = [q + 1] * rem + [q] * (T - 1 - rem)
        counts = [c for c in counts if c > 0]
        estimated = True

    def keepers_before(o: int) -> float:
        known = sum(1 for x in okos if x < o)
        return known + (_expected_keepers_before(o, T, counts) if counts else 0.0)

    if candidate_ids:
        cands = players[players["player_id"].astype(str).isin([str(c) for c in candidate_ids])].copy()
    else:
        cands = players[players["name"].isin(candidate_names)].copy()
    cands = cands.sort_values(value_col, ascending=False).reset_index(drop=True)
    n_keep = min(max_keep, len(cands))

    my_picks = pick_overall_numbers(my_slot, config.team_count, config.roster_size,
                                    getattr(config, "keeper_rounds", 0))
    span = my_picks[:max_keep]                  # every scenario is scored over these picks
    cand_ids = [str(x) for x in cands["player_id"]]
    cand_vals = [float(v) for v in cands[value_col]]
    pool_all = players[~players["player_id"].astype(str).isin(other_keeper_ids)]
    pool_all = pool_all.sort_values(value_col, ascending=False)

    totals, alts = [], []
    for k in range(n_keep + 1):
        kept = set(cand_ids[:k])
        board = pool_all[~pool_all["player_id"].astype(str).isin(kept)].reset_index(drop=True)
        vals = board[value_col].to_numpy(dtype=float)
        names = board["name"].tolist()
        total, last, row_alts = sum(cand_vals[:k]), -1, {}
        for r in range(k, len(span)):
            o = span[r]
            # live picks before this one: every earlier slot, minus rival keeper
            # slots and your own k keeper slots (all in earlier rounds)
            live = int(math.floor((o - 1) - keepers_before(o) - k + 0.5))
            idx = min(max(live, last + 1, 0), len(board) - 1) if len(board) else -1
            last = idx
            if idx >= 0:
                total += float(vals[idx])
                row_alts[r] = (names[idx], float(vals[idx]))
        totals.append(total)
        alts.append(row_alts)
    net = [t - totals[0] for t in totals]

    per_rows = []
    for i in range(n_keep):
        alt_name, alt_val = alts[i].get(i, ("(none)", 0.0))
        per_rows.append({
            "keeper": cands.loc[i, "name"],
            "pos": cands.loc[i, "pos"],
            "keeper_value": round(cand_vals[i], 1),
            "cost_round": i + 1,
            "cost_pick": span[i],
            "best_available_there": alt_name,
            "pick_value": round(alt_val, 1),
            "surplus": round(net[i + 1] - net[i], 1),
            # what keeping him does to your later keeper-round picks (e.g. +X
            # when you'd otherwise draft him back with one of them)
            "knock_on": round((net[i + 1] - net[i]) - (cand_vals[i] - alt_val), 1),
        })
    per_keeper = pd.DataFrame(per_rows)

    by_count = pd.DataFrame([{"keep": k, "net_surplus": round(net[k], 1)} for k in range(n_keep + 1)])
    recommended = int(by_count.loc[by_count["net_surplus"].idxmax(), "keep"])
    return KeeperResult(recommended, per_keeper, by_count, estimated)
