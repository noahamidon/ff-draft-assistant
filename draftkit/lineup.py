"""Start/sit -- pick the lineup that maximizes P(beating this week's opponent).

Maximizing projected points is the right call only when you're a coin flip.
Treat each side's week as roughly Normal:

    P(win) = Phi( (mu_me - mu_opp) / sqrt(sigma_me^2 + sigma_opp^2) )

* Favored (mu_me > mu_opp): shrinking sigma_me raises P(win) -> prefer safe floors.
* Underdog: raising sigma_me raises P(win) -> prefer boom/bust upside.
* The opponent's own risk (sigma_opp, from the lineup they're expected to
  field: their set starters who'll play, with bye/OUT slots filled) sits in
  the denominator: against a volatile opponent your variance matters
  less, and against a safe lineup it matters more.

Search: for a grid of risk appetites lambda, solve the exact slot assignment
maximizing sum(mu_i + lambda * sigma_i^2) (a linear objective, so the
Hungarian algorithm solves it exactly with real ESPN slot eligibility), then
keep whichever lineup has the highest true P(win). That traces the
mean-variance frontier, which is where the P(win)-optimal lineup lives.
Players whose games have kicked off are locked in their current slot.

Scores aren't independent. Measured on 2025 weekly results (residual vs
projection), a QB moves with his own WRs (r=0.36), TEs (0.27) and RBs (0.08),
against the D/ST he faces (-0.46), and with the opposing QB (0.21). Those
correlations enter each lineup's variance and the covariance between the two
lineups, so stacks read as riskier and starting a D/ST against your own QB
reads as a hedge. The Normal model itself was checked on 8,000 simulated
matchups and is well calibrated.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .config import ESPN_SLOT_LABELS
from .season import (BENCH_SLOTS, IR_SLOT, Snapshot, _model_sd, live_fraction, play_prob,
                     replacement, week_mean, week_std)

_IDP_LABELS = {8: "DT", 9: "DE", 10: "LB", 11: "DL", 12: "CB", 13: "S", 14: "DB", 15: "DP"}
_SLOT_ORDER = [0, 1, 2, 4, 6, 3, 5, 23, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]


def slot_label(slot_id) -> str:
    if slot_id is None:
        return "—"
    sid = int(slot_id)
    return ESPN_SLOT_LABELS.get(sid) or _IDP_LABELS.get(sid) or str(sid)


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def win_prob(mu_me: float, sd_me: float, mu_opp: float, sd_opp: float) -> float:
    sd = math.sqrt(sd_me ** 2 + sd_opp ** 2)
    if sd < 1e-9:
        return 1.0 if mu_me > mu_opp else (0.5 if mu_me == mu_opp else 0.0)
    return phi((mu_me - mu_opp) / sd)


# --------------------------------------------------------------------------
# Exact assignment (Hungarian, O(n^2 m)), rows = slots, cols = players
# --------------------------------------------------------------------------
def _hungarian(cost: List[List[float]]) -> List[int]:
    n, m = len(cost), len(cost[0]) if cost else 0
    if n == 0:
        return []
    INF = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            ans[p[j] - 1] = j - 1
    return ans


def best_assignment(slots: List[int], players: List[dict], score) -> List[Optional[int]]:
    """For each slot, the index into `players` to start there (None = empty).
    `score(player) -> float` is maximized subject to eligibleSlots."""
    if not slots:
        return []
    n_real = len(players)
    EMPTY, BAD = 1000.0, 1e7          # leaving a slot empty is a big penalty
    cost = []
    for sid in slots:
        row = [(-score(p) if sid in p["elig"] else BAD) for p in players]
        row += [EMPTY] * len(slots)   # dummy "nobody" columns
        cost.append(row)
    ans = _hungarian(cost)
    return [j if 0 <= j < n_real and cost[i][j] < BAD else None
            for i, j in enumerate(ans)]


def expand_slots(lineup_slots: Dict[int, int]) -> List[int]:
    order = {s: i for i, s in enumerate(_SLOT_ORDER)}
    out = []
    for sid in sorted(lineup_slots, key=lambda s: order.get(s, 99)):
        out += [sid] * lineup_slots[sid]
    return out


# --------------------------------------------------------------------------
# Lineups
# --------------------------------------------------------------------------
_RHO_SAME_TEAM = {frozenset({"QB", "WR"}): 0.36, frozenset({"QB", "TE"}): 0.27,
                  frozenset({"QB", "RB"}): 0.08}
# Opponents in the same game. Backtest (2026 wks 1-11, three leagues, residual
# correlations clustered by game): QB vs opposing D/ST -0.68 [-0.77, -0.58]
# (set at the conservative -0.60); RB/WR/TE vs opposing D/ST -0.22/-0.22/-0.28.
_RHO_SAME_GAME = {frozenset({"QB", "DST"}): -0.60, frozenset({"QB"}): 0.21,
                  frozenset({"RB", "DST"}): -0.20, frozenset({"WR", "DST"}): -0.20,
                  frozenset({"TE", "DST"}): -0.20}


def _rho(a: dict, b: dict, snap: Optional[Snapshot]) -> float:
    if a["player_id"] == b["player_id"] or a.get("pro_team") in (None, "FA"):
        return 0.0
    pair = frozenset({a["pos"], b["pos"]})
    if a["pro_team"] == b["pro_team"]:
        return _RHO_SAME_TEAM.get(pair, 0.0)
    if snap is not None:
        opp = getattr(snap, "pro_opp", {}).get(a["pro_team"], {}).get(snap.week)
        if opp is not None and opp == b["pro_team"]:
            return _RHO_SAME_GAME.get(pair, 0.0)
    return 0.0


def _cov(xs: List[dict], ys: List[dict], snap: Optional[Snapshot]) -> float:
    """Covariance from performance spread only (a player who sits doesn't
    co-move with anyone): p_a * p_b * rho * sd_a * sd_b."""
    return sum(_rho(a, b, snap) * a["p"] * b["p"] * a["psd"] * b["psd"]
               for a in xs for b in ys if a["psd"] > 0 and b["psd"] > 0)


def _lineup_stats(entries: List[dict], snap: Optional[Snapshot] = None) -> Tuple[float, float]:
    mu = sum(e["mean"] for e in entries)
    var = sum(e["std"] ** 2 for e in entries)
    if snap is not None:
        var += sum(2 * _rho(a, b, snap) * a["p"] * b["p"] * a["psd"] * b["psd"]
                   for i, a in enumerate(entries) for b in entries[i + 1:])
    return mu, math.sqrt(max(var, 0.0))


def matchup_win_prob(me: List[dict], opp: List[dict], snap: Snapshot) -> float:
    """P(me > opp) with player correlations inside and across the lineups."""
    mu_m, sd_m = _lineup_stats(me, snap)
    mu_o, sd_o = _lineup_stats(opp, snap)
    var = sd_m ** 2 + sd_o ** 2 - 2 * _cov(me, opp, snap)
    sd = math.sqrt(max(var, 1e-9))
    return phi((mu_m - mu_o) / sd)


def _entry(slot, p, snap, week: Optional[int] = None) -> dict:
    w = snap.week if week is None else week
    mu = p.get("mu", {}).get(w, 0.0)
    psd = _model_sd(p["pos"], mu, snap) if mu > 0 else 0.0
    if w == snap.week and p.get("locked"):
        psd *= live_fraction(p, snap) ** 0.5
    if w == snap.week and p.get("game_over"):
        psd = 0.0
    return {"slot": slot, "slot_label": slot_label(slot), "player_id": p["player_id"],
            "name": p["name"], "pos": p["pos"], "pro_team": p["pro_team"],
            "injury": p["injury"], "mean": week_mean(p, w, snap),
            "std": week_std(p, w, snap), "p": play_prob(p, w, snap), "psd": psd,
            "locked": bool(p.get("locked")) and w == snap.week}


def current_lineup(rows: List[dict], snap: Snapshot) -> List[dict]:
    """The lineup a team has actually set on ESPN right now."""
    return [_entry(r["slot"], r, snap) for r in rows
            if r.get("slot") is not None and int(r["slot"]) not in BENCH_SLOTS]


def solve_lineup(rows: List[dict], snap: Snapshot, lam: float = 0.0, week: Optional[int] = None,
                 bonus=None) -> List[dict]:
    """Best lineup for risk appetite `lam` (0 = max projected points) in
    `week` (default: this week). This week, locked starters stay put and
    locked bench players can't come in. `bonus(row)` adds to a player's score
    (used to keep an opponent's chosen starters)."""
    w = snap.week if week is None else week
    slots = expand_slots(snap.lineup_slots)
    fixed, free_players = [], []
    for r in rows:
        if r.get("slot") == IR_SLOT:
            continue
        in_lineup = r.get("slot") is not None and int(r["slot"]) not in BENCH_SLOTS
        if w == snap.week and r.get("locked"):
            if in_lineup and int(r["slot"]) in slots:
                slots.remove(int(r["slot"]))
                fixed.append(_entry(int(r["slot"]), r, snap, w))
            continue
        free_players.append(r)

    def score(p):
        m, sd = week_mean(p, w, snap), week_std(p, w, snap)
        return m + lam * sd * sd + (bonus(p) if bonus else 0.0)

    picks = best_assignment(slots, free_players, score)
    out = list(fixed)
    for sid, j in zip(slots, picks):
        if j is not None:
            out.append(_entry(sid, free_players[j], snap, w))
    order = {sl: i for i, sl in enumerate(_SLOT_ORDER)}
    return sorted(out, key=lambda e: order.get(e["slot"], 99))


def _waiver_fillins(snap: Snapshot, rows: List[dict]) -> List[dict]:
    """Replacement-level free agents a manager could pick up for an empty or
    dead slot (one per lineup slot a position can fill)."""
    elig: Dict[str, set] = {}
    for r in snap.all_rows():
        elig.setdefault(r["pos"], set()).update(r.get("elig", []))
    out = []
    for pos, n in _fillin_counts(snap).items():
        val = replacement(snap, pos, snap.week)
        for i in range(n):
            out.append({"player_id": f"__waiver_{pos}_{i}", "name": f"Waiver {pos}", "pos": pos,
                        "pro_team": "FA", "elig": sorted(elig.get(pos, [])), "injury": "ACTIVE",
                        "slot": 20, "mu": {snap.week: val}, "play": {snap.week: 1.0 if val > 0 else 0.0}})
    return out


def _fillin_counts(snap: Snapshot) -> Dict[str, int]:
    cfg = snap.config
    return {pos: cfg.starters.get(pos, 0) + sum(c for c, e in cfg.flex_slots if pos in e)
            for pos in snap.replacement if cfg.starters.get(pos, 0) or any(pos in e for _, e in cfg.flex_slots)}


def expected_lineup(rows: List[dict], snap: Snapshot) -> Tuple[List[dict], str]:
    """The lineup a team will most likely field this week: the starters they've
    set who will actually play stay in (a manager's choice is evidence), and
    only bye / OUT / empty slots are filled -- from their bench, or a waiver
    pickup at replacement level if the bench has no one."""
    set_lu = current_lineup(rows, snap)
    if not set_lu:
        return solve_lineup(rows + _waiver_fillins(snap, rows), snap), "projected best lineup"
    live_ids = {e["player_id"] for e in set_lu if e["mean"] > 0}
    dead = len(set_lu) - len(live_ids) + max(0, len(expand_slots(snap.lineup_slots)) - len(set_lu))
    lu = solve_lineup(rows + _waiver_fillins(snap, rows), snap,
                      bonus=lambda r: 500.0 if r["player_id"] in live_ids else 0.0)
    if dead == 0:
        return lu, "set lineup"
    return lu, f"set lineup ({dead} bye/out slot{'s' if dead != 1 else ''} filled)"


_LAMBDAS = [x / 100.0 for x in range(-10, 11, 1)]
MIN_TILT_GAIN = 0.005      # a risk tilt must add 0.5pp of win chance over max points


def start_sit(snap: Snapshot, my_tid: int, opp_tid: Optional[int] = None,
              use_schedule: bool = True) -> dict:
    """Recommended lineup vs this week's opponent, plus the comparison set.
    opp_tid=None uses the scheduled opponent unless use_schedule is False
    (then there's no opponent and the lineup maximizes points)."""
    my_rows = snap.rosters.get(int(my_tid), [])
    if opp_tid is None and use_schedule:
        opp_tid = snap.opponent_of(int(my_tid))

    opp_lineup, opp_source, opp_set = [], "none", []
    if opp_tid is not None:
        opp_rows = snap.rosters.get(int(opp_tid), [])
        opp_set = current_lineup(opp_rows, snap)
        opp_lineup, opp_source = expected_lineup(opp_rows, snap)
    mu_o, sd_o = _lineup_stats(opp_lineup, snap)

    cur = current_lineup(my_rows, snap)
    max_pts = solve_lineup(my_rows, snap, 0.0)

    def objective(lu):
        return matchup_win_prob(lu, opp_lineup, snap) if opp_tid is not None else _lineup_stats(lu)[0]

    # start from max points; a risk tilt is adopted only if it's clearly better
    p_max = objective(max_pts)
    best, best_p, best_lam = max_pts, p_max, 0.0
    seen = {tuple(sorted(e["player_id"] for e in max_pts))}
    if opp_tid is not None:
        for lam in sorted(_LAMBDAS, key=abs):
            lu = solve_lineup(my_rows, snap, lam)
            key = tuple(sorted(e["player_id"] for e in lu))
            if key in seen:
                continue
            seen.add(key)
            p = objective(lu)
            if p > best_p:
                best, best_p, best_lam = lu, p, lam
        if best_p - p_max < MIN_TILT_GAIN:
            best, best_p, best_lam = max_pts, p_max, 0.0

    def summary(lu):
        mu, sd = _lineup_stats(lu, snap)
        return {"lineup": lu, "mean": mu, "std": sd,
                "win_prob": matchup_win_prob(lu, opp_lineup, snap) if opp_tid is not None else None}

    rec = summary(best)
    mp = summary(max_pts)
    cur_ids = {e["player_id"] for e in cur}
    rec_ids = {e["player_id"] for e in best}
    names = {r["player_id"]: r["name"] for r in my_rows}
    changes = {"start": [names[i] for i in rec_ids - cur_ids if i in names],
               "bench": [names[i] for i in cur_ids - rec_ids if i in names]}

    edge = rec["mean"] - mu_o
    gain = 100 * ((rec["win_prob"] or 0) - (mp["win_prob"] or 0))
    cost = mp["mean"] - rec["mean"]
    if opp_tid is None:
        stance = "No opponent this week — maximizing projected points."
    elif best_lam > 0:
        stance = (f"You're projected {abs(edge):.1f} pts behind, so the lineup leans toward upside: "
                  f"+{gain:.1f} pts of win chance for {cost:.1f} fewer projected points.")
    elif best_lam < 0:
        stance = (f"You're projected {edge:.1f} pts ahead, so the lineup leans toward safe floors: "
                  f"+{gain:.1f} pts of win chance for {cost:.1f} fewer projected points.")
    else:
        stance = "Max projected points is also your best shot at winning this week."

    set_mu, set_sd = _lineup_stats(opp_set, snap)
    return {
        "opponent": opp_tid, "opp_lineup": opp_lineup, "opp_source": opp_source,
        "opp_mean": mu_o, "opp_std": sd_o, "opp_set_mean": set_mu, "opp_set_std": set_sd,
        "current": summary(cur), "max_points": mp, "recommended": rec,
        "risk_lambda": best_lam, "changes": changes, "stance": stance,
    }


def team_week_strength(rows: List[dict], snap: Snapshot, week: Optional[int] = None) -> Tuple[float, float]:
    """(mean, std) of a team's best lineup in `week` -- used by the outlook."""
    return _lineup_stats(solve_lineup(rows, snap, 0.0, week=week), snap)
