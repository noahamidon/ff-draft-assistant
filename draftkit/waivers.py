"""Waivers -- who to add, who to drop, and what the rest of the league is doing.

A pickup's value is how much it raises your roster's rest-of-season lineup
points (see season.roster_ros_value) after making room by dropping the player
whose loss hurts least. Because this week is valued from ESPN's weekly
projection (byes and injuries included) and later weeks from ROS rates, a
streamer who plugs a bye/injury hole this week gets credit for exactly the
points he adds this week, while a long-term upgrade earns it every week.
Players whose games have kicked off are locked: this week's points stay with
whoever started them, and a locked player can only be dropped (or moved to
IR) once his lock clears, so a move that relies on him counts from next week.
An empty IR slot is used before anyone is dropped -- but only until the
injured player is back, when someone has to go: that drop is part of the move
and counted from his return week.

Each pickup then gets a verdict -- "should I actually do it?": a move has to
clear its cost by a meaningful margin (a waiver claim spends your priority,
worth more the higher you sit: until the weekly reset when the league resets
the order, for the rest of the season on rolling waivers), and be likely to
help once projection uncertainty is accounted for. plan_moves() builds the
moves one at a time: make the best qualifying move, re-evaluate every other
pickup against the updated roster, repeat -- so two pickups that fix the same
hole don't both get recommended.
"""

from __future__ import annotations

import copy
from statistics import NormalDist
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .keeper_value import team_surplus
from .season import (IR_SLOT, OUTLOOK_SD, Snapshot, injury_label, play_prob, replacement, roster_week_values,
                     ros_points, slot_value, week_mean)

# Is a move worth making?
MIN_NET_GAIN = 3.0             # lineup pts a move must add, after its cost...
MIN_GAIN_PER_WEEK = 0.4        # ...and, for season-long upgrades, this much per week left
PRIORITY_COST_PER_WEEK = 0.5   # cost of spending top waiver priority, per week it stays spent
# Injury statuses ESPN lets into an IR slot (OUT players sit in IR slots in real leagues).
IR_ELIGIBLE = frozenset({"INJURY_RESERVE", "OUT"})
_BENCH_SLOT = 20
# "Likely to help" is evaluated on a fixed grid of each player's production
# quantiles -- the same points for every candidate, no random draws -- so it
# is exact to well under a point of probability and can't depend on the order
# candidates are scored in.
CONF_GRID = 128
_Z = np.array([NormalDist().inv_cdf((k + 0.5) / CONF_GRID) for k in range(CONF_GRID)])


def _wt(snap: Snapshot, w: int) -> float:
    """What a point in week w counts for (playoffs.title_stakes): 1 for every
    week unless title weights are set, then 0 after the title game."""
    ww = getattr(snap, "week_weight", None)
    return ww.get(w, 0.0) if ww else 1.0


def _wsum(snap: Snapshot, wv: Dict[int, float], keep: Optional[Callable[[int], bool]] = None) -> float:
    return sum(v * _wt(snap, w) for w, v in wv.items() if keep is None or keep(w))


def _weighted(snap: Snapshot) -> bool:
    return bool(getattr(snap, "week_weight", None))


def source_summary(row: dict, key: str = "est") -> str:
    """'ESPN / Sleeper / FantasyPros' numbers for display ('–' = no data)."""
    est = row.get(key) or {}
    return " / ".join("–" if est.get(k) is None else f"{est[k]:.1f}"
                      for k in ("ESPN", "Sleeper", "FantasyPros"))


def streaming_baseline(snap: Snapshot) -> dict:
    """This week's replacement level per position (what you can stream)."""
    order = ["QB", "RB", "WR", "TE", "K", "DST", "IDP"]
    return {p: round(replacement(snap, p, snap.week), 1)
            for p in order if p in snap.replacement and p in _started_positions(snap)}


def _ir_capacity(snap: Snapshot) -> int:
    """IR slots per team: the league setting, or -- for a snapshot without
    it -- the most any team has filled (a lower bound)."""
    used = max((sum(r.get("slot") == IR_SLOT for r in rows) for rows in snap.rosters.values()),
               default=0)
    return max(int(getattr(snap, "ir_slots", 0) or 0), used)


def _absence(r: dict, snap: Snapshot) -> tuple:
    """Sort key, longest absence first: on IR before OUT, then the fewest
    expected games left."""
    return (r.get("injury") != "INJURY_RESERVE",
            sum(play_prob(r, w, snap) for w in snap.remaining_weeks))


def _back_week(r: dict, snap: Snapshot) -> Optional[int]:
    """The first later week he's expected to play (None: not this season)."""
    return next((w for w in snap.remaining_weeks if w > snap.week and play_prob(r, w, snap) > 0),
                None)


def _ir_movable(r: dict, snap: Snapshot) -> bool:
    """IR-eligible, and moving him would free a spot: a locked player can't
    change slots until his lock clears (next week), so he has to still be out
    then."""
    if r.get("injury") not in IR_ELIGIBLE:
        return False
    back = _back_week(r, snap)
    return not r.get("locked") or back is None or back > snap.week + 1


def _roster_spots(rows: List[dict], snap: Snapshot
                  ) -> Tuple[List[dict], List[dict], List[List[dict]]]:
    """(active, ir, ir_moves): who takes a roster spot, who's on IR, and the
    ways to free one spot by moving IR-eligible players into empty IR slots
    (each a list of who moves). IR occupants no longer eligible count as
    active. One player normally frees the spot and every candidate is an
    option; a roster already over the limit needs several, longest absence
    first (only the first one back is charged a drop -- that roster is over
    the limit before any move, too). The spot is only free until he's back
    (_back_week), and a move relying on a locked player waits for his lock
    (like dropping one)."""
    on_ir = [r for r in rows if r.get("slot") == IR_SLOT]
    ir = [r for r in on_ir if r.get("injury") in IR_ELIGIBLE]
    active = ([r for r in rows if r.get("slot") != IR_SLOT]
              + [r for r in on_ir if r.get("injury") not in IR_ELIGIBLE])
    need = len(active) - snap.config.roster_size + 1
    cands = sorted((r for r in active if _ir_movable(r, snap)),
                   key=lambda r: (_absence(r, snap), bool(r.get("locked"))))
    if need <= 0 or need > min(_ir_capacity(snap) - len(ir), len(cands)):
        return active, ir, []
    return active, ir, ([[c] for c in cands] if need == 1 else [cands[:need]])


def _with_slot(rows: List[dict], moved: List[dict], slot: int) -> List[dict]:
    return [dict(r, slot=slot) if any(r is m for m in moved) else r for r in rows]


def _lock_note(r: dict) -> str:
    return " once his game lock clears" if r.get("locked") else ""


def _staying(rows: List[dict]) -> List[dict]:
    """The players still on the roster at season's end."""
    return [r for r in rows if r.get("_until") is None]


def _week_values(rows: List[dict], snap: Snapshot, weeks: List[int],
                 means: Optional[Dict[Tuple[str, int], float]] = None,
                 team: Optional[int] = None) -> Dict[int, float]:
    """season.roster_week_values for a roster where some players leave later:
    a row with `_until` = R is dropped in week R (to make room for an IR
    player's return), so he only counts before then."""
    leaving = [(i, r["_until"]) for i, r in enumerate(rows) if r.get("_until") is not None]
    if not leaving:
        return roster_week_values(rows, snap, weeks, means, team=team)
    groups: Dict[tuple, List[int]] = {}
    for w in weeks:
        groups.setdefault(tuple(i for i, until in leaving if w >= until), []).append(w)
    out: Dict[int, float] = {}
    for gone, span in groups.items():
        sub = [r for i, r in enumerate(rows) if i not in gone]
        out.update(roster_week_values(sub, snap, span, means, team=team))
    return {w: out[w] for w in weeks}


def _value_after(new_rows: List[dict], waits: bool, snap: Snapshot, team: int,
                 base_week: float) -> Dict[int, float]:
    """Lineup value per remaining week of the roster after a move. A move
    that relies on a locked player (dropped, or moved to IR) waits for his
    lock to clear, so this week then stays as it is (`base_week`)."""
    if waits:
        later = [w for w in snap.remaining_weeks if w > snap.week]
        return {snap.week: base_week, **_week_values(new_rows, snap, later, team=team)}
    return _week_values(new_rows, snap, snap.remaining_weeks, team=team)


def _depth_fn(rows: List[dict], snap: Snapshot, team: int) -> Callable[[dict], float]:
    """Tie-break between drops the lineup model values the same: what each
    player is worth as a fill-in. The model starts one expected-value lineup a
    week, so a backup only scores on byes -- but lineups are set once you know
    who's out, so the backup who'd start when a starter sits beats a dead
    roster spot. First order, everyone at his points if he plays:
    E[lineup] ~ V - sum_i P(i sits) * (V - V without i). Returns
    player -> what losing him costs in that, over the remaining weeks (for a
    player not on `rows`, what adding him is worth)."""
    weeks = snap.remaining_weeks
    means: dict = {}

    def value(sub: List[dict]) -> float:
        for r in sub:
            if (r["player_id"], weeks[0]) not in means:
                means.update({(r["player_id"], w): r.get("mu", {}).get(w, 0.0)
                              if play_prob(r, w, snap) > 0 else 0.0 for w in weeks})
        full = _week_values(sub, snap, weeks, means, team=team)
        tot = _wsum(snap, full)
        for i in sub:
            sits = [(w, 1.0 - play_prob(i, w, snap)) for w in weeks
                    if i.get("_until") is None or w < i["_until"]]
            if any(s > 0 for _, s in sits):
                wo = _week_values([r for r in sub if r is not i], snap, weeks, means, team=team)
                tot -= sum(s * (full[w] - wo[w]) * _wt(snap, w) for w, s in sits)
        return tot

    cache: dict = {}
    on = {r["player_id"] for r in rows}

    def loss(r: dict) -> float:
        if "_all" not in cache:
            cache["_all"] = value(rows)
        if r["player_id"] not in cache:
            cache[r["player_id"]] = round(
                cache["_all"] - value([x for x in rows if x["player_id"] != r["player_id"]])
                if r["player_id"] in on else value(rows + [r]) - cache["_all"], 3)
        return cache[r["player_id"]]
    return loss


def rank_pickups(snap: Snapshot, my_tid: int, top: int = 25,
                 pool_size: int = 80, min_gain: float = 0.5,
                 rows: Optional[List[dict]] = None, exclude: frozenset = frozenset(),
                 protect: frozenset = frozenset(), only: Optional[frozenset] = None) -> pd.DataFrame:
    """Best pickups for a roster (yours by default), each with its best drop.
    `exclude` = free agents already taken; `protect` = players not to drop.
    An empty IR slot is filled before anyone is dropped (`ir_move`), but the
    spot is only free until the injured player is back (`back_wk`): then
    whoever costs least from that week on has to go (`later_drop_id`; `drop`
    reads 'X when Y returns in wk N'), and that's counted. Dropping a locked
    player waits for his lock to clear, so that move leaves this week as it
    is (`drop_locked`); so does an IR move of a locked player.
    Moves that are worth the same go to an open spot, then an IR move
    (longest absence first), then an unlocked drop; a drop goes to whoever
    is least useful as a fill-in, then has the fewest ROS points. A player
    already leaving at a later week (`_until`) can't be dropped again."""
    my_tid = int(my_tid)
    rows = list(rows if rows is not None else snap.rosters.get(my_tid, []))
    active, ir, ir_moves = _roster_spots(rows, snap)
    base_wv = _week_values(rows, snap, snap.remaining_weeks, team=my_tid)
    base_total, base_week = _wsum(snap, base_wv), base_wv.get(snap.week, 0.0)
    open_spot = len(active) < snap.config.roster_size
    # keeper leagues: next season's keeper surplus counts too (weighted)
    kw = snap.keeper_weight if snap.keepers > 0 else 0.0
    base_keep = team_surplus(_staying(rows), snap) if kw else 0.0
    depth = _depth_fn(rows, snap, my_tid)
    droppable = [r for r in active if r["player_id"] not in protect and r.get("_until") is None]
    # each IR move: (who moves, his return week, who that is, waits on a lock, tie-break)
    ir_info = []
    for xs in ir_moves:
        back_x = min((x for x in xs if _back_week(x, snap) is not None),
                     key=lambda x: _back_week(x, snap), default=None)
        away = _absence(xs[-1], snap)
        ir_info.append((xs, None if back_x is None else _back_week(back_x, snap), back_x,
                        next((x for x in xs if x.get("locked")), None),
                        (not away[0], -away[1], not xs[-1].get("locked"))))

    def drop_key(d: dict) -> tuple:                 # higher = better to drop
        return (-depth(d), -ros_points(d, snap), -(d.get("pct_owned") or 0.0))

    def tiebreak(opt: tuple) -> tuple:
        kind, info, d = opt
        if kind == "open":
            return (3,)
        if kind == "ir":
            return (2, info[4]) if d is None else (1, info[4], drop_key(d))
        return (0, not d.get("locked")) + drop_key(d)

    # candidates: best long-term + best this-week (streamers)
    fas = [f for f in snap.free_agents
           if f["pos"] in _started_positions(snap) and f["player_id"] not in exclude]
    by_ros = sorted(fas, key=lambda f: ros_points(f, snap), reverse=True)[:pool_size]
    by_week = sorted(fas, key=lambda f: week_mean(f, snap.week, snap), reverse=True)[:20]
    pool = {f["player_id"]: f for f in by_ros + by_week}.values()
    if only is not None:                             # just these free agents
        pool = [f for f in fas if f["player_id"] in only]

    out = []
    for fa in pool:
        options = []                                 # (total, this week, keeper, option)
        added = active + ir + [fa]
        keep_added = kw * (team_surplus(_staying(added), snap) - base_keep) if kw else 0.0
        if open_spot:
            wv = _value_after(added, False, snap, my_tid, base_week)
            options.append((_wsum(snap, wv), wv[snap.week], keep_added, ("open", None, None)))
        drop_wv, drop_keep = {}, {}
        for d in droppable:
            new_rows = [r for r in active if r is not d] + ir + [fa]
            wv = drop_wv[d["player_id"]] = _value_after(new_rows, bool(d.get("locked")),
                                                        snap, my_tid, base_week)
            keep = drop_keep[d["player_id"]] = (
                kw * (team_surplus(_staying(new_rows), snap) - base_keep) if kw else 0.0)
            options.append((_wsum(snap, wv), wv[snap.week], keep, ("drop", None, d)))
        by_wait = {}
        for info in ir_info:
            waits = info[3] is not None
            if waits not in by_wait:
                by_wait[waits] = _value_after(added, waits, snap, my_tid, base_week)
            wv, back = by_wait[waits], info[1]
            if back is None:                         # out for the season: the spot is his
                options.append((_wsum(snap, wv), wv[snap.week], keep_added, ("ir", info, None)))
                continue
            # from his return on, someone goes: each plain drop's roster (or, if
            # it's the add, today's) from that week
            pre = _wsum(snap, wv, lambda w: w < back)
            for d in droppable + [fa]:
                post_wv, keep = ((base_wv, 0.0) if d is fa
                                 else (drop_wv[d["player_id"]], drop_keep[d["player_id"]]))
                options.append((pre + _wsum(snap, post_wv, lambda w: w >= back),
                                wv[snap.week], keep, ("ir", info, d)))
        best, best_tb = None, None
        for total, wk, keep, opt in options:
            gain = total - base_total
            score = round(gain + keep, 3)
            if best is not None and score < best[0]:
                continue
            if best is not None and score == best[0]:
                tb = tiebreak(opt)
                best_tb = best_tb or tiebreak(best[4])
                if not tb > best_tb:
                    continue
                best_tb = tb
            else:
                best_tb = None
            best = (score, gain, wk - base_week, keep, opt)
        if best is None or best[1] + best[3] < min_gain:
            continue
        _, gain, wgain, keep, (kind, info, d) = best
        drop = d if kind == "drop" else None
        later_drop = d if kind == "ir" else None
        if kind == "ir":
            xs, back, back_x, ir_wait = info[:4]
            ir_move = f"move {' and '.join(x['name'] for x in xs)} to IR{_lock_note(ir_wait or {})}"
        if later_drop is not None:
            who = "he" if later_drop is back_x else back_x["name"]
            drop_txt = f"{later_drop['name']} when {who} returns in wk {back}"
        out.append({
            "add": fa["name"], "pos": fa["pos"], "team": fa["pro_team"],
            "status": "Waivers" if fa["status"] == "WAIVERS" else "Free agent",
            "owned_%": round(fa["pct_owned"], 1),
            "inj": injury_label(fa, snap),
            "this_wk_proj": round(week_mean(fa, snap.week, snap), 1),
            "plays_%": round(100 * play_prob(fa, snap.week, snap)),
            "ESPN / Sleeper / FP": source_summary(fa),
            "ros_ppg": round(fa["rate"], 1),
            "gain_this_wk": round(wgain, 1),
            "gain_ros": round(gain, 1),
            "keeper_gain": round(keep, 1),
            "drop": (drop["name"] if drop else drop_txt if later_drop is not None
                     else "(open spot)"),
            "drop_pos": (drop or later_drop or {}).get("pos", ""),
            "ir_move": ir_move if kind == "ir" else "",
            "drop_locked": bool(drop and drop.get("locked")),
            "player_id": fa["player_id"],
            "drop_id": drop["player_id"] if drop else None,
            "ir_ids": tuple(x["player_id"] for x in xs) if kind == "ir" else (),
            "later_drop_id": later_drop["player_id"] if later_drop is not None else "",
            "back_wk": back if later_drop is not None else 0,
        })
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["_total"] = df["gain_ros"] + df["keeper_gain"]
    return (df.sort_values("_total", ascending=False).head(top)
            .drop(columns="_total").reset_index(drop=True))


def claim_cost(snap: Snapshot, my_tid: int, status: str, rank: Optional[int] = None) -> float:
    """Lineup points a waiver claim 'spends'. Free agents cost nothing; with
    FAAB the cost is your bid, not points. A claim drops you to the back of
    the order -- costly at #1, nearly free at last -- for the rest of the
    season on rolling waivers, but only until the next reset when the league
    resets the order every week (snap.waiver_reset). `rank` = your place in
    the order (default: your current one)."""
    if status != "Waivers" or snap.faab:
        return 0.0
    n = max(len(snap.teams), 2)
    rank = rank or (snap.teams.get(int(my_tid)) or {}).get("waiver_rank") or n
    share = 1.0 - (min(max(int(rank), 1), n) - 1) / (n - 1)
    weeks = (1.0 if getattr(snap, "waiver_reset", False)
             else sum(_wt(snap, w) for w in snap.remaining_weeks))
    return PRIORITY_COST_PER_WEEK * share * weeks


def _evaluate(snap: Snapshot, my_tid: int, rows: List[dict], pk: pd.DataFrame,
              conf_top: int = 12, rank: Optional[int] = None) -> pd.DataFrame:
    """Verdict, confidence and reasoning for each pickup against `rows`;
    `rank` = your place in the waiver order (default: your current one).

    Confidence = P(the move helps) when the added and the dropped player each
    produce above or below projection (lognormal, OUTLOOK_SD). The gain
    splits into V(new roster | add's factor) - V(old roster | drop's factor),
    so it is evaluated exactly over a CONF_GRID x CONF_GRID grid of their
    quantiles. A drop that waits for an IR player's return keeps that player
    on both rosters until then, so before that week the new roster's value
    depends on both factors: the full grid, still exact (see grid()).
    This week's points of a player whose game has locked are known and don't
    vary; a move that drops a locked player, or opens the spot by moving one
    to IR, only counts from next week."""
    res = pk.copy()
    if res.empty:
        return res
    my_tid = int(my_tid)
    own_rank = (snap.teams.get(my_tid) or {}).get("waiver_rank")
    rank = rank or own_rank
    later_claim = rank is not None and own_rank is not None and int(rank) != int(own_rank)
    reset = bool(getattr(snap, "waiver_reset", False))
    by_id = {r["player_id"]: r for r in rows}
    fa_by_id = {f["player_id"]: f for f in snap.free_agents}
    weeks = snap.remaining_weeks
    later = [w for w in weeks if w > snap.week]
    n_weeks = max(sum(_wt(snap, w) for w in weeks), 1.0)   # weighted weeks left
    adds = [fa_by_id[p] for p in res["player_id"] if p in fa_by_id]
    base_means = {(r["player_id"], w): slot_value(r, w, snap) for r in rows + adds for w in weeks}

    def factors(r: dict) -> np.ndarray:
        sd = OUTLOOK_SD.get(r["pos"], 0.35)
        return np.exp(-0.5 * sd ** 2 + sd * _Z)

    def own(r: dict, span: List[int]) -> List[Tuple[int, float]]:
        return [(w, week_mean(r, w, snap)) for w in span if not (w == snap.week and r.get("locked"))]

    def value(roster: List[dict], span: List[int], means: dict) -> float:
        return _wsum(snap, _week_values(roster, snap, span, means, team=my_tid))

    def totals(roster: List[dict], r: Optional[dict], span: List[int]) -> np.ndarray:
        """Lineup value of `roster` over `span` with r's production at each quantile."""
        if r is None:
            return np.array([value(roster, span, base_means)])
        means = dict(base_means)
        mine = own(r, span)
        out = np.empty(CONF_GRID)
        for k, f in enumerate(factors(r)):
            for w, wm in mine:
                means[(r["player_id"], w)] = base_means[(r["player_id"], w)] + wm * (f - 1.0)
            out[k] = value(roster, span, means)
        return out

    def grid(roster: List[dict], r1: dict, r2: dict, span: List[int]) -> np.ndarray:
        """Lineup value of `roster` over `span` with r1 at quantile i and r2 at
        quantile j (K x 1 when r2 scores nothing there). A week's lineup is
        the better of the best one without r2 and r2's points + the best rest
        around him, so two lineups per i give the whole row exactly."""
        o1, o2 = own(r1, span), dict(own(r2, span))
        if not any(o2.values()):
            return totals(roster, r1, span)[:, None]
        means = dict(base_means)
        pid = r2["player_id"]
        without = [r for r in roster if r is not r2]
        f2s = factors(r2)
        pts = {w: base_means[(pid, w)] + wm * (f2s - 1.0) for w, wm in o2.items()}
        out = np.zeros((CONF_GRID, CONF_GRID))
        for k, f1 in enumerate(factors(r1)):
            for w, wm in o1:
                means[(r1["player_id"], w)] = base_means[(r1["player_id"], w)] + wm * (f1 - 1.0)
            for w in o2:
                means[(pid, w)] = pts[w][-1]          # r2 at his best
            top = _week_values(roster, snap, span, means, team=my_tid)
            out_wo = _week_values(without, snap, span, means, team=my_tid)
            for w in span:
                if w in o2 and top[w] > out_wo[w] + 1e-9:     # he starts at his best
                    out[k] += _wt(snap, w) * np.maximum(out_wo[w], pts[w] + (top[w] - pts[w][-1]))
                else:
                    out[k] += _wt(snap, w) * top[w]
        return out

    old_values: dict = {}                # (drop id, span) -> old roster's values (shared)

    def old(r: Optional[dict], span: List[int]) -> np.ndarray:
        key = (r["player_id"] if r is not None else None, tuple(span))
        if key not in old_values:
            old_values[key] = totals(rows, r, span)
        return old_values[key]

    costs = [claim_cost(snap, my_tid, st, rank) for st in res["status"]]
    res["net_gain"] = [round(float(g) + float(k) - c, 1)
                       for g, k, c in zip(res["gain_ros"], res["keeper_gain"], costs)]
    conf_rows = set(res.sort_values("net_gain", ascending=False).index[:conf_top])
    out = []
    for (i, m), cost in zip(res.iterrows(), costs):
        add = fa_by_id.get(m["player_id"])
        drop = by_id.get(m["drop_id"]) if m["drop_id"] else None
        ir_ids = m.get("ir_ids")
        xs = [by_id[p] for p in (ir_ids if isinstance(ir_ids, tuple) else ()) if p in by_id]
        later_id = m.get("later_drop_id")
        later_drop = (add if add is not None and later_id == add["player_id"]
                      else by_id.get(later_id)) if later_id else None
        waits = bool(drop.get("locked")) if drop is not None else any(x.get("locked") for x in xs)
        net = m["net_gain"]
        one_week = (m["gain_ros"] > 0 and abs(m["gain_ros"] - _wt(snap, snap.week) * m["gain_this_wk"]) < 1.0
                    and m["keeper_gain"] < 0.5)
        bar = MIN_NET_GAIN if one_week else max(MIN_NET_GAIN, MIN_GAIN_PER_WEEK * n_weeks)
        conf = None
        if net > 0 and add is not None and i in conf_rows:
            new_rows = [r for r in rows if r is not drop] + [add]
            span = later if waits else weeks
            if later_drop is None:
                gain = totals(new_rows, add, span)[:, None] - old(drop, span)[None, :]
            else:                            # he goes once the IR player is back
                back = int(m["back_wk"])
                pre, post = [w for w in span if w < back], [w for w in span if w >= back]
                if later_drop is add:
                    gain = ((totals(new_rows, add, pre) + totals(rows, None, post))[:, None]
                            - old(None, span)[None, :])
                else:
                    gain = (grid(new_rows, add, later_drop, pre)
                            + totals([r for r in new_rows if r is not later_drop], add, post)[:, None]
                            - old(later_drop, span)[None, :])
            conf = float((gain + m["keeper_gain"] - cost > 1e-9).mean())
        elif net <= 0:
            conf = 0.0

        if conf is None:
            verdict = "🤏 Marginal" if net >= bar else "❌ Skip"
        elif net >= bar and conf >= 0.75:
            verdict = "✅ Make the move"
        elif net >= bar and conf >= 0.6:
            verdict = "👍 Worth it"
        elif net > 0 and conf >= 0.5:
            verdict = "🤏 Marginal"
        else:
            verdict = "❌ Skip"

        pts = "playoff-weighted pts" if _weighted(snap) else "lineup pts ROS"
        if m.get("ir_move"):
            bits = [f"+{m['gain_ros']:.1f} {pts}",
                    f"{m['ir_move']} to open the spot"
                    + (" (the move counts from next week)" if waits else "")]
            if later_drop is not None:
                bits.append(f"drop {m['drop']} (counted from then)")
        else:
            bits = [f"+{m['gain_ros']:.1f} {pts} over {m['drop']}"]
        if m.get("drop_locked"):
            bits.append(f"{m['drop']}'s game has started: drop him once his lock clears "
                        "(the move counts from next week)")
        if m["keeper_gain"] >= 0.5:
            bits.append(f"+{m['keeper_gain']:.1f} keeper value for next season")
        elif m["keeper_gain"] <= -0.5:
            bits.append(f"{m['keeper_gain']:.1f} keeper value (dropping a keeper candidate)")
        if one_week:
            bits.append("a one-week fill-in")
        elif m["gain_ros"] > 0:
            bits.append(f"{m['gain_ros'] / n_weeks:.1f}/wk")
        if m["status"] == "Waivers" and snap.faab:
            bits.append("FAAB claim")
        elif m["status"] == "Waivers" and later_claim:
            bits.append("waiver claim processed after your earlier one, from the back of the order")
        elif m["status"] == "Waivers" and reset and cost >= 0.05:
            bits.append(f"uses your #{rank} waiver priority until the weekly reset ≈ {cost:.1f} pts")
        elif m["status"] == "Waivers" and cost >= 1:
            bits.append(f"costs your waiver priority (#{rank}) ≈ {cost:.0f} pts")
        elif m["status"] == "Waivers":
            bits.append("waiver claim (you're near the back of the order — little to lose)")
        else:
            bits.append("free agent — no claim needed"
                        + ("; add before this week's lock" if m["gain_this_wk"] >= 1 else ""))
        if 0 < net < bar:
            bits.append(f"too small to bother (bar: +{bar:.0f})")
        out.append({"verdict": verdict,
                    "confidence_%": None if conf is None else round(100 * conf),
                    "why": "; ".join(bits),
                    "_score": net * (conf if conf is not None else 0.5)})
    for k in ("verdict", "confidence_%", "why", "_score"):
        res[k] = [o[k] for o in out]
    return res


def _cheapest_drop(snap: Snapshot, my_tid: int, rows: List[dict], cands: List[dict],
                   start: Optional[int] = None) -> Optional[dict]:
    """Whoever in `cands` costs `rows` the least to drop -- now (a locked
    player once his lock clears), or with `start`, from that week on -- then
    an unlocked player, whoever is least useful as a fill-in, the fewest ROS
    points."""
    if not cands:
        return None
    weeks = [w for w in snap.remaining_weeks if start is None or w >= start]
    base_wv = _week_values(rows, snap, weeks, team=my_tid)
    base = _wsum(snap, base_wv)
    kw = snap.keeper_weight if snap.keepers > 0 else 0.0
    base_keep = team_surplus(_staying(rows), snap) if kw else 0.0
    depth = _depth_fn(rows, snap, my_tid)

    def cost(d: dict) -> float:
        rest = [r for r in rows if r is not d]
        keep = kw * (team_surplus(_staying(rest), snap) - base_keep) if kw else 0.0
        after = (_value_after(rest, bool(d.get("locked")), snap, my_tid, base_wv.get(snap.week, 0.0))
                 if start is None else _week_values(rest, snap, weeks, team=my_tid))
        return round(base - _wsum(snap, after) - keep, 3)
    costs = [(cost(d), d) for d in cands]
    least = min(c for c, _ in costs)
    return min((d for c, d in costs if c == least),
               key=lambda d: (start is None and bool(d.get("locked")), depth(d), ros_points(d, snap)))


def _legal_roster(snap: Snapshot, my_tid: int, rows: List[dict]) -> Tuple[List[dict], str]:
    """ESPN blocks every roster move while an IR slot holds a player who's no
    longer IR-eligible. Activate him, making room by moving an eligible player
    into the IR slots (longest absence first; a locked one only if he's still
    out next week, once his lock clears) or, failing that, by dropping
    whoever costs least. A player moved to IR takes his spot back when he
    returns, so whoever costs least from then on is dropped that week
    (`_until`). Returns (rows after, what to do first; '' if nothing)."""
    stuck = [r for r in rows if r.get("slot") == IR_SLOT and r.get("injury") not in IR_ELIGIBLE]
    if not stuck:
        return rows, ""
    rows = _with_slot(rows, stuck, _BENCH_SLOT)
    steps = [f"activate {' and '.join(r['name'] for r in stuck)} from IR "
             f"(no longer IR-eligible — ESPN blocks roster moves until you do)"]
    over = sum(r.get("slot") != IR_SLOT for r in rows) - snap.config.roster_size
    room = _ir_capacity(snap) - sum(r.get("slot") == IR_SLOT for r in rows)
    elig = sorted((r for r in rows if r.get("slot") != IR_SLOT and _ir_movable(r, snap)),
                  key=lambda r: (_absence(r, snap), bool(r.get("locked"))))
    for r in elig[:max(0, min(room, over))]:
        rows = _with_slot(rows, [r], IR_SLOT)
        step = f"move {r['name']} to IR{_lock_note(r)}"
        back = _back_week(r, snap)
        if back is not None:
            x = next(y for y in rows if y["player_id"] == r["player_id"])
            d = _cheapest_drop(snap, my_tid, rows, start=back, cands=[
                y for y in rows if (y.get("slot") != IR_SLOT or y is x) and y.get("_until") is None])
            rows = [dict(y, _until=back) if y is d else y for y in rows]
            step += f" (then drop {'him' if d is x else d['name']} when he's back in wk {back})"
        steps.append(step)
        over -= 1
    for _ in range(max(over, 0)):
        drop = _cheapest_drop(snap, my_tid, rows, [r for r in rows if r.get("slot") != IR_SLOT
                                                   and r.get("_until") is None])
        if drop is None:
            break
        rows = [r for r in rows if r is not drop]
        steps.append(f"drop {drop['name']}{_lock_note(drop)} to make room")
    return rows, ", ".join(steps)


def adds_left(snap: Snapshot, my_tid: int) -> Optional[int]:
    """Adds you can still make under the league's acquisition limits (season
    and per matchup); None = no limit."""
    raw = getattr(snap, "rules", None) or {}
    left = []
    lim = int(raw.get("acq_limit", -1))
    if lim >= 0:
        left.append(lim - int((snap.teams.get(int(my_tid)) or {}).get("acquisitions", 0)))
    mlim = int(raw.get("matchup_acq_limit", -1))
    if mlim >= 0:
        weeks = set(snap.matchup_periods.get(snap.matchup_period, [snap.week]))
        used = sum(1 for t in snap.transactions
                   if t.get("period") in weeks and (t.get("status") or "EXECUTED") == "EXECUTED"
                   for i in t["items"] if i["type"] == "ADD" and i.get("to") == int(my_tid))
        left.append(mlim - used)
    return max(min(left), 0) if left else None


def plan_moves(snap: Snapshot, my_tid: int, max_moves: int = 3, stakes=None) -> pd.DataFrame:
    """Pickups with a verdict each. With `stakes` (playoffs.title_stakes),
    each week's points count by what they do for your title chances, and an
    eliminated team only chases keeper value (or, in a redraft league, gets
    no recommendations). Recommended moves are chosen one at a time
    against the roster as it will look after the earlier moves ("Move 1",
    "Move 2", ...); everything else is judged against that final roster.
    After a waiver claim you're at the back of the order, so later claims
    cost nothing more (but are processed last). A move's IR move carries
    forward, and so does the drop it needs when that player is back (the
    later moves see that player leave then). `roster_fix` = what has to
    happen before any move (an ineligible player stuck on IR)."""
    my_tid = int(my_tid)
    if stakes is not None and stakes.weights:
        if stakes.kind == "eliminated" and not snap.keepers:
            return pd.DataFrame()
        snap = copy.copy(snap)
        snap.week_weight = dict(stakes.weights)
    left = adds_left(snap, my_tid)
    if left is not None:
        max_moves = min(max_moves, left)
    rows, fix = _legal_roster(snap, my_tid, list(snap.rosters.get(my_tid, [])))
    rank = (snap.teams.get(my_tid) or {}).get("waiver_rank")
    taken, protect, chosen = set(), set(), []
    final = pd.DataFrame()
    for step in range(max_moves + 1):
        pk = rank_pickups(snap, my_tid, rows=rows, exclude=frozenset(taken),
                          protect=frozenset(protect))
        final = _evaluate(snap, my_tid, rows, pk, rank=rank)
        if final.empty or step == max_moves:
            break
        go = final[final["verdict"].str.startswith(("✅", "👍"))]
        if go.empty:
            break
        best = go.sort_values("_score", ascending=False).iloc[0].copy()
        best["verdict"] = f"✅ Move {step + 1}"
        chosen.append(best)
        add = next(f for f in snap.free_agents if f["player_id"] == best["player_id"])
        ids = best["ir_ids"] if isinstance(best.get("ir_ids"), tuple) else ()
        to_ir = [r for r in rows if r["player_id"] in ids]
        if best["drop_locked"] or any(r.get("locked") for r in to_ir):
            add = dict(add, locked=True)     # he joins once the lock clears: not yours this week
        if to_ir:                            # the IR move it relies on carries forward...
            rows = _with_slot(rows, to_ir, IR_SLOT)
        later_id = best.get("later_drop_id")
        if later_id:                         # ...and so does the drop when he's back
            back = int(best["back_wk"])
            if later_id == add["player_id"]:
                add = dict(add, _until=back)
            rows = [dict(r, _until=back) if r["player_id"] == later_id else r for r in rows]
        rows = [r for r in rows if r["player_id"] != best["drop_id"]] + [add]
        if best["status"] == "Waivers" and not snap.faab:
            rank = max(len(snap.teams), 2)
        taken.add(add["player_id"])
        protect.add(add["player_id"])

    rest = final[~final["player_id"].isin(taken)] if not final.empty else final
    if chosen and not rest.empty:
        rest = rest.copy()
        rest["why"] = rest["why"] + "; judged after the moves above"
        rest.loc[rest["verdict"] == "✅ Make the move", "verdict"] = "👍 Worth it"
    order = {"✅": 0, "👍": 1, "🤏": 2, "❌": 3}
    if not rest.empty:
        rest = rest.assign(_o=rest["verdict"].str[0].map(order)).sort_values(
            ["_o", "_score"], ascending=[True, False]).drop(columns="_o")
    res = pd.concat([pd.DataFrame(chosen), rest], ignore_index=True)
    if not res.empty:
        res["roster_fix"] = fix
        if stakes is not None and stakes.kind == "alive":
            # weighted points x title odds per weighted point = title odds added
            res["title_odds_+%"] = (res["net_gain"] * 100 * stakes.title_per_point).round(1)
    res = res.drop(columns=["_score"], errors="ignore").reset_index(drop=True)
    res.attrs["roster_fix"] = fix            # shown even when no pickup qualifies
    return res


def headline(res: pd.DataFrame, stakes=None, left: Optional[int] = None) -> str:
    """One-line answer: is there a move to make right now?"""
    if stakes is not None and stakes.kind == "eliminated" and (res is None or res.empty):
        return "You're out of the title race — no moves needed."
    if left == 0:
        return "You've used all the adds the league allows — no more moves this period."
    fix = (res.attrs.get("roster_fix", "") if res is not None else "") or (
        res["roster_fix"].iloc[0] if res is not None and not res.empty and "roster_fix" in res.columns else "")
    first = f" Before any move: {fix}." if fix else ""
    if res is None or res.empty:
        return "No pickup improves your lineup — hold your waiver claims." + first
    moves = res[res["verdict"].str.startswith("✅ Move")]
    if moves.empty:
        return "No waiver move clears the bar this week — hold your claims." + first
    parts = []
    for _, m in moves.iterrows():
        if m.get("later_drop_id"):
            drop = f", and drop {m['drop']}"
        else:
            drop = "" if m["drop"] == "(open spot)" else f" for {m['drop']}"
        if m.get("drop_locked"):
            drop += " once his game lock clears"
        ir = f"{m['ir_move']}, then " if m.get("ir_move") else ""
        parts.append(f"{ir}add {m['add']}{drop} (+{m['net_gain']:.1f}, "
                     f"{int(m['confidence_%'])}% likely to help)")
    return ("Make " + ("this move: " if len(parts) == 1 else f"these {len(parts)} moves: ")
            + "; then ".join(parts) + "." + first)


# Blocking: only when the swing it denies is worth this much (weighted pts).
MIN_BLOCK = 2.0


def _activity(snap: Snapshot, tid: int, periods: int = 4) -> float:
    """Share of the last few scoring weeks in which a team made an add: how
    likely they are to grab a free agent who'd help them (floor 0.25)."""
    # only the weeks the snapshot has transactions for (it fetches the last few)
    recent = sorted({t.get("period") for t in snap.transactions if t.get("period")})[-periods:]
    if not recent:
        return 0.5                               # unknown
    active = {t.get("period") for t in snap.transactions
              if t.get("period") in recent and (t.get("status") or "EXECUTED") == "EXECUTED"
              and any(i["type"] == "ADD" and i.get("to") == int(tid) for i in t["items"])}
    return max(0.25, len(active) / len(recent))


def blocking_moves(snap: Snapshot, my_tid: int, stakes, plan: Optional[pd.DataFrame] = None,
                   top: int = 5) -> pd.DataFrame:
    """Free agents worth adding mainly so this week's opponent can't. A block
    is worth: what he'd add to their lineup this week x how likely they are to
    make a move (_activity) x what this week counts for your title chances --
    plus (or minus) what he does for your own roster after your best drop.
    Only shown when that total clears the bar and beats your best regular
    move. A waiver claim the opponent outranks you on fails, so those are left
    out; a free agent goes to whoever adds him first."""
    my_tid = int(my_tid)
    if stakes is None or stakes.kind not in ("alive", "consolation"):
        return pd.DataFrame()
    m_now = stakes.weights.get(snap.week, 0.0)
    opps = stakes.opp_probs.get(snap.week) or {}
    opp = next((o for o, p in opps.items() if p >= 0.999), None)
    if opp is None or m_now <= 0.05 or opp not in snap.teams:
        return pd.DataFrame()
    theirs = rank_pickups(snap, opp, top=15)
    if theirs.empty:
        return pd.DataFrame()
    theirs = theirs[theirs["gain_this_wk"] >= 1.0]
    my_rank = (snap.teams.get(my_tid) or {}).get("waiver_rank") or 99
    opp_rank = (snap.teams.get(opp) or {}).get("waiver_rank") or 99
    if not snap.faab and opp_rank < my_rank:
        theirs = theirs[theirs["status"] != "Waivers"]
    if theirs.empty:
        return pd.DataFrame()
    w_snap = copy.copy(snap)
    w_snap.week_weight = dict(stakes.weights)
    mine = rank_pickups(w_snap, my_tid, top=50, min_gain=-1e9,
                        only=frozenset(theirs["player_id"]))
    mine = mine.set_index("player_id") if not mine.empty else mine
    p_act = _activity(snap, opp)
    best_regular = 0.0
    if plan is not None and not plan.empty and "net_gain" in plan.columns:
        best_regular = float(plan["net_gain"].max())
    out = []
    for _, t in theirs.iterrows():
        if mine.empty or t["player_id"] not in mine.index:
            continue
        me = mine.loc[t["player_id"]]
        deny = p_act * m_now * float(t["gain_this_wk"])
        cost = claim_cost(snap, my_tid, t["status"])
        total = float(me["gain_ros"]) + float(me["keeper_gain"]) + deny - cost
        if deny < MIN_BLOCK or total < max(MIN_NET_GAIN, best_regular):
            continue
        out.append({
            "verdict": "🛡️ Block",
            "add": t["add"], "pos": t["pos"], "team": t["team"], "status": t["status"],
            "their_gain_this_wk": round(float(t["gain_this_wk"]), 1),
            "denied": round(deny, 1),
            "your_gain": round(float(me["gain_ros"]) + float(me["keeper_gain"]), 1),
            "net_gain": round(total, 1),
            "title_odds_+%": round(100 * total * stakes.title_per_point, 1),
            "drop": me["drop"],
            "why": (f"{snap.team_name(opp)} would gain {t['gain_this_wk']:.1f} pts this week from him "
                    f"(they made adds in {p_act:.0%} of recent weeks); this week counts {m_now:.2f}x for "
                    f"your title odds; he's worth {float(me['gain_ros']):+.1f} to you over {me['drop']}"),
            "player_id": t["player_id"],
        })
    df = pd.DataFrame(out)
    return df.sort_values("net_gain", ascending=False).head(top).reset_index(drop=True) if not df.empty else df


def _started_positions(snap: Snapshot) -> set:
    cfg = snap.config
    pos = {p for p, c in cfg.starters.items() if c > 0}
    for _, elig in cfg.flex_slots:
        pos |= set(elig)
    return pos


def waiver_table(snap: Snapshot) -> pd.DataFrame:
    """Waiver priority, FAAB left, and move counts per team."""
    rows = []
    for tid, t in snap.teams.items():
        r = {"team": t["name"], "waiver_rank": t["waiver_rank"],
             "adds": t["acquisitions"], "drops": t["drops"], "trades": t["trades"]}
        if snap.faab:
            r["faab_left"] = snap.budget - t["faab_spent"]
        if tid == snap.my_team_id:
            r["team"] += "  (you)"
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("waiver_rank", na_position="last").reset_index(drop=True)


_TYPE_LABEL = {"WAIVER": "Waiver claim", "WAIVER_ERROR": "Failed claim",
               "FREEAGENT": "Free-agent add", "TRADE_ACCEPT": "Trade"}


def recent_activity(snap: Snapshot, limit: int = 60) -> pd.DataFrame:
    rows = []
    for t in snap.transactions[:limit]:
        adds = [snap.names.get(i["player_id"], f"#{i['player_id']}") for i in t["items"] if i["type"] == "ADD"]
        drops = [snap.names.get(i["player_id"], f"#{i['player_id']}") for i in t["items"] if i["type"] == "DROP"]
        status = (t["status"] or "").title().replace("_", " ")
        rows.append({
            "week": t["period"],
            "team": snap.team_name(t["team"]),
            "move": _TYPE_LABEL.get(t["type"], (t["type"] or "").title()),
            "added": ", ".join(adds),
            "dropped": ", ".join(drops),
            "bid": t["bid"] if snap.faab and t["bid"] is not None else None,
            "status": status,
            "when": pd.to_datetime(t["date"], unit="ms") if t["date"] else pd.NaT,
        })
    df = pd.DataFrame(rows)
    if not df.empty and not snap.faab:
        df = df.drop(columns=["bid"])
    return df
