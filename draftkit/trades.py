"""Trades -- evaluate an offer, and find ones worth proposing.

Value = change in each team's rest-of-season starting-lineup points (the same
yardstick as waivers). Lineup-aware value is what makes win-win trades exist:
your 4th RB is worth ~0 to you but may start for a team with an RB hole.

Evaluating a trade simulates the rest of the season for both rosters -- every
player on them, not just the traded ones, since a trade also changes who else
starts. Each player's ROS scoring rate gets a lognormal factor (position-
specific sd, calibrated on 2025: QB 0.25 ... WR 0.45), and each week he plays
or sits, with absences that last (an injury/benching chain with the same
week-by-week odds as play_prob, season.MISS_HAZARD), so a star can lose half a
season. Lineups are set knowing who plays that week but not how the season
will turn out: a backup scores when a starter sits (depth the single
expected-value lineup misses -- worth most for backup QBs in superflex), and
nobody gets benched with hindsight. Reported gains are the expected change
over those seasons; "your win %" is the share in which your lineup comes out
ahead. The league-wide search screens on the expected-value lineup (cheap),
ranks the survivors on a few simulated seasons, then fully simulates the
shortlist.

Acceptance odds are a heuristic: a manager says yes when the deal helps their
lineup AND looks fair. "Looks fair" uses trade value -- each remaining week,
what a player adds over what his position streams for off waivers (a week
he sits is streamed, so byes and injuries cost nothing; season.ros_surplus),
summed and raised to a power > 1 -- because a bad QB is worth about what's on
the wire and one star is worth more than two decent players (the
consolidation premium every trade-value chart builds in). Summing raw points
instead makes two bad QBs "equal" one great QB. Acceptance is the geometric
mean of P(their lineup gains) and the fairness read -- a soft trade-off, so a
deal that looks great can carry a weak lineup case; offers_for, suggest_trades
and the "Strong" verdict also require that they gain by our numbers. Treat
it as "worth sending / long shot", not a promise.

When a trade leaves a team over the roster limit, it drops whoever costs it
least to lose (lineup + keeper value; an incoming throw-in can be cut on
arrival), decided once up front and counted in the evaluation.

Keeper leagues: each side's change in next-season keeper surplus (see
keeper_value.py) is added to its lineup change, weighted by
snap.keeper_weight, and keeper-worthy players carry that premium in trade
value -- so a cheap young keeper costs more to pry loose.
"""

from __future__ import annotations

import itertools
import math
import zlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .keeper_value import premium, team_surplus
from .season import (BENCH_SLOTS, IR_SLOT, MISS_HAZARD, OUTLOOK_SD, Snapshot, play_prob,
                     replacement, roster_week_values, ros_points, ros_surplus, slot_value)

# convexity of perceived value (stars > the sum of parts). What a player adds
# to the average other team's lineup grows like surplus^1.6 (RB/WR, superflex)
# to ^2-2.5 (1-QB leagues), measured on 2026 week-5 leagues: 1.5 is the low end.
TRADE_VALUE_EXP = 1.5
DROP_SHORTLIST = 3         # forced drop: this many cheapest-to-lose players are scored exactly
DROP_SAMPLES = 64          # simulated seasons used to pick a forced drop
SCREEN_SLACK = 10.0        # search screen: the partner may lose up to this much at expected values
SCREEN_SAMPLES = 32        # simulated seasons used to rank what passes the screen
_NUDGE = 1e-6              # see _Ctx.sim


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 50), -50)))


class _Ctx:
    """Precomputed weekly means so evaluating thousands of trades is cheap."""

    def __init__(self, snap: Snapshot, tids: Sequence[int]):
        self.snap = snap
        self.weeks = snap.remaining_weeks
        self.means: Dict[Tuple[str, int], float] = {}   # slot value (with stream fill-in)
        self.raw: Dict[str, float] = {}
        self.rows: Dict[int, List[dict]] = {}
        self._vals: Dict[tuple, Tuple[float, float]] = {}
        for tid in tids:
            rows = list(snap.rosters.get(int(tid), []))
            self.rows[int(tid)] = rows
            for r in rows:
                for w in self.weeks:
                    self.means[(r["player_id"], w)] = slot_value(r, w, snap)
                self.raw[r["player_id"]] = ros_points(r, snap)
        self.base = {tid: self.value(rows, tid) for tid, rows in self.rows.items()}
        # keeper leagues: weight on next season's keeper surplus
        self.kw = snap.keeper_weight if snap.keepers > 0 else 0.0
        self.keep_base = {tid: team_surplus(rows, snap) for tid, rows in self.rows.items()}
        # perceived trade value: weekly surplus over a streamable player (a
        # week he sits is streamed, so byes and injuries don't count against
        # him), plus keeper premium, made convex
        self.tv = {r["player_id"]: (ros_surplus(r, snap, self.weeks)
                                    + self.kw * premium(r, snap)) ** TRADE_VALUE_EXP
                   for rows in self.rows.values() for r in rows}
        self._cost: Dict[int, Dict[str, float]] = {}
        self._after: Dict[tuple, Tuple[List[dict], List[dict]]] = {}
        self._draws: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._sims: Dict[tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def trade_value(self, rows: Sequence[dict]) -> float:
        return sum(self.tv[r["player_id"]] for r in rows)

    def value(self, rows: List[dict], tid: int) -> Tuple[float, float]:
        """(ROS lineup points, this week's) of `rows` as team `tid`'s roster,
        at expected values: this week its locked starters stay banked and
        other locked players add nothing (see season.roster_week_values).
        Cached by roster -- the search meets the same one many times."""
        k = (tid, frozenset(r["player_id"] for r in rows))
        if k not in self._vals:
            wv = roster_week_values(rows, self.snap, self.weeks, self.means, team=tid)
            self._vals[k] = (sum(wv.values()), wv.get(self.snap.week, 0.0))
        return self._vals[k]

    def drop_cost(self, tid: int) -> Dict[str, float]:
        """What losing each active player costs his team today (expected
        lineup + weighted keeper points)."""
        if tid not in self._cost:
            rows = self.rows[tid]
            full = self.base[tid][0] + self.kw * self.keep_base[tid]
            cost = {}
            for r in rows:
                if r.get("slot") == IR_SLOT:
                    continue
                rest = [x for x in rows if x is not r]
                cost[r["player_id"]] = (full - self.value(rest, tid)[0]
                                        - self.kw * team_surplus(rest, self.snap))
            self._cost[tid] = cost
        return self._cost[tid]

    def after(self, tid: int, out_ids: set, in_rows: List[dict],
              score: Optional[Callable[[List[dict]], float]] = None,
              key=None) -> Tuple[List[dict], List[dict]]:
        """Roster after the trade, plus the players it must drop to get back
        under the limit. Each drop is the candidate that leaves the most by
        `score` (expected lineup + keeper points by default): the
        DROP_SHORTLIST players cheapest to lose today, and the incoming ones
        (a throw-in can be cut on arrival). Decided once, before any outcome
        is known; `key` names a non-default `score` for the cache."""
        ck = (tid, frozenset(out_ids), tuple(r["player_id"] for r in in_rows), key)
        if ck in self._after:
            return self._after[ck]
        if score is None:
            def score(rows):
                return self.value(rows, tid)[0] + self.kw * team_surplus(rows, self.snap)
        new = [r for r in self.rows[tid] if r["player_id"] not in out_ids] + list(in_rows)
        in_ids = {r["player_id"] for r in in_rows}
        cost = self.drop_cost(tid)
        drops: List[dict] = []
        while sum(r.get("slot") != IR_SLOT for r in new) > self.snap.config.roster_size:
            active = [r for r in new if r.get("slot") != IR_SLOT]
            mine = sorted((r for r in active if r["player_id"] not in in_ids),
                          key=lambda r: (cost.get(r["player_id"], 0.0), self.raw.get(r["player_id"], 0.0)))
            cands = mine[:DROP_SHORTLIST] + [r for r in active if r["player_id"] in in_ids]
            out = max(cands, key=lambda c: score([r for r in new if r is not c]))
            drops.append(out)
            new = [r for r in new if r is not out]
        self._after[ck] = (new, drops)
        return new, drops

    def draws(self, r: dict, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        """n simulated seasons for one player, [n, weeks] each: the value a
        manager would see when setting that week's lineup (he plays: his
        projection; he sits: a stream at replacement), and what the slot
        actually scores (his projection times his season's rate factor).
        Seeded per player, so every trade compared sees the same seasons."""
        k = (r["player_id"], n, seed)
        if k in self._draws:
            return self._draws[k]
        snap, weeks, wk, pos = self.snap, self.weeks, self.snap.week, r["pos"]
        rng = np.random.default_rng([seed, zlib.crc32(str(r["player_id"]).encode())])
        sd = OUTLOOK_SD.get(pos, 0.35)
        factor = np.exp(rng.normal(-0.5 * sd * sd, sd, n))[:, None]
        # missed games come in stretches: a healthy/out chain whose odds of
        # being out k weeks from now are MISS_HAZARD's m * (1 - exp(-k / tau)),
        # times what is already known (byes, current injury, whether he has a
        # role at all -- one draw per season); this week is a single draw
        m, tau = MISS_HAZARD.get(pos, (0.15, 2.0))
        step = 1.0 - math.exp(-1.0 / tau)
        healthy, role = np.ones(n, bool), rng.random(n)
        plays = np.zeros((n, len(weeks)), bool)
        for j, w in enumerate(weeks):
            p = play_prob(r, w, snap)
            if w <= wk:
                plays[:, j] = rng.random(n) < p
                continue
            u = rng.random(n)
            healthy = np.where(healthy, u >= m * step, u < (1.0 - m) * step)
            hz = 1.0 - m * (1.0 - math.exp(-(w - wk) / tau))
            plays[:, j] = healthy & (role < (p / hz if hz > 0 else 0.0))
        mu = np.array([r.get("mu", {}).get(w, 0.0) for w in weeks])
        repl = np.array([replacement(snap, pos, w) for w in weeks])
        seen = np.where(plays, mu, repl)
        real = np.where(plays, mu * factor, repl)
        if wk in weeks and r.get("locked"):      # his game is under way or done
            j = weeks.index(wk)
            seen[:, j] = real[:, j] = self.means[(r["player_id"], wk)]
        self._draws[k] = (seen, real)
        return seen, real

    def sim(self, tid: int, rows: List[dict], n: int, seed: int, used: Optional[int] = None,
            realized: bool = True, cache: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per simulated season (the first `used` of n): (expected lineup
        points given who plays, the same for this week, points the lineup
        actually scores) for `rows` as team `tid`'s roster. What the lineup
        scores comes from nudging every value a hair from what the manager saw
        toward what happened: lineup points are piecewise linear in player
        values, so the nudge moves them by exactly the chosen starters'
        change."""
        used = n if used is None else used
        ck = (tid, tuple(r["player_id"] for r in rows), n, seed, used, realized)
        if ck in self._sims:
            return self._sims[ck]
        keys = [(r["player_id"], w) for r in rows for w in self.weeks]
        pairs = [self.draws(r, n, seed) for r in rows]
        seen = np.concatenate([s[:used] for s, _ in pairs], axis=1)
        if realized:
            nudged = seen + _NUDGE * (np.concatenate([x[:used] for _, x in pairs], axis=1) - seen)
        tot, week, real = np.empty(used), np.empty(used), np.empty(used)
        for i in range(used):
            wv = roster_week_values(rows, self.snap, self.weeks, dict(zip(keys, seen[i].tolist())), team=tid)
            tot[i], week[i] = sum(wv.values()), wv.get(self.snap.week, 0.0)
            if realized:
                wn = roster_week_values(rows, self.snap, self.weeks,
                                        dict(zip(keys, nudged[i].tolist())), team=tid)
                real[i] = tot[i] + (sum(wn.values()) - tot[i]) / _NUDGE
        out = (tot, week, real if realized else tot)
        if cache:
            self._sims[ck] = out
        return out

    def sim_gain(self, tid: int, out_rows: List[dict], in_rows: List[dict], n: int, seed: int,
                 used: int) -> float:
        """Team `tid`'s expected lineup + keeper gain over the first `used`
        of the n simulated seasons (the same seasons evaluate_trade starts
        from), with forced drops at expected values: a cheap stand-in for
        evaluate_trade's number, for ranking search candidates."""
        new, _ = self.after(tid, {r["player_id"] for r in out_rows}, in_rows)
        b = self.sim(tid, self.rows[tid], n, seed, used, realized=False, cache=True)[0]
        a = self.sim(tid, new, n, seed, used, realized=False)[0]
        return float((a - b).mean()) + self.kw * (team_surplus(new, self.snap) - self.keep_base[tid])


def _deltas(ctx: _Ctx, my_tid, their_tid, give, get):
    """Each side's change at expected values (the search screen)."""
    my_new, my_drops = ctx.after(my_tid, {r["player_id"] for r in give}, get)
    their_new, their_drops = ctx.after(their_tid, {r["player_id"] for r in get}, give)
    my_base, their_base = ctx.base[my_tid], ctx.base[their_tid]
    m_tot, m_wk = ctx.value(my_new, my_tid)
    t_tot, t_wk = ctx.value(their_new, their_tid)
    my_keep = ctx.kw * (team_surplus(my_new, ctx.snap) - ctx.keep_base[my_tid])
    their_keep = ctx.kw * (team_surplus(their_new, ctx.snap) - ctx.keep_base[their_tid])
    return {
        "my_ros": m_tot - my_base[0], "my_week": m_wk - my_base[1],
        "their_ros": t_tot - their_base[0], "their_week": t_wk - their_base[1],
        "my_keep": my_keep, "their_keep": their_keep,
        "my_total": m_tot - my_base[0] + my_keep, "their_total": t_tot - their_base[0] + their_keep,
        "my_drops": my_drops, "their_drops": their_drops,
    }


def _fairness(value_in: float, value_out: float) -> float:
    """0..1: how fair the deal looks to the side receiving `value_in`."""
    gap = (value_in - value_out) / max(value_in, value_out, 1.0)
    return _sigmoid(4.0 * gap)


def _accept_odds(p_their_gain: float, value_in: float, value_out: float) -> float:
    return math.sqrt(max(p_their_gain, 0.0) * _fairness(value_in, value_out))


def _chips(ctx: _Ctx, tid: int, n: int) -> List[dict]:
    """The n players a search offers from (or asks for on) a roster: the half
    others value most (trade value -- surplus depth included), then the best
    of the rest by ROS points. No K/DST: they stream for free, so as trade
    pieces they only take up search slots."""
    rows = [r for r in ctx.rows[tid] if r.get("slot") != IR_SLOT and r["pos"] not in ("K", "DST")]
    chips = sorted(rows, key=lambda r: ctx.tv[r["player_id"]], reverse=True)[: n // 2]
    taken = {r["player_id"] for r in chips}
    rest = sorted((r for r in rows if r["player_id"] not in taken),
                  key=lambda r: ctx.raw[r["player_id"]], reverse=True)
    return chips + rest[: n - len(chips)]


def _quick_accept(ctx: _Ctx, d: dict, give, get) -> float:
    """Acceptance odds for the search screen, before any simulation: P(they
    gain) ~ Phi(their expected gain / the spread of the traded players' ROS
    points), which tracks the simulated odds (a fixed 8-pt logistic scale
    read +15 pts as 85% when simulations say ~60%)."""
    sd = math.sqrt(sum((OUTLOOK_SD.get(r["pos"], 0.35) * ctx.raw[r["player_id"]]) ** 2
                       for r in list(give) + list(get)))
    p_them = 0.5 * (1.0 + math.erf(d["their_total"] / (max(sd, 1.0) * math.sqrt(2.0))))
    return _accept_odds(p_them, ctx.trade_value(give), ctx.trade_value(get))


def evaluate_trade(snap: Snapshot, my_tid: int, their_tid: int,
                   give_ids: Sequence[str], get_ids: Sequence[str],
                   n_samples: int = 300, seed: int = 0, ctx: Optional[_Ctx] = None) -> dict:
    my_tid, their_tid = int(my_tid), int(their_tid)
    ctx = ctx or _Ctx(snap, [my_tid, their_tid])
    give = [r for r in ctx.rows[my_tid] if r["player_id"] in set(map(str, give_ids))]
    get = [r for r in ctx.rows[their_tid] if r["player_id"] in set(map(str, get_ids))]
    used = min(n_samples, DROP_SAMPLES)

    def side(tid, out_rows, in_rows):
        """(lineup gain, this week's, realized total gain) per season, keeper
        gain, drops."""
        def score(rows):
            return float(ctx.sim(tid, rows, n_samples, seed, used, realized=False)[0].mean()) \
                + ctx.kw * team_surplus(rows, snap)
        new, drops = ctx.after(tid, {r["player_id"] for r in out_rows}, in_rows,
                               score, key=("sim", n_samples, seed))
        b = ctx.sim(tid, ctx.rows[tid], n_samples, seed, cache=True)
        a = ctx.sim(tid, new, n_samples, seed)
        keep = ctx.kw * (team_surplus(new, snap) - ctx.keep_base[tid])
        return a[0] - b[0], a[1] - b[1], a[2] - b[2] + keep, keep, drops

    m_ros, m_wk, m_real, my_keep, my_drops = side(my_tid, give, get)
    t_ros, t_wk, t_real, their_keep, their_drops = side(their_tid, get, give)
    my_total = float(m_ros.mean()) + my_keep
    their_total = float(t_ros.mean()) + their_keep

    raw_in = sum(ctx.raw[r["player_id"]] for r in give)     # what THEY receive
    raw_out = sum(ctx.raw[r["player_id"]] for r in get)
    tv_in, tv_out = ctx.trade_value(give), ctx.trade_value(get)
    p_me, p_them = float((m_real > 0).mean()), float((t_real > 0).mean())
    accept = _accept_odds(p_them, tv_in, tv_out)

    if my_total <= 0:
        verdict = ("Decline — this lowers your rest-of-season lineup."
                   if ctx.kw == 0 else "Decline — it costs you more than it adds, keepers included.")
    elif p_me >= 0.7 and accept >= 0.5 and their_total > 0:
        verdict = "Strong — helps you with high confidence and should appeal to them."
    elif p_me >= 0.7:
        verdict = "Good for you — but they may balk; expect a counter."
    elif p_me >= 0.55:
        verdict = "Lean accept — modest edge with real uncertainty."
    else:
        verdict = "Coin flip — the edge is within projection noise."

    return {
        "my_ros": float(m_ros.mean()), "my_week": float(m_wk.mean()),
        "their_ros": float(t_ros.mean()), "their_week": float(t_wk.mean()),
        "my_keep": my_keep, "their_keep": their_keep,
        "my_total": my_total, "their_total": their_total,
        "my_drop": my_drops[0] if my_drops else None, "their_drop": their_drops[0] if their_drops else None,
        "my_drops": my_drops, "their_drops": their_drops,
        "p_my_gain": p_me, "p_their_gain": p_them, "accept_odds": accept,
        "my_ros_p10": float(np.percentile(m_real, 10)),
        "my_ros_p90": float(np.percentile(m_real, 90)),
        "raw_given": raw_in, "raw_received": raw_out,
        "value_given": tv_in ** (1 / TRADE_VALUE_EXP), "value_received": tv_out ** (1 / TRADE_VALUE_EXP),
        "fairness_to_them": _fairness(tv_in, tv_out), "verdict": verdict,
        "give": [r["name"] for r in give], "get": [r["name"] for r in get],
    }


def suggest_trades(snap: Snapshot, my_tid: int, per_side: int = 8, per_team: int = 3,
                   top: int = 12, n_samples: int = 200, min_confidence: float = 0.6,
                   min_accept: float = 0.35) -> pd.DataFrame:
    """Search 1-for-1, 2-for-1 and 1-for-2 deals with every rival; keep the ones
    that help you and plausibly help them, then score them with full confidence.
    Only trades both sides are expected to gain from, with P(helps you) >=
    min_confidence and accept odds >= min_accept, are returned.

    Three stages: the expected-value lineup screens every package (cheap);
    a few simulated seasons rank what's left -- the expected-value lineup
    misses depth (a backup who fills in when a starter sits), so it can rank a
    backup QB's departure far too high or reject a 2-for-1 the partner gains
    from -- and the per_team best per rival get the full simulation."""
    my_tid = int(my_tid)
    rivals = [t for t in snap.teams if t != my_tid]
    ctx = _Ctx(snap, [my_tid] + rivals)
    used = min(n_samples, SCREEN_SAMPLES)

    mine = _chips(ctx, my_tid, per_side)
    shortlist = []
    for tid in rivals:
        theirs = _chips(ctx, tid, per_side)
        shapes = [(1, 1), (2, 1), (1, 2)]
        found = []
        for ng, nr in shapes:
            for give in itertools.combinations(mine, ng):
                for get in itertools.combinations(theirs, nr):
                    d = _deltas(ctx, my_tid, tid, list(give), list(get))
                    if d["my_total"] <= 3.0 or d["their_total"] <= -SCREEN_SLACK:
                        continue
                    # only deals both lineups are expected to gain from
                    me = ctx.sim_gain(my_tid, list(give), list(get), n_samples, 0, used)
                    them = ctx.sim_gain(tid, list(get), list(give), n_samples, 0, used)
                    if me <= 0 or them <= 0:
                        continue
                    quick = _quick_accept(ctx, dict(d, their_total=them), give, get)
                    found.append((me * quick, tid, give, get))
        found.sort(key=lambda x: x[0], reverse=True)
        shortlist += found[:per_team]

    shortlist.sort(key=lambda x: x[0], reverse=True)
    rows = []
    for _, tid, give, get in shortlist[: top * 3]:
        ev = evaluate_trade(snap, my_tid, tid, [r["player_id"] for r in give],
                            [r["player_id"] for r in get], n_samples=n_samples, ctx=ctx)
        if (ev["my_total"] <= 0 or ev["their_total"] <= 0
                or ev["p_my_gain"] < min_confidence or ev["accept_odds"] < min_accept):
            continue
        rows.append({
            "partner": snap.team_name(tid), "partner_id": tid,
            "you_give": ", ".join(ev["give"]), "you_get": ", ".join(ev["get"]),
            "your_gain_ros": round(ev["my_ros"], 1),
            "your_keeper_gain": round(ev["my_keep"], 1),
            "your_total": round(ev["my_total"], 1),
            "their_total": round(ev["their_total"], 1),
            "your_win_%": round(100 * ev["p_my_gain"]),
            "accept_%": round(100 * ev["accept_odds"]),
            "_score": ev["my_total"] * ev["accept_odds"] * ev["p_my_gain"],
            "give_ids": [r["player_id"] for r in give],
            "get_ids": [r["player_id"] for r in get],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("_score", ascending=False).head(top).drop(columns="_score").reset_index(drop=True)


def offers_for(snap: Snapshot, my_tid: int, target_id: str, per_side: int = 10,
               top: int = 8, n_samples: int = 200, min_confidence: float = 0.6,
               min_accept: float = 0.35) -> Tuple[pd.DataFrame, str]:
    """Offers you could make for one player on another roster, and whether any
    is worth sending: it has to help you confidently, help them by our
    numbers, and have decent accept odds. Packages: 1, 2 or 3 of your players
    for him; when you send more than one, optionally taking back one of
    their bench players they'd miss least, so they needn't cut anyone.
    Returns (offers, one-line answer)."""
    my_tid = int(my_tid)
    owner = next((t for t, rows in snap.rosters.items()
                  if any(r["player_id"] == str(target_id) for r in rows)), None)
    if owner is None or owner == my_tid:
        return pd.DataFrame(), "Pick a player on another team."
    ctx = _Ctx(snap, [my_tid, owner])
    target = next(r for r in ctx.rows[owner] if r["player_id"] == str(target_id))
    mine = _chips(ctx, my_tid, per_side)
    cost = ctx.drop_cost(owner)
    fillers = sorted((r for r in ctx.rows[owner] if r is not target and r.get("slot") != IR_SLOT
                      and r.get("slot") is not None and int(r["slot"]) in BENCH_SLOTS),
                     key=lambda r: (cost.get(r["player_id"], 0.0), ctx.raw[r["player_id"]]))[:3]

    scored = []
    for n in (1, 2, 3):
        pool = mine if n < 3 else mine[:7]
        for give in itertools.combinations(pool, n):
            # a throw-in only keeps their roster legal when they receive more
            for get in [[target]] + ([[target, f] for f in fillers] if n >= 2 else []):
                d = _deltas(ctx, my_tid, owner, list(give), get)
                scored.append((d["my_total"], _quick_accept(ctx, d, give, get), list(give), get))

    # best deals for you that they might take -- re-ranked on a few simulated
    # seasons, since the expected-value lineup misses depth (see
    # suggest_trades) -- plus the cheapest offers they'd likely take even if
    # they cost you (so you see what it would take)
    used = min(n_samples, SCREEN_SAMPLES)
    good = []
    for _, _, give, get in sorted((x for x in scored if x[0] > 0),
                                  key=lambda x: x[0] * x[1], reverse=True)[: 3 * top]:
        me = ctx.sim_gain(my_tid, give, get, n_samples, 0, used)
        if me > 0:
            them = ctx.sim_gain(owner, get, give, n_samples, 0, used)
            good.append((me, _quick_accept(ctx, {"their_total": them}, give, get), give, get, them > 0))
    # deals they gain from first: only those can be worth sending
    good = sorted(good, key=lambda x: (x[4], x[0] * x[1]), reverse=True)[:top]
    likely = sorted((x for x in scored if x[1] >= 0.5), key=lambda x: -x[0])[:3]
    seen, rows = set(), []
    for _, _, give, get, *_ in good + likely:
        key = (tuple(r["player_id"] for r in give), tuple(r["player_id"] for r in get))
        if key in seen:
            continue
        seen.add(key)
        ev = evaluate_trade(snap, my_tid, owner, list(key[0]), list(key[1]),
                            n_samples=n_samples, ctx=ctx)
        helps_me = ev["my_total"] > 0 and ev["p_my_gain"] >= min_confidence
        if helps_me and ev["their_total"] > 0 and ev["accept_odds"] >= min_accept:
            verdict = "📨 Worth sending"
        elif helps_me and ev["their_total"] <= 0:
            verdict = "🤞 Long shot — they lose by our numbers"
        elif helps_me:
            verdict = "🤞 Long shot"
        elif ev["my_total"] > 0:
            verdict = "🤷 Coin flip for you"
        else:
            verdict = "⚠️ Overpay"
        rows.append({
            "verdict": verdict, "you_give": ", ".join(ev["give"]), "you_get": ", ".join(ev["get"]),
            "your_gain": round(ev["my_total"], 1), "their_gain": round(ev["their_total"], 1),
            "your_win_%": round(100 * ev["p_my_gain"]), "accept_%": round(100 * ev["accept_odds"]),
            "partner_id": owner, "give_ids": list(key[0]), "get_ids": list(key[1]),
            "_score": max(ev["my_total"], 0) * ev["accept_odds"] * ev["p_my_gain"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df, f"No realistic offer for {target['name']}."
    order = {"📨": 0, "🤞": 1, "🤷": 2, "⚠": 3}
    df = (df.assign(_o=df["verdict"].str[0].map(order))
          .sort_values(["_o", "_score", "accept_%"], ascending=[True, False, False])
          .drop_duplicates(subset="you_give")        # one version of each package
          .drop(columns=["_o", "_score"]).reset_index(drop=True))
    send = df[df["verdict"].str.startswith("📨")]
    if not send.empty:
        b = send.iloc[0]
        answer = (f"Worth sending: {b['you_give']} for {b['you_get']} — +{b['your_gain']:.1f} pts "
                  f"for you, {b['accept_%']}% accept odds.")
    else:
        over = df[df["verdict"].str.startswith("⚠️")]
        answer = (f"Nothing worth sending for {target['name']}: offers that help you are "
                  f"unlikely to be accepted"
                  + (f", and what they'd likely take ({over.iloc[0]['you_give']}) costs you "
                     f"{-over.iloc[0]['your_gain']:.1f} pts." if not over.empty else "."))
    return df, answer


def trade_ideas(snap: Snapshot, my_tid: int, per_side: int = 8, top: int = 5) -> pd.DataFrame:
    """When suggest_trades finds nothing that clears its bar: the packages
    that help BOTH lineups by expected value, ranked by the smaller of the two
    gains (a deal is only as likely as its less happy side). Expected values
    only -- no confidence or acceptance read -- so these are starting points
    for a conversation, not recommendations."""
    my_tid = int(my_tid)
    rivals = [t for t in snap.teams if t != my_tid]
    ctx = _Ctx(snap, [my_tid] + rivals)
    mine = _chips(ctx, my_tid, per_side)
    rows = []
    for tid in rivals:
        theirs = _chips(ctx, tid, per_side)
        for ng, nr in ((1, 1), (2, 1), (1, 2)):
            for give in itertools.combinations(mine, ng):
                for get in itertools.combinations(theirs, nr):
                    d = _deltas(ctx, my_tid, tid, list(give), list(get))
                    if d["my_total"] > 0 and d["their_total"] > 0:
                        rows.append({
                            "partner": snap.team_name(tid), "partner_id": tid,
                            "you_give": ", ".join(r["name"] for r in give),
                            "you_get": ", ".join(r["name"] for r in get),
                            "your_gain": round(d["my_total"], 1), "their_gain": round(d["their_total"], 1),
                            "give_ids": [r["player_id"] for r in give],
                            "get_ids": [r["player_id"] for r in get],
                            "_score": min(d["my_total"], d["their_total"]),
                        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("_score", ascending=False).head(top).drop(columns="_score").reset_index(drop=True)
