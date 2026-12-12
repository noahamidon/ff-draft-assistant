"""Playoffs -- the league's bracket rules, a simulation of the rest of the
season through the championship, and what a point in each remaining week is
worth to your title chances.

Rules come from ESPN's settings (snapshot.rules): playoff team count, how
many byes that leaves (a bracket of 2^rounds slots, the top seeds filling the
empty ones), each round's scoring weeks (2-week rounds included), re-seeding
after each round, the seeding tiebreaker, divisions (division winners seed
first), and whether there's a consolation ladder.

The simulation is outlook.py's regular season (same team strengths, weekly
spread, persistent strength error and this week's correlated lineups) plus
the playoff bracket. Results already in -- regular-season games, finished
playoff games, weeks already played in a multi-week round -- count as they
happened.

Title leverage: g_w = dP(title)/d(your points in week w), from the same
random draws with your score shifted up and down (common random numbers, so
only the outcomes the shift flips count). A clinched #1 seed's last regular-
season week is worth little; a bubble team's is worth a lot; a playoff week
is worth roughly P(you're playing that week) x how close that game is. The
waiver engine uses weights m_w = g_w / mean(g): long-term upgrades keep their
usual scale, but their points are moved toward the weeks that decide the title.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .lineup import _cov, _lineup_stats, expected_lineup, solve_lineup
from .season import OUTLOOK_SD, Snapshot, roster_week_values

# Projections also miss in a way that persists: a team projected too high is
# too high every week. Each simulated season draws one such error per team and
# applies it to every week after this one, as a multiple of the best lineup's
# summed per-player ROS uncertainty (OUTLOOK_SD, lognormal). That sum ignores
# bench swaps and waiver streams, which absorb much of a player's miss: in a
# 2024-25 backtest (week-5 projections for 300 simulated 12-team leagues per
# season, scored on actual results) the persistent team error measured
# 0.4-0.55x it, and 0.5x moved the playoff odds' average calibration slope
# from 0.9 (too sure) to ~1.05 (1x: 1.4).
K_TAU = 0.5
# Below this title chance the leverage estimates are mostly noise: weeks
# count equally (the plain rest-of-season view).
LONG_SHOT = 0.01


def default_sims(snap: Snapshot, n_sims: int = 4000) -> int:
    """Late in the season there are few weeks to tell apart: spend the time
    on more draws instead (same cost, less noise). Shared by every caller so
    the same league gets the same draws everywhere."""
    return 2 * n_sims if len(snap.remaining_weeks) <= 6 else n_sims


@dataclass
class Rules:
    reg_periods: int
    playoff_teams: int
    rounds: List[List[int]]              # scoring weeks of each playoff round
    byes: int
    reseed: bool
    seeding_rule: str
    divisions: int
    consolation: bool
    acq_limit: int                       # adds per team per season (-1 = no limit)
    matchup_acq_limit: int               # adds per matchup (-1 = no limit)
    trade_deadline_ms: Optional[int]

    @property
    def playoff_weeks(self) -> List[int]:
        return [w for rd in self.rounds for w in rd]

    @property
    def last_week(self) -> int:
        return self.rounds[-1][-1] if self.rounds else 0

    def describe(self) -> str:
        n, r = self.playoff_teams, len(self.rounds)
        weeks = ", ".join(f"wk {rd[0]}" if len(rd) == 1 else f"wks {rd[0]}-{rd[-1]}" for rd in self.rounds)
        bits = [f"{n} teams make the playoffs ({weeks})"]
        if self.byes:
            bits.append(f"top {self.byes} seed{'s' if self.byes > 1 else ''} get a first-round bye")
        bits.append("bracket re-seeds each round" if self.reseed else "fixed bracket")
        bits.append("ties in record broken by " + ("head-to-head" if self.seeding_rule == "H2H_RECORD"
                                                   else "points for"))
        if self.divisions > 1:
            bits.append(f"{self.divisions} divisions (winners seeded first)")
        if self.acq_limit >= 0:
            bits.append(f"{self.acq_limit} adds per season")
        if self.matchup_acq_limit >= 0:
            bits.append(f"{self.matchup_acq_limit} adds per matchup")
        return "; ".join(bits) + f" ({r} round{'s' if r > 1 else ''})."


def league_rules(snap: Snapshot) -> Rules:
    raw = getattr(snap, "rules", None) or {}
    n = max(int(snap.playoff_teams or 0), 1)
    n_rounds = max(1, math.ceil(math.log2(n))) if n > 1 else 0
    reg = int(snap.reg_season_periods)
    reg_end = max(snap.matchup_periods.get(reg, [reg]))
    rounds, nxt = [], reg_end + 1
    for k in range(1, n_rounds + 1):
        weeks = snap.matchup_periods.get(reg + k) or [nxt]
        rounds.append([int(w) for w in weeks])
        nxt = rounds[-1][-1] + 1
    return Rules(
        reg_periods=reg, playoff_teams=n, rounds=rounds,
        byes=(2 ** n_rounds - n) if n_rounds else 0,
        reseed=bool(raw.get("reseed", False)),
        seeding_rule=str(getattr(snap, "seeding_rule", "TOTAL_POINTS_SCORED")),
        divisions=int(raw.get("divisions", 1) or 1),
        consolation=bool(raw.get("consolation", True)),
        acq_limit=int(raw.get("acq_limit", -1)),
        matchup_acq_limit=int(raw.get("matchup_acq_limit", -1)),
        trade_deadline_ms=raw.get("trade_deadline_ms"),
    )


def _bracket_order(size: int) -> List[int]:
    """Seeds (1-based) in bracket-slot order: 1 v 8, 4 v 5, 2 v 7, 3 v 6..."""
    order = [1]
    while len(order) < size:
        m = 2 * len(order) + 1
        order = [x for s in order for x in (s, m - s)]
    return order


def _tau(lineup: List[dict]) -> float:
    return K_TAU * math.sqrt(sum((math.exp(OUTLOOK_SD.get(e["pos"], 0.35) ** 2) - 1) * e["mean"] ** 2
                                 for e in lineup))


class SeasonSim:
    """The rest of the season, regular season and playoffs, with fixed random
    draws so runs that differ only in a score shift are directly comparable."""

    def __init__(self, snap: Snapshot, n_sims: int = 4000, seed: int = 0):
        self.snap, self.rules = snap, league_rules(snap)
        self.n_sims = n_sims
        tids = self.tids = sorted(snap.teams)
        self.idx = {t: i for i, t in enumerate(tids)}
        n = self.n = len(tids)
        cw = self.cw = snap.week
        ru = self.rules
        reg_weeks = {w for p in range(1, ru.reg_periods + 1) for w in snap.matchup_periods.get(p, [p])}
        self.reg_weeks = reg_weeks
        weeks = [w for w in snap.remaining_weeks if w in reg_weeks or w in ru.playoff_weeks]
        self.mu: Dict[int, Dict[int, float]] = {}
        self.sd: Dict[int, Dict[int, float]] = {}
        self.tau: Dict[int, float] = {}
        self.this_week: Dict[int, List[dict]] = {}
        for t in tids:
            rows = snap.rosters.get(t, [])
            vals = roster_week_values(rows, snap, team=t)
            self.mu[t], self.sd[t] = {}, {}
            for w in weeks:
                if w == cw:
                    self.this_week[t] = expected_lineup(rows, snap)[0]
                    self.mu[t][w], self.sd[t][w] = _lineup_stats(self.this_week[t], snap)
                    continue
                lu = solve_lineup(rows, snap, week=w)
                self.mu[t][w] = vals.get(w, 0.0)
                self.sd[t][w] = max(_lineup_stats(lu, snap)[1], 8.0)
                if t not in self.tau:
                    self.tau[t] = _tau(lu)
            self.tau.setdefault(t, 0.0)

        # points already scored, per team and scoring week (multi-week matchups)
        self.scored: Dict[int, Dict[int, float]] = {t: {} for t in tids}
        for m in snap.schedule:
            for side, key in (("home", "home_pbs"), ("away", "away_pbs")):
                if m.get(side) in self.scored:
                    for w, v in (m.get(key) or {}).items():
                        if int(w) < cw:
                            self.scored[m[side]][int(w)] = float(v)

        rng = np.random.default_rng(seed)
        self.shock = rng.standard_normal((n_sims, n))
        self.reg = [m for m in snap.schedule
                    if not m["playoff"] and m["away"] is not None and m["period"] <= ru.reg_periods
                    and m["winner"] == "UNDECIDED" and m["home"] in self.idx and m["away"] in self.idx]
        self.reg_z = [(rng.standard_normal(n_sims), rng.standard_normal(n_sims)) for _ in self.reg]
        self.po_z = {w: rng.standard_normal((n_sims, n)) for w in ru.playoff_weeks}

        self.wins0 = np.array([snap.teams[t]["wins"] + 0.5 * snap.teams[t]["ties"] for t in tids], float)
        self.pf0 = np.array([snap.teams[t]["pf"] for t in tids], float)
        self.h2h0 = np.zeros((n, n))
        for m in snap.schedule:
            if m["playoff"] or m["away"] is None or m["home"] not in self.idx or m["away"] not in self.idx:
                continue
            i, j = self.idx[m["home"]], self.idx[m["away"]]
            if m["winner"] == "HOME":
                self.h2h0[i, j] += 1
            elif m["winner"] == "AWAY":
                self.h2h0[j, i] += 1
            elif m["winner"] == "TIE":
                self.h2h0[i, j] += 0.5
                self.h2h0[j, i] += 0.5
        self.division = np.array([snap.teams[t].get("division", 0) or 0 for t in tids])

        # playoffs under way: seeds are set, finished games are decided
        self.in_playoffs = snap.matchup_period > ru.reg_periods
        self.forced: Dict[frozenset, int] = {}
        for m in snap.schedule:
            if (m.get("tier") == "WINNERS_BRACKET" and m["winner"] in ("HOME", "AWAY")
                    and m["home"] in self.idx and m["away"] in self.idx):
                win = m["home"] if m["winner"] == "HOME" else m["away"]
                self.forced[frozenset((self.idx[m["home"]], self.idx[m["away"]]))] = self.idx[win]
        seeds = [snap.teams[t].get("seed") for t in tids]
        self.actual_seeds = (np.array(seeds, int) - 1) if self.in_playoffs and all(seeds) else None

    # ------------------------------------------------------------------
    def _period_score(self, t: int, weeks: List[int], z: Dict[int, np.ndarray],
                      shift: Dict[int, float]) -> np.ndarray:
        """Simulated points of team t over `weeks` (n_sims,)."""
        i = self.idx[t]
        out = np.zeros(self.n_sims)
        later = 0
        for w in weeks:
            if w < self.cw and w in self.scored[t]:
                out += self.scored[t][w]
                continue
            mu = self.mu[t].get(w)
            sd = self.sd[t].get(w)
            if mu is None:
                vals = [v for x, v in self.mu[t].items() if x != self.cw]
                mu = float(np.mean(vals)) if vals else 0.0
                sd = float(np.mean(list(self.sd[t].values()))) if self.sd[t] else 8.0
            out += mu + shift.get(w, 0.0) + sd * z[w][:, i]
            later += w > self.cw
        return out + later * self.tau[t] * self.shock[:, i]

    def _seed(self, shift: Dict[int, float], me: Optional[int]):
        """Regular season -> (seed rank of each team per sim (0 = #1), final
        wins), both (n_sims, n)."""
        if self.actual_seeds is not None:
            return np.tile(self.actual_seeds, (self.n_sims, 1)), np.tile(self.wins0, (self.n_sims, 1))
        S, n, cw = self.n_sims, self.n, self.cw
        wins = np.tile(self.wins0, (S, 1))
        pf = np.tile(self.pf0, (S, 1))
        h2h = np.tile(self.h2h0, (S, 1, 1))
        for m, (zh, za) in zip(self.reg, self.reg_z):
            h, a = m["home"], m["away"]
            weeks = self.snap.matchup_periods.get(m["period"], [m["period"]])
            mh, sh2, la = self._side(h, weeks, m.get("home_pbs"), shift if h == me else {})
            ma, sa2, lb = self._side(a, weeks, m.get("away_pbs"), shift if a == me else {})
            sdh, sda = math.sqrt(sh2), math.sqrt(sa2)
            rho = 0.0
            if cw in weeks and h in self.this_week and a in self.this_week and sdh > 0 and sda > 0:
                rho = max(-1.0, min(1.0, _cov(self.this_week[h], self.this_week[a], self.snap) / (sdh * sda)))
            i, j = self.idx[h], self.idx[a]
            s_h = mh + sdh * zh + la * self.tau[h] * self.shock[:, i]
            s_a = ma + sda * (rho * zh + math.sqrt(1 - rho * rho) * za) + lb * self.tau[a] * self.shock[:, j]
            hw, aw, tie = s_h > s_a, s_a > s_h, s_h == s_a
            wins[:, i] += hw + 0.5 * tie
            wins[:, j] += aw + 0.5 * tie
            h2h[:, i, j] += hw + 0.5 * tie
            h2h[:, j, i] += aw + 0.5 * tie
            pf[:, i] += s_h
            pf[:, j] += s_a
        tiebreak = np.zeros_like(wins)
        if self.rules.seeding_rule == "H2H_RECORD":
            tied = wins[:, :, None] == wins[:, None, :]
            w_ = (h2h * tied).sum(axis=2)
            l_ = (h2h.transpose(0, 2, 1) * tied).sum(axis=2)
            tiebreak = np.where(w_ + l_ > 0, w_ / np.maximum(w_ + l_, 1e-9), 0.5)
        key = wins * 1e7 + tiebreak * 1e5 + pf
        if self.rules.divisions > 1:                 # division winners seed first
            best = np.zeros_like(key, dtype=bool)
            for d in np.unique(self.division):
                cols = np.where(self.division == d)[0]
                top = cols[np.argmax(key[:, cols], axis=1)]
                best[np.arange(S), top] = True
            key = key + best * 1e12
        order = np.argsort(-key, axis=1)
        seeds = np.empty_like(order)
        seeds[np.arange(S)[:, None], order] = np.arange(n)[None, :]
        return seeds, wins

    def _side(self, t, weeks, pbs, shift):
        scored = {int(k): float(v) for k, v in (pbs or {}).items()}
        mean = var = 0.0
        later = 0
        for w in weeks:
            if w < self.cw and w in scored:
                mean += scored[w]
                continue
            mu, s = self.mu[t].get(w), self.sd[t].get(w)
            if mu is None:
                vals = [v for x, v in self.mu[t].items() if x in self.reg_weeks]
                mu = float(np.mean(vals)) if vals else 0.0
                s = float(np.mean(list(self.sd[t].values()))) if self.sd[t] else 8.0
            mean += mu + shift.get(w, 0.0)
            var += s * s
            later += w > self.cw
        return mean, var, later

    def _bracket(self, seeds: np.ndarray, shift: Dict[int, float], me: Optional[int]) -> dict:
        """Playoffs from each sim's seeds. Returns champion (n_sims,) team
        index, playing[k] (n_sims, n) = played in round k, my_opp[k] (n_sims,)
        = my opponent's index in round k (-1: not playing)."""
        S, n, ru = self.n_sims, self.n, self.rules
        P, R = min(ru.playoff_teams, n), len(ru.rounds)
        rows = np.arange(S)
        team_at = np.argsort(seeds, axis=1)              # team_at[s, k] = team seeded k+1
        scores = []
        for weeks in ru.rounds:
            sc = np.empty((S, n))
            for t in self.tids:
                sc[:, self.idx[t]] = self._period_score(t, weeks, self.po_z, shift if t == me else {})
            scores.append(sc)
        me_i = self.idx.get(me) if me is not None else None
        playing = [np.zeros((S, n), bool) for _ in range(R)]
        my_opp = [np.full(S, -1) for _ in range(R)]

        def play(k, sa, sb):
            """Seed arrays (0-based, -1 = bye slot) -> winning seed per sim."""
            ta = np.where(sa >= 0, team_at[rows, np.maximum(sa, 0)], -1)
            tb = np.where(sb >= 0, team_at[rows, np.maximum(sb, 0)], -1)
            both = (ta >= 0) & (tb >= 0)
            pa = scores[k][rows, np.maximum(ta, 0)]
            pb = scores[k][rows, np.maximum(tb, 0)]
            a_wins = np.where(both, (pa > pb) | ((pa == pb) & (sa < sb)), tb < 0)
            for pair, w in self.forced.items():
                x, y = tuple(pair)
                hit = both & (((ta == x) & (tb == y)) | ((ta == y) & (tb == x)))
                a_wins = np.where(hit, ta == w, a_wins)
            for t_, o_ in ((ta, tb), (tb, ta)):
                ok = both & (t_ >= 0)
                playing[k][rows[ok], t_[ok]] = True
                if me_i is not None:
                    mine = ok & (t_ == me_i)
                    my_opp[k][mine] = o_[mine]
            return np.where(a_wins, sa, sb)

        if not R:
            return {"champ": team_at[:, 0], "playing": playing, "my_opp": my_opp}
        size = 2 ** R
        if ru.reseed:
            alive = np.tile(np.arange(P), (S, 1))         # seeds still in, best first
            for k in range(R):
                n_bye = ru.byes if k == 0 else 0      # top seeds sit out round 1
                rest = alive[:, n_bye:]
                half = rest.shape[1] // 2
                winners = [play(k, rest[:, i], rest[:, -1 - i]) for i in range(half)]
                alive = np.sort(np.column_stack([alive[:, :n_bye]] + [w[:, None] for w in winners]), axis=1)
            champ_seed = alive[:, 0]
        else:
            slots = [np.full(S, s - 1 if s <= P else -1) for s in _bracket_order(size)]
            for k in range(R):
                slots = [play(k, slots[i], slots[i + 1]) for i in range(0, len(slots), 2)]
            champ_seed = slots[0]
        return {"champ": team_at[rows, champ_seed], "playing": playing, "my_opp": my_opp}

    def run(self, me: Optional[int] = None, shift: Optional[Dict[int, float]] = None) -> dict:
        shift = shift or {}
        seeds, wins = self._seed(shift, me)
        out = self._bracket(seeds, shift, me)
        out["seeds"], out["wins"] = seeds, wins
        return out


@dataclass
class Stakes:
    status: str                              # one-line situation
    kind: str                                # alive | eliminated | consolation | long_shot | done
    p_playoffs: float
    p_bye: float
    p_title: float
    weights: Dict[int, float]                # week -> m_w (mean 1 over weeks that count)
    leverage: Dict[int, float] = field(default_factory=dict)   # week -> dP(title)/dpt
    p_playing: Dict[int, float] = field(default_factory=dict)  # playoff week -> P(you play)
    opp_probs: Dict[int, Dict[int, float]] = field(default_factory=dict)  # week -> opp tid -> P
    rules: Optional[Rules] = None

    @property
    def title_per_point(self) -> float:
        """Title odds per weighted point (mean leverage)."""
        vals = [v for v in self.leverage.values()]
        return float(np.mean(vals)) if vals else 0.0


def title_stakes(snap: Snapshot, tid: int, n_sims: int = 4000, seed: int = 0,
                 sim: Optional[SeasonSim] = None) -> Stakes:
    """Your title chances and what each remaining week's points are worth to
    them (see module docstring)."""
    tid = int(tid)
    sim = sim or SeasonSim(snap, n_sims=default_sims(snap, n_sims), seed=seed)
    ru = sim.rules
    me = sim.idx.get(tid)
    team = snap.teams.get(tid, {})
    weeks = [w for w in snap.remaining_weeks if w <= ru.last_week
             and (w in sim.reg_weeks or w in ru.playoff_weeks)]
    if me is None:
        return Stakes("", "alive", 0, 0, 0, {}, rules=ru)
    base = sim.run(tid)
    seeds = base["seeds"][:, me]
    p_po = float((seeds < ru.playoff_teams).mean())
    p_bye = float((seeds < ru.byes).mean()) if ru.byes else 0.0
    p_title = float((base["champ"] == me).mean())
    p_playing, opp_probs = {}, {}
    for k, rd in enumerate(ru.rounds):
        pk = float(base["playing"][k][:, me].mean())
        for w in rd:
            p_playing[w] = pk
            opp = base["my_opp"][k]
            vals, cnt = np.unique(opp[opp >= 0], return_counts=True)
            opp_probs[w] = {sim.tids[v]: c / sim.n_sims for v, c in zip(vals, cnt)}
    for w in weeks:
        if w in sim.reg_weeks:
            o = snap.opponent_of(tid, next((p for p, ws in snap.matchup_periods.items() if w in ws), w))
            if o is not None:
                opp_probs[w] = {o: 1.0}

    clinch = team.get("clinch", "UNKNOWN")
    if p_title <= 0.0 or clinch == "ELIMINATED" and not sim.in_playoffs:
        # out of the title race: a 3rd/5th-place game still counts, if the
        # league plays a consolation ladder and you're in one this week
        cur = next((m for m in snap.schedule if m["period"] == snap.matchup_period
                    and tid in (m["home"], m["away"])), None)
        if cur is not None and cur.get("tier") == "WINNERS_CONSOLATION_LADDER" and ru.consolation:
            wk = snap.matchup_periods.get(snap.matchup_period, [snap.week])
            return Stakes("Out of the title race — playing for a consolation place this week",
                          "consolation", p_po, p_bye, 0.0, {w: (1.0 if w in wk else 0.0) for w in weeks},
                          p_playing=p_playing, opp_probs=opp_probs, rules=ru)
        return Stakes("Eliminated from the title race", "eliminated", p_po, p_bye, 0.0,
                      {w: 0.0 for w in weeks}, p_playing=p_playing, opp_probs=opp_probs, rules=ru)

    status = _status(sim, ru, p_po, p_bye, p_title, clinch, base, me)
    if p_title < LONG_SHOT:
        return Stakes(status, "long_shot", p_po, p_bye, p_title, {w: 1.0 for w in weeks},
                      p_playing=p_playing, opp_probs=opp_probs, rules=ru)
    # leverage by central difference; h ~ a quarter of a week's margin spread
    margin = [math.hypot(sim.sd[tid].get(w, 25.0), 25.0) for w in weeks]
    h = max(4.0, 0.25 * float(np.mean(margin))) if margin else 8.0
    lev, se = {}, {}
    for w in weeks:
        d = ((sim.run(tid, {w: h})["champ"] == me).astype(float)
             - (sim.run(tid, {w: -h})["champ"] == me)) / (2 * h)
        lev[w], se[w] = float(d.mean()), float(d.std() / math.sqrt(len(d)))
    # Regular-season weeks are alike (one game each), so each week's estimate
    # is shrunk toward their mean by its own Monte Carlo noise (empirical
    # Bayes): real differences -- a close matchup, this week's known lineups
    # -- survive, sampling noise doesn't.
    reg = [w for w in weeks if w in sim.reg_weeks]
    if len(reg) >= 2:
        g = np.array([lev[w] for w in reg])
        noise = np.array([se[w] ** 2 for w in reg])
        between = max(float(g.var()) - float(noise.mean()), 0.0)
        for w, v in zip(reg, noise):
            k = between / (between + v) if between + v > 0 else 0.0
            lev[w] = float(g.mean() + k * (lev[w] - g.mean()))
    lev = {w: max(0.0, g_) for w, g_ in lev.items()}
    mean = float(np.mean(list(lev.values()))) if lev else 0.0
    if mean <= 0:
        return Stakes(status, "done", p_po, p_bye, p_title, {w: 0.0 for w in weeks}, lev,
                      p_playing, opp_probs, ru)
    weights = {w: round(g / mean, 3) for w, g in lev.items()}
    return Stakes(status, "alive", p_po, p_bye, p_title, weights, lev, p_playing, opp_probs, ru)


def _status(sim: SeasonSim, ru: Rules, p_po, p_bye, p_title, clinch, base, me) -> str:
    snap = sim.snap
    if sim.in_playoffs:
        k = next((i for i, rd in enumerate(ru.rounds) if snap.week in rd), None)
        if k is not None and not base["playing"][k][:, me].any():
            return f"Bye this round — {p_title:.0%} to win the title"
        names = {1: "the final", 2: "the semifinals"}
        rnd = names.get(len(ru.rounds) - (k or 0), f"round {(k or 0) + 1}")
        return f"In {rnd} — {p_title:.0%} to win the title"
    if p_po >= 0.999 or clinch in ("PLAYOFFS", "PLAYOFFS_BYE"):
        if ru.byes and (p_bye >= 0.999 or clinch == "PLAYOFFS_BYE"):
            head = "Clinched a first-round bye"
        elif ru.byes:
            head = f"Clinched a playoff spot — {p_bye:.0%} to get a bye"
        else:
            head = "Clinched a playoff spot"
    elif p_po >= 0.85:
        head = f"Likely in — {p_po:.0%} to make the playoffs"
    elif p_po >= 0.15:
        head = f"On the bubble — {p_po:.0%} to make the playoffs"
    else:
        head = f"Long shot — {p_po:.0%} to make the playoffs"
    return f"{head}; {p_title:.0%} to win the title"
