"""Rest-of-season outlook -- projected strength, final record, playoff odds.

Each team's expected score for every remaining week is its best lineup that
week (byes + injuries handled by season.roster_week_values), with spread from
that lineup's player volatility (byes and injuries change it; summed in
quadrature over multi-week periods). This week instead uses the lineup
start/sit expects each team to field (lineup.expected_lineup: set starters
who'll play, points already scored included), with the same player
correlations inside and across the two lineups, so both pages give the same
odds for this week's matchups. Weeks already played in a multi-week matchup
period count at their real scores.

Projections also miss in a way that persists: a team projected too high is
too high every week. Each simulated season draws one such error per team and
applies it to every week after this one (see K_TAU).

Remaining regular-season matchups and then the playoff bracket are
simulated many times (playoffs.SeasonSim, following the league's rules:
byes, re-seeding, divisions, round lengths); seeds go by wins, then the
league's tiebreaker (head-to-head among tied teams, or points for).

Power rank / proj pts/wk is projected strength: best-lineup points per
remaining regular-season week as projected before this week's first kickoff
(points already scored this week don't move it).
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .season import Snapshot, apply_model, roster_week_values

from .playoffs import K_TAU, SeasonSim, default_sims  # noqa: E402,F401  (K_TAU documented there)


def _before_kickoff(snap: Snapshot) -> Snapshot:
    """The league as projected before this week's first kickoff: copies of the
    rows with their lock state cleared and the model re-run, so finished games
    count at their projections, not their results (`snap` is untouched)."""
    if not any(r.get("locked") for r in snap.all_rows()):
        return snap
    pre = copy.copy(snap)

    def fresh(r):
        return dict(r, locked=False, game_over=False, elapsed=0.0)
    pre.rosters = {t: [fresh(r) for r in rows] for t, rows in snap.rosters.items()}
    pre.free_agents = [fresh(r) for r in snap.free_agents]
    pre.keepers = 0                          # next season's values aren't needed
    apply_model(pre)
    return pre


def season_outlook(snap: Snapshot, n_sims: int = 4000, seed: int = 0) -> pd.DataFrame:
    tids = sorted(snap.teams)
    if not tids:
        return pd.DataFrame()
    n_sims = default_sims(snap, n_sims)
    sim = SeasonSim(snap, n_sims=n_sims, seed=seed)
    res = sim.run()
    seeds, wins, idx = res["seeds"], res["wins"], sim.idx
    ru = sim.rules
    playoff = (seeds < ru.playoff_teams).mean(axis=0)
    first = (seeds == 0).mean(axis=0)
    bye = (seeds < ru.byes).mean(axis=0) if ru.byes else None
    title = np.bincount(res["champ"], minlength=len(tids)) / n_sims
    remaining = sim.reg
    reg_weeks = sim.reg_weeks
    sim_weeks = [w for w in snap.remaining_weeks if w in reg_weeks]

    # projected strength: the same best lineups, as projected before kickoff
    future_weeks = sim_weeks or snap.remaining_weeks
    pre = _before_kickoff(snap)
    rows = []
    for t in tids:
        tm = snap.teams[t]
        strength = roster_week_values(pre.rosters.get(t, []), pre, weeks=future_weeks, team=t)
        wk = [strength.get(w, 0.0) for w in future_weeks]
        rows.append({
            "team": tm["name"] + ("  (you)" if t == snap.my_team_id else ""),
            "record": f"{tm['wins']}-{tm['losses']}" + (f"-{tm['ties']}" if tm["ties"] else ""),
            "points_for": round(tm["pf"], 1),
            "proj_weekly": round(float(np.mean(wk)) if wk else 0.0, 1),
            "proj_wins": round(float(wins[:, idx[t]].mean()), 1),
            "playoff_%": round(100 * float(playoff[idx[t]])),
            **({"bye_%": round(100 * float(bye[idx[t]]))} if bye is not None else {}),
            "top_seed_%": round(100 * float(first[idx[t]])),
            "title_%": round(100 * float(title[idx[t]]), 1),
            "espn_playoff_%": round(tm["espn_playoff_pct"]),
            "remaining_games": sum(1 for m in remaining if t in (m["home"], m["away"])),
        })
    df = pd.DataFrame(rows).sort_values(["playoff_%", "proj_wins"], ascending=False)
    df.insert(0, "power_rank", df["proj_weekly"].rank(ascending=False, method="min").astype(int))
    return df.reset_index(drop=True)
