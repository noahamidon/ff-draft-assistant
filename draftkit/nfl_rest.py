"""Late-season rest model: how much of a starter's normal fantasy output to
expect when his NFL team's playoff situation is settled (or nearly so).

Pieces
------
fetch_games(season)            nflverse schedule/results for one season (cached).
classify(...)                  playoff situation entering a week, from standings
                               and the remaining schedule only (win-count bounds).
team_situations(games, season, from_week, weeks, n_sims)
                               Monte Carlo of the rest of the regular season ->
                               {espn_abbr: {week: {situation: prob, "_games_left": n}}}
production_factor(team, week, pos, situations)
                               expected fraction of normal production (0..1+).

Situations (entering a week, before any of that week's games):
  "locked"            clinched a playoff spot AND the seed cannot change
  "clinched_bye_race" clinched, seed open, first-round bye (#1 seed since
                      2020, #1-2 before) still reachable
  "clinched_no_bye"   clinched, seed open, bye out of reach
  "alive"             neither clinched nor eliminated (in the race)
  "eliminated"        cannot make the playoffs

Win-count bounds, tiebreaker approximation
------------------------------------------
Records are counted in half-wins (2*W + T).  A team's floor is its current
record (loses out), its ceiling is current + all remaining games.  Clinch /
lock use the team's floor against every rival's ceiling; elimination uses the
team's ceiling against every rival's floor.  Rival-vs-rival games are ignored
(each rival is allowed to win/lose all of its games at once), which only ever
makes the test MORE conservative.  Tiebreakers are approximated by the
first two steps of the NFL two-club procedure: head-to-head, then division
record (same division) or conference record (different divisions).  Team A is
credited with a tie against B only if that holds even when A loses, and B wins,
everything left.  Everything else (common games, strength of victory, the
multi-club procedures) is treated as unknown, i.e. a tie goes against
the team for clinching and in its favour for elimination.  Effect: no false
clinches/eliminations in 2017-2025 (validated with data/dev/calib/rest/scripts/s1_situations.py), but
some true clinches that hinge on deeper tiebreakers are called a week late.

Playoff format: 2017-2019 six teams per conference (seeds 1-2 bye),
2020+ seven teams (seed 1 bye).  16-game seasons (<=2020) end in week 17,
17-game seasons in week 18; the model works on games-left, so both align.

Team abbreviations: nflverse uses LA, WAS, OAK (<=2019), SD/STL (old), JAC
(old); the app uses ESPN abbreviations (draftkit/espn_client.py _PRO_TEAM):
LAR, WSH, LV.  NFLVERSE_TO_ESPN maps them; every public function returns
ESPN abbreviations and accepts either spelling.
"""
from __future__ import annotations

import io
import math
import os
import time
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")
_CACHE_NAME = "nflverse_games.csv"
_TTL_S = 6 * 3600

SITUATIONS = ("locked", "clinched_bye_race", "clinched_no_bye", "alive", "eliminated")
CLINCHED = ("locked", "clinched_bye_race", "clinched_no_bye")
POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")

NFLVERSE_TO_ESPN = {"LA": "LAR", "STL": "LAR", "WAS": "WSH", "OAK": "LV", "SD": "LAC",
                    "JAC": "JAX", "LVR": "LV"}
ESPN_TO_NFLVERSE = {"LAR": "LA", "WSH": "WAS"}  # LV/LAC/JAX are the same in both

# (conference, division) by ESPN abbreviation -- stable since 2002
_DIVISIONS = {
    ("AFC", "East"): ("BUF", "MIA", "NE", "NYJ"),
    ("AFC", "North"): ("BAL", "CIN", "CLE", "PIT"),
    ("AFC", "South"): ("HOU", "IND", "JAX", "TEN"),
    ("AFC", "West"): ("DEN", "KC", "LV", "LAC"),
    ("NFC", "East"): ("DAL", "NYG", "PHI", "WSH"),
    ("NFC", "North"): ("CHI", "DET", "GB", "MIN"),
    ("NFC", "South"): ("ATL", "CAR", "NO", "TB"),
    ("NFC", "West"): ("ARI", "LAR", "SF", "SEA"),
}
TEAMS = tuple(t for d in _DIVISIONS.values() for t in d)          # 32, division-major
_IDX = {t: i for i, t in enumerate(TEAMS)}
_DIV = np.repeat(np.arange(8), 4)                                 # division id per team
_CONF = _DIV // 4                                                 # 0 AFC, 1 NFC
_DIVMAT = (np.arange(8)[None, :] == _DIV[:, None]).astype(np.int16)  # (32, 8)
_SAMECONF = _CONF[:, None] == _CONF[None, :]
_SAMEDIV = _DIV[:, None] == _DIV[None, :]


def espn_abbr(team) -> str:
    t = str(team or "").upper().strip()
    return NFLVERSE_TO_ESPN.get(t, t)


def n_playoff_teams(season: int) -> int:
    return 6 if int(season) <= 2019 else 7


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _read_games_bytes(max_age_s: float) -> Optional[bytes]:
    path = os.path.join(_CACHE_DIR, _CACHE_NAME)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_s:
        with open(path, "rb") as fh:
            return fh.read()
    try:
        import requests
        resp = requests.get(GAMES_URL, timeout=30, headers={"User-Agent": "draftkit"})
        resp.raise_for_status()
        body = resp.content
        os.makedirs(_CACHE_DIR, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(body)
        os.replace(tmp, path)
        return body
    except Exception:  # noqa: BLE001
        if os.path.exists(path):                       # stale beats nothing
            with open(path, "rb") as fh:
                return fh.read()
        return None


def fetch_games(season: int, max_age_s: float = _TTL_S) -> Optional[pd.DataFrame]:
    """nflverse games for one season (all game types), or None on any failure.
    Columns used: game_id, season, game_type, week, gameday, gametime,
    away_team, home_team, away_score, home_score, result, spread_line."""
    try:
        body = _read_games_bytes(max_age_s)
        if body is None:
            return None
        g = pd.read_csv(io.BytesIO(body), low_memory=False)
        g = g[g.season == int(season)].copy()
        if g.empty:
            return None
        return g.reset_index(drop=True)
    except Exception:  # noqa: BLE001
        return None


def _reg(games: pd.DataFrame, season: Optional[int] = None) -> pd.DataFrame:
    g = games
    if season is not None and "season" in g:
        g = g[g.season == int(season)]
    g = g[g.game_type == "REG"].copy()
    g["h"] = [_IDX[espn_abbr(t)] for t in g.home_team]
    g["a"] = [_IDX[espn_abbr(t)] for t in g.away_team]
    return g


# --------------------------------------------------------------------------
# Situation classifier (vectorised over simulations)
# --------------------------------------------------------------------------
def classify(pts: np.ndarray, h2h: np.ndarray, rem: np.ndarray, h2h_rem: np.ndarray,
             season: int, detail: bool = False):
    """Playoff situation per team from standings + remaining schedule.

    pts      (S, 32) record so far in half-wins (2*W + T)
    h2h      (S, 32, 32) half-wins of row team vs column team so far
    rem      (32,) regular-season games still to play
    h2h_rem  (32, 32) remaining games between each pair
    Returns an int array (S, 32) indexing SITUATIONS, plus (best, worst,
    div_clinched) seed bounds when detail=True.
    """
    pts = np.asarray(pts, dtype=np.int32)
    if pts.ndim == 1:
        pts, h2h = pts[None], np.asarray(h2h)[None]
    n_po = n_playoff_teams(season)
    n_wc = n_po - 4
    lo = pts
    hi = pts + 2 * np.asarray(rem, dtype=np.int32)[None, :]
    # sec[s, i, j]: i wins a two-team tie with j no matter what is left.
    # Step 1 head-to-head; step 2 division record (same division) or
    # conference record (different divisions) -- the first two steps of the
    # NFL two-club procedure.  Worst case for i = i loses every remaining game.
    h2h = np.asarray(h2h, dtype=np.int32)
    h2h_rem = np.asarray(h2h_rem, dtype=np.int32)
    wc_h2h = h2h - np.transpose(h2h, (0, 2, 1)) - 2 * h2h_rem[None]
    conf_lo = (h2h * _SAMECONF[None]).sum(-1)
    div_lo = (h2h * _SAMEDIV[None]).sum(-1)
    conf_hi = conf_lo + 2 * (h2h_rem * _SAMECONF).sum(-1)[None]
    div_hi = div_lo + 2 * (h2h_rem * _SAMEDIV).sum(-1)[None]
    wc_next = np.where(_SAMEDIV[None], div_lo[:, :, None] - div_hi[:, None, :],
                       conf_lo[:, :, None] - conf_hi[:, None, :])
    sec = (wc_h2h > 0) | ((wc_h2h == 0) & (wc_next > 0))
    other = _SAMECONF & ~np.eye(32, dtype=bool)

    # threat[s, T, U]: U can finish level with or ahead of T's floor (T loses the tie)
    threat = (hi[:, None, :] > lo[:, :, None]) | ((hi[:, None, :] == lo[:, :, None]) & ~sec)
    threat &= other[None]
    # ahead[s, T, U]: U is already sure to finish ahead of T's ceiling
    ahead = (lo[:, None, :] > hi[:, :, None]) | ((lo[:, None, :] == hi[:, :, None])
                                                   & np.transpose(sec, (0, 2, 1)))
    ahead &= other[None]

    t_by_div = threat.astype(np.int16) @ _DIVMAT        # (S, 32, 8)
    a_by_div = ahead.astype(np.int16) @ _DIVMAT
    own = (np.arange(8)[None, :] == _DIV[:, None])      # (32, 8)
    same_conf_div = (np.arange(8)[None, :] // 4) == _CONF[:, None]
    other_div = same_conf_div & ~own                    # (32, 8)

    t_own = (t_by_div * own[None]).sum(-1)
    a_own = (a_by_div * own[None]).sum(-1)
    t_oth = t_by_div * other_div[None]
    a_oth = a_by_div * other_div[None]

    div_clinched = t_own == 0
    nw_threats = np.clip(t_oth - 1, 0, None).sum(-1) + np.clip(t_own - 1, 0, None)
    clinched = div_clinched | (nw_threats < n_wc)
    worst = np.where(div_clinched, 1 + (t_oth > 0).sum(-1), 5 + nw_threats)

    can_win_div = a_own == 0
    nw_ahead = np.clip(a_oth - 1, 0, None).sum(-1) + np.clip(a_own - 1, 0, None)
    best = np.where(can_win_div, 1 + (a_oth > 0).sum(-1), 5 + nw_ahead)
    eliminated = ~can_win_div & (nw_ahead >= n_wc)

    n_bye = 2 if int(season) <= 2019 else 1
    sit = np.full(pts.shape, 3, dtype=np.int8)          # alive
    sit[clinched] = 2                                   # clinched, bye out of reach
    sit[clinched & (best <= n_bye)] = 1                 # clinched, bye still reachable
    sit[clinched & (best == np.minimum(worst, n_po))] = 0
    sit[eliminated] = 4
    if detail:
        return sit, best, np.minimum(worst, n_po), div_clinched
    return sit


def standings_state(games: pd.DataFrame, season: int, week: int):
    """(pts, h2h, rem, h2h_rem) entering `week`, from actual results of weeks < week."""
    g = _reg(games, season)
    done = g[(g.week < week) & g.result.notna()]
    todo = g[g.week >= week]
    pts = np.zeros(32, dtype=np.int32)
    h2h = np.zeros((32, 32), dtype=np.int32)
    for h, a, r in zip(done.h.values, done.a.values, done.result.values):
        ph = 2 if r > 0 else (1 if r == 0 else 0)
        pts[h] += ph
        pts[a] += 2 - ph
        h2h[h, a] += ph
        h2h[a, h] += 2 - ph
    rem = np.zeros(32, dtype=np.int32)
    h2h_rem = np.zeros((32, 32), dtype=np.int32)
    for h, a in zip(todo.h.values, todo.a.values):
        rem[h] += 1
        rem[a] += 1
        h2h_rem[h, a] += 1
        h2h_rem[a, h] += 1
    # games from earlier weeks still unplayed (postponed) count as remaining
    late = g[(g.week < week) & g.result.isna()]
    for h, a in zip(late.h.values, late.a.values):
        rem[h] += 1
        rem[a] += 1
        h2h_rem[h, a] += 1
        h2h_rem[a, h] += 1
    return pts, h2h, rem, h2h_rem


def actual_situations(games: pd.DataFrame, season: int, week: int) -> Dict[str, str]:
    """Deterministic situation entering `week` from real results."""
    pts, h2h, rem, h2h_rem = standings_state(games, season, week)
    sit = classify(pts, h2h, rem, h2h_rem, season)[0]
    return {TEAMS[i]: SITUATIONS[sit[i]] for i in range(32)}


# --------------------------------------------------------------------------
# Monte Carlo of the remaining regular season
# --------------------------------------------------------------------------
MARGIN_SD = 13.5      # sd of (result - spread) in nflverse 2017-2025
HFA = 1.5             # home edge (pts) for rating-based games
RATING_SHRINK = 5.0   # games of pseudo-data pulling point differential to 0


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def win_probs(games: pd.DataFrame, season: int, from_week: int) -> pd.DataFrame:
    """Unplayed REG games from `from_week` on with p_home.  Uses spread_line
    (home-favoured positive) when present, else a shrunk point-differential
    rating from this season's completed games."""
    g = _reg(games, season)
    done = g[g.result.notna()]
    pd_sum = np.zeros(32)
    n = np.zeros(32)
    for h, a, r in zip(done.h.values, done.a.values, done.result.values):
        pd_sum[h] += r
        pd_sum[a] -= r
        n[h] += 1
        n[a] += 1
    rating = pd_sum / (n + RATING_SHRINK)
    todo = g[g.result.isna()].copy()
    margin = rating[todo.h.values] - rating[todo.a.values] + HFA
    if "spread_line" in todo:
        sp = pd.to_numeric(todo.spread_line, errors="coerce").values
        margin = np.where(np.isnan(sp), margin, sp)
    todo["p_home"] = _phi(margin / MARGIN_SD)
    return todo


def team_situations(games_df: pd.DataFrame, season: int, from_week: int, weeks: Iterable[int],
                    n_sims: int = 2000, seed: int = 0) -> Dict[str, Dict[int, Dict[str, float]]]:
    """P(situation) for each team entering each week in `weeks`.

    Completed games (result present) are taken as fact; every unplayed regular
    season game before the target week is simulated.  `from_week` is the first
    week that may still be unplayed (games in earlier weeks with no result,
    e.g. postponements, are simulated too).  Output keys are ESPN
    abbreviations; each week dict also carries "_games_left" (games left
    including that week's, 0 = bye-week-after-season / no game).
    """
    weeks = sorted({int(w) for w in weeks})
    out: Dict[str, Dict[int, Dict[str, float]]] = {t: {} for t in TEAMS}
    if games_df is None or not weeks:
        return out
    g = _reg(games_df, season)
    if g.empty:
        return out
    last_week = int(g.week.max())
    done = g[g.result.notna()]
    base_pts = np.zeros(32, dtype=np.int32)
    base_h2h = np.zeros((32, 32), dtype=np.int32)
    for h, a, r in zip(done.h.values, done.a.values, done.result.values):
        ph = 2 if r > 0 else (1 if r == 0 else 0)
        base_pts[h] += ph
        base_pts[a] += 2 - ph
        base_h2h[h, a] += ph
        base_h2h[a, h] += 2 - ph
    todo = win_probs(games_df, season, from_week)
    rng = np.random.default_rng(seed)
    S = int(n_sims)
    gh, ga, gw = todo.h.values, todo.a.values, todo.week.values.astype(int)
    home_win = rng.random((S, len(todo))) < todo.p_home.values[None, :]
    for w in weeks:
        if w > last_week:
            continue
        before = gw < w
        pts = np.repeat(base_pts[None], S, axis=0)
        h2h = np.repeat(base_h2h[None], S, axis=0)
        for k in np.nonzero(before)[0]:
            hw = home_win[:, k].astype(np.int32) * 2
            h, a = gh[k], ga[k]
            pts[:, h] += hw
            pts[:, a] += 2 - hw
            h2h[:, h, a] += hw
            h2h[:, a, h] += 2 - hw
        rem = np.zeros(32, dtype=np.int32)
        h2h_rem = np.zeros((32, 32), dtype=np.int32)
        for h, a in zip(gh[~before], ga[~before]):
            rem[h] += 1
            rem[a] += 1
            h2h_rem[h, a] += 1
            h2h_rem[a, h] += 1
        sit = classify(pts, h2h, rem, h2h_rem, season)
        sched = g[g.week >= w]
        left = np.bincount(np.r_[sched.h.values, sched.a.values], minlength=32)
        plays = np.zeros(32, dtype=bool)
        wk = g[g.week == w]
        plays[wk.h.values] = True
        plays[wk.a.values] = True
        for i, t in enumerate(TEAMS):
            cnt = np.bincount(sit[:, i], minlength=len(SITUATIONS)) / S
            d = {s: float(cnt[j]) for j, s in enumerate(SITUATIONS)}
            d["_games_left"] = int(left[i]) if plays[i] else 0
            out[t][w] = d
    return out


# --------------------------------------------------------------------------
# Fitted effects (data/dev/calib/rest/, seasons 2017-2025)
# --------------------------------------------------------------------------
# Unit: established starters' player-games in each team's last 6 regular-season
# games -- QB (team's QB with most snaps over its previous 2 games, >=75% season
# snap share), RB (>=40% snaps, >=8 PPR ppg), WR (>=60%, >=8), TE (>=55%, >=6);
# >=4 prior games, played one of the team's last 2 games (a missed game must
# not have been injury-related).  7,122 player-games, 288 team-seasons
# (QB 1,439 / RB 1,785 / WR 2,774 / TE 1,124).
#
# Factor = sum(actual PPR) / sum(expected PPR) where expected = season-to-date
# ppg x the position's ratio among "alive" teams (0.89 QB/RB/WR, 0.95 TE: the
# usual regression of a selected starter).  So 1.0 == what a starter on a team
# still in the race produces.  All-cause: injuries, healthy scratches, early
# exits and pulled-at-halftime all count -- including "phantom" injury
# designations, which jump on settled teams in the final game (injury-listed
# absence 14% for locked / 15% clinched-no-bye vs 5.6% alive).  95% CIs from a
# team-season cluster bootstrap (B=2000):
#
#   final regular-season game (games_left == 1)    n   teams  factor [95% CI]
#     locked                                       78    19   0.24 [0.11, 0.40]
#     clinched, bye out of reach                  162    35   0.76 [0.59, 0.93]
#     clinched, bye still reachable               151    34   0.86 [0.75, 0.97]
#     alive                                       280    66   1.02 [0.93, 1.12]  -> 1.0
#     eliminated                                  472   133   0.99 [0.90, 1.08]  -> 1.0
#   two or more games left (incl. the 2nd-to-last)
#     clinched (any)                              474    64   1.06 [0.99, 1.13]  -> 1.0
#     eliminated                                  788   104   1.03 [0.97, 1.09]  -> 1.0
#   No team was ever "locked" with 2+ games left in 2017-2025 (see below).
#
# Position differences: a position x situation interaction is not supported for
# rest (likelihood-ratio p=0.93).  Production factors are partially pooled (empirical Bayes)
# toward the all-position cell; between-position sd ~0 for locked and
# clinched-bye, 0.12 for clinched-no-bye (QB .71, RB .60, WR .82, TE 1.00 raw
# -> .73/.67/.79/.84 shrunk).  Cells whose pooled CI covers 1 are set to 1.0.
#
# K / DST (team level, 1,728 team-games): locked team's kicker 0.59 [0.38,0.84],
# its DST 0.57 [0.36,0.80] (points allowed x1.23 [1.03,1.45]), n=19.  Kicker
# in clinched final games 0.91 [0.77,1.05], DST 1.09 [0.89,1.29]: not
# supported -> 1.0.  Facing a resting opponent: DST 1.11 [0.84,1.40], offense
# points 1.18 [0.98,1.38]: not significant, NOT applied.
#
# Validation: leave-one-season-out, production model MSE (pts^2) in final
# games 72.3 vs 82.1 for factor=1; held-out obs/pred within 1% in every cell.
SKILL = ("QB", "RB", "WR", "TE")
_FINAL = {   # games_left == 1
    "QB": {"locked": 0.24, "clinched_no_bye": 0.73, "clinched_bye_race": 0.86},
    "RB": {"locked": 0.24, "clinched_no_bye": 0.67, "clinched_bye_race": 0.86},
    "WR": {"locked": 0.24, "clinched_no_bye": 0.79, "clinched_bye_race": 0.86},
    "TE": {"locked": 0.24, "clinched_no_bye": 0.84, "clinched_bye_race": 0.86},
    "K": {"locked": 0.59},
    "DST": {"locked": 0.57},
    # not fitted: IDP assumed to follow the pooled offensive-starter factors
    "IDP": {"locked": 0.24, "clinched_no_bye": 0.76, "clinched_bye_race": 0.86},
}
_POS_ALIAS = {"D/ST": "DST", "DEF": "DST", "D": "DST", "PK": "K", "DL": "IDP", "LB": "IDP",
              "DB": "IDP", "DE": "IDP", "DT": "IDP", "CB": "IDP", "S": "IDP", "FB": "RB"}

# Rest probability (logistic, cluster-robust SEs by team-season): "rested" =
# inactive or < 50% of his recent snap share, with no injury designation
# (Out/Doubtful, Questionable-and-inactive, or on reserve).  Reference: QB,
# alive, 2+ games left (base rate 4.3% for all positions).  Odds ratios:
# final-game locked 44.8 [25.4, 79.3], clinched-no-bye 5.9 [3.3, 10.4],
# clinched-bye 2.0 [0.8, 5.1], eliminated 2.0 [1.4, 2.8], alive 0.9 [0.5, 1.7];
# 2+ left clinched 0.44 [0.23, 0.82], eliminated 1.33 [0.92, 1.92];
# RB 0.80, WR 0.54, TE 0.40 vs QB.  LOSO Brier 0.0486 vs 0.0529 base rate
# (final games 0.091 vs 0.116).
_LOGIT_B0 = -2.7212
_LOGIT_CELL = {"E_alive": 0.0, "E_eliminated": 0.2834, "E_clinched": -0.8315, "F_alive": -0.0829,
               "F_eliminated": 0.6815, "F_clinched_bye_race": 0.6775, "F_clinched_no_bye": 1.7696,
               "F_locked": 3.8032}
_LOGIT_POS = {"QB": 0.0, "RB": -0.2175, "WR": -0.6110, "TE": -0.9060}


def _norm_pos(pos) -> str:
    p = str(pos or "").upper().strip()
    return _POS_ALIAS.get(p, p)


def situation_factor(pos, situation: str, games_left: int) -> float:
    """Expected fraction of normal production for one known situation."""
    p = _norm_pos(pos)
    tab = _FINAL.get(p)
    if tab is None or games_left is None or games_left <= 0:
        return 1.0
    f = tab.get(situation, 1.0)
    if games_left == 1:
        return f
    if situation != "locked":
        return 1.0          # no measurable effect with 2+ games left
    # Locked with 2+ games left never happened in 2017-2025.  Assumption (not
    # data): full final-game effect with 2 left, half of it with 3+.
    return f if games_left == 2 else 0.5 * (1.0 + f)


def _week_entry(team, week, situations):
    if not situations:
        return None
    t = espn_abbr(team)
    d = situations.get(t) or situations.get(ESPN_TO_NFLVERSE.get(t, t))
    if not d:
        return None
    return d.get(int(week)) or d.get(str(week))


def production_factor(team_abbr, week, pos, situations, games_left: Optional[int] = None) -> float:
    """Expected fraction (0..1+) of a starter's normal fantasy production in
    `week`, averaging the fitted situation effects over P(situation) from
    team_situations().  1.0 when nothing is known."""
    d = _week_entry(team_abbr, week, situations)
    if not d:
        return 1.0
    gl = games_left if games_left is not None else d.get("_games_left", 1)
    if not gl:
        return 1.0
    tot = sum(float(d.get(s, 0.0)) for s in SITUATIONS)
    if tot <= 0:
        return 1.0
    return float(sum(float(d.get(s, 0.0)) * situation_factor(pos, s, gl) for s in SITUATIONS) / tot)


def rest_probability(team_abbr, week, pos, situations, games_left: Optional[int] = None) -> float:
    """P(an established QB/RB/WR/TE is rested or limited without an injury
    designation) in `week`.  None for K/DST/other positions."""
    p = _norm_pos(pos)
    if p not in _LOGIT_POS:
        return None
    d = _week_entry(team_abbr, week, situations)
    if not d:
        return None
    gl = games_left if games_left is not None else d.get("_games_left", 1)
    if not gl:
        return 0.0
    tot = sum(float(d.get(s, 0.0)) for s in SITUATIONS) or 1.0
    out = 0.0
    for s in SITUATIONS:
        if gl == 1 or (s == "locked" and gl == 2):
            cell = "F_" + s
        else:
            cell = "E_clinched" if s in CLINCHED else "E_" + s
        z = _LOGIT_B0 + _LOGIT_CELL[cell] + _LOGIT_POS[p]
        out += float(d.get(s, 0.0)) / tot / (1.0 + math.exp(-z))
    return out


def _demo(season: Optional[int] = None, n_sims: int = 2000):
    """Print situation probabilities and factors for the remaining weeks."""
    import datetime as _dt
    season = season or (_dt.date.today().year if _dt.date.today().month >= 9 else _dt.date.today().year - 1)
    g = fetch_games(season)
    if g is None:
        print("could not load games")
        return
    reg = g[g.game_type == "REG"]
    pending = reg[reg.result.isna()]
    last = int(reg.week.max())
    replay = pending.empty
    if replay:   # finished season: blank the last 3 weeks and compare with what happened
        cur = last - 2
        truth = {w: actual_situations(g, season, w) for w in range(cur, last + 1)}
        g = g.copy()
        fut = (g.game_type == "REG") & (g.week >= cur)
        g.loc[fut, ["result", "home_score", "away_score"]] = np.nan
        g.loc[fut & (g.week > cur), "spread_line"] = np.nan
        print(f"{season} replay: forecasting weeks {cur}-{last} from standings entering week {cur}")
    else:
        cur = int(pending.week.min())
    weeks = list(range(cur, last + 1))[-4:]
    t0 = time.time()
    sits = team_situations(g, season, cur, weeks, n_sims=n_sims)
    dt = time.time() - t0
    print(f"{season}: simulated weeks {weeks} from week {cur} ({n_sims} sims, {dt:.2f}s)")
    hdr = "team " + " ".join(f"{'wk' + str(w):>22s}" for w in weeks)
    print(hdr + "   (P locked/clinched/elim ; QB factor)")
    for t in TEAMS:
        cells = []
        for w in weeks:
            d = sits[t].get(w, {})
            clin = sum(d.get(s, 0) for s in CLINCHED)
            cells.append(f"{d.get('locked', 0):.2f}/{clin:.2f}/{d.get('eliminated', 0):.2f};{production_factor(t, w, 'QB', sits):.2f}")
        tail = ""
        if replay:
            tail = "   actual final wk: " + truth[last][t]
        print(f"{t:4s} " + " ".join(f"{c:>22s}" for c in cells) + tail)


if __name__ == "__main__":
    import sys as _sys
    _demo(int(_sys.argv[1]) if len(_sys.argv) > 1 else None)
