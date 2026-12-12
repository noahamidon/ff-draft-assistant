"""In-season data: one Snapshot of the league that every in-season tool reads.

build_snapshot(client) makes ~5 ESPN calls (league, player cards, free agents,
NFL schedule, transactions) and parses them into plain dicts, so lineup,
waiver, trade and outlook logic never touch raw ESPN JSON.

Player row (dict) fields:
    player_id, name, pos, subpos (IDP only: DL/LB/DB), pro_team, slot (ESPN
    lineupSlotId or None), elig (eligible slot ids), injury, status
    (ROSTER/FREEAGENT/WAIVERS), pct_owned, week_proj, week_actual,
    season_proj (rest-of-season total in season), season_proj_games (games
    ESPN expects in it), season_pts, games_played, ppg,
    weekly {period: pts}, src (other sources' raw numbers, see sources.py),
    mu {week: projected pts if he plays}, play {week: P(plays)},
    rate (blended ROS pts per game), est / est_ros (per-source numbers),
    avail (1; 0 when ESPN projects no more games and nothing disagrees),
    std_week (weekly scoring std), locked (game already kicked off this week)

The projection model (apply_model):
  1. Blend sources with equal weight -- ESPN, Sleeper/RotoWire (rescored to
     your league), FantasyPros consensus (rank-matched to points) -- plus this
     season's production, shrunk by how predictive it is at the position.
  2. Projections are regressed toward the position average by how predictive
     they proved in a 2025 backtest (kickers most, skill players a little for
     rest-of-season); Sleeper's too-flat D/ST projections are widened.
  3. Availability: P(plays) = 0 on byes/OUT/IR, position-specific rates when
     Questionable (~0.7; QBs lower), ~0.02 if Doubtful, and for future weeks a
     fitted injury/benching hazard curve per position. A player ESPN projects
     for nothing more, with no other source disagreeing, has no role.
  4. Replacement level comes from the actual waiver pool: for every position
     and week, a realistically obtainable free agent (the 3rd best; 2nd for
     the deep K/DST pools) who's healthy the week you pick him up, less a
     small cost for using a roster move. An empty slot -- bye, injury -- is
     filled at that level instead of scoring 0.

  5. Keeper leagues: next season's keeper surplus (keeper_value.py) is added
     to trade and waiver values, weighted by snap.keeper_weight.

Rest-of-season (ROS) value of a roster = sum over the remaining weeks of its
best possible starting lineup that week, where any slot can always be filled
at replacement level. So a pickup is only worth what it adds over streaming.
This week, a player whose game has locked can't be moved: his points count
only for the team that started him.
"""

from __future__ import annotations

import copy
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from . import injuries, keeper_value
from .config import ESPN_DEDICATED_SLOT, ESPN_FLEX_ELIGIBILITY, ESPN_IDP_SLOTS, LeagueConfig
from .espn_client import player_pos, pro_team_abbrev
from .sources import SOURCES, attach, calibration_scale, fetch_all, rank_to_points
from .valuation import league_starter_counts, optimal_lineup_value

BENCH_SLOTS = {20, 21, 24, 25}       # bench, IR, (unused), rookie
IR_SLOT = 21

# --------------------------------------------------------------------------
# Calibrated constants. Fit on the 2025 season: Sleeper/RotoWire weekly
# projections vs Sportradar actuals, nflverse injury reports + box scores
# (2023-2025) and per-game production 2017-2025. Method notes per constant.
# --------------------------------------------------------------------------
# Weekly score spread around the projection: sd = ALPHA * (league position
# mean) + BETA * projection. Fit in two scoring systems; the intercept scales
# with the league's position mean. A player's own past spread added nothing
# (out-of-sample likelihood was best ignoring it), so it isn't used.
# IDP refit on the 2026 backtest (AFF wks 1-11): realized spread is flat
# (~4.5) across projection levels and the old 0.45/0.25 ran 1.3x too wide;
# 0.60/0.0 restores 50/80/95% coverage (+0.074 out-of-sample loglik/obs).
SD_ALPHA = {"QB": 0.50, "RB": 0.27, "WR": 0.34, "TE": 0.32, "K": 0.43, "DST": 0.68, "IDP": 0.60}
SD_BETA = {"QB": 0.02, "RB": 0.36, "WR": 0.30, "TE": 0.38, "K": 0.12, "DST": 0.20, "IDP": 0.0}
_POS_MEAN_FALLBACK = {"QB": 18.0, "RB": 11.5, "WR": 11.0, "TE": 9.0, "K": 8.5, "DST": 6.6, "IDP": 7.0}
_GAME_LENGTH_MS = 3.5 * 3600 * 1000

# Weight on this season's points-per-game vs the projections, w = g/(g+PRIOR):
# fit by minimizing rest-of-season error. Projections already absorb recent
# production, so ppg adds little for skill players; kickers' ppg adds more.
PRIOR_GAMES = {"QB": 50, "RB": 20, "WR": 100, "TE": 50, "K": 10, "DST": 15, "IDP": 20}

# How much of a projection's gap from the position average actually shows up
# (slope of actual on projected deviation among startable players).
# Weekly: K 0.50 (CI 0-1); skill positions ~0.9 single-source, ~1 once blended.
RELIABILITY_WEEK = {"K": 0.5}
# Rest of season, projected at week 5: QB .60 RB .82 WR .74 TE .73 K .41 DST .44
# (wide CIs; our blended rate is steadier than one week's projection, so the
# skill-position values are set between that estimate and 1).
RELIABILITY_ROS = {"QB": 0.8, "RB": 0.9, "WR": 0.85, "TE": 0.85, "K": 0.4, "DST": 0.45}
# D/ST projections are too flat: actual-on-projected slope for Sleeper 2.36
# (2025) and 2.17 [1.51, 2.85] (2026 wks 1-11), ESPN 1.57 [0.97, 2.07]. Widen
# each source's spread around that week's D/ST mean. With 2.1 / 1.5 the
# blend's slope goes 1.60 -> 1.19 and D/ST MSE drops ~2% (backtest).
SLEEPER_DST_SPREAD = 2.1
ESPN_DST_SPREAD = 1.5
# A Sleeper (RotoWire) week under this share of the player's median week is
# a stub -- a placeholder or partial line -- and is left out of his ROS average.
STUB_WEEK_FRAC = 0.4

# Availability this week for fantasy regulars (nflverse 2024-25): Questionable
# plays 68% (RB 78, WR 73, TE 69, QB 29 on n=51 -> shrunk), Doubtful 0/61.
# A Questionable player who suits up scores ~10% below his norm.
PLAY_PROB_Q = {"QB": 0.40, "RB": 0.77, "WR": 0.72, "TE": 0.69}
_PLAY_PROB_Q_DEFAULT = 0.68
PLAY_PROB_WEEK = {"DOUBTFUL": 0.02, "OUT": 0.0, "INJURY_RESERVE": 0.0, "SUSPENSION": 0.0}
Q_SCORE_FACTOR = 0.90
# weeks an absence lasts (NFL IR is a 4-game minimum)
_OUT_WEEKS = {"INJURY_RESERVE": 4, "OUT": 1, "SUSPENSION": 1}
# Chance a player who is active now misses a game k weeks ahead (injury or
# benching): M * (1 - exp(-k / tau)). QB-TE: binomial MLE on nflverse
# 2017-25 fantasy starters -- the top 24 QB / 36 RB / 48 WR / 18 TE by PPR
# points per game over weeks 1-4 who played every team game in them; a miss
# = no stat line in a week his team played, weeks 5-16 (2017-20) / 5-17
# (2021-), leaving out the rest week. Fitted to that week-4 population's
# misses k = 1..13 weeks ahead, it reproduces their shares of games missed:
# QB .151 RB .156 WR .147 TE .178 (with the 2017-20 rest week counted: .155
# / .161 / .152 / .185). The old curve's 12-game averages, .201 / .115 /
# .129 / .140, had QBs too frail and the rest too sturdy; a fit pooled over
# weeks 4-10 runs ~.01-.02 low here (players who stay healthy longer are
# sturdier). QB misses keep climbing all season (late injuries, benchings),
# hence the long QB tau. IDP: the old curve already matches the top 60
# defenders by tackles (.13 of games), so it stays.
MISS_HAZARD = {"QB": (0.351, 11.3), "RB": (0.183, 2.39), "WR": (0.166, 1.95), "TE": (0.201, 1.97),
               "K": (0.02, 2.0), "DST": (0.0, 1.0), "IDP": (0.15, 2.0)}
# Rest-of-season uncertainty in a player's own production (sd of log realized
# / projected ROS points per game), used by the trade and waiver simulations.
OUTLOOK_SD = {"QB": 0.25, "RB": 0.40, "WR": 0.45, "TE": 0.32, "K": 0.25, "DST": 0.33, "IDP": 0.40}

# ESPN projects 0 the rest of the way for an injured player and Sleeper
# doesn't back that up (no feed for his position -- IDP, or Sleeper down --
# or it still projects him while switched off): RotoWire still projects a
# return for 18 of the 27 such offensive IR players (2026 week 5), so he keeps
# that chance of coming back. Corroborated zeros (or a healthy backup) = no role.
IR_RETURN_PROB = 0.67

# Replacement level: the Nth best free agent that week (claims compete -- the
# K/DST pools are deep and churned freely), picked the week he plays, so no
# injury hazard. A 2025 backtest of week-5 forecasts against what the 2nd-4th
# best healthy free agents scored in weeks 9-17 put no-cost replacement at
# 0.8-1.05x actual; the old hazard plus 25% haircut ran at 0.5-0.7x. Keep a
# small cost for using a roster move (waiver priority is charged separately,
# in waivers.py).
REPLACEMENT_RANK = {"K": 2, "DST": 2}
_DEFAULT_REPL_RANK = 3
STREAM_COST = 0.05


@dataclass
class Snapshot:
    config: LeagueConfig
    year: int
    week: int                                    # current scoring period
    matchup_period: int
    final_week: int                              # last scoring period of the season
    reg_season_periods: int
    matchup_periods: Dict[int, List[int]]        # matchup period -> scoring periods
    playoff_teams: int
    faab: bool
    budget: int
    lineup_slots: Dict[int, int]                 # starting slot id -> count
    teams: Dict[int, dict]
    rosters: Dict[int, List[dict]]
    free_agents: List[dict]
    schedule: List[dict]
    transactions: List[dict]
    games: Dict[str, Dict[int, int]]             # pro team -> {week: kickoff ms}
    my_team_id: Optional[int]
    names: Dict[str, str] = field(default_factory=dict)
    fetched_at: float = field(default_factory=time.time)
    scoring_items: Dict[int, float] = field(default_factory=dict)
    sources: Tuple[str, ...] = SOURCES
    source_coverage: Dict[str, int] = field(default_factory=dict)
    source_errors: Dict[str, str] = field(default_factory=dict)
    replacement: Dict[str, Dict[int, float]] = field(default_factory=dict)
    pos_mean: Dict[str, float] = field(default_factory=dict)   # for the weekly sd model
    pro_opp: Dict[str, Dict[int, str]] = field(default_factory=dict)  # pro team -> {week: opponent}
    starter_n: Dict[str, int] = field(default_factory=dict)
    pick_order: List[int] = field(default_factory=list)      # team ids in draft-slot order  # league-wide starters per position
    seeding_rule: str = "TOTAL_POINTS_SCORED"   # playoff tiebreaker after wins
    keepers: int = 0                        # keepers per team (0 = not a keeper league)
    keeper_weight: float = 0.5              # how much next season counts vs this one
    keeper_cost: List[float] = field(default_factory=list)   # value of the R1..RK picks
    keeper_premium: Dict[str, float] = field(default_factory=dict)  # trade-chart keeper value
    waiver_reset: bool = False              # waiver order resets every week (vs rolling)
    ir_slots: int = 0                       # IR spots each roster has
    # league rules beyond the basics (playoffs.league_rules reads them): bracket
    # re-seeding, divisions, consolation ladder, acquisition limits, trade deadline
    rules: Dict[str, object] = field(default_factory=dict)
    # what a point scored in each week is worth relative to an average remaining
    # week, for your title chances (playoffs.title_stakes); empty = all weeks equal
    week_weight: Dict[int, float] = field(default_factory=dict)
    # NFL teams' simulated playoff situation per future week (nfl_rest), for
    # late-season rest of starters; empty = not fetched
    nfl_situations: Dict[str, dict] = field(default_factory=dict)

    def all_rows(self) -> List[dict]:
        return [r for rows in self.rosters.values() for r in rows] + list(self.free_agents)

    @property
    def remaining_weeks(self) -> List[int]:
        return list(range(self.week, self.final_week + 1))

    def team_name(self, tid) -> str:
        t = self.teams.get(int(tid)) if tid is not None else None
        return t["name"] if t else f"Team {tid}"

    def opponent_of(self, tid: int, matchup_period: Optional[int] = None) -> Optional[int]:
        mp = matchup_period or self.matchup_period
        for m in self.schedule:
            if m["period"] != mp:
                continue
            if m["home"] == tid:
                return m["away"]
            if m["away"] == tid:
                return m["home"]
        return None

    def has_game(self, pro_team: str, week: int) -> bool:
        sched = self.games.get(pro_team)
        if not sched:                                # no schedule data: assume yes
            return pro_team not in ("FA", "0")
        return week in sched


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def parse_player_stats(player: dict, year: int, week: int) -> dict:
    """Pull projections + weekly history out of an ESPN player's `stats` list."""
    out = {"week_proj": None, "week_actual": None, "season_proj": None,
           "season_proj_games": None, "season_pts": None, "weekly": {}, "week_played": False}
    played = set()
    for s in player.get("stats", []) or []:
        if s.get("seasonId") not in (year, None):
            continue
        total = s.get("appliedTotal")
        if total is None:
            continue
        src, split, per = s.get("statSourceId"), s.get("statSplitTypeId"), s.get("scoringPeriodId")
        if split == 1 and per:
            if src == 0:
                out["weekly"][int(per)] = float(total)
                if s.get("stats"):                   # empty breakdown = didn't play
                    played.add(int(per))
                if int(per) == week:
                    out["week_actual"] = float(total)
                    out["week_played"] = bool(s.get("stats"))   # has a stat line = he's active
            elif src == 1 and int(per) == week:
                out["week_proj"] = float(total)
        elif split == 0:
            if src == 0:
                out["season_pts"] = float(total)
            elif src == 1:
                # in season this is a REST-of-season total (this week through
                # NFL week 18); stat 210 = the games ESPN expects him to play
                out["season_proj"] = float(total)
                gp = (s.get("stats") or {}).get("210")
                out["season_proj_games"] = float(gp) if gp else None
    # history = completed weeks only (the current week may be in progress)
    hist = {p: v for p, v in out["weekly"].items() if p < week and (p in played or v != 0)}
    out["weekly"] = hist
    out["games_played"] = len(hist)
    out["ppg"] = (sum(hist.values()) / len(hist)) if hist else None
    return out


def _player_row(player: dict, year: int, week: int, idp: bool = True, **extra) -> Optional[dict]:
    pos = player_pos(player, idp=idp)
    if pos is None:
        return None
    row = {
        "player_id": str(player.get("id")),
        "name": player.get("fullName", "Unknown"),
        "pos": pos,
        "pro_team": pro_team_abbrev(player.get("proTeamId")),
        "elig": [int(x) for x in player.get("eligibleSlots", []) or []],
        "injury": (player.get("injuryStatus") or "ACTIVE").upper(),
        "pct_owned": float((player.get("ownership") or {}).get("percentOwned", 0.0) or 0.0),
        "slot": None,
        "status": "ROSTER",
    }
    row["subpos"] = idp_group(row)
    row.update(parse_player_stats(player, year, week))
    row.update(extra)
    return row


def idp_group(row: dict) -> Optional[str]:
    """An IDP's sub-position from his ESPN eligibility (DL / LB / DB): IDP
    projections and rankings are only comparable within one of these."""
    if row.get("pos") != "IDP":
        return None
    elig = set(row.get("elig") or [])
    for group, slots in (("LB", {10}), ("DL", {8, 9, 11}), ("DB", {12, 13, 14})):
        if elig & slots:
            return group
    return None


def _merge_stats(primary: dict, card: Optional[dict]) -> dict:
    """Combine stats from the roster entry and the player card (card wins ties)."""
    if not card:
        return primary
    merged = dict(primary)
    seen = {}
    for s in (primary.get("stats") or []) + (card.get("stats") or []):
        key = (s.get("seasonId"), s.get("statSourceId"), s.get("statSplitTypeId"),
               s.get("scoringPeriodId"))
        seen[key] = s
    merged["stats"] = list(seen.values())
    for k in ("injuryStatus", "ownership", "eligibleSlots", "proTeamId"):
        if card.get(k) is not None:
            merged[k] = card[k]
    return merged


def _parse_opponents(pro_sched: dict) -> Dict[str, Dict[int, str]]:
    opp: Dict[str, Dict[int, str]] = {}
    for team in (pro_sched.get("settings", {}) or {}).get("proTeams", []) or []:
        if not team.get("id"):
            continue
        abbr = pro_team_abbrev(team["id"])
        for per, glist in (team.get("proGamesByScoringPeriod") or {}).items():
            if glist:
                g = glist[0]
                other = g.get("awayProTeamId") if g.get("homeProTeamId") == team["id"] else g.get("homeProTeamId")
                if other is not None:
                    opp.setdefault(abbr, {})[int(per)] = pro_team_abbrev(other)
    return opp


def _parse_games(pro_sched: dict) -> Dict[str, Dict[int, int]]:
    games: Dict[str, Dict[int, int]] = {}
    for team in (pro_sched.get("settings", {}) or {}).get("proTeams", []) or []:
        if not team.get("id"):
            continue
        abbr = pro_team_abbrev(team["id"])
        wk = {}
        for per, glist in (team.get("proGamesByScoringPeriod") or {}).items():
            if glist:
                wk[int(per)] = int(glist[0].get("date", 0) or 0)
        games[abbr] = wk
    return games


def _parse_transactions(raws: List[dict]) -> List[dict]:
    out, seen = [], set()
    for raw in raws:
        for t in (raw or {}).get("transactions", []) or []:
            if t.get("id") in seen:
                continue
            seen.add(t.get("id"))
            items = [i for i in t.get("items", []) or [] if i.get("type") in ("ADD", "DROP")]
            if not items:
                continue
            out.append({
                "id": t.get("id"),
                "type": t.get("type"),
                "status": t.get("status"),
                "team": t.get("teamId"),
                "period": t.get("scoringPeriodId"),
                "bid": t.get("bidAmount"),
                "date": t.get("processDate") or t.get("proposedDate"),
                "items": [{"type": i["type"], "player_id": str(i.get("playerId")),
                           "from": i.get("fromTeamId"), "to": i.get("toTeamId")}
                          for i in items],
            })
    out.sort(key=lambda t: t["date"] or 0, reverse=True)
    return out


def snapshot_from_raw(
    league: dict,
    cards: dict,
    free_agents: dict,
    pro_sched: dict,
    transactions: List[dict],
    year: int,
    my_team_id: Optional[int] = None,
    now_ms: Optional[float] = None,
    raw_sources: Optional[dict] = None,
    sources: Iterable[str] = SOURCES,
    nfl_situations: Optional[dict] = None,
) -> Snapshot:
    """Pure parse of raw payloads -> Snapshot (no network). `raw_sources` is
    sources.fetch_all() output; without it only ESPN is used."""
    settings = league.get("settings", {}) or {}
    status = league.get("status", {}) or {}
    cfg = LeagueConfig.from_espn_settings(league)
    week = int(league.get("scoringPeriodId") or status.get("currentMatchupPeriod") or 1)
    sched_set = settings.get("scheduleSettings", {}) or {}
    acq = settings.get("acquisitionSettings", {}) or {}

    slot_counts = (settings.get("rosterSettings", {}) or {}).get("lineupSlotCounts", {}) or {}
    lineup_slots = {int(k): int(v) for k, v in slot_counts.items()
                    if int(v) > 0 and int(k) not in BENCH_SLOTS}

    card_by_id = {str(p.get("id")): p for p in (cards or {}).get("players", []) or []
                  if isinstance(p, dict)}
    # kona_playercard wraps as {"player": {...}} in some responses
    for p in (cards or {}).get("players", []) or []:
        if isinstance(p, dict) and "player" in p:
            card_by_id[str(p["player"].get("id"))] = p["player"]

    teams: Dict[int, dict] = {}
    rosters: Dict[int, List[dict]] = {}
    for t in league.get("teams", []) or []:
        tid = int(t["id"])
        name = (t.get("name") or f"{t.get('location', '')} {t.get('nickname', '')}").strip()
        rec = ((t.get("record") or {}).get("overall") or {})
        tc = t.get("transactionCounter", {}) or {}
        teams[tid] = {
            "id": tid,
            "name": name or t.get("abbrev") or f"Team {tid}",
            "abbrev": t.get("abbrev", ""),
            "owners": t.get("owners", []) or [],
            "wins": int(rec.get("wins", 0) or 0),
            "losses": int(rec.get("losses", 0) or 0),
            "ties": int(rec.get("ties", 0) or 0),
            "pf": float(rec.get("pointsFor", 0) or 0),
            "pa": float(rec.get("pointsAgainst", 0) or 0),
            "waiver_rank": t.get("waiverRank"),
            "faab_spent": int(tc.get("acquisitionBudgetSpent", 0) or 0),
            "acquisitions": int(tc.get("acquisitions", 0) or 0),
            "drops": int(tc.get("drops", 0) or 0),
            "trades": int(tc.get("trades", 0) or 0),
            "espn_playoff_pct": float((t.get("currentSimulationResults") or {}).get("playoffPct", 0) or 0) * 100,
            "seed": t.get("playoffSeed"),
            "clinch": t.get("playoffClinchType") or "UNKNOWN",   # PLAYOFFS, PLAYOFFS_BYE, ELIMINATED...
            "division": int(t.get("divisionId") or 0),
        }
        rows = []
        for e in (t.get("roster", {}) or {}).get("entries", []) or []:
            player = (e.get("playerPoolEntry", {}) or {}).get("player", {}) or {}
            player = _merge_stats(player, card_by_id.get(str(player.get("id", e.get("playerId")))))
            row = _player_row(player, year, week, idp=cfg.idp_starters > 0,
                              slot=e.get("lineupSlotId"), status="ROSTER")
            if row:
                rows.append(row)
        rosters[tid] = rows

    fas = []
    for e in (free_agents or {}).get("players", []) or []:
        player = e.get("player", e) or {}
        row = _player_row(player, year, week, idp=cfg.idp_starters > 0,
                          status=(e.get("status") or "FREEAGENT").upper())
        if row:
            fas.append(row)

    schedule = []
    for m in league.get("schedule", []) or []:
        home = (m.get("home") or {}).get("teamId")
        away = (m.get("away") or {}).get("teamId")
        if home is None:
            continue
        schedule.append({
            "period": int(m.get("matchupPeriodId", 0) or 0),
            "home": int(home), "away": int(away) if away is not None else None,
            "home_pts": float((m.get("home") or {}).get("totalPoints", 0) or 0),
            "away_pts": float((m.get("away") or {}).get("totalPoints", 0) or 0),
            "winner": m.get("winner", "UNDECIDED"),
            # per-scoring-week points, so multi-week matchups can bank weeks already played
            "home_pbs": {int(k): float(v) for k, v in
                         (((m.get("home") or {}).get("pointsByScoringPeriod")) or {}).items()},
            "away_pbs": {int(k): float(v) for k, v in
                         (((m.get("away") or {}).get("pointsByScoringPeriod")) or {}).items()},
            "playoff": (m.get("playoffTierType") or "NONE") != "NONE",
            "tier": m.get("playoffTierType") or "NONE",   # WINNERS_BRACKET, *_CONSOLATION_LADDER
        })

    mp_raw = sched_set.get("matchupPeriods", {}) or {}
    matchup_periods = {int(k): [int(x) for x in v] for k, v in mp_raw.items()}
    final_week = int(status.get("finalScoringPeriod") or (max(
        (w for ws in matchup_periods.values() for w in ws), default=17)))

    snap = Snapshot(
        config=cfg, year=int(year), week=week,
        matchup_period=int(status.get("currentMatchupPeriod") or week),
        final_week=final_week,
        reg_season_periods=int(sched_set.get("matchupPeriodCount") or 14),
        matchup_periods=matchup_periods,
        playoff_teams=int(sched_set.get("playoffTeamCount") or 4),
        seeding_rule=str(sched_set.get("playoffSeedingRule") or "TOTAL_POINTS_SCORED"),
        faab=bool(acq.get("isUsingAcquisitionBudget")),
        budget=int(acq.get("acquisitionBudget") or 0),
        lineup_slots=lineup_slots,
        teams=teams, rosters=rosters, free_agents=fas, schedule=schedule,
        transactions=_parse_transactions(transactions),
        games=_parse_games(pro_sched or {}),
        pro_opp=_parse_opponents(pro_sched or {}),
        my_team_id=my_team_id,
    )
    snap.scoring_items = {int(i["statId"]): float(i.get("points", 0) or 0)
                          for i in (settings.get("scoringSettings", {}) or {}).get("scoringItems", []) or []
                          if "statId" in i}
    now_ms = now_ms if now_ms is not None else time.time() * 1000
    for r in snap.all_rows():
        _game_state(r, snap, now_ms)
        snap.names[r["player_id"]] = r["name"]
    snap.keepers = int(getattr(cfg, "keeper_future", cfg.keeper_rounds) or 0)
    snap.waiver_reset = bool(acq.get("waiverOrderReset"))
    snap.ir_slots = int(slot_counts.get("21", 0) or 0)
    snap.nfl_situations = nfl_situations or {}
    trade = settings.get("tradeSettings", {}) or {}
    snap.rules = {
        "reseed": bool(sched_set.get("playoffReseed")),
        "divisions": len(sched_set.get("divisions") or []) or 1,
        "consolation": not sched_set.get("consolationLadderDisabled", False),
        "acq_limit": int(acq.get("acquisitionLimit", -1) if acq.get("acquisitionLimit") is not None else -1),
        "matchup_acq_limit": int(acq.get("matchupAcquisitionLimit", -1)
                                 if acq.get("matchupAcquisitionLimit") is not None else -1),
        "trade_deadline_ms": trade.get("deadlineDate"),
    }
    apply_model(snap, sources, raw_sources or {})
    return snap


# Free agents per started slot type, on top of the most-owned pool: a
# most-owned list across every position thins out unevenly (an IDP league's
# fills with defenders), so each started position also gets its own list.
# 100 deep: on the real snapshots the best streamers sit as low as 53rd (RB)
# and 85th (WR) by ownership among free agents at their position.
FA_SLOT_LIMIT = 100
_FA_POS_SLOT = {pos: sid for sid, pos in ESPN_DEDICATED_SLOT.items()}


def _fa_slot_ids(league: dict) -> List[int]:
    """ESPN slot ids to query free agents for: every started dedicated or IDP
    slot, plus the dedicated slot of each position a started flex accepts."""
    counts = ((league.get("settings", {}) or {}).get("rosterSettings", {}) or {}).get(
        "lineupSlotCounts", {}) or {}
    started = {int(k) for k, v in counts.items() if int(v or 0) > 0}
    out = {sid for sid in started if sid in ESPN_DEDICATED_SLOT or sid in ESPN_IDP_SLOTS}
    for sid in started & set(ESPN_FLEX_ELIGIBILITY):
        out |= {_FA_POS_SLOT[p] for p in ESPN_FLEX_ELIGIBILITY[sid] if p in _FA_POS_SLOT}
    return sorted(out)


def _free_agent_pool(client, league: dict, week: int, fa_limit: int, slot_limit: int,
                     pool: Optional[ThreadPoolExecutor] = None) -> dict:
    """The most-owned free agents (`fa_limit`) plus the most-owned
    `slot_limit` per started slot type, deduped by player id. A per-slot call
    that fails just leaves that slot to the most-owned pool. The calls run
    concurrently when an executor is given."""
    def fetch(sid):
        try:
            return client.raw_free_agents(week, limit=slot_limit, slot_ids=[sid])
        except Exception:  # noqa: BLE001
            return None
    slots = _fa_slot_ids(league)
    if pool is not None:
        main_f = pool.submit(client.raw_free_agents, week, limit=fa_limit)
        extras = list(pool.map(fetch, slots))
        main = main_f.result()
    else:
        main = client.raw_free_agents(week, limit=fa_limit)
        extras = [fetch(sid) for sid in slots]
    players = list((main or {}).get("players", []) or [])
    seen = {(e.get("player", e) or {}).get("id", e.get("id")) for e in players}
    for extra in extras:
        for e in (extra or {}).get("players", []) or []:
            pid = (e.get("player", e) or {}).get("id", e.get("id"))
            if pid is not None and pid not in seen:
                seen.add(pid)
                players.append(e)
    return {**(main or {}), "players": players}


# The NFL schedule is the same for every league: fetch it once every few hours.
_PRO_SCHED_CACHE: Dict[int, Tuple[float, dict]] = {}
_PRO_SCHED_TTL = 6 * 3600


def _pro_schedule(client) -> dict:
    hit = _PRO_SCHED_CACHE.get(client.year)
    if hit and time.time() - hit[0] < _PRO_SCHED_TTL:
        return hit[1]
    try:
        data = client.raw_pro_schedule()
    except Exception:  # noqa: BLE001 -- byes then come from "no game" stats
        return hit[1] if hit else {}
    _PRO_SCHED_CACHE[client.year] = (time.time(), data)
    return data


def build_snapshot(client, fa_limit: int = 300, sources: Iterable[str] = SOURCES,
                   fa_slot_limit: int = FA_SLOT_LIMIT) -> Snapshot:
    """Fetch everything the in-season tools need from ESPN. Free agents: the
    `fa_limit` most-owned across all positions, plus the `fa_slot_limit`
    most-owned per started slot type (see _free_agent_pool). A single
    most-owned list has to run very deep to cover every position: at 200, an
    IDP superflex league's pool stopped at 5% owned with 127 IDPs and 3 QBs,
    missing that week's fill-in starting QBs (replacement level and pickups
    never saw them). After the league call, everything else is fetched
    concurrently."""
    league = client.raw_league()
    week = int(league.get("scoringPeriodId") or 1)
    ids = [e.get("playerId") for t in league.get("teams", [])
           for e in (t.get("roster", {}) or {}).get("entries", []) or []]
    final = int((league.get("status") or {}).get("finalScoringPeriod") or 17)

    def safe(fn, *args, default=None):
        try:
            return fn(*args)
        except Exception:  # noqa: BLE001 -- each piece degrades on its own
            return default

    with ThreadPoolExecutor(max_workers=8) as pool:
        cards_f = pool.submit(safe, client.raw_players_by_id, ids, week, default={})
        pro_f = pool.submit(_pro_schedule, client)
        txn_fs = [pool.submit(safe, client.raw_transactions, per)
                  for per in sorted({week, max(week - 1, 1)})]
        src_f = pool.submit(fetch_all, client.year, range(week, final + 1), sources)
        nfl_f = pool.submit(safe, _nfl_situations, client.year, week, final, default={})
        fas = _free_agent_pool(client, league, week, fa_limit, fa_slot_limit, pool)
        cards, pro = cards_f.result(), pro_f.result()
        txns = [t for t in (f.result() for f in txn_fs) if t is not None]
        raw_sources = src_f.result()
        nfl_sits = nfl_f.result()
    my_tid = client.my_team_id(league)
    snap = snapshot_from_raw(league, cards, fas, pro, txns, client.year, my_tid,
                             raw_sources=raw_sources, sources=sources, nfl_situations=nfl_sits)
    snap.pick_order = list((league.get("settings", {}) or {}).get("draftSettings", {}).get("pickOrder", []) or [])
    return snap


def _nfl_situations(season: int, week: int, final: int) -> dict:
    """Each NFL team's simulated playoff situation for the weeks after this
    one (nfl_rest; public nflverse schedule/results). {} when unavailable."""
    from . import nfl_rest
    games = nfl_rest.fetch_games(season)
    last = min(int(final), 18)
    if games is None or week >= last:
        return {}
    return nfl_rest.team_situations(games, season, week, range(week + 1, last + 1))


# Late-season rest applies to each NFL team's established starters (what
# nfl_rest's factors were fitted on); a backup on a resting team usually
# plays more, so he's left alone rather than discounted.
REST_DEPTH = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "IDP": 6}


def _apply_rest(rows: List[dict], snap: Snapshot, weeks: List[int]) -> None:
    """Scale starters' points in weeks after this one by nfl_rest's expected
    production factor: teams that have locked their playoff seed (or clinched
    with no bye to chase) rest starters in their final regular-season game.
    This week is left alone -- ESPN's projection and the injury report already
    carry announced rest. r["rest"] = {week: factor} where it bites."""
    from . import nfl_rest
    sits = getattr(snap, "nfl_situations", None) or {}
    by_team: Dict[Tuple[str, str], List[dict]] = {}
    for r in rows:
        r["rest"] = {}
        by_team.setdefault((r["pro_team"], r["pos"]), []).append(r)
    if not sits:
        return
    later = [w for w in weeks if w > snap.week]
    for (team, pos), grp in by_team.items():
        depth = REST_DEPTH.get(pos)
        grp = sorted(grp, key=lambda r: r.get("rate", 0.0), reverse=True)
        for r in grp[:depth] if depth else grp:
            for w in later:
                f = nfl_rest.production_factor(team, w, pos, sits)
                if f < 0.995 and w in r["mu"]:
                    r["mu"][w] *= f
                    r["rest"][w] = round(f, 2)


# --------------------------------------------------------------------------
# The projection model
# --------------------------------------------------------------------------
def _game_state(row: dict, snap: Snapshot, now_ms: float) -> None:
    kickoff = snap.games.get(row["pro_team"], {}).get(snap.week)
    row["locked"] = bool(kickoff and kickoff <= now_ms)
    row["game_over"] = bool(kickoff and kickoff + _GAME_LENGTH_MS <= now_ms)
    row["elapsed"] = (min(max((now_ms - kickoff) / _GAME_LENGTH_MS, 0.0), 1.0)
                      if row["locked"] else 0.0)


def _in_progress(row: dict, snap: Snapshot, week: int) -> bool:
    return week == snap.week and bool(row.get("locked")) and not row.get("game_over")


def live_fraction(row: dict, snap: Snapshot) -> float:
    """Share of his game still to play (1 before kickoff, 0 when it's over)."""
    if not row.get("locked"):
        return 1.0
    if row.get("game_over"):
        return 0.0
    return 1.0 - float(row.get("elapsed", 0.0))


def _mean(vals) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _sleeper_scale(rows: List[dict], snap: Snapshot) -> Dict[object, float]:
    """Per-position factor mapping Sleeper's points onto ESPN's league-scored
    points (catches scoring rules we couldn't map stat-by-stat): the median
    of each player's own ESPN/Sleeper ratio this week (sources.
    calibration_scale). Without Sleeper numbers for this week (a failed
    fetch), the nearest week that has them stands in for everyone (against
    ESPN's numbers for this week -- the per-player median absorbs the
    matchup noise; measured on SNU, scales move <= 0.07). IDPs also get one per
    sub-position, ("IDP", "LB") etc., when it has enough pairs."""
    have = {w for r in rows for w in r["src"]["sleeper"]}
    ref = snap.week if snap.week in have else min(have, key=lambda w: (abs(w - snap.week), -w),
                                                  default=snap.week)

    def ratio(sub: List[dict]) -> Optional[float]:
        return calibration_scale((r.get("week_proj"), r["src"]["sleeper"].get(ref)) for r in sub)

    out: Dict[object, float] = {}
    for pos in {r["pos"] for r in rows}:
        prs = [r for r in rows if r["pos"] == pos]
        k = ratio(prs)
        # kickers: Sleeper's raw line is the most accurate K source (backtest
        # MAE 4.00 vs ESPN 4.22) and scaling it onto ESPN copied ESPN's 7%
        # over-projection (bias -0.70 -> -0.06 unscaled). The map is complete.
        out[pos] = 1.0 if k is None or pos == "K" else k
        if pos == "IDP":
            for g in {r.get("subpos") for r in prs} - {None}:
                kg = ratio([r for r in prs if r.get("subpos") == g])
                out[(pos, g)] = out[pos] if kg is None else kg
    return out


_INJURY_CURVE_STATUSES = ("QUESTIONABLE", "DOUBTFUL", "OUT", "INJURY_RESERVE")


def _injury_curve(row: dict, week: int, snap: Snapshot) -> Optional[float]:
    """P(back by `week`) from the injury-type return curve (injuries.py), or
    None when it doesn't apply. Indexed by his team's games, so byes don't
    count as games missed."""
    curve = row.get("inj_curve")
    if not curve or not snap.has_game(row["pro_team"], week):
        return None
    j = sum(1 for w in range(snap.week, week) if snap.has_game(row["pro_team"], w))
    return curve[j] if j < len(curve) else curve[-1]


def _play_prob(row: dict, week: int, snap: Snapshot) -> float:
    if not snap.has_game(row["pro_team"], week):
        return 0.0
    inj = row.get("injury", "ACTIVE")
    back = _injury_curve(row, week, snap)
    if week == snap.week:
        if inj == "QUESTIONABLE":
            # position base rate, scaled by how this injury type compares
            p = PLAY_PROB_Q.get(row["pos"], _PLAY_PROB_Q_DEFAULT)
            if back is not None:
                p *= back / (1.0 - injuries.Q_SURV["pooled"][0])
            return min(max(p, 0.02), 0.98)
        if inj in PLAY_PROB_WEEK:
            return PLAY_PROB_WEEK[inj]
        return 1.0
    if back is None and week < snap.week + _OUT_WEEKS.get(inj, 0):
        return 0.0
    m, tau = MISS_HAZARD.get(row["pos"], (0.15, 2.0))
    healthy = 1.0 - m * (1.0 - math.exp(-(week - snap.week) / tau))
    return healthy * (back if back is not None else 1.0)


def games_missed_run(row: dict, snap: Snapshot) -> int:
    """Consecutive team games he has missed going into this week (byes skipped)."""
    played = set(row.get("weekly", {}))
    n = 0
    for w in range(snap.week - 1, 0, -1):
        if not snap.has_game(row["pro_team"], w):
            continue
        if w in played:
            break
        n += 1
    return n


def _set_injury_curve(row: dict, snap: Snapshot) -> None:
    """Attach the injury-type return curve (P(back by each of his next games))
    for a Questionable / Doubtful / Out / IR player; healthy players get none."""
    row.pop("inj_curve", None)
    status = row.get("injury", "ACTIVE")
    if status not in _INJURY_CURVE_STATUSES:
        return
    row["inj_group"] = injuries.injury_group(row.get("injury_part"))
    row["games_missed"] = games_missed_run(row, snap) if status != "QUESTIONABLE" else 0
    n = len(snap.remaining_weeks) + 1
    row["inj_curve"] = injuries.play_curve(status, row["inj_group"], row["games_missed"], n)


def expected_return_week(row: dict, snap: Snapshot, threshold: float = 0.5) -> Optional[int]:
    """First week he's more likely than not back (None if he isn't hurt, or
    isn't expected back this season)."""
    if not row.get("inj_curve"):
        return None
    for w in snap.remaining_weeks:
        b = _injury_curve(row, w, snap)
        if b is not None and b >= threshold:
            return w
    return None


_STATUS_SHORT = {"QUESTIONABLE": "Q", "DOUBTFUL": "D", "OUT": "Out", "INJURY_RESERVE": "IR",
                 "SUSPENSION": "Susp"}


def injury_label(row: dict, snap: Snapshot) -> str:
    """'Q · Hamstring', 'Out · Groin · back ~wk 13', 'IR · Knee · likely out for
    the season' -- '' for a healthy player."""
    status = row.get("injury", "ACTIVE")
    if status == "ACTIVE":
        return ""
    bits = [_STATUS_SHORT.get(status, status.title().replace("_", " "))]
    if row.get("injury_part"):
        bits.append(str(row["injury_part"]))
    if status in ("OUT", "DOUBTFUL", "INJURY_RESERVE"):
        ret = expected_return_week(row, snap)
        if row.get("avail", 1.0) <= 0 or ret is None:
            bits.append("likely out for the season")
        elif ret > snap.week:
            bits.append(f"back ~wk {ret}")
    return " · ".join(bits)


def _known_avail(row: dict, week: int, snap: Snapshot) -> float:
    """P(plays) from what is known today -- byes, his current absence, this
    week's designation -- without the hazard for later weeks."""
    if week <= snap.week:
        return _play_prob(row, week, snap)
    if not snap.has_game(row["pro_team"], week):
        return 0.0
    back = _injury_curve(row, week, snap)
    if back is not None:
        return back
    return 0.0 if week < snap.week + _OUT_WEEKS.get(row.get("injury", "ACTIVE"), 0) else 1.0


def _last_nfl_week(snap: Snapshot) -> int:
    return max((w for g in snap.games.values() for w in g), default=18)


def _stream_value(row: dict, week: int, snap: Snapshot) -> float:
    """What a free agent is worth as a stream in `week` (replacement level)."""
    if week == snap.week:
        return 0.0 if row.get("locked") else row["play"][week] * row["mu"][week]
    if (row.get("injury", "ACTIVE") in _OUT_WEEKS or row.get("inj_curve")
            or row.get("avail", 1.0) < 1.0):
        return row["play"][week] * row["mu"][week]
    return _known_avail(row, week, snap) * row["mu"][week]


def starter_counts(rows: List[dict], cfg: LeagueConfig, key: str = "rate") -> Dict[str, int]:
    """League-wide starters per position: fill every team's lineup best-first,
    dedicated slots then flex slots seated exactly (so a superflex league
    counts ~2 QBs per team, not a fixed share; see
    valuation.league_starter_counts)."""
    ranked = sorted(rows, key=lambda r: -float(r.get(key) or 0.0))
    return league_starter_counts([r["pos"] for r in ranked], cfg)


def _starter_demand(snap: Snapshot, pos: str) -> int:
    n = getattr(snap, "starter_n", {}).get(pos)
    if n:
        return n
    cfg = snap.config
    share = sum(c / max(len(e), 1) for c, e in cfg.flex_slots if pos in e)
    return max(1, int(round(cfg.team_count * (cfg.starters.get(pos, 0) + share))))


def _fp_points(rows: List[dict], key: str, value_fn, anchor_fn, extra_fn=None) -> Dict[str, float]:
    """FantasyPros ranks -> points, matched onto the enabled sources' values;
    positions where those have no numbers use `anchor_fn`'s instead.
    `extra_fn` = points the ranks don't price (see sources.rank_to_points)."""
    out = rank_to_points(rows, key, value_fn, extra_fn)
    have = {r["pos"] for r in rows if r["player_id"] in out}
    rest = [r for r in rows if r["pos"] not in have]
    if rest:
        out.update(rank_to_points(rest, key, anchor_fn, extra_fn))
    return out


def apply_model(snap: Snapshot, sources: Optional[Iterable[str]] = None,
                raw_sources: Optional[dict] = None) -> None:
    """(Re)compute every player's projection from the enabled sources. Cheap to
    call again when the user toggles sources (raw numbers stay on the rows)."""
    if sources is not None:
        snap.sources = tuple(s for s in SOURCES if s in set(sources)) or ("espn",)
    rows = snap.all_rows()
    if raw_sources is not None:
        snap.source_coverage = attach(rows, raw_sources, snap.scoring_items, snap.config.ppr)
        snap.source_errors = dict(raw_sources.get("errors", {}))
    for r in rows:
        r.setdefault("src", {"sleeper": {}, "sleeper_ret": {}, "fp_week": None, "fp_ros": None,
                             "fp_dyn": None})
        if "subpos" not in r:                    # snapshots saved before it existed
            r["subpos"] = idp_group(r)
    use = set(snap.sources)
    wk, weeks = snap.week, snap.remaining_weeks
    scale = _sleeper_scale(rows, snap)

    dst_mean = {}                                # weekly mean of Sleeper D/ST projections
    for w in weeks:
        vals = [r["src"]["sleeper"][w] for r in rows if r["pos"] == "DST" and w in r["src"]["sleeper"]]
        if vals:
            dst_mean[w] = sum(vals) / len(vals)
    espn_dst = [r["week_proj"] for r in rows if r["pos"] == "DST" and (r.get("week_proj") or 0) > 0]
    espn_dst_mean = sum(espn_dst) / len(espn_dst) if espn_dst else None

    last_wk = _last_nfl_week(snap)

    # `anchor=True` reads a source even when it's switched off: FantasyPros
    # ranks need some points scale to be matched onto (see step 1).
    def sl(r, w, anchor=False):
        v = r["src"]["sleeper"].get(w)
        if v is None or ("sleeper" not in use and not anchor):
            return None
        if r["pos"] == "DST" and w in dst_mean:
            v = dst_mean[w] + SLEEPER_DST_SPREAD * (v - dst_mean[w])
        return v * scale.get((r["pos"], r.get("subpos")), scale.get(r["pos"], 1.0))

    def espn_wk(r, anchor=False):                # ESPN this week, D/ST widened
        v = r.get("week_proj")
        if "espn" not in use and not anchor:
            return None
        if v and r["pos"] == "DST" and espn_dst_mean is not None:
            v = espn_dst_mean + ESPN_DST_SPREAD * (v - espn_dst_mean)
        return v

    def espn_ros(r, anchor=False):
        if "espn" not in use and not anchor:
            return None
        tot = r.get("season_proj")
        if tot and tot > 0:
            # In season ESPN's season split is a REST-of-season total: this
            # week (even once his game is over) through NFL week 18. Per game =
            # total / games he'll play. ESPN's own count also drops games it
            # expects him to miss or sit; take those only as far as our
            # availability zeroes them too, so a backup's total is preserved
            # and an injured player's absence isn't counted twice.
            n = sum(_known_avail(r, w, snap) for w in range(wk, last_wk + 1))
            gp = r.get("season_proj_games")
            if gp and r["pos"] != "DST":                 # D/ST counts are always 17
                n_team = sum(1 for w in range(wk, last_wk + 1) if snap.has_game(r["pro_team"], w))
                n = max(n, min(gp, n_team)) if n_team else gp
            if n > 0:
                return tot / n
        return r["week_proj"] if r.get("week_proj") else None

    def sleeper_ros(r, anchor=False):
        vals = [(sl(r, w, anchor), r["src"]["sleeper"].get(w)) for w in weeks
                if w > wk and snap.has_game(r["pro_team"], w)]
        vals = [(v, raw) for v, raw in vals if v is not None]
        if len(vals) < 2:
            return None
        # RotoWire stub weeks (a placeholder or partial line far below his
        # norm) would drag the rate -- and the shape normaliser, which reads
        # this -- down for every week: leave out weeks under 0.4x his median.
        # A real dip keeps its own week's (floored) shape. Judged on the raw
        # line: D/ST's widened spread would flag a real bad matchup.
        med = statistics.median(raw for _, raw in vals)
        keep = [v for v, raw in vals if raw >= STUB_WEEK_FRAC * med] if med > 0 else []
        keep = keep or [v for v, _ in vals]
        return sum(keep) / len(keep)

    def ret_pts(r, w):    # Sleeper's kick/punt-return part, on sl()'s scale
        v = r["src"].get("sleeper_ret", {}).get(w)
        if not v or "sleeper" not in use:
            return 0.0
        return v * scale.get((r["pos"], r.get("subpos")), scale.get(r["pos"], 1.0))

    def ret_ros(r):
        vals = [ret_pts(r, w) for w in weeks
                if w > wk and snap.has_game(r["pro_team"], w) and w in r["src"]["sleeper"]]
        return sum(vals) / len(vals) if vals else 0.0

    # 1) per-source numbers for this week and for the rest of the season
    for r in rows:
        r["est"] = {"ESPN": espn_wk(r),
                    "Sleeper": sl(r, wk)}
        r["est_ros"] = {"ESPN": espn_ros(r), "Sleeper": sleeper_ros(r)}
    if "fantasypros" in use:
        # rank matching only uses the sorted list of values per position, so
        # where no enabled source has numbers (FantasyPros alone, or Sleeper
        # down) ESPN/Sleeper's raw numbers give the scale; the order stays FP's
        # FantasyPros' ranks don't price kick/punt returns: matched without
        # Sleeper's return points, which each returner then gets back
        fpw = _fp_points(rows, "fp_week", lambda r: _mean(r["est"].values()),
                         lambda r: _mean([espn_wk(r, True), sl(r, wk, True)]),
                         lambda r: ret_pts(r, wk))
        fpr = _fp_points(rows, "fp_ros", lambda r: _mean(r["est_ros"].values()),
                         lambda r: _mean([espn_ros(r, True), sleeper_ros(r, True)]), ret_ros)
    else:
        fpw, fpr = {}, {}
    for r in rows:
        r["est"]["FantasyPros"] = fpw.get(r["player_id"])
        r["est_ros"]["FantasyPros"] = fpr.get(r["player_id"])

    # positions an independent weekly source covers (to corroborate ESPN's
    # zeros). Availability is a fact about the player, not a modelling
    # choice, so it reads the raw feeds whatever the source toggles say --
    # ESPN's zero as much as Sleeper's silence (as with ESPN's injury status).
    sl_pos = {r["pos"] for r in rows if r["src"]["sleeper"]}

    # 2) blend (equal weights) + this season's production
    no_info = set()                              # no projection and no games
    for r in rows:
        src_rate = _mean(r["est_ros"].values())
        g, ppg = r.get("games_played", 0), r.get("ppg")
        if src_rate is None:
            rate = ppg or 0.0
        elif g and ppg is not None:
            w = g / (g + PRIOR_GAMES.get(r["pos"], 6))
            rate = (1 - w) * src_rate + w * ppg
        else:
            rate = src_rate
        rate = max(float(rate), 0.0)
        # ESPN projects nothing more and no source says otherwise: a backup, or
        # a season-ending injury. That's availability, not a rate -- `rate`
        # stays his per-game level (next season's keeper value uses it).
        r["avail"] = 1.0
        if src_rate is None and r.get("season_proj") == 0.0:
            hurt = r.get("injury", "ACTIVE") in _OUT_WEEKS
            confirmed = r["pos"] in sl_pos and sleeper_ros(r, True) is None
            r["avail"] = IR_RETURN_PROB if hurt and not confirmed else 0.0
        if src_rate is None and not ppg:
            no_info.add(r["player_id"])
        sl_avg = r["est_ros"]["Sleeper"]
        mu = {}
        for w in weeks:
            if w == wk:
                if r.get("game_over") and r.get("week_actual") is not None:
                    mu[w] = r["week_actual"]
                else:
                    this = _mean(r["est"].values())
                    if this is None and r.get("week_proj") == 0.0:
                        this = 0.0               # ESPN's explicit zero, as for `avail`
                    mu[w] = this if this is not None else rate
                    if r.get("injury") == "QUESTIONABLE":
                        mu[w] *= Q_SCORE_FACTOR          # if he plays, he's often limited
            else:
                shape = 1.0                      # Sleeper's matchup/schedule shape
                v = sl(r, w)
                if v is not None and sl_avg:
                    shape = min(max(v / sl_avg, 0.6), 1.5)
                mu[w] = rate * shape
        r["rate"], r["mu"] = rate, mu

    snap.starter_n = starter_counts([r for r in rows if r["avail"] > 0], snap.config, "rate")

    # 3) regress projections toward the position average of startable players
    #    (calibrated per position; see RELIABILITY_*). Within the startable
    #    pool (top 2N) it's the fitted linear shrink; below it the lift fades
    #    to zero so deep bench / waiver players aren't pulled up. Players with
    #    nothing to regress (no projection, no games) stay at 0, and those
    #    without a role from next week on (avail 0) are left out like a bye.
    def shrink(vals: Dict[str, float], n: int, rel: float) -> Dict[str, float]:
        order = sorted(vals, key=vals.get, reverse=True)
        pool = order[: 2 * n]
        if len(pool) < 3 or rel >= 1.0:
            return vals
        base = sum(vals[p] for p in order[:n]) / min(n, len(order))
        out = {p: base + rel * (vals[p] - base) for p in pool}
        last = pool[-1]
        delta = out[last] - vals[last]
        for p in order[2 * n:]:
            frac = (vals[p] / vals[last]) if vals[last] > 0 else 0.0
            out[p] = vals[p] + delta * max(0.0, min(1.0, frac))
        return out

    for pos in {r["pos"] for r in rows}:
        rel_ros = RELIABILITY_ROS.get(pos, 1.0)
        rel_wk = RELIABILITY_WEEK.get(pos, 1.0)
        prs = [r for r in rows if r["pos"] == pos and r["player_id"] not in no_info]
        n = _starter_demand(snap, pos)
        for w in weeks:
            rel = rel_wk if w == wk else rel_ros
            live = {r["player_id"]: r["mu"][w] for r in prs
                    if snap.has_game(r["pro_team"], w) and not (w == wk and r.get("game_over"))
                    and (w == wk or r["avail"] > 0)}
            new = shrink(live, n, rel)
            for r in prs:
                if r["player_id"] in new:
                    r["mu"][w] = new[r["player_id"]]
        rates = shrink({r["player_id"]: r["rate"] for r in prs}, n, rel_ros)
        for r in prs:
            r["rate"] = rates[r["player_id"]]

    # 4) availability + weekly volatility (position model, scaled to the league)
    snap.pos_mean = {}
    for pos in {r["pos"] for r in rows}:
        vals = [r["mu"][wk] for r in rows if r["pos"] == pos and r["mu"].get(wk, 0) >= 5]
        snap.pos_mean[pos] = (sum(vals) / len(vals)) if len(vals) >= 5 else _POS_MEAN_FALLBACK.get(pos, 8.0)
    for r in rows:
        _set_injury_curve(r, snap)
        r["play"] = {w: _play_prob(r, w, snap) * (r["avail"] if w > wk else 1.0) for w in weeks}
        r["std_week"] = _model_sd(r["pos"], r["rate"], snap)
        # first game back after an absence runs below normal (injuries.FIRST_GAME_BACK)
        factor = injuries.FIRST_GAME_BACK.get(r.get("injury", "ACTIVE"))
        if factor and r.get("inj_curve"):
            games = [w for w in weeks if w > wk and snap.has_game(r["pro_team"], w)]
            back = [_injury_curve(r, w, snap) or 0.0 for w in games]
            first = injuries.first_back_probs(back)
            for w, pb, pf in zip(games, back, first):
                if pb > 0:
                    r["mu"][w] *= 1.0 - (1.0 - factor) * min(pf / pb, 1.0)
    # NFL teams resting starters in their last regular-season game (nfl_rest)
    _apply_rest(rows, snap, weeks)

    # 5) replacement level from the real free-agent pool. A streamer is picked
    #    the week he plays, so a free agent who's healthy now counts in full
    #    whenever his team plays (no injury hazard); one who's hurt keeps his
    #    absence and return risk. This week only players whose games haven't
    #    locked can still be picked up and started. A pool with fewer than k
    #    free agents counts the missing ones as 0 (adding a worse free agent
    #    can then never lower the level).
    snap.replacement = {}
    for pos in {r["pos"] for r in rows}:
        fas = [r for r in snap.free_agents if r["pos"] == pos]
        k = REPLACEMENT_RANK.get(pos, _DEFAULT_REPL_RANK)
        per = {}
        for w in weeks:
            vals = sorted((_stream_value(r, w, snap) for r in fas), reverse=True)
            per[w] = (vals[k - 1] if len(vals) >= k else 0.0) * (1 - STREAM_COST)
        snap.replacement[pos] = per

    # 6) next-season keeper value (keeper leagues only)
    if snap.keepers > 0:
        keeper_value.compute(snap)


def set_keepers(snap: Snapshot, keepers: int, weight: float) -> None:
    """Change the keeper settings and recompute keeper values."""
    snap.keepers, snap.keeper_weight = int(keepers), float(weight)
    snap.keeper_cost = []
    if snap.keepers > 0:
        keeper_value.compute(snap)


def _model_sd(pos: str, mu: float, snap: Snapshot) -> float:
    base = getattr(snap, "pos_mean", {}).get(pos, _POS_MEAN_FALLBACK.get(pos, 8.0))
    return max(SD_ALPHA.get(pos, 0.4) * base + SD_BETA.get(pos, 0.25) * max(mu, 0.0), 1.5)


def replacement(snap: Snapshot, pos: str, week: int) -> float:
    return snap.replacement.get(pos, {}).get(week, 0.0)


def play_prob(row: dict, week: int, snap: Snapshot) -> float:
    """P(he plays). Once his game is underway, a stat line proves he's active."""
    if _in_progress(row, snap, week) and row.get("week_played"):
        return 1.0
    return row.get("play", {}).get(week, 0.0)


def _gone(row: dict, week: int, snap: Snapshot) -> bool:
    """A free agent whose game has locked: nobody can add and start him this
    week, so his points this week count for no one."""
    return week == snap.week and bool(row.get("locked")) and row.get("status", "ROSTER") != "ROSTER"


def week_mean(row: dict, week: int, snap: Snapshot) -> float:
    """Expected points the player himself scores in `week` (0 if he sits).
    During his game: points already scored + the rest of his projection."""
    if _gone(row, week, snap):
        return 0.0
    if week == snap.week and row.get("game_over") and row.get("week_actual") is not None:
        return row["week_actual"]
    mu = row.get("mu", {}).get(week, 0.0)
    if _in_progress(row, snap, week):
        return (row.get("week_actual") or 0.0) + play_prob(row, week, snap) * live_fraction(row, snap) * mu
    return play_prob(row, week, snap) * mu


def slot_value(row: dict, week: int, snap: Snapshot) -> float:
    """Expected points from holding this player in a lineup slot: when he
    doesn't play, the slot is streamed at replacement level (only possible
    before his game locks)."""
    if _gone(row, week, snap):
        return 0.0
    if week == snap.week and row.get("game_over") and row.get("week_actual") is not None:
        return row["week_actual"]
    if _in_progress(row, snap, week):
        return week_mean(row, week, snap)
    p = play_prob(row, week, snap)
    return p * row.get("mu", {}).get(week, 0.0) + (1 - p) * replacement(snap, row["pos"], week)


def week_std(row: dict, week: int, snap: Snapshot) -> float:
    """Spread of the player's own score, including the chance he doesn't play."""
    if (week == snap.week and row.get("game_over")) or _gone(row, week, snap):
        return 0.0
    p = play_prob(row, week, snap)
    mu = row.get("mu", {}).get(week, 0.0)
    if p <= 0 or mu <= 0:
        return 0.0
    frac = live_fraction(row, snap) if week == snap.week else 1.0
    s = _model_sd(row["pos"], mu, snap) * math.sqrt(frac)
    m = mu * frac
    return math.sqrt(p * s * s + p * (1 - p) * m * m)


def ros_points(row: dict, snap: Snapshot) -> float:
    """Raw expected points the player scores over the rest of the season
    (what managers 'see' -- not lineup-aware)."""
    return sum(week_mean(row, w, snap) for w in snap.remaining_weeks)


def ros_surplus(row: dict, snap: Snapshot, weeks: Optional[Iterable[int]] = None) -> float:
    """Expected points over streaming his slot, summed over the weeks (all
    remaining by default): each week slot_value - replacement, i.e. P(plays)
    * (mu - replacement), floored at 0. A week he sits is streamed, so byes
    and injuries cost nothing -- unlike ros_points minus the summed
    replacement, which charges each of them a full replacement week. This
    week's points are left out once his game locks (no move changes who gets
    them)."""
    tot = 0.0
    for w in (snap.remaining_weeks if weeks is None else weeks):
        if w == snap.week and row.get("locked"):
            continue
        tot += max(0.0, slot_value(row, w, snap) - replacement(snap, row["pos"], w))
    return tot


# --------------------------------------------------------------------------
# Roster value over the rest of the season
# --------------------------------------------------------------------------
def _phantom_slots(snap: Snapshot) -> Dict[str, int]:
    """How many lineup slots each position could fill (for replacement fill-ins)."""
    cfg = snap.config
    out = {}
    for pos in snap.replacement:
        n = cfg.starters.get(pos, 0) + sum(c for c, e in cfg.flex_slots if pos in e)
        if n:
            out[pos] = n
    return out


def _lineup_fn(cfg: LeagueConfig, starters: Dict[str, int], flex_slots):
    """valuation.optimal_lineup_value over (pos, value) pairs for these slot
    counts: the same greedy fill in the same summation order (so the result is
    bit-identical), minus the per-player dicts. Flex slots that overlap
    without nesting go to optimal_lineup_value itself."""
    flex = [(c, e) for c, e in sorted(flex_slots, key=lambda f: len(f[1])) if c > 0]
    if any(not set(a[1]) <= set(b[1]) for a, b in zip(flex, flex[1:])):
        sub = copy.copy(cfg)
        sub.starters, sub.flex_slots = dict(starters), list(flex_slots)
        return lambda pairs: optimal_lineup_value([{"pos": p, "proj": v} for p, v in pairs], sub)
    dedicated = list(starters.items())

    def value(pairs: List[Tuple[str, float]]) -> float:
        by_pos: Dict[str, List[float]] = {}
        for pos, v in pairs:
            by_pos.setdefault(pos, []).append(v)
        for vals in by_pos.values():
            vals.sort(reverse=True)
        total, used = 0.0, {}
        for pos, count in dedicated:
            take = by_pos.get(pos, [])[:count]
            total += sum(take)
            used[pos] = len(take)
        left = sorted(((v, pos) for pos, vals in by_pos.items() for v in vals[used.get(pos, 0):]),
                      reverse=True)
        for count, elig in flex:            # most restrictive first
            taken, rest = 0, []
            for v, pos in left:
                if taken < count and pos in elig:
                    total += v
                    taken += 1
                else:
                    rest.append((v, pos))
            left = rest
        return total

    value.slots = (dedicated, flex)             # for _absence_losses
    return value


def _starting_slot(row: dict) -> bool:
    return row.get("slot") is not None and int(row["slot"]) not in BENCH_SLOTS


def _owner(rows: List[dict], snap: Snapshot) -> Optional[int]:
    """The team most of `rows` comes from (None without a majority)."""
    team_of = {r["player_id"]: t for t, lst in snap.rosters.items() for r in lst}
    cnt: Dict[int, int] = {}
    for r in rows:
        t = team_of.get(r["player_id"])
        if t is not None:
            cnt[t] = cnt.get(t, 0) + 1
    t = max(cnt, key=cnt.get, default=None)
    return t if t is not None and 2 * cnt[t] > len(rows) else None


def _locked_this_week(rows: List[dict], snap: Snapshot, team: Optional[int]):
    """(points the locked starters bank, lineup fn for the slots left, the
    rows that can still be moved) for the current week."""
    cfg = snap.config
    team = team if team is not None else _owner(rows, snap)
    src = snap.rosters.get(int(team), []) if team is not None else rows
    pinned = [r for r in src if r.get("locked") and _starting_slot(r)]
    free = [r for r in rows if not r.get("locked")]
    if not pinned and len(free) == len(rows):
        return 0.0, None, rows
    starters = dict(cfg.starters)
    flex = [[c, e] for c, e in cfg.flex_slots]
    banked = 0.0
    for r in pinned:
        sid, took = int(r["slot"]), False
        if sid in ESPN_DEDICATED_SLOT or sid in ESPN_IDP_SLOTS:
            pos = "IDP" if sid in ESPN_IDP_SLOTS else ESPN_DEDICATED_SLOT[sid]
            if starters.get(pos, 0) > 0:
                starters[pos] -= 1
                took = True
        elif sid in ESPN_FLEX_ELIGIBILITY:
            for f in flex:
                if f[0] > 0 and set(f[1]) == ESPN_FLEX_ELIGIBILITY[sid]:
                    f[0] -= 1
                    took = True
                    break
        if took:                             # (a slot the config doesn't model counts 0)
            banked += week_mean(r, snap.week, snap)
    return banked, _lineup_fn(cfg, starters, [(c, e) for c, e in flex]), free


def _absence_losses(pairs: List[Tuple[str, float]], slots) -> Tuple[float, Dict[int, float]]:
    """_lineup_fn's greedy fill (nested flex slots) over (pos, value) pairs:
    (total, {index of each starter: V(all) - V(all without him)}).
    A player is worth the same in any slot he can fill, so the lineups form
    a transversal matroid: without starter i the best lineup is the old one
    minus i plus the best leftover player who can enter -- one eligible for
    i's slot group, or for any group reachable from it by sliding starters
    over (a flex RB moving into the RB slot frees the flex). That's exact,
    so no lineup is re-solved per starter."""
    dedicated, flex = slots
    order = sorted(((v, pos, i) for i, (pos, v) in enumerate(pairs)), reverse=True)
    need = dict(dedicated)
    total, group_of, left = 0.0, {}, []
    for v, pos, i in order:
        if need.get(pos, 0) > 0:
            need[pos] -= 1
            total += v
            group_of[i] = pos                # dedicated group = its position
        else:
            left.append((v, pos, i))
    members: List[set] = []                  # positions started in each flex group
    for j, (count, e) in enumerate(flex):    # most restrictive first
        taken, rest, mem = 0, [], set()
        for v, pos, i in left:
            if taken < count and pos in e:
                total += v
                group_of[i] = j
                mem.add(pos)
                taken += 1
            else:
                rest.append((v, pos, i))
        members.append(mem)
        left = rest

    def best(e) -> float:                    # best leftover who can take a slot of `e`
        return next((v for v, pos, _ in left if pos in e), 0.0)

    # A flex group's leftover pool contains its dedicated positions' pools, so
    # only the flex groups reached matter: from flex j, flex k is reached if a
    # starter in k can slide into j (directly, or through a dedicated slot of
    # a position j accepts -- the same test).
    def closure(start) -> float:
        seen, todo = set(start), list(start)
        while todo:
            j = todo.pop()
            for k, mem in enumerate(members):
                if k not in seen and mem & flex[j][1]:
                    seen.add(k)
                    todo.append(k)
        return max((best(flex[j][1]) for j in seen), default=0.0)

    reach: Dict[object, float] = {}
    for g in set(group_of.values()):
        if isinstance(g, int):
            reach[g] = closure([g])
        else:
            reach[g] = max(best((g,)), closure([j for j, mem in enumerate(members) if g in mem]))
    return total, {i: pairs[i][1] - reach[g] for i, g in group_of.items()}


def _depth_entry(row: dict, week: int, snap: Snapshot) -> Tuple[float, float, bool]:
    """(points he scores if he plays, P(he sits), can he score at all) for the
    availability-aware lineup value. This week's locked players are fixed:
    points banked (plus the rest of an in-progress game's expectation), no
    absence left to model; a locked free agent is worth nothing (_gone), and
    so is a player who can't play (p = 0: bye, OUT, IR) -- the flag says so,
    since P(he sits) is 0 for both fixed and impossible cases."""
    if _gone(row, week, snap):
        return 0.0, 0.0, False
    if week == snap.week and row.get("game_over") and row.get("week_actual") is not None:
        return row["week_actual"], 0.0, True
    if _in_progress(row, snap, week):
        return week_mean(row, week, snap), 0.0, True
    p = play_prob(row, week, snap)
    if p <= 0:
        return 0.0, 0.0, False
    return row.get("mu", {}).get(week, 0.0), 1.0 - p, True


_FILL_CACHE: Dict[int, tuple] = {}


def _fills(snap: Snapshot) -> Dict[int, List[Tuple[str, float]]]:
    """Per week, the replacement fill-ins (pos, level) every lineup gets --
    cached per snapshot until apply_model replaces snap.replacement."""
    hit = _FILL_CACHE.get(id(snap))
    if hit is None or hit[0] is not snap.replacement or hit[1] is not snap.config:
        if len(_FILL_CACHE) > 64:
            _FILL_CACHE.clear()
        hit = _FILL_CACHE[id(snap)] = (snap.replacement, snap.config, {})
    return hit[2]


def roster_week_values(rows: List[dict], snap: Snapshot, weeks: Optional[List[int]] = None,
                       means: Optional[Dict[Tuple[str, int], float]] = None,
                       team: Optional[int] = None, depth: Optional[bool] = None) -> Dict[int, float]:
    """Optimal starting-lineup points for each week, where every slot can also
    be streamed at replacement level.

    Availability (`depth`, on by default when `means` isn't given): lineups
    are set once you know who sits, so a starter's absence is filled by the
    best bench player who can take his slot, or a stream at replacement if
    that's better -- not always the stream. First order in the absences:
    E[V] ~ V(all) - sum_i P(i sits) * (V(all) - V(all without i)), V
    valuing each player at his points if he plays (0 when he can't) next to
    the replacement fill-ins. Only starters' absences change V, and each one's
    V(all without i) comes in closed form (_absence_losses, exact); flex
    slots that overlap without nesting re-solve the lineup per player. With one player per slot and no usable
    backup this is slot_value's p * mu + (1 - p) * replacement. First order
    counts one backup once per absent starter, so two starters out the same
    week can both lean on him (P(both out) is small).
    With depth=False, every player is his slot_value (or `means`, which
    overrides it per (player_id, week) -- e.g. simulated outcomes where who
    plays is already drawn); depth=True with `means` reads them as points
    if he plays, and a player who can't play that week (p = 0 or gone)
    still counts 0 whatever `means` says.

    This week, players whose games have locked can't be moved. With `team`,
    that team's real ESPN starters who are locked count at their own points
    whether or not `rows` still has them (a dropped or traded-away starter's
    points stay banked), their slots leave the optimisation, and every other
    locked player in `rows` -- bench, free agent, incoming trade piece -- adds
    nothing. Without `team` it's the team most of `rows` comes from (or, with
    no such team, the locked starters are read from `rows`' own slots). Banked
    points ignore `means`. Later weeks don't depend on `team`."""
    weeks = weeks if weeks is not None else snap.remaining_weeks
    depth = means is None if depth is None else depth
    cfg = snap.config
    full = _lineup_fn(cfg, cfg.starters, cfg.flex_slots)
    fills = _fills(snap)
    out: Dict[int, float] = {}
    for w in weeks:
        banked, value, pool = 0.0, full, rows
        if w == snap.week:
            banked, value, pool = _locked_this_week(rows, snap, team)
            value = value or full
        fill = fills.get(w)
        if fill is None:
            fill = fills[w] = [(pos, replacement(snap, pos, w))
                               for pos, n in _phantom_slots(snap).items() for _ in range(n)]
        if depth and w != snap.week:         # _depth_entry, inlined (hot in the trade search)
            ent = []
            for r in pool:
                p = r.get("play", {}).get(w, 0.0)
                ent.append((r.get("mu", {}).get(w, 0.0), 1.0 - p, True) if p > 0 else (0.0, 0.0, False))
        elif depth:
            ent = [_depth_entry(r, w, snap) for r in pool]
        if not depth:
            pairs = [(r["pos"], means[(r["player_id"], w)] if means is not None
                      else slot_value(r, w, snap)) for r in pool]
            out[w] = banked + value(pairs + fill)
            continue
        if means is not None:
            # a player who can't play (p = 0, gone) scores nothing whatever `means` says
            ent = [(means[(r["player_id"], w)] if ok else 0.0, q, ok) for r, (_, q, ok) in zip(pool, ent)]
        pairs = [(r["pos"], v) for r, (v, _, _) in zip(pool, ent)] + fill
        slots = getattr(value, "slots", None)
        loss = 0.0
        if slots is not None:
            tot, drop = _absence_losses(pairs, slots)
            for i, d in drop.items():
                if i < len(pool) and ent[i][1] > 0:
                    loss += ent[i][1] * d
        else:
            tot = value(pairs)
            for i in range(len(pool)):
                if ent[i][1] > 0:
                    loss += ent[i][1] * (tot - value(pairs[:i] + pairs[i + 1:]))
        out[w] = banked + tot - loss
    return out


def roster_ros_value(rows: List[dict], snap: Snapshot,
                     team: Optional[int] = None) -> Tuple[float, float]:
    """(total ROS lineup points, this week's lineup points); `team` as in
    roster_week_values."""
    wv = roster_week_values(rows, snap, team=team)
    return sum(wv.values()), wv.get(snap.week, 0.0)


def team_rows(snap: Snapshot, tid: int) -> List[dict]:
    return list(snap.rosters.get(int(tid), []))
