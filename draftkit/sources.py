"""External projection sources, blended with ESPN's.

Why more than one: across 12 seasons, a simple average of projection sources
beat individual sources in 69% of head-to-head comparisons, and equal weights
did as well as historically tuned ones (Fantasy Football Analytics, 2026).
So the model averages every available source with equal weight.

Sources (all free, no login):
  * ESPN            -- this week's + season projection, already in your league's
                       scoring (comes with the league pull).
  * Sleeper         -- RotoWire's weekly projections for every remaining week
                       (api.sleeper.com). Raw stat lines are rescored with YOUR
                       league's ESPN scoring settings.
  * FantasyPros     -- expert consensus rankings (ECR): weekly, rest-of-season
                       ("redraft") and dynasty (used for next-season keeper value),
                       via DynastyProcess's daily open-data scrape.
                       ECR is a ranking, so it's converted to points by rank-
                       matching onto the other sources' points at that position.

Player ids are joined through DynastyProcess's id crosswalk (ESPN <-> Sleeper <->
FantasyPros); D/STs join by team; anything else falls back to name + position.
A FantasyPros rank only joins a row at the position it was ranked at (the page:
an IDP's DL / LB / DB rank only joins at his own sub-position).
Downloads are cached in data/cache/ (gitignored).
"""

from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import requests

CACHE_DIR = os.path.join("data", "cache")
_UA = {"User-Agent": "Mozilla/5.0 (draftkit)"}
_DP = "https://github.com/dynastyprocess/data/raw/master/files/"
_SLEEPER = ("https://api.sleeper.com/projections/nfl/{season}/{week}?season_type=regular"
            "&position%5B%5D=QB&position%5B%5D=RB&position%5B%5D=WR&position%5B%5D=TE"
            "&position%5B%5D=K&position%5B%5D=DEF&order_by=pts_ppr")

SOURCES = ("espn", "sleeper", "fantasypros")
SOURCE_LABELS = {"espn": "ESPN", "sleeper": "Sleeper (RotoWire)", "fantasypros": "FantasyPros consensus"}

# one spelling per NFL team
_TEAM_ALIAS = {"WAS": "WSH", "JAC": "JAX", "LA": "LAR", "STL": "LAR", "SD": "LAC",
               "OAK": "LV", "LVR": "LV", "KCC": "KC", "GBP": "GB", "NEP": "NE",
               "NOS": "NO", "SFO": "SF", "TBB": "TB", "ARZ": "ARI", "BLT": "BAL",
               "CLV": "CLE", "HST": "HOU"}


def norm_team(t) -> str:
    t = str(t or "").upper().strip()
    return _TEAM_ALIAS.get(t, t)


def norm_name(s) -> str:
    s = str(s or "").lower()
    for suf in (" jr.", " jr", " sr.", " sr", " iii", " ii", " iv", " v"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return "".join(c for c in s if c.isalnum())


# --------------------------------------------------------------------------
# Download helpers (with a small on-disk cache)
# --------------------------------------------------------------------------
_HTTP = requests.Session()


def _cached_get(url: str, name: str, max_age_s: float, timeout: int = 30) -> bytes:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_s:
        with open(path, "rb") as fh:
            return fh.read()
    try:
        resp = _HTTP.get(url, headers=_UA, timeout=timeout)
        resp.raise_for_status()
        body = resp.content
    except Exception:
        if os.path.exists(path):                 # stale beats nothing
            with open(path, "rb") as fh:
                return fh.read()
        raise
    with open(path, "wb") as fh:
        fh.write(body)
    return body


def _csv(url: str, name: str, max_age_s: float) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(_cached_get(url, name, max_age_s)), low_memory=False)


# --------------------------------------------------------------------------
# Fetch
# --------------------------------------------------------------------------
def fetch_all(season: int, weeks: Iterable[int], enabled: Iterable[str] = SOURCES) -> dict:
    """Raw data for every enabled external source. Failures are recorded in
    out['errors'] and the model simply runs without that source."""
    enabled = set(enabled)
    out: dict = {"errors": {}, "sleeper": {}, "fp_week": None, "fp_ros": None,
                 "fp_dyn": None, "ids": None}
    try:
        ids = _csv(_DP + "db_playerids.csv", "db_playerids.csv", 3 * 86400)
        out["ids"] = ids
    except Exception as exc:  # noqa: BLE001
        out["errors"]["ids"] = str(exc)

    if "sleeper" in enabled:
        def one(w):
            # per week, so one bad week doesn't throw away the others
            name = f"sleeper_{season}_{w}.json"
            try:
                body = _cached_get(_SLEEPER.format(season=season, week=w), name, 3 * 3600)
            except Exception as exc:  # noqa: BLE001
                return int(w), None, exc
            try:
                return int(w), json.loads(body), None
            except ValueError as exc:            # bad body: don't keep serving it from cache
                try:
                    os.remove(os.path.join(CACHE_DIR, name))
                except OSError:
                    pass
                return int(w), None, exc
        failed = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for w, data, exc in pool.map(one, list(weeks)):
                if exc is None and data is not None:
                    out["sleeper"][w] = data
                else:
                    failed[w] = str(exc)
        if failed:
            key = ("sleeper" if not out["sleeper"] else
                   "sleeper week" + ("s " if len(failed) > 1 else " ") + ", ".join(map(str, sorted(failed))))
            out["errors"][key] = "; ".join(f"week {w}: {e}" for w, e in sorted(failed.items()))

    if "fantasypros" in enabled:
        try:
            out["fp_week"] = _csv(_DP + "fp_latest_weekly.csv", "fp_latest_weekly.csv", 6 * 3600)
        except Exception as exc:  # noqa: BLE001
            out["errors"]["fantasypros_weekly"] = str(exc)
        try:
            ecr = _csv(_DP + "db_fpecr_latest.csv", "db_fpecr_latest.csv", 12 * 3600)
            out["fp_ros"] = ecr[ecr["ecr_type"] == "rp"]          # redraft (= ROS in season)
            out["fp_dyn"] = ecr[ecr["ecr_type"] == "dp"]          # dynasty (keeper value)
        except Exception as exc:  # noqa: BLE001
            out["errors"]["fantasypros_ros"] = str(exc)
    return out


# --------------------------------------------------------------------------
# League scoring for Sleeper stat lines
# --------------------------------------------------------------------------
# ESPN scoring statId -> Sleeper stat key(s). Map every scored stat Sleeper
# projects: the per-position calibration (season._sleeper_scale) only fixes the
# overall level, so a stat that's missing for some players (returns, long FGs)
# skews them against the rest.
_ESPN_TO_SLEEPER = {
    0: ["pass_att"], 1: ["pass_cmp"], 2: ["pass_inc"], 3: ["pass_yd"], 4: ["pass_td"],
    19: ["pass_2pt"], 20: ["pass_int"], 23: ["rush_att"], 24: ["rush_yd"], 25: ["rush_td"],
    26: ["rush_2pt"], 41: ["rec"], 42: ["rec_yd"], 43: ["rec_td"], 44: ["rec_2pt"],
    53: ["rec"], 58: ["rec_tgt"], 62: ["pass_2pt", "rush_2pt", "rec_2pt"],
    64: ["pass_sack"], 68: ["fum"], 72: ["fum_lost"],
    # FG by distance. 74 counts every 50+ make (= 198 + 201); Sleeper only has
    # 50+, so it goes to 198 (50-59): ESPN projects 60+ (201) as zero too.
    # The 50+ ids are only scored on lines with a short-FG breakdown (_LONG_FG).
    74: ["fgm_50p"], 76: ["fgmiss_50p"], 77: ["fgm_40_49"], 79: ["fgmiss_40_49"],
    198: ["fgm_50p"], 200: ["fgmiss_50p"],
    80: ["fgm_0_19", "fgm_20_29", "fgm_30_39"],
    82: ["fgmiss_0_19", "fgmiss_20_29", "fgmiss_30_39"],
    85: ["fgmiss_0_19", "fgmiss_20_29", "fgmiss_30_39", "fgmiss_40_49", "fgmiss_50p"],
    86: ["xpm"], 88: ["xpmiss"],
    # long-TD and big-game bonuses (the bands match ESPN's: bonus_pass_yd_300 is
    # 300-399). RotoWire's projections don't carry these keys today, so they add
    # 0 and the per-position calibration absorbs them.
    15: ["pass_td_40p"], 16: ["pass_td_50p"], 35: ["rush_td_40p"], 36: ["rush_td_50p"],
    45: ["rec_td_40p"], 46: ["rec_td_50p"],
    17: ["bonus_pass_yd_300"], 18: ["bonus_pass_yd_400"], 37: ["bonus_rush_yd_100"],
    38: ["bonus_rush_yd_200"], 56: ["bonus_rec_yd_100"], 57: ["bonus_rec_yd_200"],
}

# Sleeper's season file (consensus_season) has K lines with only 40-49, 50+ and
# XP counts: no FGs under 40, and 50+ is missing or 1 for some starters. Scoring
# 50+ on such a line roughly doubles the kicker spread on the draft board, so
# the 50+ ids are skipped on season lines without the short FGs. Weekly lines
# keep them: a game's actual line can have only a 50+ (backtest: a 19-point
# week rescored as 7 under the old line-agnostic guard).
_SHORT_FG = ("fgm_0_19", "fgm_20_29", "fgm_30_39")
_LONG_FG = (74, 76, 198, 200)

# Kick/punt returns by individual players: ESPN statId -> Sleeper keys, first
# one present wins (RotoWire projections say def_kr_*, Sleeper's stat lines
# kr_*). D/ST lines never get here (score_stats returns their own points), so
# a D/ST rescore would need def_kr_td / def_pr_td / st_td instead.
_KR_YD, _PR_YD = ("def_kr_yd", "kr_yd"), ("pr_yd",)
_RETURN_STATS = {101: ("def_kr_td", "kr_td"), 102: ("pr_td",), 114: _KR_YD, 115: _PR_YD}
_RETURN_BUCKETS = {116: (_KR_YD, 10), 117: (_KR_YD, 25), 118: (_PR_YD, 10), 119: (_PR_YD, 25)}

# "1 point every N yards" scoring: ESPN statId -> (Sleeper yards key, N).
# Points are whole buckets, so the expected count is about yards/N - 0.5. A
# season line (consensus_season) gets that rounding once, not once a game: ESPN
# scores its own season projections the same way (one floor on the season
# total), and those are what Sleeper is calibrated to and averaged with.
_YARD_BUCKETS = {
    5: ("pass_yd", 5), 6: ("pass_yd", 10), 7: ("pass_yd", 20), 8: ("pass_yd", 25),
    9: ("pass_yd", 50), 10: ("pass_yd", 100),
    27: ("rush_yd", 5), 28: ("rush_yd", 10), 29: ("rush_yd", 20), 30: ("rush_yd", 25),
    31: ("rush_yd", 50), 32: ("rush_yd", 100),
    47: ("rec_yd", 5), 48: ("rec_yd", 10), 49: ("rec_yd", 20), 50: ("rec_yd", 25),
    51: ("rec_yd", 50), 52: ("rec_yd", 100),
}


def _first(stats: dict, keys) -> float:
    for k in keys:
        if stats.get(k) is not None:
            return float(stats[k] or 0.0)
    return 0.0


def return_points(stats: dict, scoring_items: Dict[int, float]) -> float:
    """League points from a line's kick/punt-return stats (0 if the league
    doesn't score returns)."""
    total = 0.0
    for sid, pts in (scoring_items or {}).items():
        sid = int(sid)
        if not pts:
            continue
        if sid in _RETURN_BUCKETS:
            keys, per = _RETURN_BUCKETS[sid]
            yds = _first(stats, keys)
            if yds > 0:
                total += max(0.0, yds / per - 0.5) * float(pts)
        elif sid in _RETURN_STATS:
            total += _first(stats, _RETURN_STATS[sid]) * float(pts)
    return total


def score_stats(stats: dict, pos: str, scoring_items: Dict[int, float], ppr: float,
                season_line: bool = False) -> Optional[float]:
    """League-scored points for one Sleeper projection line (`season_line`:
    a full-season line from consensus_season, rather than one week's)."""
    if not stats:
        return None
    key = "pts_ppr" if ppr >= 0.75 else ("pts_half_ppr" if ppr >= 0.25 else "pts_std")
    fallback = stats.get(key, stats.get("pts_std"))
    fallback = None if fallback is None else float(fallback)
    if pos == "DST" or not scoring_items:
        return fallback
    if stats.get("pass_inc") is None and stats.get("pass_att") and stats.get("pass_cmp") is not None:
        # season lines carry attempts + completions but no incompletions (nor
        # sacks, which have no stand-in, so stat 64 is lost there)
        stats = dict(stats, pass_inc=max(float(stats["pass_att"]) - float(stats["pass_cmp"]), 0.0))
    # don't double count: 41 and 53 are both receptions; ESPN uses one of them
    items = dict(scoring_items)
    if 53 in items and 41 in items:
        items.pop(41)
    if season_line and not any(stats.get(k) is not None for k in _SHORT_FG):
        items = {sid: pts for sid, pts in items.items() if int(sid) not in _LONG_FG}
    total, hit = 0.0, False
    for sid, pts in items.items():
        if int(sid) in _YARD_BUCKETS and pts:
            key, per = _YARD_BUCKETS[int(sid)]
            yds = float(stats.get(key) or 0.0)
            if yds > 0:
                hit = True
                total += max(0.0, yds / per - 0.5) * float(pts)
            continue
        keys = _ESPN_TO_SLEEPER.get(int(sid))
        if not keys or not pts:
            continue
        val = sum(float(stats.get(k) or 0.0) for k in keys)
        if val:
            hit = True
        total += val * float(pts)
    base = total if hit else fallback
    # returns are added on top, and alone don't make a line count as a
    # projection (RotoWire keeps return stats on some injured players)
    return None if base is None else base + return_points(stats, items)


# --------------------------------------------------------------------------
# Join sources onto snapshot player rows
# --------------------------------------------------------------------------
def _id_maps(ids: Optional[pd.DataFrame]):
    sl, fp = {}, {}
    if ids is None or ids.empty:
        return sl, fp
    sub = ids.dropna(subset=["espn_id"])
    for _, r in sub.iterrows():
        e = str(int(r["espn_id"]))
        if pd.notna(r.get("sleeper_id")):
            sl[str(r["sleeper_id"]).split(".")[0]] = e
        if pd.notna(r.get("fantasypros_id")):
            fp[str(r["fantasypros_id"]).split(".")[0]] = e
    return sl, fp


def _ages(ids: Optional[pd.DataFrame]) -> Dict[str, float]:
    if ids is None or ids.empty or "age" not in ids:
        return {}
    sub = ids.dropna(subset=["espn_id", "age"])
    return {str(int(e)): float(a) for e, a in zip(sub["espn_id"], sub["age"])}


_SLEEPER_POS = ("QB", "RB", "WR", "TE", "K", "DST")

# FantasyPros position page -> (row position, IDP sub-position). The page, not
# the player's listed position, is what a rank is measured against (the ROS DL
# page ranks players FantasyPros lists as LB), and the DL, LB and DB pages
# aren't comparable with each other.
_FP_PAGE_POS = {"QB": ("QB", None), "RB": ("RB", None), "WR": ("WR", None), "TE": ("TE", None),
                "K": ("K", None), "DST": ("DST", None),
                "DL": ("IDP", "DL"), "LB": ("IDP", "LB"), "DB": ("IDP", "DB")}


def _fp_page_pos(e) -> str:
    """The position page a FantasyPros row was ranked on: the weekly file's
    page_pos, else the page's last word ('/nfl/rankings/ros-ppr-rb.php' -> RB),
    else the listed position."""
    for col in ("page_pos", "fp_page"):
        v = e.get(col)
        if isinstance(v, str) and v:
            return v.rsplit("/", 1)[-1].split(".")[0].rsplit("-", 1)[-1].upper()
    return str(e.get("pos", "")).upper()


def attach(rows: List[dict], raw: dict, scoring_items: Dict[int, float], ppr: float) -> Dict[str, int]:
    """Write each source's numbers onto rows as row['src'] (in place):
        sleeper      {week: league-scored pts}
        sleeper_ret  {week: the kick/punt-return part of those pts} (returners only)
        fp_week      FantasyPros weekly ECR (positional rank, lower = better)
        fp_ros       FantasyPros rest-of-season ECR
        fp_dyn       FantasyPros dynasty ECR
    Returns {source: players matched} for display."""
    by_id = {r["player_id"]: r for r in rows}
    by_name = {(norm_name(r["name"]), r["pos"]): r for r in rows if r["pos"] != "DST"}
    by_dst = {norm_team(r["pro_team"]): r for r in rows if r["pos"] == "DST"}
    for r in rows:
        r["src"] = {"sleeper": {}, "sleeper_ret": {}, "fp_week": None, "fp_ros": None, "fp_dyn": None}
    sl_map, fp_map = _id_maps(raw.get("ids"))
    ages = _ages(raw.get("ids"))
    for r in rows:
        r["age"] = ages.get(r["player_id"])

    def find(pid_espn, name, pos, team, strict_pos=False):
        if pos == "DST":
            return by_dst.get(norm_team(team))
        r = by_id.get(pid_espn) if pid_espn else None
        if r is not None:
            # the id join is authoritative; a rank only means something at the
            # position it was ranked at (a two-way player's WR rank on his IDP row)
            return r if not strict_pos or r["pos"] == pos else None
        return by_name.get((norm_name(name), pos))

    matched = {"sleeper": set(), "fantasypros": set()}
    for week, entries in (raw.get("sleeper") or {}).items():
        for e in entries or []:
            p = e.get("player") or {}
            pos = {"DEF": "DST"}.get(p.get("position"), p.get("position"))
            alt = p.get("fantasy_positions") or []
            via_alt = pos not in _SLEEPER_POS
            if via_alt:                          # e.g. a fullback who plays as an RB
                pos = next((q for q in alt if q in _SLEEPER_POS), None)
                if pos is None:
                    continue
            name = f"{p.get('first_name', '')} {p.get('last_name', '')}"
            r = find(sl_map.get(str(e.get("player_id"))), name, pos, e.get("team") or p.get("team"))
            if r is None or (via_alt and r["pos"] not in alt):
                continue                         # e.g. a two-way player's offense on his IDP row
            if p.get("injury_body_part") or p.get("injury_status"):
                # what's hurt (Sleeper's player record), for injury-type-aware availability
                r["injury_part"] = p.get("injury_body_part")
                r["injury_notes"] = p.get("injury_notes")
            stats = e.get("stats") or {}
            pts = score_stats(stats, pos, scoring_items, ppr, season_line=int(week) == 0)
            if pts is not None:
                r["src"]["sleeper"][int(week)] = pts
                matched["sleeper"].add(r["player_id"])
                ret = return_points(stats, scoring_items) if pos != "DST" else 0.0
                if ret:
                    r["src"]["sleeper_ret"][int(week)] = ret

    def subpos(r):
        if "subpos" in r:
            return r["subpos"]
        from .season import idp_group            # local import: season imports us
        return idp_group(r)

    for key, df, id_col, name_col in (("fp_week", raw.get("fp_week"), "fantasypros_id", "player_name"),
                                      ("fp_ros", raw.get("fp_ros"), "id", "player"),
                                      ("fp_dyn", raw.get("fp_dyn"), "id", "player")):
        if df is None or df.empty:
            continue
        for _, e in df.iterrows():
            pos, sub = _FP_PAGE_POS.get(_fp_page_pos(e), (None, None))
            if pos is None or pd.isna(e.get("ecr")):
                continue
            fid = str(e.get(id_col)).split(".")[0]
            team = e.get("team") if "team" in df else e.get("tm")
            r = find(fp_map.get(fid), e.get(name_col), pos, team, strict_pos=True)
            # an edge rusher can be on both the DL and LB pages: keep the rank
            # from the page of the sub-position his ESPN row is matched in
            if r is not None and (sub is None or subpos(r) == sub):
                r["src"][key] = float(e["ecr"])
                matched["fantasypros"].add(r["player_id"])
    return {k: len(v) for k, v in matched.items()}


# Past the deepest rank that has a value from the other sources, the curve falls
# to 0 over this many (median) rank steps instead of holding its last value.
# Nobody projects those players: Sleeper's ~33 QBs a week are the starters, and
# FantasyPros ranks the backups behind them. Held flat, every such backup got the
# last starter's points (11-16 a week in Sleeper + FantasyPros mode, where all
# sources give 0-3). Scored against the all-sources values of the 64 such
# players in the three test leagues, steps 1/2/3/5 and "zero at twice the last
# rank" give MAE 0.45/0.60/0.70/1.20/5.63 (flat 8.22); 3 is the one without bias.
_TAIL_STEPS = 3


def rank_to_points(rows: List[dict], rank_key: str, value_fn, extra_fn=None) -> Dict[str, float]:
    """Convert a ranking into points (rank matching). Within each position (an
    IDP's sub-position: FantasyPros' DL, LB and DB ranks are separate lists), the
    players that have both a rank and a value from the other sources are paired
    best-to-best: the k-th best rank gets the k-th highest value, tied ranks
    share the mean. That gives a rank -> points curve, and every ranked player
    reads his points off it, so a ranked player the other sources leave out
    (e.g. injured) still gets a number. Ranks deeper than every valued one fall
    to 0 within a few rank steps (_TAIL_STEPS). Keeps the ranking's opinion
    while speaking your league's scoring.

    `extra_fn(r)`: a part of each player's points the ranking doesn't price
    (kick/punt returns for FantasyPros). It's taken out of the values before
    matching, and each ranked player gets his own back."""
    out: Dict[str, float] = {}
    by_pos: Dict[tuple, List[dict]] = {}
    for r in rows:
        by_pos.setdefault((r["pos"], r.get("subpos") if r["pos"] == "IDP" else None), []).append(r)
    for pos, rs in by_pos.items():
        ranked = [r for r in rs if r["src"].get(rank_key) is not None]
        extra = {r["player_id"]: float((extra_fn(r) if extra_fn else 0.0) or 0.0) for r in ranked}
        both = []
        for r in ranked:
            v = value_fn(r)
            if v is not None:
                both.append((float(r["src"][rank_key]), max(float(v) - extra[r["player_id"]], 0.0)))
        # too little overlap to say what a rank is worth here (one stray rank
        # would otherwise get the position's top value)
        if len(both) < max(5, 0.3 * len(ranked)):
            continue
        ranks = np.sort([b[0] for b in both])
        vals = np.sort([b[1] for b in both])[::-1]
        xs, grp = np.unique(ranks, return_inverse=True)
        ys = np.bincount(grp, weights=vals) / np.bincount(grp)
        step = float(np.median(np.diff(xs))) if len(xs) > 1 else 1.0
        xs, ys = np.append(xs, xs[-1] + _TAIL_STEPS * step), np.append(ys, 0.0)
        for r in ranked:
            out[r["player_id"]] = float(np.interp(float(r["src"][rank_key]), xs, ys)) + extra[r["player_id"]]
    return out


# --------------------------------------------------------------------------
# Draft-time consensus (season totals)
# --------------------------------------------------------------------------
_SLEEPER_SEASON = ("https://api.sleeper.com/projections/nfl/{season}?season_type=regular"
                   "&position%5B%5D=QB&position%5B%5D=RB&position%5B%5D=WR&position%5B%5D=TE"
                   "&position%5B%5D=K&position%5B%5D=DEF&order_by=pts_ppr")


def calibration_scale(pairs, top: int = 40) -> Optional[float]:
    """Factor mapping Sleeper's points onto ESPN's league-scored points for one
    position, from (espn, sleeper) pairs: the median of each player's own
    ESPN/Sleeper ratio over the top players by the two sources' sum (so neither
    source alone picks the sample). None with fewer than 5 usable pairs."""
    pairs = [(float(e), float(s)) for e, s in pairs if e and s and e > 0 and s > 0]
    pairs = sorted(pairs, key=lambda p: -(p[0] + p[1]))[:top]
    if len(pairs) < 5:
        return None
    return min(max(float(np.median([e / s for e, s in pairs])), 0.5), 2.5)


def consensus_season(espn_df: pd.DataFrame, season: int, scoring_items: Dict[int, float],
                     ppr: float, enabled: Iterable[str] = SOURCES) -> pd.DataFrame:
    """Season projections averaged across ESPN, Sleeper and FantasyPros (equal
    weights), for the draft board. Input/output: [player_id, name, pos, team,
    proj, adp] with ESPN player ids; adds proj_espn / proj_sleeper / proj_fp."""
    enabled = set(enabled)
    raw = {"errors": {}, "sleeper": {}, "fp_week": None, "fp_ros": None, "ids": None}
    try:
        raw["ids"] = _csv(_DP + "db_playerids.csv", "db_playerids.csv", 3 * 86400)
    except Exception as exc:  # noqa: BLE001
        raw["errors"]["ids"] = str(exc)
    if "sleeper" in enabled:
        try:
            raw["sleeper"][0] = json.loads(_cached_get(_SLEEPER_SEASON.format(season=season),
                                                       f"sleeper_{season}_season.json", 12 * 3600))
        except Exception as exc:  # noqa: BLE001
            raw["errors"]["sleeper"] = str(exc)
    if "fantasypros" in enabled:
        try:
            ecr = _csv(_DP + "db_fpecr_latest.csv", "db_fpecr_latest.csv", 12 * 3600)
            raw["fp_ros"] = ecr[ecr["ecr_type"] == "rp"]
        except Exception as exc:  # noqa: BLE001
            raw["errors"]["fantasypros"] = str(exc)

    rows = [{"player_id": str(r["player_id"]), "name": r["name"], "pos": r["pos"],
             "pro_team": r["team"], "espn": float(r["proj"])} for _, r in espn_df.iterrows()]
    attach(rows, raw, scoring_items, ppr)
    # calibrate Sleeper to ESPN's league scoring per position
    scale = {}
    for pos in {r["pos"] for r in rows}:
        k = calibration_scale((r["espn"], r["src"]["sleeper"].get(0)) for r in rows if r["pos"] == pos)
        if k is not None:
            scale[pos] = k
    for r in rows:
        v = r["src"]["sleeper"].get(0)
        r["sleeper"] = v * scale.get(r["pos"], 1.0) if v is not None else None
    def points_view(r):
        vals = [v for v in ((r["espn"] if "espn" in enabled else None), r["sleeper"]) if v is not None]
        # nothing enabled projects him (FantasyPros alone, or a player Sleeper's
        # season file leaves out): ESPN's number still gives the ranks a points
        # scale -- only the scale, the order stays FantasyPros'
        return sum(vals) / len(vals) if vals else r["espn"]

    def returns(r):                              # FantasyPros' ranks don't price returns
        return r["src"]["sleeper_ret"].get(0, 0.0) * scale.get(r["pos"], 1.0)

    fp = rank_to_points(rows, "fp_ros", points_view, returns)
    out = espn_df.copy()
    out["proj_espn"] = [r["espn"] for r in rows]
    out["proj_sleeper"] = [r["sleeper"] for r in rows]
    out["proj_fp"] = [fp.get(r["player_id"]) for r in rows]
    cols = [c for c, s in (("proj_espn", "espn"), ("proj_sleeper", "sleeper"), ("proj_fp", "fantasypros"))
            if s in enabled]
    out["proj"] = out[cols].mean(axis=1, skipna=True).fillna(out["proj_espn"]).round(1)
    out.attrs["errors"] = raw["errors"]
    return out.sort_values("proj", ascending=False).reset_index(drop=True)
