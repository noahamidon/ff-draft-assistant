"""Fantasy draft assistant -- Streamlit front end.

Run from the repo root:
    streamlit run app.py

Primary live-input path is fast manual entry (one click per pick). Load your
league config (scraped from ESPN or the YAML fallback) and your projections in
the sidebar, set your draft seat, and go.
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from draftkit import profiles
from draftkit.config import LeagueConfig
from draftkit.draft_state import DraftState
from draftkit.projections import load_projections
from draftkit.recommender import build_board, reason_for
from draftkit.simulation import simulate_candidates

load_dotenv()

st.set_page_config(page_title="Draft Assistant", layout="wide", page_icon="🏈")

DATA_DIR = "data"

# --------------------------------------------------------------------------
# Theme -- dark "command center": slate surfaces, teal accent
# --------------------------------------------------------------------------
_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

:root {
    --bg:      #0e1318;
    --panel:   #151c22;
    --panel-2: #1a232b;
    --ink:     #e6edf3;
    --muted:   #8b96a1;
    --faint:   #5d6873;
    --line:    #232b33;
    --line-2:  #2b343d;
    --teal:    #2dd4bf;
    --teal-ink:#5eead4;
    --teal-bg: #12332f;
    --amber:   #f0b429;
    --red:     #f87171;
}

html, body, [class*="css"], .stApp, .block-container {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg);
    color: var(--ink);
}
.block-container { padding-top: 3.6rem; max-width: 1280px; }
/* Streamlit's top header: keep its controls, drop the opaque bar */
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
h1, h2, h3, h4 { font-family: 'Inter', sans-serif; color: var(--ink); font-weight: 600; }
h3 { font-size: 1.15rem; }

/* top bar */
.topbar { display:flex; align-items:baseline; gap:12px; margin-bottom:4px; }
.topbar .title { font-size:1.35rem; font-weight:600; letter-spacing:.3px; }
.topbar .title .accent { color: var(--teal-ink); }
.topbar .sub { font-size:.85rem; color: var(--muted); }

/* sidebar = nav rail */
[data-testid="stSidebar"] { background: #0b1014; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .nav-group {
    font-size:.68rem; letter-spacing:1.5px; text-transform:uppercase;
    color: var(--faint); margin: 14px 4px 4px;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%; justify-content: flex-start; text-align: left;
    background: transparent; border: none; color: #aab4be;
    padding: 6px 10px; font-weight: 500; border-radius: 6px;
}
[data-testid="stSidebar"] .stButton > button:hover { background: var(--panel); color: var(--ink); }
[data-testid="stSidebar"] .stButton > button[kind="primary"] { background: #16262a; color: var(--teal-ink); }

/* league pills (horizontal radio) */
div[data-testid="stRadio"] div[role="radiogroup"] { gap: 6px; flex-wrap: wrap; }
div[data-testid="stRadio"] div[role="radiogroup"] > label {
    border: 1px solid var(--line-2); border-radius: 999px; padding: 2px 12px;
    color: var(--muted); background: transparent; margin: 0;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child { display: none; }
div[data-testid="stRadio"] div[role="radiogroup"] > label {
    display: flex; align-items: center; justify-content: center; text-align: center; min-width: 64px;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:last-child,
div[data-testid="stRadio"] div[role="radiogroup"] > label p { margin: 0 auto; padding-left: 0; text-align: center; width: 100%; }
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--teal-bg); color: var(--teal-ink); border-color: var(--teal-bg);
}

/* buttons */
.stButton > button { border-radius: 6px; border: 1px solid var(--line-2); background: var(--panel); color: var(--ink); }
.stButton > button:hover { border-color: var(--teal); color: var(--teal-ink); }
.stButton > button[kind="primary"] { background: var(--teal); border-color: var(--teal); color: #06201c; }
.stButton > button[kind="primary"]:hover { background: var(--teal-ink); color: #06201c; }

/* metric tiles */
[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
[data-testid="stMetricLabel"] p { font-size: .72rem !important; color: var(--muted); }
[data-testid="stMetricValue"] { font-weight: 600; color: var(--ink); }

/* section labels, cards */
.section-label {
    font-size: .72rem; font-weight: 500; letter-spacing: 1.5px; text-transform: uppercase;
    color: var(--muted); border-bottom: 1px solid var(--line); padding-bottom: 6px; margin: 8px 0 12px;
}
.card { background: var(--panel); border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; }
.card.accent { border-left: 3px solid var(--teal); border-radius: 0 8px 8px 0; }
.card.warn   { border-left: 3px solid var(--amber); border-radius: 0 8px 8px 0; }
.card.bad    { border-left: 3px solid var(--red); border-radius: 0 8px 8px 0; }
.card .k { font-size: .72rem; color: var(--muted); }
.card .v { font-size: .95rem; color: var(--ink); }
.card .s { font-size: .78rem; color: var(--muted); }
.card.accent .s { color: var(--teal-ink); }
.card.warn .s { color: var(--amber); }
.card.bad .s { color: var(--red); }

[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 8px; background: var(--panel); }
#MainMenu, footer { visibility: hidden; }
</style>
"""
st.markdown(_THEME_CSS, unsafe_allow_html=True)


def topbar(subtitle: str = "") -> None:
    st.markdown(
        f'<div class="topbar"><span class="title">War <span class="accent">room</span></span>'
        f'<span class="sub">{subtitle}</span></div>',
        unsafe_allow_html=True,
    )


def section(label: str) -> None:
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Config + projections loading (cached)
# --------------------------------------------------------------------------
def load_config() -> LeagueConfig:
    """Startup fallback config. Real config comes from the Settings tab
    'Connect' action, which pulls your league live and overwrites this.
    """
    yaml_path = os.path.join("config", "league.example.yaml")
    return LeagueConfig.from_yaml(yaml_path)


@st.cache_data(show_spinner=False, max_entries=24)
def load_players(path: str, cfg_key: str, _cfg: LeagueConfig, mtime: float) -> pd.DataFrame:
    return load_projections(path, _cfg)


def cfg_signature(c: LeagueConfig) -> str:
    return f"{c.summary()}|{sorted(c.scoring.items())}|{c.keeper_rounds}"


# --------------------------------------------------------------------------
# Credentials: saved league profiles (config/leagues.local.json, gitignored)
# loaded into the session; .env is the fallback.
# --------------------------------------------------------------------------
CRED_KEYS = {"LEAGUE_ID": "league_id", "SEASON": "season", "SWID": "swid", "ESPN_S2": "espn_s2"}
# session keys that belong to one league and must be cleared when switching
_LEAGUE_KEYS = ("state", "rosters", "keeper_result", "snapshot", "snapshot_error",
                "my_team_id", "pick_order", "team_names", "apply_my_keepers",
                "my_keepers_sel", "trade_partner", "trade_give", "trade_get", "_trade_loaded",
                "trade_load", "trade_target", "offer_load", "_offer_loaded", "idea_load", "_idea_loaded")


def get_cred(key: str, default: str = "") -> str:
    """Credential value: session (Settings tab / saved league) first, then .env."""
    return st.session_state.get(f"cred_{key}") or os.environ.get(key, default)


def reset_league_state() -> None:
    for k in list(st.session_state.keys()):
        if _is_league_key(k):
            del st.session_state[k]


def _is_league_key(k) -> bool:
    return k in _LEAGUE_KEYS or str(k).startswith(("keep_team_", "ss_opp"))


# Leagues loaded this session, so switching back is instant: name -> what
# connect() put in the session, plus that league's in-progress work (draft
# board, keeper picks, ...) parked while you're in another league.
LEAGUE_CACHE_TTL = 15 * 60          # seconds before a cached league is re-pulled


def _league_cache() -> dict:
    return st.session_state.setdefault("_league_cache", {})


def _park_current_league() -> None:
    name = st.session_state.get("active_league")
    entry = _league_cache().get(name)
    if entry is not None:
        entry["parked"] = {k: st.session_state[k] for k in list(st.session_state.keys())
                           if _is_league_key(k) and k not in ("snapshot", "snapshot_error")}


def _load_league(profile: dict) -> dict:
    """Fetch a league from ESPN into a session entry (nothing in the session
    changes until this succeeds)."""
    from draftkit.espn_client import ESPNClient
    from draftkit.season import build_snapshot
    creds = {f"cred_{e}": str(profile.get(k) or "").strip() for e, k in CRED_KEYS.items()}
    creds["cred_SEASON"] = creds["cred_SEASON"] or "2026"
    client = ESPNClient(int(creds["cred_LEAGUE_ID"] or 0), int(creds["cred_SEASON"]),
                        swid=creds["cred_SWID"] or None, espn_s2=creds["cred_ESPN_S2"] or None)
    entry = {"creds": creds, "loaded_at": time.time(), "parked": {}}
    try:
        snap = build_snapshot(client)           # one league call; settings, teams, draft order inside
        entry.update(snapshot=snap, config=snap.config, scoring_items=dict(snap.scoring_items),
                     pick_order=list(snap.pick_order),
                     team_names={tid: t["name"] for tid, t in snap.teams.items()},
                     my_team_id=profile.get("team_id") or snap.my_team_id, snapshot_error=None)
    except PermissionError:
        raise
    except Exception as exc:  # noqa: BLE001 -- settings alone still power the draft tools
        raw = client.raw_settings()
        entry.update(snapshot=None, config=LeagueConfig.from_espn_settings(raw),
                     scoring_items={int(i["statId"]): float(i.get("points", 0) or 0)
                                    for i in raw.get("settings", {}).get("scoringSettings", {})
                                    .get("scoringItems", []) or [] if "statId" in i},
                     pick_order=list(raw.get("settings", {}).get("draftSettings", {}).get("pickOrder", [])),
                     team_names=client.teams(), my_team_id=profile.get("team_id") or client.my_team_id(),
                     snapshot_error=str(exc))
    if entry["snapshot"] is not None and entry["my_team_id"]:
        entry["snapshot"].my_team_id = int(entry["my_team_id"])
    if entry["snapshot"] is None:
        entry["loaded_at"] = 0.0            # degraded: re-pull next time instead of reusing
    return entry


def _activate(name: str, entry: dict) -> None:
    """Swap a loaded league into the session in one step."""
    reset_league_state()
    st.session_state.update(entry["creds"])
    st.session_state.config = entry["config"]
    st.session_state.scoring_items = entry["scoring_items"]
    st.session_state.pick_order = entry["pick_order"]
    st.session_state.team_names = entry["team_names"]
    tid = entry["my_team_id"]
    st.session_state.my_team_id = int(tid) if tid else None
    st.session_state.snapshot = entry["snapshot"]
    if entry.get("snapshot_error"):
        st.session_state.snapshot_error = entry["snapshot_error"]
    for k, v in entry.get("parked", {}).items():       # restore that league's work
        st.session_state[k] = v
    if "state" not in entry.get("parked", {}) and tid and int(tid) in entry["pick_order"]:
        # applied before the seat widget renders on the next run
        st.session_state._pending_my_slot = entry["pick_order"].index(int(tid)) + 1
    st.session_state.connected = True
    st.session_state.active_league = name


def connect(profile: dict, save_as: str = "", force: bool = True) -> None:
    """Switch to a league (raises on failure, leaving the current league as it
    was). A league loaded in the last LEAGUE_CACHE_TTL is reused unless
    `force`. Optionally saves it as a profile."""
    name = save_as or profile.get("name") or f"League {profile.get('league_id')}"
    cache = _league_cache()
    entry = cache.get(name)
    fresh = entry is not None and time.time() - entry["loaded_at"] < LEAGUE_CACHE_TTL
    if force or not fresh:
        new = _load_league(profile)
        if entry is not None and not save_as:
            new["parked"] = entry.get("parked", {})       # keep that league's work on refresh
        entry = new
    _park_current_league()
    cache[name] = entry
    _activate(name, entry)
    if save_as:
        prof = {k: st.session_state[f"cred_{e}"] for e, k in CRED_KEYS.items()}
        prof["team_id"] = st.session_state.my_team_id
        profiles.upsert(save_as, prof)


def switch_league(name: str) -> None:
    """League pill callback: runs before the page draws, so one run, no flash."""
    saved = profiles.load()["leagues"]
    if name not in saved or name == st.session_state.get("active_league"):
        return
    try:
        connect(dict(saved[name], name=name), force=False)
        profiles.set_active(name)
        st.session_state.pop("switch_error", None)
    except Exception as exc:  # noqa: BLE001
        st.session_state.switch_error = f"Couldn't connect to {name}: {exc}"


def refresh_snapshot() -> None:
    """Re-pull the active league from ESPN, keeping your in-progress work."""
    name = st.session_state.get("active_league")
    saved = profiles.load()["leagues"]
    if name not in saved:
        return
    try:
        connect(dict(saved[name], name=name), force=True)
    except Exception as exc:  # noqa: BLE001
        st.session_state.snapshot_error = str(exc)


def is_connected() -> bool:
    return bool(st.session_state.get("connected"))


def espn_client():
    """Build an ESPN client from the current session credentials."""
    from draftkit.espn_client import ESPNClient
    return ESPNClient(
        int(get_cred("LEAGUE_ID", "0") or 0),
        int(get_cred("SEASON", "2026") or 2026),
        swid=get_cred("SWID") or None,
        espn_s2=get_cred("ESPN_S2") or None,
    )


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "config" not in st.session_state:
    st.session_state.config = load_config()

cfg: LeagueConfig = st.session_state.config

if not st.session_state.get("_autoconnect_tried"):
    st.session_state._autoconnect_tried = True
    _prof = profiles.active_profile()
    if _prof and _prof.get("league_id") and _prof.get("swid") and _prof.get("espn_s2"):
        try:
            with st.spinner(f"Connecting to {_prof['name']}..."):
                connect(_prof)
        except Exception as exc:  # noqa: BLE001
            st.session_state.connected = False
            st.session_state.autoconnect_error = f"{_prof['name']}: {exc}"
    cfg = st.session_state.config

if "pick_order" not in st.session_state:
    st.session_state.pick_order = []
if "team_names" not in st.session_state:
    st.session_state.team_names = {}


def seat_name(seat: int) -> str:
    """Map a draft seat (1-indexed) to its ESPN team name, if known."""
    order = st.session_state.get("pick_order", [])
    names = st.session_state.get("team_names", {})
    if 1 <= seat <= len(order):
        tid = order[seat - 1]
        return names.get(tid, names.get(int(tid), f"Seat {seat}"))
    return f"Seat {seat}"

# --------------------------------------------------------------------------
# Navigation (sidebar rail) -- only the selected page is computed
# --------------------------------------------------------------------------
SEASON_PAGES = ["Lineup", "Waivers", "Trades", "Outlook"]
DRAFT_PAGES = ["Draft board", "Keepers", "League"]
_saved = profiles.load()
if "page" not in st.session_state:
    st.session_state.page = "Lineup" if (_saved["leagues"] or is_connected()) else "Settings"


def _go(p: str) -> None:
    st.session_state.page = p


for _group, _pages in (("Season", SEASON_PAGES), ("Draft", DRAFT_PAGES), ("", ["Settings"])):
    if _group:
        st.sidebar.markdown(f'<div class="nav-group">{_group}</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="nav-group">&nbsp;</div>', unsafe_allow_html=True)
    for _p in _pages:
        st.sidebar.button(_p, key=f"nav_{_p}", on_click=_go, args=(_p,),
                          type="primary" if st.session_state.page == _p else "secondary")
page = st.session_state.page

st.sidebar.markdown('<div class="nav-group">League settings</div>', unsafe_allow_html=True)
snap = st.session_state.get("snapshot")
_settings_box = st.sidebar.expander("Team, sources, keepers", expanded=False)
if snap is not None and snap.teams:
    with _settings_box:
        _tids = sorted(snap.teams)
        _mine = st.session_state.get("my_team_id") or snap.my_team_id
        _sel = st.selectbox(
            "Your team", _tids, index=_tids.index(_mine) if _mine in _tids else 0,
            format_func=snap.team_name,
            help="Auto-detected from your SWID when you own a team in this league.",
        )
        if _sel != _mine:
            st.session_state.my_team_id = int(_sel)
            _al = st.session_state.get("active_league")
            if _al in _saved["leagues"]:
                profiles.upsert(_al, dict(_saved["leagues"][_al], team_id=int(_sel)), make_active=False)
        snap.my_team_id = int(_sel)
        from draftkit.season import apply_model
        from draftkit.sources import SOURCE_LABELS, SOURCES
        _src = st.multiselect(
            "Projection sources", list(SOURCES), default=list(snap.sources),
            format_func=SOURCE_LABELS.get,
            help="Blended with equal weight — averaging sources beats any single one.",
        ) or ["espn"]
        if tuple(s for s in SOURCES if s in _src) != snap.sources:
            apply_model(snap, _src)

        # keeper league settings (ESPN's keeper count by default; saved per league)
        from draftkit.season import set_keepers
        _al = st.session_state.get("active_league")
        _prof = _saved["leagues"].get(_al, {})
        _k = st.number_input(
            "Keepers per team", min_value=0, max_value=6, step=1,
            value=int(_prof.get("keepers") if _prof.get("keepers") is not None else getattr(cfg, "keeper_future", cfg.keeper_rounds) or 0),
            key=f"keepers_{_al}",
            help="0 = not a keeper league. Keeper i costs your round-i pick.",
        )
        _w = snap.keeper_weight
        if _k:
            _w = st.slider(
                "Next season's weight", 0.0, 1.0, step=0.1,
                value=float(_prof.get("keeper_weight") if _prof.get("keeper_weight") is not None else 0.5),
                key=f"keeper_w_{_al}",
                help="How much next season's keeper value counts against this season's "
                     "points in trades and waivers. 0 = win now, 1 = next year matters as much.",
            )
        if (_k, _w) != (snap.keepers, snap.keeper_weight):
            set_keepers(snap, _k, _w)
            if _al in _saved["leagues"]:
                profiles.upsert(_al, dict(_prof, keepers=int(_k), keeper_weight=float(_w)),
                                make_active=False)
        _cov = snap.source_coverage
        st.caption(f"Matched players — Sleeper {_cov.get('sleeper', 0)}, "
                   f"FantasyPros {_cov.get('fantasypros', 0)}"
                           + (f" · ⚠️ {', '.join(snap.source_errors)} unavailable" if snap.source_errors else ""))
        st.caption(f"Week {snap.week} · updated "
                           f"{pd.Timestamp(snap.fetched_at, unit='s').tz_localize('UTC').tz_convert('America/New_York'):%a %-I:%M %p}")
my_tid = snap.my_team_id if snap is not None else None

# always available (also when the last pull failed, so you can retry)
if is_connected() and st.sidebar.button("Refresh league data",
                                         help="Re-pull rosters, projections, waivers and injuries."):
    with st.spinner("Refreshing from ESPN..."):
        refresh_snapshot()
    st.rerun()

with _settings_box:
    st.caption("League rules")
    st.code(cfg.summary(), language=None)

proj_default = os.path.join(DATA_DIR, "projections.csv")
if not os.path.exists(proj_default):
    proj_default = os.path.join(DATA_DIR, "projections.sample.csv")
proj_path = st.session_state.get("proj_path", proj_default)

# your seat lives in "seat": a widget's state is dropped on pages that don't show it
if "_pending_my_slot" in st.session_state:
    st.session_state.seat = st.session_state.pop("_pending_my_slot")
st.session_state.seat = min(max(int(st.session_state.get("seat", 1)), 1), cfg.team_count)

# draft-only controls (defaults when you're on an in-season page)
use_sim, n_sims, n_cands, sim_lookahead, defense = True, 80, 6, 10, 0.15
if page in DRAFT_PAGES:
    st.sidebar.markdown('<div class="nav-group">Draft settings</div>', unsafe_allow_html=True)
    def _seat_changed() -> None:            # callbacks run before the rerun
        st.session_state.seat = int(st.session_state.my_slot)

    st.session_state.my_slot = st.session_state.seat
    st.sidebar.number_input("Your draft seat", min_value=1, max_value=cfg.team_count,
                            step=1, key="my_slot", on_change=_seat_changed)

    with st.sidebar.expander("Projections"):
        proj_source = st.radio(
            "Source",
            ["CSV file", "Consensus (pull live)", "ESPN (pull live)"],
            help="Consensus averages ESPN, Sleeper (RotoWire) and FantasyPros, scored to "
                 "your league. ESPN pulls ESPN's league-scored projections + ADP only.",
        )
        proj_path = st.text_input("Projections CSV", value=proj_path)
        st.session_state.proj_path = proj_path
        if proj_source != "CSV file" and st.button(f"Pull {proj_source.split(' (')[0]} projections now"):
            if not is_connected():
                st.error("Connect first in Settings.")
            else:
                try:
                    dfp = espn_client().projections(limit=500)
                    if not dfp.empty and proj_source.startswith("Consensus"):
                        from draftkit.sources import consensus_season
                        dfp = consensus_season(dfp, int(get_cred("SEASON", "2026") or 2026),
                                               st.session_state.get("scoring_items", {}), cfg.ppr)
                        for src, err in dfp.attrs.get("errors", {}).items():
                            st.warning(f"{src} unavailable ({err}); blended the rest.")
                    if dfp.empty:
                        st.error("ESPN returned no players. Tell me and I'll adjust.")
                    else:
                        dfp.to_csv(os.path.join(DATA_DIR, "projections.csv"), index=False)
                        st.session_state.proj_path = os.path.join(DATA_DIR, "projections.csv")
                        st.success(f"Pulled {len(dfp)} players. Saved to projections.csv.")
                        st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Pull failed: {exc}")

    with st.sidebar.expander("Simulation"):
        use_sim = st.checkbox("Use Monte Carlo (stronger)", value=True)
        n_sims = st.slider("Sims per candidate", 30, 300, 80, step=10)
        n_cands = st.slider("Candidates simulated", 4, 12, 6, step=1)
        sim_lookahead = st.slider(
            "Only simulate within N picks of your turn", 1, 40, 10, step=1,
            help="When you're further away than this, the fast VORP/VONA board is shown "
                 "instead — no need to simulate a pick that's 30 slots off.",
        )
        defense = st.slider(
            "Draft defense (depth / blocking)", 0.0, 0.5, 0.15, step=0.05,
            help="Small bonus for scarce, high-value players even if they'd sit your "
                 "bench — insurance value and denying rivals. Kept a fraction so it "
                 "never outweighs filling your own starters. 0 = pure lineup optimization.",
        )
    if st.sidebar.button("Reset draft"):
        st.session_state.pop("state", None)
        st.rerun()
my_seat = st.session_state.seat

# players
try:
    players = load_players(proj_path, cfg_signature(cfg), cfg,
                           os.path.getmtime(proj_path) if os.path.exists(proj_path) else 0.0)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load projections from {proj_path}: {exc}")
    st.stop()
if page in DRAFT_PAGES:
    from draftkit.projections import coverage_warnings
    for _w in coverage_warnings(players, cfg):
        st.warning(f"Projections: {_w}")

# draft state -- rebuilt when the league changes; changing your seat keeps
# picks and keepers (they're recorded by seat, not by "you")
if "state" not in st.session_state or st.session_state.state.config is not cfg:
    st.session_state.state = DraftState(config=cfg, my_team=int(my_seat))
state: DraftState = st.session_state.state
state.my_team = int(my_seat)


# --------------------------------------------------------------------------
# Cached simulation -- only recomputes when the draft actually changes.
# Editing keepers / switching tabs hits the cache and returns instantly.
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=24)
def cached_sim(sig: str, _state, _players, _cfg, n_sims: int, n_cands: int, defense: float = 0.0):
    from draftkit.recommender import candidate_pool
    cands = candidate_pool(_state, _players, _cfg, n_cands, defense=defense)
    if cands.empty:
        return cands
    return simulate_candidates(
        _state, _players, _cfg, candidates=cands,
        n_sims=n_sims, max_candidates=len(cands), seed=1,
    )


def sim_signature() -> str:
    from draftkit.recommender import suppressed_positions
    drafted = ",".join(sorted(state.drafted_ids))
    reserved = ",".join(sorted(f"{p.overall}:{p.player_id}" for p in state.reserved_picks))
    supp = ",".join(sorted(suppressed_positions(state, cfg)))
    return (f"{cfg_signature(cfg)}|{drafted}|{reserved}|{state.my_team}|{n_sims}|{n_cands}|"
            f"{defense}|{len(players)}|{round(float(players['proj'].sum()), 1)}|{supp}")

# --------------------------------------------------------------------------
# Hero + tabs
# --------------------------------------------------------------------------
_tc1, _tc2 = st.columns([2, 3])
with _tc1:
    topbar(f"{cfg.name} · Week {snap.week}" if snap is not None else cfg.name)
with _tc2:
    if _saved["leagues"]:
        _names = list(_saved["leagues"])
        _cur = st.session_state.get("active_league")
        if st.session_state.get("league_pills") != _cur and _cur in _names:
            st.session_state.league_pills = _cur          # keep the pills in sync with the session
        if st.session_state.get("league_pills") not in _names:
            st.session_state.league_pills = _names[0]
        st.radio("League", _names, horizontal=True, label_visibility="collapsed", key="league_pills",
                 on_change=lambda: switch_league(st.session_state.league_pills))
        if st.session_state.get("switch_error"):
            st.error(st.session_state.pop("switch_error"))

if not is_connected():
    st.warning(
        "**Not connected to ESPN.** Open **Settings** to paste your "
        "league ID and cookies — then your real league, rosters, and team "
        "names load. Until then you're seeing placeholder settings."
    )

if st.session_state.get("autoconnect_error") and not is_connected():
    st.error(f"Couldn't reconnect to your saved league — {st.session_state.autoconnect_error}. "
             f"Cookies may have expired; update them in Settings.")
if st.session_state.get("snapshot_error"):
    st.warning(f"League connected, but in-season data didn't load: "
               f"{st.session_state.snapshot_error}. Try **Refresh league data** in the sidebar.")

import season_ui  # noqa: E402

if page in SEASON_PAGES:
    season_ui.render_tiles(snap, my_tid)
if page == "Lineup":
    season_ui.render_start_sit(snap, my_tid)
elif page == "Waivers":
    season_ui.render_waivers(snap, my_tid)
elif page == "Trades":
    season_ui.render_trades(snap, my_tid)
elif page == "Outlook":
    season_ui.render_outlook(snap, my_tid)

# ==========================================================================
# TAB 4 -- SETTINGS (credentials entered here, held only in memory)
# ==========================================================================
if page == "Settings":
    section("Connect to ESPN")
    st.markdown(
        "Paste your league ID and cookies below. Tick **Remember** to save the league "
        "to `config/leagues.local.json` — a gitignored, owner-only file on this computer "
        "— so it reconnects automatically next time. Save as many leagues as you like "
        "and switch between them from the sidebar."
    )
    if is_connected():
        st.success(f"Connected to **{cfg.name}** "
                   f"({cfg.team_count} teams, {len(st.session_state.team_names)} names loaded).")

    saved = profiles.load()
    edit_names = ["➕ New league"] + list(saved["leagues"])
    active = st.session_state.get("active_league")
    edit = st.selectbox("League to edit", edit_names,
                        index=edit_names.index(active) if active in edit_names else 0)
    base = saved["leagues"].get(edit, {}) if edit != "➕ New league" else {}
    last = next(iter(saved["leagues"].values()), {})   # reuse cookies for a new league

    def _pref(key, env_key, fallback=""):
        return str(base.get(key) or os.environ.get(env_key, fallback) or "")

    # Cookies are never sent back to the browser (a pre-filled password box can
    # be read from the page). Blank = keep the saved cookie, or reuse the one
    # from another saved league (the same cookies work for every league).
    def _saved_cookie(key):
        return base.get(key) or last.get(key) or os.environ.get(key.upper(), "")

    with st.form("connect_form"):
        sc1, sc2 = st.columns(2)
        with sc1:
            v_name = st.text_input("Name for this league",
                                   value="" if edit == "➕ New league" else edit,
                                   placeholder="e.g. Work league")
            v_league = st.text_input("League ID", value=_pref("league_id", "LEAGUE_ID"),
                                     placeholder="198442399")
            v_season = st.text_input("Season", value=_pref("season", "SEASON", "2026"))
        with sc2:
            v_swid = st.text_input("SWID cookie", type="password",
                                   placeholder="saved — leave blank to keep" if _saved_cookie("swid")
                                   else "{XXXXXXXX-....}")
            v_s2 = st.text_input("espn_s2 cookie", type="password",
                                 placeholder="saved — leave blank to keep" if _saved_cookie("espn_s2")
                                 else "long string with %2F, %3D ...")
            v_remember = st.checkbox("Remember this league on this computer", value=True)
        go = st.form_submit_button("Connect", type="primary")

    if go:
        prof = {"league_id": v_league.strip(), "season": v_season.strip() or "2026",
                "swid": v_swid.strip() or _saved_cookie("swid"),
                "espn_s2": v_s2.strip() or _saved_cookie("espn_s2"),
                "team_id": base.get("team_id"),
                "name": v_name.strip() or f"League {v_league.strip()}"}
        try:
            with st.spinner("Connecting..."):
                connect(prof, save_as=prof["name"] if v_remember else "")
            if v_remember and edit not in ("➕ New league", prof["name"]):
                profiles.remove(edit)                     # renamed
            st.success("Connected. Your league, draft order, and team names loaded.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.session_state.connected = False
            st.error(f"Could not connect: {exc}\n\nDouble-check the League ID and "
                     f"that both cookies are current (they expire — re-copy if needed).")

    with st.expander("How to get your SWID and espn_s2 cookies"):
        st.markdown(
            "1. Log into ESPN in your browser and open your league.\n"
            "2. Open DevTools (**F12** or right-click → Inspect).\n"
            "3. Go to **Application** (Chrome/Edge) or **Storage** (Firefox) → "
            "**Cookies** → `https://fantasy.espn.com`.\n"
            "4. Copy the **Value** of `SWID` (keep the curly braces) and "
            "`espn_s2` (a long string), and paste them above.\n\n"
            "Your League ID is the number in your league's URL "
            "(`.../leagueId=XXXXXXXXX`). The same two cookies work for every "
            "league on your ESPN account."
        )
        st.caption("These cookies act like your ESPN login — keep them private. Saved "
                   "leagues live only in config/leagues.local.json, which git ignores.")

    st.divider()
    d1, d2 = st.columns(2)
    with d1:
        if edit != "➕ New league" and st.button(f"Forget “{edit}”"):
            profiles.remove(edit)
            st.rerun()
    with d2:
        if st.button("Disconnect"):
            for k in ("cred_LEAGUE_ID", "cred_SEASON", "cred_SWID", "cred_ESPN_S2", "active_league"):
                st.session_state.pop(k, None)
            reset_league_state()
            st.session_state.connected = False
            st.rerun()

# ==========================================================================
# TAB 1 -- DRAFT BOARD
# ==========================================================================
if page == "Draft board":
    state.auto_fill_keepers()   # consume any leading keeper slots first
    if state.keeper_total:
        st.caption(f"🔒 {state.keeper_total} keepers locked in — off the board and "
                   f"holding each team's early picks.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall pick", state.next_overall)
    c2.metric("Round", (state.next_overall - 1) // cfg.team_count + 1)
    c3.metric("On the clock", seat_name(state.current_team))
    c4.metric("Until your pick", state.picks_until_my_turn())

    on_clock = state.current_team
    my_turn = state.is_my_turn()
    if my_turn:
        st.success("**You are on the clock.** Your best picks below.")
    else:
        st.markdown(f"On the clock: **{seat_name(on_clock)}** — showing the best "
                    f"pick *for them* (a read on what may go before your turn).")

    # Confidence sim runs only for YOUR decision (near your pick). For opponents
    # we show their roster-aware best-available board as a fast prediction.
    sim_results = None
    near_turn = my_turn or state.picks_until_my_turn() <= sim_lookahead
    if use_sim and my_turn and state.next_overall <= state.total_picks:
        with st.spinner("Simulating the rest of the draft..."):
            sim_results = cached_sim(sim_signature(), state, players, cfg, n_sims, n_cands, defense)

    # main board = the ON-CLOCK team's perspective
    board = build_board(state, players, cfg, sim_results, team=on_clock, defense=defense)

    # confidence: P(this candidate is the best pick), from paired simulations
    # plus model error. The board keeps build_board's order (simulated value;
    # near-ties broken by the roster-aware score, which carries the defense dial).
    probs, verdict = {}, {}
    if sim_results is not None and not sim_results.empty:
        from draftkit.simulation import pick_probabilities, pick_verdict
        probs = pick_probabilities(sim_results)
        verdict = pick_verdict(sim_results)

    left, right = st.columns([3, 2])

    _POS_COLORS = {
        "QB": "#5eead4", "RB": "#f87171", "WR": "#fbbf24",
        "TE": "#fb923c", "K": "#94a3b8", "IDP": "#7dd3fc", "DST": "#94a3b8",
    }

    with left:
        section("Recommended picks")
        if state.next_overall > state.total_picks:
            st.info("Draft complete.")
        elif board.empty:
            st.info("Nothing to recommend right now: the players left are deferred K/DST/IDP "
                    "(offered in the last rounds) or your projections ran out.")
        else:
            top = board.head(8).copy()
            top["confidence"] = top["player_id"].astype(str).map(probs).astype(float) * 100

            # top-pick banner: the edge over the runner-up in season points
            tr = board.iloc[0]
            if verdict:
                label = verdict["label"]
                color = {"clear": "#2dd4bf", "lean": "#f0b429"}.get(label, "#f87171")
                names = dict(zip(board["player_id"].astype(str), board["name"]))
                if verdict.get("runner_up") is None:
                    detail = "the only candidate simulated"
                elif label == "toss-up":
                    tied = [names.get(p, p) for p in verdict["near"] if names.get(p, p) != tr["name"]]
                    detail = "about even with " + (", ".join(tied) or "the next option")
                else:
                    detail = (f"+{verdict['gap']:.0f} ± {verdict['se']:.0f} season pts over "
                              f"{names.get(verdict['runner_up'], 'the next option')} "
                              f"(~{verdict['gap'] / 17:.1f}/wk)")
                st.markdown(
                    f"<div style='padding:12px 16px;border-left:5px solid {color};"
                    f"background:#151c22;border-radius:6px;margin-bottom:12px;'>"
                    f"<span style='font-size:0.7rem;letter-spacing:2px;text-transform:"
                    f"uppercase;color:#8b96a1;'>Top pick · {label}</span><br>"
                    f"<span style='font-size:1.4rem;font-weight:700;color:{color};'>"
                    f"{tr['name']}</span> <span style='color:#aab4be;'>({tr['pos']}, "
                    f"{tr['team']}) — {detail}</span></div>",
                    unsafe_allow_html=True,
                )

            top["why"] = top.apply(lambda r: reason_for(r, cfg), axis=1)
            show_cols = ["name", "pos", "team", "proj", "vorp", "vona", "tier"]
            if top["sim_ev"].notna().any():
                show_cols.insert(3, "sim_ev")
            if top["confidence"].notna().any():
                show_cols.insert(0, "confidence")
            display = top[show_cols + ["why"]].copy()
            for col in ("proj", "vorp", "vona", "sim_ev"):
                if col in display:
                    display[col] = display[col].round(1)

            def _conf_bg(v):
                if pd.isna(v):
                    return ""
                frac = min(max(v / 100.0, 0), 1)
                return f"background-color: rgba(45,212,191,{0.12 + 0.55 * frac:.2f}); font-weight:600"

            try:
                sty = display.style.format(precision=1)
                if "confidence" in display:
                    sty = sty.map(_conf_bg, subset=["confidence"]).format({"confidence": "{:.0f}%"})
                sty = sty.map(
                    lambda v: f"color:{_POS_COLORS.get(v, '#e6edf3')}; font-weight:600",
                    subset=["pos"],
                )
                st.dataframe(sty, use_container_width=True, hide_index=True)
            except Exception:  # styling is cosmetic; never let it break the board
                if "confidence" in display:
                    display["confidence"] = display["confidence"].map(
                        lambda v: "" if pd.isna(v) else f"{v:.0f}%")
                st.dataframe(display, use_container_width=True, hide_index=True)

        if state.next_overall <= state.total_picks:
            st.markdown("**Draft a player** — defaults to the top pick; "
                        "type to search, Enter to select, then Record. "
                        "Applies to the team on the clock.")
            avail_df = state.available(players).copy()
            # order the list by the recommendation ranking so the #1 pick is the
            # default; gated/late players fall to the end but stay searchable.
            order_index = {str(pid): i for i, pid in enumerate(board["player_id"].tolist())} if not board.empty else {}
            avail_df["_ord"] = avail_df["player_id"].astype(str).map(
                lambda p: order_index.get(p, 10 ** 9))
            pick_pool = avail_df.sort_values(["_ord", "adp"])
            options = {
                f"{r['name']} ({r['pos']}, {r['team']}) — ADP {r['adp']:.0f}": r["player_id"]
                for _, r in pick_pool.iterrows()
            }
            opt_labels = list(options.keys())
            if opt_labels:
                with st.form("draft_form"):
                    chosen = st.selectbox("Player", opt_labels, index=0)
                    submitted = st.form_submit_button("Record pick", type="primary")
                if submitted and chosen:
                    pid = options[chosen]
                    row = players.loc[players["player_id"] == pid].iloc[0].to_dict()
                    state.record_pick(row)
                    st.rerun()
        if st.button("Undo last pick"):
            state.undo()
            st.rerun()

    with right:
        # Your recommendation, always from your roster's view. On your turn the
        # look-ahead target is your NEXT pick; otherwise it's your upcoming pick.
        my_board = board if my_turn else build_board(state, players, cfg, team=state.my_team, defense=defense)
        look_pick = state.my_pick_after_next() if my_turn else (state.my_next_pick() or state.next_overall)

        section("Around at your next pick?" if my_turn else "Your pick — quick view")
        if my_board.empty:
            st.caption("Nothing to suggest.")
        elif my_turn and look_pick is None:
            st.caption("This is your last pick — no next pick to look ahead to.")
        else:
            from draftkit.simulation import availability_until
            if my_turn:
                # exactly the main board's top 5, in the same order, with the
                # odds each falls back to your next pick appended.
                cand = my_board.head(5).copy().reset_index(drop=True)
                take = str(board.iloc[0]["player_id"]) if not board.empty else None
                avail_map = availability_until(
                    state, players, cfg, look_pick, cand["player_id"].tolist(), n_sims=250,
                    take_now=take,
                )
                cand["avail"] = cand["player_id"].astype(str).map(avail_map).fillna(1.0) * 100
                if take is not None:     # the player you take now isn't "available next"
                    cand = cand[cand["player_id"].astype(str) != take].reset_index(drop=True)
            else:
                cand = my_board.head(10).copy().reset_index(drop=True)
                avail_map = availability_until(
                    state, players, cfg, look_pick, cand["player_id"].tolist(), n_sims=250,
                )
                cand["avail"] = cand["player_id"].astype(str).map(avail_map).fillna(1.0) * 100
                # fold availability into the ordering: a mild urgency boost so a
                # scarce, high-value target edges above one that'll come back.
                n = max(1, len(cand) - 1)
                cand["_value_rank"] = 1 - cand.index / n
                cand["priority"] = cand["_value_rank"] + 0.35 * (1 - cand["avail"] / 100)
                cand = cand.sort_values("priority", ascending=False).head(5).reset_index(drop=True)

            if my_turn:
                st.caption(f"Assuming you take {board.iloc[0]['name']} now, here's how likely "
                           f"each other target is to last to your next pick (#{look_pick}). "
                           f"Rivals draft near ADP, with a spread that widens later in the draft.")
            else:
                st.caption(f"Your next pick is #{look_pick} "
                           f"({state.picks_until_my_turn()} away). "
                           f"“Avail” = chance they're still there, with rivals drafting near ADP "
                           f"(spread widens later in the draft) and filling their needs.")

            if cand.empty:
                st.caption("No other targets to show.")
            else:
                t0 = cand.iloc[0]
                st.markdown(
                    f"<div style='padding:10px 14px;border-left:4px solid #f87171;"
                    f"background:#151c22;border-radius:6px;margin-bottom:8px;'>"
                    f"<span style='font-size:0.65rem;letter-spacing:2px;text-transform:"
                    f"uppercase;color:#8b96a1;'>{'Grab now' if float(t0['avail'])<55 else 'Top target'}</span><br>"
                    f"<span style='font-size:1.1rem;font-weight:700;color:#f87171;'>"
                    f"{t0['name']}</span> <span style='color:#aab4be;'>({t0['pos']}) · "
                    f"{float(t0['avail']):.0f}% avail next</span></div>",
                    unsafe_allow_html=True,
                )

                mini = cand[["name", "pos", "avail"]].copy()
                try:
                    msty = mini.style.map(
                        lambda v: f"color:{_POS_COLORS.get(v, '#e6edf3')};font-weight:600",
                        subset=["pos"]).format({"avail": "{:.0f}%"})
                    st.dataframe(msty, use_container_width=True, hide_index=True)
                except Exception:
                    mini["avail"] = mini["avail"].map(lambda v: f"{v:.0f}%")
                    st.dataframe(mini, use_container_width=True, hide_index=True)

        section("Your roster")
        mine = state.my_roster()
        proj_by_id = dict(zip(players["player_id"].astype(str), players["proj"].astype(float)))
        if mine:
            rdf = pd.DataFrame([{"round": p.round, "player": p.name, "pos": p.pos} for p in mine])
            try:
                rsty = rdf.style.map(
                    lambda v: f"color:{_POS_COLORS.get(v, '#e6edf3')}; font-weight:600",
                    subset=["pos"])
                st.dataframe(rsty, use_container_width=True, hide_index=True)
            except Exception:
                st.dataframe(rdf, use_container_width=True, hide_index=True)
            from draftkit.valuation import optimal_lineup_value
            roster_rows = [{"pos": p.pos, "proj": proj_by_id.get(str(p.player_id), 0.0)}
                           for p in mine]
            lineup_val = optimal_lineup_value(roster_rows, cfg)
            st.markdown(
                f"<div style='padding:10px 14px;background:#2dd4bf;border-radius:6px;"
                f"color:#06201c;'><span style='font-size:0.7rem;letter-spacing:2px;"
                f"text-transform:uppercase;opacity:0.85;'>Starting lineup value</span>"
                f"<br><span style='font-size:1.6rem;font-weight:700;'>{lineup_val:.0f}"
                f" pts</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("No picks yet.")

        section("Positional scarcity")
        avail = state.available(players)
        scarce = (
            avail.groupby("pos")["proj"]
            .agg(["count", "max"])
            .rename(columns={"count": "left", "max": "best_left"})
            .round(1)
        )
        st.dataframe(scarce, use_container_width=True)

    with st.expander("Full available board"):
        if not board.empty:
            cols = ["name", "pos", "team", "proj", "vorp", "vona", "tier", "adp"]
            st.dataframe(board[cols].round(1), use_container_width=True, hide_index=True)

# ==========================================================================
# LEAGUE -- draft log
# ==========================================================================
if page == "League":
    section("Draft log")
    if state.picks:
        log = pd.DataFrame(
            [{"overall": p.overall, "round": p.round, "team": seat_name(p.team),
              "player": p.name, "pos": p.pos} for p in state.picks]
        )
        st.dataframe(log, use_container_width=True, hide_index=True)
    else:
        st.caption("No picks recorded yet.")

# ==========================================================================
# TAB 2 -- KEEPERS
# ==========================================================================
if page == "Keepers":
    section("Keeper board")
    st.caption(
        "Keeping costs your round-1/2/3 picks (1st/2nd/3rd keeper). Load every "
        "team's roster from ESPN; your whole roster is considered automatically, "
        "and you mark each rival's keepers under their team name."
    )

    if "rosters" not in st.session_state:
        st.session_state.rosters = {}

    kc1, kc2 = st.columns([1, 2])
    with kc1:
        my_team_id = st.number_input(
            "Your ESPN team id", min_value=1, step=1,
            value=int(st.session_state.get("my_team_id") or 1),
            help="Auto-detected from your SWID when you connect.",
        )
        if st.button("Load all rosters from ESPN"):
            if not is_connected():
                st.error("Connect first in Settings.")
            else:
                try:
                    client = espn_client()
                    st.session_state.rosters = client.rosters()
                    st.session_state.team_names = client.teams()
                    slot = client.my_slot(int(my_team_id))
                    if slot:
                        st.session_state._pending_my_slot = slot
                    st.success(f"Loaded {len(st.session_state.rosters)} rosters. "
                               + (f"Your draft slot: {slot}." if slot else ""))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Roster pull failed: {exc}. You can still mark keepers "
                             f"manually below.")

    with kc2:
        my_slot_val = int(my_seat)
        st.metric("Your draft slot", my_slot_val, help="Set in the sidebar (auto-filled from ESPN).")

    rosters = st.session_state.rosters
    team_names = st.session_state.team_names

    def _tname(tid: int) -> str:
        return team_names.get(tid, f"Team {tid}")

    def _norm_name(s: str) -> str:
        return "".join(c for c in str(s).lower() if c.isalnum())

    name_to_pid = {r["name"]: str(r["player_id"]) for _, r in players.iterrows()}
    pid_set = set(name_to_pid.values())
    projname_to_pid = {_norm_name(r["name"]): str(r["player_id"]) for _, r in players.iterrows()}

    def _resolve_pid(player: dict):
        pid = str(player.get("player_id"))
        if pid in pid_set:
            return pid
        return projname_to_pid.get(_norm_name(player.get("name", "")))

    _looks_sample = bool(players["name"].str.match(r"^(QB|RB|WR|TE|K|DST|IDP)\d+$").all())
    st.info(
        f"Projections loaded: **{len(players)}** players "
        f"({'⚠️ SAMPLE data — pull ESPN projections in the sidebar' if _looks_sample else 'real names ✓'}).  "
        f"Rosters loaded: **{len(rosters)}**."
    )

    pool_names = sorted(name_to_pid.keys())
    name_to_pos = {r["name"]: r["pos"] for _, r in players.iterrows()}
    team_ids = (sorted(rosters) if rosters
                else sorted(team_names) if team_names
                else list(range(1, cfg.team_count + 1)))
    rosters_populated = bool(rosters) and any(len(v) > 0 for v in rosters.values())

    # ---- your keeper candidates: pick from the full pool (auto-fill if the
    #      roster is already populated, e.g. mid-draft) ---------------------
    section("Your keeper candidates")
    default_my = []
    if rosters_populated and int(my_team_id) in rosters:
        for p in rosters[int(my_team_id)]:
            rid = _resolve_pid(p)
            nm = next((n for n, pid in name_to_pid.items() if pid == rid), None) if rid else None
            if nm:
                default_my.append(nm)
    st.caption("Add the players you're considering keeping. Rosters are empty until "
               "the draft fills them, so just search the full list — this works live.")
    picked_my = st.multiselect("Your keeper candidates", options=pool_names,
                               default=default_my, key="my_keepers_sel")
    my_candidate_ids = [name_to_pid[n] for n in picked_my]

    # ---- rival keepers in a form (full pool, per team) --------------------
    section("Other teams' keepers")
    st.caption("For each rival, search and add the player(s) they've kept. "
               "Nothing recalculates until you press Compute.")
    if not st.session_state.get("pick_order"):
        st.warning("Pull league settings in Settings so teams map to draft "
                   "seats — needed to place rival keepers on the board correctly.")
    others = [t for t in team_ids if t != int(my_team_id)]
    with st.form("keepers_form"):
        fcols = st.columns(2)
        for i, tid in enumerate(others):
            with fcols[i % 2]:
                st.multiselect(f"{_tname(tid)} kept:", options=pool_names,
                               key=f"keep_team_{tid}",
                               max_selections=cfg.keeper_rounds or 4)
        submitted = st.form_submit_button("Compute keeper recommendation", type="primary")

    if submitted:
        other_keeper_ids: set = set()
        other_keeper_overalls: list = []
        unseated_counts: list = []        # rivals whose draft seat isn't known
        labels = []
        order = st.session_state.get("pick_order", [])
        from draftkit.keepers import pick_overall_numbers
        for tid in others:
            names_kept = st.session_state.get(f"keep_team_{tid}", [])
            for nm in names_kept:
                if nm in name_to_pid:
                    other_keeper_ids.add(name_to_pid[nm])
                    labels.append(f"{_tname(tid)} kept {nm}")
            c = len(names_kept)
            if c and tid in order:
                seat = order.index(tid) + 1
                other_keeper_overalls += pick_overall_numbers(
                    seat, cfg.team_count, cfg.roster_size, cfg.keeper_rounds)[:c]
            elif c:
                unseated_counts.append(c)

        if my_candidate_ids:
            from draftkit.keepers import evaluate_keepers
            res = evaluate_keepers(
                [], players, cfg, int(my_slot_val),
                other_keeper_ids=other_keeper_ids, candidate_ids=my_candidate_ids,
                # seats known: pass the exact slots, even if nobody keeps ([])
                other_keeper_overalls=other_keeper_overalls if order else None,
                other_keeper_counts=unseated_counts or None,
            )
            st.session_state.keeper_result = {
                "per": res.per_keeper, "by": res.by_count,
                "keep": res.recommended_keep, "labels": labels,
                "seats_estimated": bool(getattr(res, "seats_estimated", False)),
            }
        else:
            st.session_state.keeper_result = None

    # ---- render the last committed result (persists across reruns) --------
    kr = st.session_state.get("keeper_result")
    if kr:
        if kr["labels"]:
            st.caption(" · ".join(kr["labels"]))
        st.markdown(f"### Recommendation: keep **{kr['keep']}** players")
        st.markdown("**Each candidate vs. the pick it would cost:**")
        st.dataframe(kr["per"], use_container_width=True, hide_index=True)
        st.markdown("**Net surplus by number kept** (pick the peak):")
        st.dataframe(kr["by"], use_container_width=True, hide_index=True)
        st.caption("Surplus = keeper value − the value of the player you'd draft with that "
                   "pick + knock-on (keeping him changes who's left for your later keeper-round "
                   "picks). Positive = worth more than the pick. Values are VORP, so superflex "
                   "and your scoring are baked in.")
        if kr.get("seats_estimated"):
            st.caption("⚠️ Some rivals' draft seats aren't known, so their keeper slots were "
                       "estimated. Pull league settings in Settings for exact slots.")

    # ---- apply keepers to the draft board ---------------------------------
    section("Lock keepers into the draft")
    st.caption("Applying keepers removes every kept player from the board and "
               "assigns each team's keepers to its first picks (1st→R1, 2nd→R2, "
               "3rd→R3). Do this once, before live drafting.")

    default_keep = []
    if kr and not kr["per"].empty:
        default_keep = [n for n in kr["per"].head(kr["keep"])["keeper"] if n in name_to_pid]
    my_keepers = st.multiselect(
        "Your keepers (these go off the board and use your first picks)",
        options=pool_names, default=default_keep or picked_my,
        key="apply_my_keepers",
        help="Defaults to the recommended set; adjust to whatever you'll actually keep.",
    )

    order = st.session_state.get("pick_order", [])
    if st.button("Apply keepers to draft board", type="primary"):
        keeper_slots: dict = {}
        applied = 0
        missing_seat = []
        for tid in team_ids:
            if tid == int(my_team_id):
                names, seat = my_keepers, int(my_slot_val)
            else:
                names = st.session_state.get(f"keep_team_{tid}", [])
                seat = order.index(tid) + 1 if tid in order else None
            if not names:
                continue
            if seat is None:
                missing_seat.append(_tname(tid))
                continue
            plist = [{"player_id": name_to_pid[nm], "name": nm, "pos": name_to_pos.get(nm, "")}
                     for nm in names if nm in name_to_pid]
            keeper_slots[seat] = plist
            applied += len(plist)

        new_state = DraftState(config=cfg, my_team=int(my_slot_val))
        new_state.set_keepers(keeper_slots)
        new_state.auto_fill_keepers()
        st.session_state.state = new_state
        msg = (f"Locked in {applied} keepers across {len(keeper_slots)} teams. "
               f"They're off the board and hold each team's early picks. "
               f"Head to Draft board.")
        if missing_seat:
            msg += (f"  ⚠️ Couldn't place: {', '.join(missing_seat)} "
                    f"(no draft seat — pull league settings).")
        st.success(msg)
        st.rerun()

# ==========================================================================
# LEAGUE -- loaded rosters
# ==========================================================================
if page == "League":
    rosters = st.session_state.get("rosters", {})
    my_team_id = int(st.session_state.get("my_team_id") or 0)

    def _tname(tid: int) -> str:
        return st.session_state.team_names.get(tid, f"Team {tid}")

    if rosters:
        section("Loaded rosters")
        for tid in sorted(rosters):
            tag = "  ·  (you)" if tid == int(my_team_id) else ""
            st.markdown(f"**{_tname(tid)}**{tag}")
            rdf = pd.DataFrame(rosters.get(tid) or [])
            if rdf.empty:
                st.caption("No players.")
                continue
            show = [c for c in ("name", "pos", "pro_team") if c in rdf.columns]
            st.dataframe(
                rdf[show] if show else rdf,
                use_container_width=True, hide_index=True,
            )
