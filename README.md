# 🏈 Fantasy Draft Assistant

A mathematically-grounded live draft assistant for ESPN fantasy football. Input
picks as they happen and get recommendations based on **value over replacement
(VORP)**, **value over next available (VONA)**, and a **Monte Carlo simulation**
of the rest of the draft — all calibrated to *your* exact league rules.

The core idea: don't rank by raw projected points. Rank by the expected value
of your final **optimal starting lineup**, integrated over how the draft is
likely to unfold. Points you can't start are worthless; points you could get
anyway off waivers aren't really yours.

---

## Hosting on GitHub / entering credentials

This repo contains **no secrets**. Your ESPN login is entered in the app's
**Settings** page:

1. `streamlit run app.py`
2. Open **Settings**, give the league a name, paste your **League ID**,
   **SWID**, and **espn_s2** (the page explains how to grab the cookies), keep
   **Remember this league** ticked, and click **Connect**.
3. Repeat for each of your leagues — the same two cookies work for all of
   them. Switch leagues any time with the league pills at the top of the app.

Saved leagues live in `config/leagues.local.json`, written with owner-only
permissions and **gitignored**, and the app reconnects to the last one
automatically. Untick **Remember** to keep a league in memory for that session
only. Cookies expire every so often; when a reconnect fails, re-paste them in
Settings.

**Publishing:** push with `git` so `.gitignore` keeps `config/leagues.local.json`,
`.env`, and pulled league data out of the repo. If you upload through GitHub's
web UI instead (which ignores `.gitignore`), delete those files first. The CLI
scripts in `scripts/` use your active saved league (or pass a league name as
the first argument), falling back to `.env`.

---

## In-season tools

After connecting, the app pulls your rosters, ESPN's weekly projections, free
agents, the NFL schedule, and recent transactions (**Refresh league data** in
the sidebar's settings panel re-pulls). Your team is detected from your SWID; if it isn't, pick
it under **Your team** in the sidebar.

- **Start / Sit** — picks the lineup that maximizes your *chance of winning*
  this week, not just projected points. It reads the lineup your opponent has
  actually set and how volatile it is: when you're favored it leans toward
  safe floors, when you're the underdog it leans toward upside. It also shows
  the changes to make versus your current ESPN lineup. Players whose games have
  started are locked.
- **Waivers** — free agents ranked by rest-of-season lineup points gained,
  each paired with the drop that costs you least. This week counts at ESPN's
  weekly projection, so bye and injury fill-ins get credit. A banner answers
  **"should you make a move?"**: each pickup gets a verdict (✅ Move 1/2/3,
  👍 Worth it, 🤏 Marginal, ❌ Skip) based on its net gain after the claim's
  cost (a claim spends your waiver priority until the order resets next week
  in reset leagues, or for the rest of the season on rolling waivers, and
  priority is worth more near the top), a minimum size, and its chance of
  actually helping once projection uncertainty is accounted for. An open IR
  slot is used before anyone is dropped. Moves are planned in order, each
  judged against the roster after the ones before it. Also shows waiver order,
  FAAB left, and recent adds/drops across the league.

  **Playoff-aware.** The app reads the league's playoff rules from ESPN (bracket
  size, byes, re-seeding, seeding tiebreaker, divisions, 2-week rounds,
  consolation ladder, acquisition limits, trade deadline) and simulates the rest
  of the season through the championship. Each remaining week is weighted by
  how much a point that week moves **your title odds**: a clinched team's last
  regular-season week counts little, a bubble team's counts a lot, a bye week
  counts nothing, and each playoff week counts by how likely you are to be
  playing and how close that game projects. Every pickup is valued on those
  weights and shows the title odds it adds. **Blocking moves** (grabbing a free
  agent your current opponent would gain from) are shown when the swing you
  deny, scaled by how active that manager is on waivers, beats your best
  regular move. Out of the title race, a keeper league judges moves only on
  next season's keeper value; a redraft league says no moves are needed (a
  consolation-place game still counts that week). After the trade deadline the
  trade search turns off.

  **NFL teams resting starters.** Projections for weeks after this one are
  scaled for each NFL team's chance of resting its starters, fitted on
  2017-25 nflverse data (snap counts, injury reports, results) and fed by a
  simulation of the current NFL standings. The effect only shows up in a
  team's final regular-season game: starters on a team whose seed is locked
  produce ~24% of normal, ~76% when clinched with no bye left to chase, ~86% in
  a bye race; no measurable effect with two or more games left. Only each
  team's starters are discounted (a backup on a resting team usually plays
  more). The Outlook roster table shows it as "late-season rest".
- **Trades** — searches 1-for-1, 2-for-1 and 1-for-2 deals with every team
  and lists the ones that help you with ≥60% confidence and that have a
  realistic chance of being accepted. The evaluator scores any offer, one
  you received or one you're drafting, for both sides.
- **Outlook** — weekly power ranking, projected final wins, playoff, bye and
  title odds from simulating the remaining schedule and the playoff bracket
  under the league's rules, next to ESPN's own odds, plus each of
  your players' rest-of-season outlook and remaining byes.

### How players are valued in season

- **Several sources, equal weight.** Every projection averages **ESPN**,
  **Sleeper** (RotoWire's weekly projections, rescored to your league's ESPN
  scoring settings), and the **FantasyPros** expert consensus (weekly and
  rest-of-season ranks, converted to points by rank-matching). Averaging
  sources beat individual sources in 69% of head-to-head comparisons over 12
  seasons, and equal weights did as well as tuned ones
  ([Fantasy Football Analytics](https://fantasyfootballanalytics.net/2026/08/we-analyzed-12-seasons-of-fantasy-football-projections-heres-what-we-found.html)).
  Toggle sources in the sidebar's **Team, sources, keepers** panel, which also holds your keeper settings (keepers per team, and how much next season counts). For the draft,
  pick **Consensus (pull live)** under Projections on the Draft pages.
- **Replacement level is the real waiver pool.** Any lineup slot can be
  streamed at the level of a realistically available free agent (3rd best;
  2nd for K/DST) who isn't already locked into a game, less a small cost for
  the roster move. Byes and injuries are filled at that level instead of 0, so
  a pickup only counts for what it adds over streaming. That fixes kickers and
  defenses being overvalued.
- **Calibrated on real outcomes.** The model's constants were fit on the 2025
  season (Sleeper/RotoWire projections vs actual results) and nflverse data
  (2017-2025); the measurements are recorded next to each constant in
  `draftkit/season.py`:
  - projections are regressed toward the position average by how predictive
    they proved — kickers most (week-to-week reliability ~0.5), skill players
    a little for rest-of-season — and Sleeper's too-flat D/ST projections are
    widened;
  - this season's points-per-game barely moves a skill player's rate (the
    projections already absorb it) but matters more for kickers;
  - weekly volatility is a per-position model scaled to your league's scoring
    (a player's own past swings proved uninformative), and start/sit accounts
    for correlations (QB with his WR/TE, against the D/ST he faces);
  - availability: Questionable regulars play ~68% (RBs 78%, QBs far less) and
    score ~10% below normal when they do, Doubtful ~2%, IR 4+ weeks, and future
    weeks carry a per-position injury/benching risk that rises over the first
    few weeks and levels off;
  - keeper value ages each player one year along a fitted age curve.
- **Injury type matters.** The body part (from Sleeper's injury report) and
  how many games he has already missed set each injured player's week-by-week
  return odds, fit on 1,524 injury episodes (2017-2025): "Out" means about 2
  games for a concussion but 3-4 for knee/foot injuries, hamstring/quad
  Questionables play far less often than groin or ribs, and the first game
  back averages ~86% of normal. Injury columns show it, e.g. "Out · Groin ·
  back ~wk 13" (`draftkit/injuries.py`).
- **ESPN's in-season season projection is rest-of-season.** It's divided by
  the games a player has left, not by 17.

Tunable constants live at the top of `draftkit/season.py`. Source downloads
are cached in `data/cache/` (gitignored).

If something looks off against your real league, run
`python scripts/dump_season.py` and check what ESPN returned in
`data/raw_season/` (gitignored).

---

## Quick start

```bash
# 1. clone / unzip, then from the repo root:
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. run the app, then connect your league(s) in the Settings page
streamlit run app.py

# optional: confirm ESPN auth + dump your parsed league rules from the CLI
python scripts/test_connection.py
```

If `streamlit run app.py` complains it can't find `draftkit`, run it from the
repo root (the folder containing `app.py`).

---

## The workstream

1. **Connect + confirm league rules.** `scripts/test_connection.py` logs into
   ESPN with your cookies, writes `data/raw_settings.json`, and prints a parsed
   summary of your league (teams, starters, flex, PPR, superflex). If the "weird"
   rules parse wrong, send me `data/raw_settings.json` and I'll calibrate the
   parser in `draftkit/config.py`.
2. **Projections.** Drop real projections at `data/projections.csv` (see
   [Projections](#projections)). This is the single biggest quality lever.
3. **Draft night.** `streamlit run app.py`, set your seat, click picks as they
   come in, read the recommendation panel.

---

## Grabbing cookies (private leagues)

`espn_s2` is HttpOnly, so the `document.cookie` console trick won't show it —
use the cookies panel in dev tools:

1. Log into ESPN, open your league.
2. DevTools (`F12`) → **Application** tab → **Storage → Cookies →**
   `https://fantasy.espn.com`.
3. Copy the **Value** of:
   - `SWID` — a GUID in curly braces `{....}` (keep the braces)
   - `espn_s2` — a long percent-encoded string
4. Paste both into the app's Settings page.

Firefox: same under the **Storage** tab. Safari: enable the Develop menu first.

**Security:** these two cookies are effectively your ESPN login. They live only
in `config/leagues.local.json` (or `.env`), both gitignored. Never commit them. If one leaks, log
out of ESPN and back in to rotate `espn_s2`.

---

## Projections

The model reads `data/projections.csv` (falls back to
`data/projections.sample.csv`). Required columns: `name, pos, team`, plus **one**
of:

- **Pre-scored:** a `proj` (or `fpts`) column of season point totals. Easiest.
  Export consensus projections from FantasyPros and save as CSV.
- **Raw stats:** columns like `pass_yds, pass_td, rush_yds, rush_td, rec_yds,
  rec_td, receptions`. The model scores them with *your* league's scoring
  settings — the most accurate path for unusual scoring.

Optional: `adp` (used by the simulator; if absent, projection rank is used) and
`std` (risk; defaulted per position if absent). Blend multiple sources with
`draftkit.projections.blend_projections`.

---

## Architecture

```
draftkit/
  config.py       LeagueConfig + ESPN settings parser (the ROI inputs)
  espn_client.py  auth + pull settings / draft / players
  projections.py  load, (re)score to league rules, blend
  valuation.py    replacement levels, VORP, VONA, optimal-lineup value
  simulation.py   Monte Carlo over the remaining draft
  draft_state.py  snake order, picks, rosters, whose turn
  recommender.py  fold every signal into one ranked board + reasoning
  profiles.py     saved league logins (config/leagues.local.json)
  season.py       in-season snapshot + projection model (blend, shrink, availability, replacement)
  sources.py      Sleeper / FantasyPros fetch, id joins, league rescoring
  lineup.py       win-probability start/sit (exact slot assignment)
  waivers.py      pickups + drops, waiver order, league activity
  trades.py       trade evaluator + win-win trade search
  outlook.py      rest-of-season table (power rank, wins, playoff/bye/title odds)
  playoffs.py     league playoff rules, season + bracket simulation, title leverage per week
  nfl_rest.py     NFL standings simulation + fitted late-season rest factors
app.py            Streamlit front end (draft + settings)
season_ui.py      in-season tabs
scripts/          test_connection.py, pull_espn_projections.py, dump_season.py
```

**How the recommendation is formed.** For each candidate you could take now, the
simulator plays out the rest of the draft many times — opponents pick around ADP
with a spread that widens through the draft (calibrated to how real drafts
scatter), and future-you fills picks by marginal starting-lineup value over
replacement without stranding a starting slot — then scores each sim by your
final optimal-lineup points. Every candidate is played through the same
simulated drafts, so their gap is a paired comparison. The banner reports the
top pick's edge over the runner-up in season points (clear / lean / toss-up);
confidence combines that paired noise with an allowance for model error. VORP and
VONA are shown alongside as fast, interpretable cross-checks.

---

## Notes on ESPN live drafts

ESPN's standard API exposes the draft as a *recap* that populates after the fact,
not a clean live pick-by-pick feed — the live draft room is a separate real-time
system. So the app's primary live-input path is **fast manual entry** (one click
per pick), which is platform-agnostic and reliable under the clock. Pulling your
**settings** from ESPN, on the other hand, is fully reliable and automated.

---

## Roadmap / stretch goals

- Auto-ingest picks from the ESPN draft room via a browser extension (v2).
- Custom re-scoring from a full raw-stat projection source.
- Auction-draft value model (`$` bids from VORP).
- Injury/bye-aware bench valuation and boom/bust (Sharpe-style) risk toggles.
```
