"""In-season Streamlit tabs: Start/Sit, Waivers, Trades, Outlook.

Kept out of app.py so the draft UI and the in-season UI stay readable. Every
function takes the current Snapshot (draftkit.season) and renders into
whatever container it's called inside.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from draftkit.lineup import start_sit
from draftkit.outlook import season_outlook
from draftkit.playoffs import title_stakes
from draftkit.season import IR_SLOT, Snapshot, injury_label, ros_points, week_mean
from draftkit.trades import evaluate_trade, offers_for, suggest_trades, trade_ideas
from draftkit.waivers import (MIN_GAIN_PER_WEEK, MIN_NET_GAIN, adds_left, blocking_moves,
                              headline, plan_moves, recent_activity, source_summary,
                              streaming_baseline, waiver_table)

_POS_COLORS = {
    "QB": "#5eead4", "RB": "#f87171", "WR": "#fbbf24",
    "TE": "#fb923c", "K": "#94a3b8", "IDP": "#7dd3fc", "DST": "#94a3b8",
}


def _section(label: str) -> None:
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def _show(df: pd.DataFrame, pos_cols=("pos",), **kw) -> None:
    try:
        floats = [c for c in df.columns if pd.api.types.is_float_dtype(df[c])]
        sty = df.style.format("{:.1f}", subset=floats, na_rep="–")
        for c in pos_cols:
            if c in df:
                sty = sty.map(lambda v: f"color:{_POS_COLORS.get(v, '#e6edf3')};font-weight:600",
                              subset=[c])
        st.dataframe(sty, use_container_width=True, hide_index=True, **kw)
    except Exception:  # styling is cosmetic
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


OK, WARN, BAD = "#2dd4bf", "#f0b429", "#f87171"


def _banner(label: str, value: str, sub: str, color: str = OK) -> None:
    st.markdown(
        f"<div style='padding:12px 16px;border-left:3px solid {color};background:#151c22;"
        f"border-radius:0 8px 8px 0;margin-bottom:12px;'><span style='font-size:0.72rem;"
        f"color:#8b96a1;'>{label}</span><br><span style='font-size:1.25rem;"
        f"font-weight:600;color:{color};'>{value}</span> <span style='color:#aab4be;'>{sub}</span></div>",
        unsafe_allow_html=True,
    )


def _card(kind: str, key: str, value: str, sub: str = "") -> None:
    """Small verdict card; kind is '', 'accent', 'warn' or 'bad'."""
    st.markdown(f'<div class="card {kind}"><div class="k">{key}</div><div class="v">{value}</div>'
                + (f'<div class="s">{sub}</div>' if sub else "") + "</div>",
                unsafe_allow_html=True)


def _snap_key(snap: Snapshot) -> str:
    return (f"{snap.config.name}|{snap.year}|{snap.fetched_at}|{snap.my_team_id}|"
            f"{','.join(snap.sources)}|{snap.keepers}|{snap.keeper_weight}")


@st.cache_data(show_spinner=False, max_entries=24)
def _stakes(key: str, _snap: Snapshot, tid: int):
    return title_stakes(_snap, tid)


@st.cache_data(show_spinner=False, max_entries=24)
def _pickups(key: str, _snap: Snapshot, tid: int) -> pd.DataFrame:
    return plan_moves(_snap, tid, stakes=_stakes(key, _snap, tid))


@st.cache_data(show_spinner=False, max_entries=24)
def _blocks(key: str, _snap: Snapshot, tid: int) -> pd.DataFrame:
    return blocking_moves(_snap, tid, _stakes(key, _snap, tid), _pickups(key, _snap, tid))


@st.cache_data(show_spinner=False, max_entries=24)
def _suggestions_cached(key: str, _snap: Snapshot, tid: int) -> pd.DataFrame:
    return suggest_trades(_snap, tid)


def _suggestions(key: str, snap: Snapshot, tid: int) -> pd.DataFrame:
    """League-wide trade search (slow the first time); remembered per session
    so other pages can show the result without re-running it."""
    df = _suggestions_cached(key, snap, tid)
    st.session_state.setdefault("_trade_search", {})[(key, tid)] = df
    return df


@st.cache_data(show_spinner=False, max_entries=24)
def _ideas(key: str, _snap: Snapshot, tid: int) -> pd.DataFrame:
    return trade_ideas(_snap, tid)


@st.cache_data(show_spinner=False, max_entries=24)
def _offers(key: str, _snap: Snapshot, tid: int, target: str):
    return offers_for(_snap, tid, target)


@st.cache_data(show_spinner=False, max_entries=24)
def _outlook(key: str, _snap: Snapshot) -> pd.DataFrame:
    return season_outlook(_snap)


def render_tiles(snap: Snapshot, tid) -> None:
    """The four summary tiles above every in-season page."""
    if snap is None or tid is None:
        return
    tid = int(tid)
    res = start_sit(snap, tid)                  # always this week's scheduled opponent
    rec = res["recommended"]
    plan = _pickups(_snap_key(snap), snap, tid)
    stakes = _stakes(_snap_key(snap), snap, tid)
    move = headline(plan, stakes).startswith("Make")
    ol = _outlook(_snap_key(snap), snap)
    mine = ol[ol["team"].str.endswith("(you)")] if not ol.empty else ol
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Win chance", f"{100 * rec['win_prob']:.0f}%" if rec["win_prob"] is not None else "—")
    if res["opponent"] is None:
        c2.metric("Projected", f"{rec['mean']:.0f} pts", help="No opponent this week")
    else:
        c2.metric("Projected", f"{rec['mean']:.0f}–{res['opp_mean']:.0f}",
                  help="Your projection – your opponent's expected lineup")
    c3.metric("Waiver move", "Yes" if move else "Hold")
    if not mine.empty and mine.iloc[0]["playoff_%"] >= 100 and "title_%" in mine:
        c4.metric("Title odds", f"{mine.iloc[0]['title_%']:.0f}%", help=stakes.status)
    else:
        c4.metric("Playoff odds", f"{int(mine.iloc[0]['playoff_%'])}%" if not mine.empty else "—",
                  help=stakes.status)


def _need(snap, tid) -> bool:
    if snap is None:
        st.info("Connect to ESPN in **Settings** to load your league for the season.")
        return True
    if tid is None:
        st.warning("Pick **your team** in the sidebar (we couldn't match your SWID to a team owner).")
        return True
    return False


# --------------------------------------------------------------------------
def render_start_sit(snap: Snapshot, tid) -> None:
    if _need(snap, tid):
        return
    tid = int(tid)
    sched_opp = snap.opponent_of(tid)
    others = [t for t in snap.teams if t != tid]
    labels = {t: snap.team_name(t) for t in others}
    opts = ([None] if sched_opp is None else []) + others
    c1, c2 = st.columns([2, 1])
    with c1:
        opp = st.selectbox(
            f"Opponent — week {snap.week}", opts,
            index=0 if sched_opp is None else opts.index(sched_opp),
            format_func=lambda t: "No opponent — maximize points" if t is None
            else labels[t] + ("  (scheduled)" if t == sched_opp else ""),
            key=f"ss_opp_{snap.week}",
        )
    res = start_sit(snap, tid, opp, use_schedule=False)
    rec, cur = res["recommended"], res["current"]
    ch = res["changes"]

    left, right = st.columns([3, 2])
    with left:
        n = len(ch["start"])
        _section(f"Recommended lineup · {n} change{'s' if n != 1 else ''}" if n
                 else "Recommended lineup · no changes")
        st.caption(res["stance"])
        by_id = {r["player_id"]: r for r in snap.rosters.get(tid, [])}
        lu = pd.DataFrame([{
            "slot": e["slot_label"],
            "player": ("▲ " if e["player_id"] not in {c["player_id"] for c in cur["lineup"]} else "") + e["name"],
            "pos": e["pos"], "team": e["pro_team"],
            "proj": round(e["mean"], 1), "± sd": round(e["std"], 1),
            "ESPN / Sleeper / FP": source_summary(by_id.get(e["player_id"], {})),
            "status": ("🔒 locked" if e["locked"] else "") +
                      (" " + injury_label(by_id[e["player_id"]], snap) if e["player_id"] in by_id else ""),
        } for e in rec["lineup"]])
        _show(lu)
        if ch["start"]:
            st.caption("▲ = start him (not in your current ESPN lineup). Bench: "
                       + ", ".join(ch["bench"]) + ".")
        _section("Bench")
        starters = {e["player_id"] for e in rec["lineup"]}
        bench = [r for r in snap.rosters.get(tid, []) if r["player_id"] not in starters]
        bdf = pd.DataFrame([{
            "player": r["name"], "pos": r["pos"], "team": r["pro_team"],
            "proj": round(week_mean(r, snap.week, snap), 1),
            "ESPN / Sleeper / FP": source_summary(r),
            "where": "IR" if r.get("slot") == IR_SLOT else "bench",
            "injury": injury_label(r, snap),
        } for r in bench])
        if not bdf.empty:
            _show(bdf.sort_values("proj", ascending=False))

    with right:
        _section("This week's calls")
        plan = _pickups(_snap_key(snap), snap, tid)
        moves = plan[plan["verdict"].str.startswith("✅ Move")] if not plan.empty else plan
        fix = plan["roster_fix"].iloc[0] if (not plan.empty and "roster_fix" in plan.columns) else ""
        if fix:
            _card("bad", "Roster", "Fix your roster first", fix)
        if not moves.empty:
            m = moves.iloc[0]
            drop = "" if m["drop"] == "(open spot)" else f", drop {m['drop']}"
            if m.get("drop_locked"):
                drop += " (after his game's lock clears)"
            first = f"{m['ir_move']} first · " if m.get("ir_move") else ""
            _card("accent", "Waivers", f"Add {m['add']}{drop}",
                  first + f"+{m['net_gain']:.0f} pts · {int(m['confidence_%'])}% likely to help"
                  + (f" · {len(moves) - 1} more" if len(moves) > 1 else ""))
        else:
            _card("", "Waivers", "Hold your claims", "No move clears the bar")
        sug = st.session_state.get("_trade_search", {}).get((_snap_key(snap), tid))
        if sug is None:
            _card("", "Trades", "Not searched yet", "Open Trades to search the league")
        elif not sug.empty:
            t = sug.iloc[0]
            _card("warn", "Trades", f"Send {t['you_give']} for {t['you_get']}",
                  f"+{t['your_total']:.0f} pts · {t['accept_%']}% accept · {t['partner']}")
        else:
            _card("", "Trades", "Nothing worth sending", "Try Target a player on Trades")
        if opp is not None:
            vol = "volatile" if res["opp_std"] >= rec["std"] else "steady"
            filled = abs(res["opp_mean"] - res["opp_set_mean"]) >= 0.5
            _card("bad" if filled else "", "Opponent",
                  f"{snap.team_name(opp)} · {vol} (± {res['opp_std']:.0f})",
                  f"{res['opp_mean']:.0f} expected" + (
                      f" — their set lineup projects {res['opp_set_mean']:.0f}, but a bye/OUT "
                      f"starter will likely be swapped" if filled else f", from their {res['opp_source']}"))
        comp = pd.DataFrame([
            {"lineup": "Currently set", "proj": cur["mean"], "± sd": cur["std"], "win %": cur["win_prob"]},
            {"lineup": "Max projected", "proj": res["max_points"]["mean"],
             "± sd": res["max_points"]["std"], "win %": res["max_points"]["win_prob"]},
            {"lineup": "Recommended", "proj": rec["mean"], "± sd": rec["std"], "win %": rec["win_prob"]},
        ])
        comp["win %"] = (comp["win %"].fillna(0) * 100).round(0)
        st.dataframe(comp.round(1), use_container_width=True, hide_index=True)
        with st.expander(f"{snap.team_name(opp) if opp is not None else 'Opponent'}'s {res['opp_source']}"):
            odf = pd.DataFrame([{"slot": e["slot_label"], "player": e["name"], "pos": e["pos"],
                                 "proj": round(e["mean"], 1), "± sd": round(e["std"], 1)}
                                for e in res["opp_lineup"]])
            if not odf.empty:
                _show(odf)
    st.caption("Projections average ESPN, Sleeper (RotoWire) and FantasyPros consensus, "
               "then are multiplied by the chance the player suits up (Questionable ≈ 71%, "
               "Doubtful ≈ 6%). ± sd comes from his weekly scoring this season plus that "
               "chance of a zero. K and D/ST are pulled toward the position average — their "
               "week-to-week scoring is mostly noise. Players whose games have kicked off are locked.")


# --------------------------------------------------------------------------
def render_waivers(snap: Snapshot, tid) -> None:
    if _need(snap, tid):
        return
    key, tid = _snap_key(snap), int(tid)
    stakes = _stakes(key, snap, tid)
    _section("Playoff picture")
    color = {"alive": OK, "long_shot": WARN, "consolation": WARN}.get(stakes.kind, BAD)
    _banner("Where you stand", stakes.status.split(";")[0].split(" — ")[0],
            ("— " + stakes.status.split(" — ", 1)[1]) if " — " in stakes.status else
            ("— " + stakes.status.split("; ", 1)[1]) if "; " in stakes.status else "", color)
    if stakes.rules is not None:
        st.caption("League rules: " + stakes.rules.describe())
    if stakes.kind == "alive" and stakes.weights:
        st.caption("What a point is worth each week, for your title chances (1.0 = an average "
                   "remaining week): " + " · ".join(f"wk {w} ×{m:.2f}" for w, m in stakes.weights.items())
                   + ". Clinched weeks count little; playoff weeks count by how likely you are "
                   "to be playing and how close those games project. Pickups below are valued "
                   "on these weights.")
    elif stakes.kind == "consolation":
        st.caption("Only this week's consolation game counts now.")
    elif stakes.kind == "eliminated" and snap.keepers:
        st.caption("Out of the title race: pickups are judged only on next season's keeper value.")
    elif stakes.kind == "long_shot":
        st.caption("Title odds are too small to weight weeks reliably, so every remaining week "
                   "counts equally.")
    left = adds_left(snap, tid)
    if left is not None:
        st.caption(f"Adds left under the league's limits: {left}.")

    _section("Best pickups for your roster")
    st.caption("Ranked by lineup points gained (each week weighted as above) over what you "
               "could stream anyway, after dropping whoever costs you least. Byes and injuries "
               "are filled at the streaming baseline, so a kicker or defense only scores here if "
               "he's clearly better than the next free agent.")
    base = streaming_baseline(snap)
    if base:
        st.caption("Streaming baseline this week (a realistically available free agent, "
                   "less the cost of a roster move): "
                   + " · ".join(f"{p} {v:.1f}" for p, v in base.items()))
    with st.spinner("Scoring free agents and planning moves..."):
        pk = _pickups(key, snap, tid)
        blocks = _blocks(key, snap, tid)
    msg = headline(pk, stakes, left)
    color = OK if msg.startswith("Make") else WARN
    _banner("Should you make a move?", "Yes" if msg.startswith("Make") else "Hold",
            "— " + msg, color)
    claim = ("A waiver claim uses your priority only until the order resets next week (more "
             "when you're near the top)" if getattr(snap, "waiver_reset", False) else
             "On rolling waivers a claim costs your priority for the rest of the season (more "
             "when you're near the top)")
    st.caption(f"A move must add at least +{MIN_NET_GAIN:.0f} lineup points after its cost "
               f"(and ~{MIN_GAIN_PER_WEEK:.1f}/week for season-long upgrades), and be ≥60% "
               f"likely to help once projection uncertainty is accounted for. {claim}; free "
               "agents cost nothing. An open IR slot is used before anyone is dropped. Moves are "
               "planned in order, each judged against the roster after the ones before it. "
               "Waiver claims assume you win the claim.")
    if pk.empty:
        st.caption("No free agent improves your lineup right now.")
    else:
        cols = ["verdict", "confidence_%", "net_gain", "title_odds_+%", "add", "pos", "team", "status",
                "ir_move", "drop", "drop_pos", "this_wk_proj", "plays_%", "ESPN / Sleeper / FP",
                "ros_ppg", "gain_this_wk", "gain_ros", "keeper_gain", "owned_%", "inj", "why"]
        show = pk[[c for c in cols if c in pk.columns]]
        if "ir_move" in show and not show["ir_move"].astype(bool).any():
            show = show.drop(columns=["ir_move"])
        if not snap.keepers:
            show = show.drop(columns=["keeper_gain"])
        _show(show, pos_cols=("pos", "drop_pos"),
              column_config={
                  "confidence_%": st.column_config.ProgressColumn(
                      "likely to help", format="%d%%", min_value=0, max_value=100),
                  "net_gain": st.column_config.NumberColumn(
                      "net gain", help="Rest-of-season lineup points added, after the claim's cost"),
                  "gain_ros": st.column_config.NumberColumn("gain ROS", help="Before the claim's cost"),
                  "gain_this_wk": st.column_config.NumberColumn("gain this wk"),
                  "keeper_gain": st.column_config.NumberColumn(
                      "keeper +", help="Next season's keeper surplus, × your next-season weight"),
                  "ir_move": st.column_config.TextColumn("IR move first"),
                  "title_odds_+%": st.column_config.NumberColumn(
                      "title odds +", format="%.1f%%",
                      help="How much the move raises your chance of winning the title"),
              })
    if not blocks.empty:
        _section("Blocking moves")
        st.caption("Free agents your opponent this week would gain the most from. Worth it only "
                   "when what you deny them (× how active they are on waivers × what this week "
                   "counts for your title odds) plus what he does for you beats your best regular "
                   "move.")
        _show(blocks.drop(columns=["player_id"]), column_config={
            "their_gain_this_wk": st.column_config.NumberColumn("their gain this wk"),
            "denied": st.column_config.NumberColumn("denied", help="Their gain × activity × week weight"),
            "your_gain": st.column_config.NumberColumn("your gain"),
            "title_odds_+%": st.column_config.NumberColumn("title odds +", format="%.1f%%")})

    _section("League waiver activity")
    wt = waiver_table(snap)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Waiver order" + (" & FAAB" if snap.faab else "") + "**")
        if not wt.empty:
            st.dataframe(wt, use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Recent adds & drops**")
        ra = recent_activity(snap)
        if ra.empty:
            st.caption("No waiver or free-agent moves in the last two weeks.")
        else:
            st.dataframe(ra, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------
def _trade_result(snap: Snapshot, ev: dict, partner: int) -> None:
    color = OK if ev["p_my_gain"] >= 0.7 else (WARN if ev["p_my_gain"] >= 0.55 else BAD)
    _banner("Verdict", ev["verdict"].split(" — ")[0], "— " + ev["verdict"].split(" — ")[-1], color)
    m1, m2, m3, m4 = st.columns(4)
    keep = snap.keepers > 0
    m1.metric("Your gain" if keep else "Your ROS lineup", f"{ev['my_total']:+.1f} pts",
              help=f"80% range {ev['my_ros_p10']:+.0f} to {ev['my_ros_p90']:+.0f}"
              + (f". Lineup {ev['my_ros']:+.1f}, keeper value {ev['my_keep']:+.1f}." if keep else ""))
    m2.metric("Chance it helps you", f"{100 * ev['p_my_gain']:.0f}%")
    m3.metric(f"{snap.team_name(partner)} gain" if keep else f"{snap.team_name(partner)} ROS lineup",
              f"{ev['their_total']:+.1f} pts",
              help=(f"Lineup {ev['their_ros']:+.1f}, keeper value {ev['their_keep']:+.1f}." if keep else None))
    m4.metric("Accept odds (heuristic)", f"{100 * ev['accept_odds']:.0f}%")
    st.caption(f"This week: you {ev['my_week']:+.1f}, them {ev['their_week']:+.1f}.  "
               f"Trade value (ROS points above a waiver-wire player at the position): you send "
               f"{ev['value_given']:.0f}, get {ev['value_received']:.0f} — looks "
               f"{'fair' if 0.35 <= ev['fairness_to_them'] <= 0.65 else ('good' if ev['fairness_to_them'] > 0.65 else 'bad')} "
               f"to them. Depth doesn't add up to a star: two players near replacement level "
               f"are worth about nothing in a trade.")
    if ev["my_drop"] is not None:
        st.caption(f"⚠️ You'd be over the roster limit and drop **{ev['my_drop']['name']}** (counted).")
    if ev["their_drop"] is not None:
        st.caption(f"They'd need to drop **{ev['their_drop']['name']}** (counted).")


def render_trades(snap: Snapshot, tid) -> None:
    if _need(snap, tid):
        return
    tid = int(tid)
    deadline = (getattr(snap, "rules", None) or {}).get("trade_deadline_ms")
    if deadline and snap.fetched_at * 1000 > float(deadline):
        when = pd.to_datetime(float(deadline), unit="ms").strftime("%b %-d")
        _banner("Trade deadline", "Passed", f"— the league's deadline was {when}, so ESPN won't "
                "process trades. Trade search and offers are off; the evaluator still works "
                "for reference.", WARN)
        _render_evaluator(snap, tid)
        return
    _section("Trades worth proposing")
    st.caption("Searched 1-for-1, 2-for-1 and 1-for-2 deals with every team. Shown only when the "
               "trade helps you with ≥60% confidence and has a realistic shot of being accepted.")
    with st.spinner("Searching trades across the league (a few seconds)..."):
        sug = _suggestions(_snap_key(snap), snap, tid)
    if sug.empty:
        ideas = _ideas(_snap_key(snap), snap, tid)
        if ideas.empty:
            st.caption("No trade with any rival helps both lineups right now — hold, or use "
                       "Target a player below to test a specific idea.")
        else:
            st.caption("No trade clears the bar (helps you with ≥60% confidence and is likely "
                       "to be accepted). Closest ideas — both lineups gain a little by expected "
                       "value, but the edge is within projection noise. Load one into the "
                       "evaluator to see its full read.")
            st.dataframe(ideas.drop(columns=["partner_id", "give_ids", "get_ids"]),
                         use_container_width=True, hide_index=True)
            pick_i = st.selectbox("Load an idea into the evaluator", ["—"] + list(range(len(ideas))),
                                  format_func=lambda i: "—" if i == "—" else
                                  f"{ideas.iloc[i]['partner']}: give {ideas.iloc[i]['you_give']} "
                                  f"for {ideas.iloc[i]['you_get']}", key="idea_load")
            if pick_i != "—" and st.session_state.get("_idea_loaded") != pick_i:
                row = ideas.iloc[pick_i]
                st.session_state["trade_partner"] = int(row["partner_id"])
                st.session_state["trade_give"] = list(row["give_ids"])
                st.session_state["trade_get"] = list(row["get_ids"])
                st.session_state["_idea_loaded"] = pick_i
    else:
        st.dataframe(
            sug.drop(columns=["partner_id", "give_ids", "get_ids"]
                     + ([] if snap.keepers else ["your_keeper_gain"])),
            use_container_width=True, hide_index=True,
            column_config={
                "your_win_%": st.column_config.ProgressColumn("helps you", format="%d%%", min_value=0, max_value=100),
                "accept_%": st.column_config.ProgressColumn("accept odds", format="%d%%", min_value=0, max_value=100),
            },
        )
        pick = st.selectbox("Load a suggestion into the evaluator", ["—"] + list(range(len(sug))),
                            format_func=lambda i: "—" if i == "—" else
                            f"{sug.iloc[i]['partner']}: give {sug.iloc[i]['you_give']} for {sug.iloc[i]['you_get']}",
                            key="trade_load")
        if pick != "—" and st.session_state.get("_trade_loaded") != pick:
            row = sug.iloc[pick]
            st.session_state["trade_partner"] = int(row["partner_id"])
            st.session_state["trade_give"] = list(row["give_ids"])
            st.session_state["trade_get"] = list(row["get_ids"])
            st.session_state["_trade_loaded"] = pick

    _section("Target a player")
    st.caption("Pick anyone on another roster to see the offers worth making for him — "
               "and whether any is actually worth sending.")
    pool = sorted(((r, t) for t, rows in snap.rosters.items() if t != tid for r in rows),
                  key=lambda x: ros_points(x[0], snap), reverse=True)
    labels = {r["player_id"]: f"{r['name']} ({r['pos']}, {r['pro_team']}) — {snap.team_name(t)}"
              for r, t in pool}
    target = st.selectbox("Player you want", ["—"] + list(labels), key="trade_target",
                          format_func=lambda p: "—" if p == "—" else labels[p])
    if target != "—":
        with st.spinner("Building offers..."):
            offers, answer = _offers(_snap_key(snap), snap, tid, target)
        send = answer.startswith("Worth sending")
        _banner("Worth sending?", "Yes" if send else "Not really", "— " + answer,
                OK if send else BAD)
        if not offers.empty:
            st.dataframe(
                offers.drop(columns=["partner_id", "give_ids", "get_ids"]),
                use_container_width=True, hide_index=True,
                column_config={
                    "your_win_%": st.column_config.ProgressColumn(
                        "helps you", format="%d%%", min_value=0, max_value=100),
                    "accept_%": st.column_config.ProgressColumn(
                        "accept odds", format="%d%%", min_value=0, max_value=100),
                })
            st.caption("📨 worth sending · 🤞 good for you but unlikely accepted · "
                       "🤷 too uncertain to help you · ⚠️ what they'd likely take, at a cost to you")
            pick_o = st.selectbox(
                "Load an offer into the evaluator", ["—"] + list(range(len(offers))),
                format_func=lambda i: "—" if i == "—" else
                f"give {offers.iloc[i]['you_give']} for {offers.iloc[i]['you_get']}",
                key="offer_load")
            if pick_o != "—" and st.session_state.get("_offer_loaded") != (target, pick_o):
                row = offers.iloc[pick_o]
                st.session_state["trade_partner"] = int(row["partner_id"])
                st.session_state["trade_give"] = list(row["give_ids"])
                st.session_state["trade_get"] = list(row["get_ids"])
                st.session_state["_offer_loaded"] = (target, pick_o)

    _render_evaluator(snap, tid)


def _render_evaluator(snap: Snapshot, tid: int) -> None:
    _section("Trade evaluator")
    st.caption("Evaluate any offer — one you received, or one you're thinking of sending.")
    others = [t for t in snap.teams if t != tid]
    if st.session_state.get("trade_partner") not in others:
        st.session_state["trade_partner"] = others[0]
    partner = st.selectbox("Trade partner", others, format_func=snap.team_name, key="trade_partner")

    def _opts(t):
        rows = sorted(snap.rosters.get(int(t), []), key=lambda r: ros_points(r, snap), reverse=True)
        return {r["player_id"]: f"{r['name']} ({r['pos']}, {r['pro_team']})" for r in rows}

    mine, theirs = _opts(tid), _opts(partner)
    for k, pool in (("trade_give", mine), ("trade_get", theirs)):
        st.session_state[k] = [p for p in st.session_state.get(k, []) if p in pool]
    c1, c2 = st.columns(2)
    with c1:
        give = st.multiselect("You give", list(mine), format_func=mine.get, key="trade_give")
    with c2:
        get = st.multiselect("You get", list(theirs), format_func=theirs.get, key="trade_get")
    if give or get:
        with st.spinner("Evaluating..."):
            ev = evaluate_trade(snap, tid, partner, give, get)
        _trade_result(snap, ev, partner)


# --------------------------------------------------------------------------
def render_outlook(snap: Snapshot, tid) -> None:
    if snap is None:
        st.info("Connect to ESPN in **Settings** to load your league for the season.")
        return
    _section("Rest-of-season outlook")
    from draftkit.playoffs import league_rules
    st.caption(f"Week {snap.week} of {snap.final_week}. The rest of the regular season and the "
               f"playoff bracket simulated 4,000 times from each roster's bye- and injury-aware "
               f"weekly lineup strength, with a persistent error in each team's projected strength. "
               f"This week's games use the same expected lineups as Start/Sit. Seeds go by wins, "
               f"then the league's tiebreaker. " + league_rules(snap).describe())
    with st.spinner("Simulating the rest of the season..."):
        ol = _outlook(_snap_key(snap), snap)
    if not ol.empty:
        st.dataframe(
            ol, use_container_width=True, hide_index=True,
            column_config={
                "playoff_%": st.column_config.ProgressColumn("playoff odds", format="%d%%", min_value=0, max_value=100),
                "bye_%": st.column_config.NumberColumn("bye odds", format="%d%%"),
                "title_%": st.column_config.NumberColumn("title odds", format="%.1f%%"),
                "proj_weekly": st.column_config.NumberColumn(
                    "proj pts/wk", help="Best-lineup points per remaining regular-season week, as "
                                        "projected before this week's games — points already scored don't count"),
                "espn_playoff_%": st.column_config.NumberColumn("ESPN's odds", format="%d%%"),
            },
        )
    if tid is None:
        return
    _section("Your roster, rest of season")
    rows = snap.rosters.get(int(tid), [])
    df = pd.DataFrame([{
        "player": r["name"], "pos": r["pos"], "team": r["pro_team"],
        "ros_ppg": round(r["rate"], 1), "ros_pts": round(ros_points(r, snap), 0),
        "ppg_so_far": round(r["ppg"], 1) if r.get("ppg") is not None else None,
        "byes_left": ", ".join(str(w) for w in snap.remaining_weeks
                               if not snap.has_game(r["pro_team"], w)),
        "injury": injury_label(r, snap),
        "late_rest": ", ".join(f"wk {w} ×{f:.2f}" for w, f in sorted((r.get("rest") or {}).items())),
    } for r in rows])
    if not df.empty:
        if not df["late_rest"].astype(bool).any():
            df = df.drop(columns=["late_rest"])
        _show(df.sort_values("ros_pts", ascending=False), column_config={
            "late_rest": st.column_config.TextColumn(
                "late-season rest", help="Expected share of his normal output in weeks his NFL "
                "team may rest starters (seed locked or clinched with no bye to chase, in its last "
                "regular-season game), from 2017-25 nflverse data and a simulation of the NFL "
                "standings")})
