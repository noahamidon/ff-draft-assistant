"""Smoke test for every algorithm: python tests/smoke.py [--full]

Runs the in-season pipeline (projection model, start/sit, waivers, trades,
outlook, keepers) on the synthetic fixture and, when present, on local
snapshots of your real leagues in data/dev/*_snapshot.pkl (gitignored; see
scripts/dump_season.py), then a short mock draft. --full adds the slow
league-wide trade search. Exits non-zero on any failure.
"""

import glob
import os
import pickle
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FULL = "--full" in sys.argv
failures = 0


def step(name, fn):
    global failures
    t = time.time()
    try:
        out = fn()
        print(f"  ok   {name:<18} {time.time() - t:5.1f}s  {'' if out is None else out}")
    except Exception:  # noqa: BLE001
        failures += 1
        print(f"  FAIL {name}")
        traceback.print_exc(limit=4)


def season_checks(snap, tid):
    from draftkit.lineup import start_sit
    from draftkit.outlook import season_outlook
    from draftkit.trades import evaluate_trade, offers_for, suggest_trades
    from draftkit.waivers import headline, plan_moves

    step("start_sit", lambda: (lambda r: f"win {r['recommended']['win_prob']:.2f} "
                               f"{r['recommended']['mean']:.0f}-{r['opp_mean']:.0f}")(start_sit(snap, tid)))
    step("plan_moves", lambda: headline(plan_moves(snap, tid))[:110])
    rival = next(t for t in snap.teams if t != tid)
    target = max(snap.rosters[rival], key=lambda r: r.get("rate", 0))
    mine = max(snap.rosters[tid], key=lambda r: r.get("rate", 0))
    step("offers_for", lambda: offers_for(snap, tid, target["player_id"])[1][:110])
    step("evaluate_trade", lambda: (lambda e: f"me {e['my_total']:+.0f} them {e['their_total']:+.0f}")(
        evaluate_trade(snap, tid, rival, [mine["player_id"]], [target["player_id"]])))
    if FULL:
        step("suggest_trades", lambda: f"{len(suggest_trades(snap, tid))} suggestions")
    step("season_outlook", lambda: f"{len(season_outlook(snap))} teams")

    from draftkit.playoffs import SeasonSim, title_stakes
    from draftkit.waivers import blocking_moves

    def stakes_check():
        sim = SeasonSim(snap, n_sims=2000)
        champ = sim.run()["champ"]
        assert len(set(champ.tolist())) >= 1 and champ.min() >= 0 and champ.max() < len(snap.teams)
        st_ = title_stakes(snap, tid, sim=sim)
        assert all(v >= 0 for v in st_.weights.values()), st_.weights
        if st_.kind == "alive":
            assert abs(sum(st_.weights.values()) / len(st_.weights) - 1) < 0.01
        plan = plan_moves(snap, tid, stakes=st_)
        blocking_moves(snap, tid, st_, plan)
        return f"{st_.kind}: {st_.status} | {headline(plan, st_)[:60]}"
    step("title_stakes", stakes_check)


def main():
    from draftkit.season import apply_model, set_keepers, snapshot_from_raw
    import fixture

    print("== fixture")
    snap = snapshot_from_raw(*fixture.make(), fixture.YEAR, my_team_id=3)
    step("apply_model", lambda: apply_model(snap, snap.sources))
    season_checks(snap, 3)

    for path in sorted(glob.glob(os.path.join(ROOT, "data", "dev", "*_snapshot.pkl"))):
        print(f"== {os.path.basename(path)}")
        snap = pickle.load(open(path, "rb"))
        step("apply_model", lambda: apply_model(snap, snap.sources))
        if snap.keepers:
            step("set_keepers", lambda: set_keepers(snap, snap.keepers, snap.keeper_weight)
                 or [round(c) for c in snap.keeper_cost])
        season_checks(snap, snap.my_team_id or next(iter(snap.teams)))

    print("== scoring")

    def long_fg_week():
        from draftkit.sources import score_stats
        items = {74: 5.0, 77: 3.0, 86: 1.0}       # FG 50+ = 5, FG 40-49 = 3, PAT = 1
        line = {"fgm_50p": 2, "fgm_40_49": 2, "xpm": 3}
        wk, ssn = score_stats(line, "K", items, 1.0), score_stats(line, "K", items, 1.0, season_line=True)
        assert wk == 19 and ssn == 9, (wk, ssn)
        return f"weekly {wk:g}, season {ssn:g}"
    step("50+ FG on weekly line", long_fg_week)

    print("== draft engine")

    def mock_draft():
        from draftkit.config import LeagueConfig
        from draftkit.draft_state import DraftState
        from draftkit.projections import load_projections
        from draftkit.recommender import build_board, candidate_pool
        from draftkit.simulation import availability_until, pick_verdict, simulate_candidates
        cfg = LeagueConfig.from_yaml(os.path.join(ROOT, "config", "league.example.yaml"))
        players = load_projections(os.path.join(ROOT, "data", "projections.sample.csv"), cfg)
        state = DraftState(config=cfg, my_team=3)
        while not state.is_my_turn():
            state.record_pick(build_board(state, players, cfg, team=state.current_team).iloc[0].to_dict())
        cands = candidate_pool(state, players, cfg, 5)
        sim = simulate_candidates(state, players, cfg, candidates=cands, n_sims=20, seed=1)
        avail = availability_until(state, players, cfg, state.my_pick_after_next(),
                                   cands["player_id"].tolist(), n_sims=30)
        return f"{pick_verdict(sim).get('label')} · {len(avail)} availability reads"
    step("mock draft", mock_draft)

    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
