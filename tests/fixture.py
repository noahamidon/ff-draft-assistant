"""Synthetic ESPN-shaped league payloads for offline tests (no real data).

make(seed, n_teams) returns (league, player_cards, free_agents, pro_schedule,
transactions) in the shapes draftkit.season.snapshot_from_raw expects.
"""

import random
import time

YEAR, WEEK = 2026, 5
SLOTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "7": 1, "16": 1, "17": 1, "20": 6, "21": 1}
ELIG = {1: [0, 7, 20, 21], 2: [2, 3, 23, 7, 20, 21], 3: [4, 3, 5, 23, 7, 20, 21],
        4: [6, 5, 23, 7, 20, 21], 5: [17, 20, 21], 16: [16, 20, 21]}
BASE = {1: 20, 2: 14, 3: 13, 4: 9, 5: 8, 16: 7}
_LABEL = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}


def _player(pid, pos_id, rnd, team_id, inj="ACTIVE", bye=None):
    base = BASE[pos_id] * rnd.uniform(0.4, 1.4)
    stats = []
    for w in range(1, WEEK):
        if bye == w:
            continue
        pts = max(0, rnd.gauss(base, base * 0.5))
        stats.append({"seasonId": YEAR, "statSourceId": 0, "statSplitTypeId": 1,
                      "scoringPeriodId": w, "appliedTotal": pts, "stats": {"3": 1}})
    stats.append({"seasonId": YEAR, "statSourceId": 1, "statSplitTypeId": 1, "scoringPeriodId": WEEK,
                  "appliedTotal": 0 if bye == WEEK else base * rnd.uniform(.8, 1.2)})
    n_left = sum(1 for w in range(WEEK, 18) if w != bye)   # in-season split 0 is rest-of-season
    stats.append({"seasonId": YEAR, "statSourceId": 1, "statSplitTypeId": 0, "scoringPeriodId": 0,
                  "appliedTotal": base * n_left, "appliedAverage": base, "stats": {"210": n_left}})
    return {"id": pid, "fullName": f"P{pid} {_LABEL[pos_id]}", "defaultPositionId": pos_id,
            "eligibleSlots": ELIG[pos_id], "proTeamId": team_id, "injuryStatus": inj,
            "ownership": {"percentOwned": rnd.uniform(0, 100)}, "stats": stats}


def make(seed=0, n_teams=10):
    rnd = random.Random(seed)
    pid = iter(range(1001, 100000))
    byes = {t: 5 + (t % 6) for t in range(1, 35)}
    comp = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 5, 16]
    teams = []
    for t in range(1, n_teams + 1):
        entries = []
        for i, pos in enumerate(comp):
            pt = rnd.randint(1, 30)
            p = _player(next(pid), pos, rnd, pt, bye=byes[pt],
                        inj=rnd.choice(["ACTIVE"] * 12 + ["QUESTIONABLE", "OUT", "INJURY_RESERVE"]))
            slot = {0: 0, 1: 7, 2: 2, 3: 2, 4: 23, 7: 4, 8: 4, 12: 6, 14: 17, 15: 16}.get(i, 20)
            entries.append({"playerId": p["id"], "lineupSlotId": slot, "playerPoolEntry": {"player": p}})
        wins = rnd.randint(0, 4)
        teams.append({"id": t, "name": f"Team {t}", "abbrev": f"T{t}",
                      "owners": ["{ME-SWID}" if t == 3 else f"{{O{t}}}"],
                      "record": {"overall": {"wins": wins, "losses": 4 - wins, "ties": 0,
                                             "pointsFor": rnd.uniform(400, 600), "pointsAgainst": 500}},
                      "waiverRank": t, "transactionCounter": {"acquisitionBudgetSpent": rnd.randint(0, 60),
                                                              "acquisitions": 3, "drops": 3, "trades": 0},
                      "currentSimulationResults": {"playoffPct": rnd.random()}, "roster": {"entries": entries}})
    sched, ids = [], list(range(1, n_teams + 1))
    for p in range(1, 15):
        rot = ids[:1] + ids[1:][p % (n_teams - 1):] + ids[1:][:p % (n_teams - 1)]
        for i in range(n_teams // 2):
            sched.append({"matchupPeriodId": p, "home": {"teamId": rot[i], "totalPoints": 100},
                          "away": {"teamId": rot[-1 - i], "totalPoints": 90},
                          "winner": "HOME" if p < WEEK else "UNDECIDED", "playoffTierType": "NONE"})
    league = {"scoringPeriodId": WEEK, "status": {"currentMatchupPeriod": WEEK, "finalScoringPeriod": 17},
              "settings": {"name": "Fixture League", "size": n_teams, "rosterSettings": {"lineupSlotCounts": SLOTS},
                           "scoringSettings": {"scoringItems": [{"statId": 53, "points": 1}]},
                           "draftSettings": {"keeperCount": 0, "pickOrder": ids},
                           "scheduleSettings": {"matchupPeriodCount": 14, "playoffTeamCount": 4,
                                                "matchupPeriods": {str(i): [i] for i in range(1, 18)}},
                           "acquisitionSettings": {"isUsingAcquisitionBudget": True, "acquisitionBudget": 100,
                                                   "waiverOrderReset": True}},
              "teams": teams, "schedule": sched}
    fas = {"players": []}
    for _ in range(120):
        pos, pt = rnd.choice([1, 2, 2, 3, 3, 3, 4, 5, 16]), rnd.randint(1, 30)
        p = _player(next(pid), pos, rnd, pt, bye=byes[pt])
        for s in p["stats"]:
            s["appliedTotal"] *= 0.6
        fas["players"].append({"player": p, "status": rnd.choice(["FREEAGENT", "WAIVERS"])})
    now = time.time() * 1000
    pro = {"settings": {"proTeams": [
        {"id": t, "byeWeek": byes[t],
         "proGamesByScoringPeriod": {str(w): [{"date": now + 86400000 * (w - WEEK) + 3600000,
                                               "homeProTeamId": t, "awayProTeamId": (t % 34) + 1}]
                                     for w in range(1, 18) if w != byes[t]}}
        for t in range(1, 35)]}}
    some = teams[0]["roster"]["entries"][5]["playerId"]
    txns = [{"transactions": [
        {"id": "a", "type": "WAIVER", "status": "EXECUTED", "teamId": 2, "scoringPeriodId": WEEK,
         "bidAmount": 12, "processDate": now,
         "items": [{"type": "ADD", "playerId": some, "toTeamId": 2},
                   {"type": "DROP", "playerId": 99999, "fromTeamId": 2}]}]}]
    return league, {"players": []}, fas, pro, txns
