"""Injury-type-aware availability: how long a player is likely out, by what's hurt.

Fit on nflverse injury reports + box scores, 2017-2025: 1,524 episodes of a
fantasy-relevant player (7+ PPR points per game beforehand) first listed
Questionable / Doubtful / Out with a body part. For each, the number of his
team's games he went on to miss (Kaplan-Meier, censored at season end), and
his scoring on return relative to healthy players of the same position and
level over the same span (so regression to the mean isn't charged to the
injury). Body-part curves are shrunk toward the pooled curve with the weight
of {PRIOR} episodes; groups with fewer than 10 episodes use the pooled curve.

Findings that drive the model:
  * "Out" usually means several games: on average about 2 (concussion) to 4
    (foot/toe); half of hamstring/knee/ankle Outs miss 3+.
  * Questionable odds depend on the injury: hamstring/quad ~60% play, groin/
    hip ~80%; ~1 in 6 hamstring Questionables misses 2+ games.
  * The first game back runs ~86% of normal after an Out (~76% after
    Doubtful); by games 2-3 he's back to ~98%.

The body part comes from Sleeper's player record (injury_body_part, notes).
"""

from __future__ import annotations

import re
from typing import List, Optional

PRIOR = 30

# P(total consecutive games missed >= k), k = 1..10, for an episode that
# starts with the player listed Out (or Doubtful).
OUT_SURV = {
    "pooled": [0.995, 0.705, 0.493, 0.314, 0.219, 0.177, 0.162, 0.153, 0.112, 0.112],
    "ankle": [0.991, 0.743, 0.536, 0.328, 0.230, 0.171, 0.149, 0.147, 0.082, 0.082],
    "back_neck": [0.977, 0.637, 0.486, 0.351, 0.267, 0.214, 0.206, 0.200, 0.175, 0.175],
    "calf": [0.997, 0.721, 0.469, 0.239, 0.179, 0.113, 0.103, 0.097, 0.071, 0.071],
    "concussion": [0.990, 0.600, 0.327, 0.209, 0.142, 0.114, 0.110, 0.108, 0.097, 0.097],
    "foot_toe": [0.998, 0.754, 0.548, 0.410, 0.327, 0.251, 0.217, 0.166, 0.146, 0.146],
    "groin_hip": [0.998, 0.663, 0.467, 0.337, 0.257, 0.239, 0.206, 0.202, 0.185, 0.185],
    "hamstring": [0.998, 0.735, 0.522, 0.236, 0.178, 0.119, 0.114, 0.111, 0.082, 0.082],
    "hand_arm": [0.997, 0.755, 0.603, 0.380, 0.259, 0.207, 0.200, 0.195, 0.096, 0.096],
    "knee": [0.999, 0.746, 0.563, 0.386, 0.252, 0.229, 0.207, 0.204, 0.153, 0.153],
    "other": [0.997, 0.803, 0.606, 0.487, 0.331, 0.303, 0.293, 0.287, 0.074, 0.074],
    "quad": [0.996, 0.732, 0.552, 0.384, 0.157, 0.126, 0.116, 0.109, 0.080, 0.080],
    "ribs": [0.997, 0.731, 0.511, 0.248, 0.161, 0.136, 0.127, 0.121, 0.097, 0.097],
    "shoulder": [0.998, 0.648, 0.368, 0.228, 0.156, 0.121, 0.116, 0.085, 0.070, 0.070],
}
# Same, for an episode that starts Questionable (k=1 is "misses this game").
Q_SURV = {
    "pooled": [0.288, 0.124, 0.068, 0.047, 0.040, 0.029, 0.024, 0.021, 0.015, 0.015],
    "ankle": [0.305, 0.145, 0.097, 0.072, 0.071, 0.069, 0.052, 0.028, 0.027, 0.027],
    "back_neck": [0.263, 0.147, 0.106, 0.099, 0.097, 0.052, 0.050, 0.049, 0.047, 0.047],
    "calf": [0.252, 0.116, 0.069, 0.059, 0.038, 0.032, 0.030, 0.028, 0.025, 0.025],
    "concussion": [0.292, 0.080, 0.042, 0.019, 0.016, 0.012, 0.010, 0.008, 0.006, 0.006],
    "foot_toe": [0.290, 0.105, 0.066, 0.059, 0.046, 0.032, 0.030, 0.029, 0.027, 0.027],
    "groin_hip": [0.202, 0.083, 0.026, 0.021, 0.020, 0.018, 0.016, 0.016, 0.014, 0.014],
    "hamstring": [0.385, 0.174, 0.080, 0.048, 0.028, 0.008, 0.006, 0.005, 0.004, 0.004],
    "hand_arm": [0.276, 0.114, 0.049, 0.040, 0.037, 0.033, 0.031, 0.029, 0.027, 0.027],
    "illness": [0.249, 0.072, 0.038, 0.031, 0.029, 0.025, 0.023, 0.022, 0.021, 0.021],
    "knee": [0.312, 0.140, 0.065, 0.043, 0.042, 0.023, 0.005, 0.004, 0.003, 0.003],
    "quad": [0.366, 0.174, 0.105, 0.066, 0.063, 0.058, 0.056, 0.054, 0.007, 0.007],
    "ribs": [0.268, 0.078, 0.033, 0.023, 0.019, 0.014, 0.012, 0.010, 0.007, 0.007],
    "shoulder": [0.285, 0.146, 0.084, 0.034, 0.032, 0.018, 0.017, 0.016, 0.015, 0.015],
}

FIRST_GAME_BACK = {"OUT": 0.86, "DOUBTFUL": 0.76, "INJURY_RESERVE": 0.86}   # x normal scoring
IR_MIN_GAMES = 4                                                  # NFL IR minimum

_GROUPS = [("concussion", r"concuss|head"), ("hamstring", r"hamstring"), ("ankle", r"ankle"),
           ("knee", r"knee|acl|mcl|meniscus|patella"), ("achilles", r"achilles"), ("calf", r"calf"),
           ("quad", r"quad|thigh"), ("groin_hip", r"groin|hip|pelvis|abdom|core|oblique"),
           ("foot_toe", r"foot|toe|heel|plantar"),
           ("shoulder", r"shoulder|collarbone|clavicle|pectoral|chest"),
           ("back_neck", r"back|neck|spine"), ("ribs", r"rib"),
           ("hand_arm", r"hand|wrist|finger|thumb|elbow|forearm|arm"),
           ("illness", r"illness|ill|flu|covid|virus")]


def injury_group(body_part: Optional[str]) -> Optional[str]:
    s = str(body_part or "").lower()
    if not s or s in ("nan", "none", "undisclosed"):
        return None
    for g, pat in _GROUPS:
        if re.search(pat, s):
            return g
    return "other"


def _surv(table: dict, group: Optional[str], k: int) -> float:
    """P(games missed >= k) (k >= 0), extrapolating past the table with its
    last step's hazard."""
    s = table.get(group or "pooled") or table["pooled"]
    if k <= 0:
        return 1.0
    if k <= len(s):
        return s[k - 1]
    last, prev = s[-1], s[-2] if len(s) > 1 else 1.0
    h = last / prev if prev > 0 else 0.0
    return last * h ** (k - len(s))


def play_curve(status: str, group: Optional[str], missed: int, n_games: int) -> List[float]:
    """P(he plays) in each of his team's next n_games games (index 0 = this
    week), given his status now and how many games of this absence he has
    already missed."""
    status = (status or "ACTIVE").upper()
    if status == "QUESTIONABLE":
        # D = games missed starting now; he misses game j if D >= j+1
        return [1.0 - _surv(Q_SURV, group, j + 1) for j in range(n_games)]
    if status not in ("OUT", "DOUBTFUL", "INJURY_RESERVE"):
        return [1.0] * n_games
    m = max(int(missed), 0)
    floor = m + 1                              # he's out this game too
    if status == "INJURY_RESERVE":
        floor = max(floor, IR_MIN_GAMES)
    base = _surv(OUT_SURV, group, floor)
    out = []
    for j in range(n_games):
        g = m + j                              # this game's index within the absence
        if g < floor:
            out.append(0.0)
        else:                                  # back by game g: D <= g
            out.append(1.0 - _surv(OUT_SURV, group, g + 1) / base if base > 0 else 1.0)
    return out


def first_back_probs(curve: List[float]) -> List[float]:
    """P(game j is his first game back), from a play curve."""
    out, prev = [], 0.0
    for p in curve:
        out.append(max(p - prev, 0.0))
        prev = max(prev, p)
    return out
