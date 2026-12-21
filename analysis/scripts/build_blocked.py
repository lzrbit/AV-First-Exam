#!/usr/bin/env python3
"""On the 23 blocked routes (accident, construction, parked car): what the DeepSeek scorer reviewed after the car had stopped. The further left a plan moves, the more often it is rejected. Run build_paper_data.py first.
The coordinates of the plans were not saved, but the scorer's reasons often state how many metres a plan moves left; this script reads that number from the text (the leftward shift of the car centre within 3 s; numbers about a car corner, the body or the route do not count).
The forward distance is read the same way. On 2026-12-21, 100 randomly drawn reasons were checked against the text (60 drawn from all, 40 from those with 1 to 2 m forward): the leftward shift was read correctly in 98; one read 1.05 m as 2.80 m (not crossing a bin below),
one read 0.36 m as 0.23 m (crossing one bin); the forward distance was right in all 40. Writes out/blocked_reviews.csv (one row per review) and out/blocked_summary.csv."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, ROOT = HERE.parent / "out", HERE.parent
BLOCK = ["Accident", "AccidentTwoWays", "ConstructionObstacle", "ConstructionObstacleTwoWays", "ParkedObstacle", "ParkedObstacleTwoWays"]
T = pd.read_csv(OUT / "tests.csv", dtype={"route": str}); blocked = T[(T.benchmark == "b2d") & T.scenario_family.isin(BLOCK)].route.tolist(); assert len(blocked) == 23
q = pd.read_csv(ROOT / "inputs/h2/decision_reasons_blocked.csv.gz", dtype={"route": str})
q = q[(q.arm == "deepseek_high") & (q.benchmark == "b2d") & (q.stage == "review") & q.route.isin(blocked)].copy(); q["decision"] = q.decision.astype(int)
d = pd.read_csv(ROOT / "inputs/h2/decisions.csv", dtype={"route": str}); d = d[(d.arm == "deepseek_high") & (d.benchmark == "b2d") & d.route.isin(blocked)]
assert len(q) == len(d) and not q.duplicated(["route", "decision"]).any()
q = q.merge(d[["route", "decision", "sim_s", "speed_mps", "accepted"]], on=["route", "decision"], validate="1:1"); q = q[(q.sim_s > 30) & (q.speed_mps < .1)].copy()

NUM = r"[+\-−–]?\d+(?:\.\d+)?"
BAD = re.compile(r"corner|footprint|overhang|front-left|front left|front-right|left-front|\bedge\b|left side|body|nose|route|waypoint|reference|centre ?line of|lane width|wide|\bpoint\b|boundary|divider|grid", re.I)
POSE = re.compile(r"[\[\(]\s*(?:x\s*[=≈~]\s*)?[~≈]?\s*(" + NUM + r")\s*m?\s*,\s*(?:y\s*[=≈~]\s*)?[~≈]?\s*(" + NUM + r")\s*m?\s*(?:,\s*(?:yaw|heading)?\s*[=≈~]?\s*(" + NUM + r")\s*(?:rad)?\s*)?[\]\)]")
YEQ = re.compile(r"\by\b\s*(?:(?:reaches|reaching|rises?|rising|increas\w+|grow\w*|is|of|up|from|to|about|only|roughly|approximately|around|near|just|under|over|=|≈|~|at)\s*)*\+?(" + NUM + r")(?:\s*m)?(?:\s*(?:to|→|–|-)\s*(?:y\s*[=≈~]\s*)?(?:about\s*|roughly\s*)?\+?(" + NUM + r")\s*m)?")
SIDE = re.compile(r"(" + NUM + r")\s*(m|cm)\b\s*(?:of\s+)?(?:to\s+(?:the\s+|its\s+)?)?(?:left(?:ward)?|lateral(?:ly)?)\b|(?:lateral|leftward|left)\s+(?:offset|shift|displacement|drift|movement|motion|deviation)\s*(?:\w+\s*){0,3}?[≈~]?\+?(" + NUM + r")\s*(m|cm)\b|(?:left|leftward)\s+(?:by|about|only|roughly|to about|by about|by only|by roughly|approximately)+\s*(" + NUM + r")\s*(m|cm)\b", re.I)
XEQ = re.compile(r"\bx\b\s*(?:(?:reaches|reaching|increas\w+|is|of|up|from|to|about|only|roughly|approximately|around|near|just|under|over|=|≈|~|at)\s*)*\+?(" + NUM + r")(?:\s*m)?(?:\s*(?:to|→|–|-)\s*(?:x\s*[=≈~]\s*)?(?:about\s*|roughly\s*)?\+?(" + NUM + r")\s*m)?")
FWD = re.compile(r"(?:advanc\w+|mov\w+|creep\w*|travel\w*|progress\w*|reach\w*|cover\w*|driv\w+|goes|rolls?)\s+(?:(?:slowly|gently|forward|ahead|straight|by|to|up|of|only|just|about|roughly|approximately|around|less|than|under|at|most|a|total|near|nearly)\s+)*[~≈]?\s*(" + NUM + r")\s*(m|cm)\b(?!\s*(?:/s|left|lateral|to the left))|(" + NUM + r")\s*(m|cm)\s+(?:forward|ahead|of forward|longitudinal)", re.I)
STILL = re.compile(r"station|stopp|motionless|near-?zero|zero|hold(?:s|ing)?\b|standstill|stand still|at rest|creep|no (?:\w+ )?(?:motion|progress|movement)|wait|negligible|barely|hardly", re.I)
num = lambda s: float(s.replace("−", "-").replace("–", "-").replace("+", ""))


def lateral(t):
    """First look for poses [x, y, heading] and "y = ..."; if there are none, look for "... m left". Skip a match if the 40 characters before it are about a car corner, the body or the route. Take the largest."""
    ok = lambda m: not BAD.search(t[max(0, m.start() - 40):m.start()])
    pose = [num(m[2]) for m in POSE.finditer(t) if ok(m)] + [num(g) for m in YEQ.finditer(t) if ok(m) for g in m.groups() if g]
    side = []
    for m in SIDE.finditer(t):
        if ok(m):
            g = [x for x in m.groups() if x]; side.append(abs(num(g[0])) * (.01 if g[1] == "cm" else 1))
    v = [x for x in pose if abs(x) < 6] or [x for x in side if abs(x) < 6]
    return max(v) if v else np.nan



def forward(t):
    """Forward distance in metres: x in poses, "x = ...", "advances ... m"; take the largest."""
    ok = lambda m: not BAD.search(t[max(0, m.start() - 40):m.start()])
    v = [num(m[1]) for m in POSE.finditer(t) if ok(m)] + [num(g) for m in XEQ.finditer(t) if ok(m) for g in m.groups() if g]
    for m in FWD.finditer(t):
        if ok(m):
            g = [x for x in m.groups() if x]; v.append(abs(num(g[0])) * (.01 if g[1] == "cm" else 1))
    v = [x for x in v if 0 <= x < 25]
    return max(v) if v else np.nan


q["left_m"] = [lateral(str(t)) for t in q.reason]; q["forward_m"] = [forward(str(t)) for t in q.reason]; q["rejected"] = 1 - q.accepted
q[["route", "decision", "sim_s", "left_m", "forward_m", "rejected"]].to_csv(OUT / "blocked_reviews.csv", index=False)
rows = []
for name, k in (("all", q), ("no number", q[q.left_m.isna()]), ("number", q[q.left_m.notna()]), ("below 0.3", q[q.left_m < .3]), ("0.3 to 0.5", q[(q.left_m >= .3) & (q.left_m < .5)]), ("0.5 or more", q[q.left_m >= .5]),
                ("forward 1 to 2, below 0.3", q[q.forward_m.between(1, 2, inclusive="right") & (q.left_m < .3)]), ("forward 1 to 2, 0.3 to 0.5", q[q.forward_m.between(1, 2, inclusive="right") & (q.left_m >= .3) & (q.left_m < .5)]),
                ("forward 1 to 2, 0.5 or more", q[q.forward_m.between(1, 2, inclusive="right") & (q.left_m >= .5)])):
    rows.append(dict(group=name, n=len(k), routes=k.route.nunique(), rejected=100 * k.rejected.mean(), rejected_by_route=100 * k.groupby("route").rejected.mean().mean()))
n = q[q.left_m.isna()]; print("No leftward shift stated:", len(n), "forward distance stated", n.forward_m.notna().sum(), "of these below 1 m: %.1f%%" % (100 * (n.forward_m.dropna() < 1).mean()), "median", n.forward_m.median(), "; of those stating neither, saying the plan stands, waits or barely moves: %.1f%%" % (100 * n[n.forward_m.isna()].reason.str.contains(STILL).mean()))
R = pd.DataFrame(rows); R.to_csv(OUT / "blocked_summary.csv", index=False); print(R.round(1).to_string())
