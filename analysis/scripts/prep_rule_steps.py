#!/usr/bin/env python3
"""Condenses the per-step records of the car-following rule in HUGSIM (rule_steps.jsonl, one per scenario) into one row per scenario and writes inputs/control/rule_steps_by_scenario.csv, which build_rule_extra.py reads.
The raw records are not published. They were fetched from the experiment server (outputs/follow_rule/exam/runs/hugsim/{image,true}/<scenario>/.../rule_steps.jsonl); pass the folder that holds image/ and true/ as the argument. Usage: prep_rule_steps.py <folder>
Columns: n steps; limited steps in which the rule shortened the plan; limited_added of these, the steps where the car ahead is the vehicle added to the scenario (matched by the measured distance and its position in the lane); gap_med, lead_med median measured distance (m) and speed of the car ahead (m/s) when shortening; cut_med median of how many metres less the plan covers in 4 s; beyond shortened steps where the car ahead is further away than the whole plan; far, far_beyond steps with the car ahead beyond 25 m, and of these the ones further away than the whole plan; end_gap smallest distance to an added vehicle at the last step (m); end_speed speed at the last step."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

SRC, R = Path(sys.argv[1]), []
plen = lambda p: float(np.hypot(*np.diff(np.vstack([[0, 0], np.array(p)]), axis=0).T).sum())


def apart(b):
    """Smallest distance between the box of an added vehicle and the ego box (3.0 x 1.6 m, reference point at the centre), approximated by points on the box outline."""
    x, y, l, w, yaw, _ = b; c, s = np.cos(yaw), np.sin(yaw)
    q = [(a, k) for a in np.linspace(-l / 2, l / 2, 11) for k in (-w / 2, w / 2)] + [(a, k) for a in (-l / 2, l / 2) for k in np.linspace(-w / 2, w / 2, 7)]
    p = np.array([[x + c * a - s * k, y + s * a + c * k] for a, k in q])
    return float(np.hypot(np.maximum(np.abs(p[:, 0]) - 1.5, 0), np.maximum(np.abs(p[:, 1]) - .8, 0)).min())


for v in ("image", "true"):
    for f in sorted(glob.glob(str(SRC / v / "*" / "**" / "rule_steps.jsonl"), recursive=True)):
        route = Path(f).relative_to(SRC / v).parts[0]; A = [json.loads(x) for x in open(f)]; lim = [s for s in A if "limited" in s]
        # the distance measured by the image version has errors: a step counts as the added vehicle if the measured gap is within 15% (at least 2 m) of that vehicle's gap and the vehicle is ahead and within 2.5 m to the side
        hit = [any(b[0] > 0 and abs(b[1]) < 2.5 and abs(s["gap"] - (b[0] - b[2] / 2 - 1.5)) < max(2, .15 * s["gap"]) for b in s["boxes"]) for s in lim]
        med = lambda k: round(float(np.median([k(s) for s in lim])), 2) if lim else np.nan
        R.append(dict(version=v, route=route, n=len(A), limited=len(lim), limited_added=int(sum(hit)), gap_med=med(lambda s: s["gap"]), lead_med=med(lambda s: s["lead_speed"]), cut_med=med(lambda s: plen(s["plan"]) - plen(s["limited"])),
                      beyond=sum(s["gap"] > plen(s["plan"]) for s in lim), far=sum(s["gap"] > 25 for s in lim), far_beyond=sum(s["gap"] > max(25, plen(s["plan"])) for s in lim),
                      end_gap=round(min(map(apart, A[-1]["boxes"])), 2) if A[-1]["boxes"] else np.nan, end_speed=A[-1]["speed"]))
R = pd.DataFrame(R); assert (R.groupby("version").route.nunique() == 100).all() and len(R) == 200, R.groupby("version").size()
R.to_csv(Path(__file__).resolve().parent.parent / "inputs/control/rule_steps_by_scenario.csv", index=False); print(R.groupby("version")[["n", "limited", "limited_added"]].sum())
