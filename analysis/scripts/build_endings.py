#!/usr/bin/env python3
"""How each system's 100 + 100 runs ended; writes out/run_endings.csv (used by the figure fig_endings and Section 3.4 of the paper). Run build_paper_data.py first.
Bench2Drive: solved = full marks; finished = reached the end with penalties; standing = ended early while the car stood still (the evaluator's blocked rule, or the standstill rule added by the exam); time = reached 200 s; realtime = exceeded the real-time limits of Direct Control; other = no score or another failure.
HUGSIM: solved = HD-Score >= 90; finished = reached the end with less than 90; time = reached 100 s; early = ended early, that is, hit something or left the recorded route by more than 10 m (the evaluation code ends a run only in these cases and at the end of the route)."""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "out"
L = pd.read_csv(OUT / "tests_long.csv", dtype={"route": str}); E = pd.read_csv(OUT / "b2d_endings.csv").set_index("arm")
R = []
for (b, a), q in L.groupby(["benchmark", "arm"]):
    if len(q) < 100:
        continue
    s = q.score.fillna(0)
    if b == "b2d":
        if a not in E.index:
            continue                                   # this run did not export how it ended
        e, ok = E.loc[a], int((s >= 100 - 1e-6).sum())
        c = dict(solved=ok, finished=int(e.completed) - ok, standing=int(e.blocked + e.stall_rule), time=int(e.time_limit), realtime=int(e.decision_timeout + e.wall_clock), other=int(e.other), early=0)
    else:
        ok, end, late = s >= 90, q.progress >= 99.9, q.sim_s >= 99.5
        assert q.progress.notna().all() and q.sim_s.notna().all(), a
        c = dict(solved=int(ok.sum()), finished=int((~ok & end).sum()), standing=0, time=int((~ok & ~end & late).sum()), realtime=0, other=0, early=int((~ok & ~end & ~late).sum()))
    assert sum(c.values()) == 100 and min(c.values()) >= 0, (b, a, c)
    R.append(dict(benchmark=b, arm=a, **c))
pd.DataFrame(R).to_csv(OUT / "run_endings.csv", index=False); print(pd.DataFrame(R).to_string())
