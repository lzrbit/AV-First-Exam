#!/usr/bin/env python3
"""Cuts from the full table of reasons written by the H2 scorers (34,358 rows, not published) the rows that build_blocked.py reads:
the DeepSeek scorer (arm deepseek_high), Bench2Drive, review stage, on the 23 blocked routes. Writes inputs/h2/decision_reasons_blocked.csv.gz.
Run build_paper_data.py first. Usage: prep_review_reasons.py <full table of reasons, decision_reasons.csv.gz>"""
import gzip, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BLOCK = ["Accident", "AccidentTwoWays", "ConstructionObstacle", "ConstructionObstacleTwoWays", "ParkedObstacle", "ParkedObstacleTwoWays"]
T = pd.read_csv(ROOT / "out/tests.csv", dtype={"route": str}); blocked = T[(T.benchmark == "b2d") & T.scenario_family.isin(BLOCK)].route.tolist(); assert len(blocked) == 23
q = pd.read_csv(sys.argv[1], dtype={"route": str})
q = q[(q.arm == "deepseek_high") & (q.benchmark == "b2d") & (q.stage == "review") & q.route.isin(blocked)]
with open(ROOT / "inputs/h2/decision_reasons_blocked.csv.gz", "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=2) as z:
    z.write(q.to_csv(index=False).encode())
print(len(q), "rows")
