#!/usr/bin/env python3
"""Extracts from the raw H2 run logs the part that build_extra.py (sections 7 and 15) uses, and writes inputs/h2/b2d_plans.csv.gz.
For the counted attempt of each Bench2Drive route of the two arms run by us (folder native = drivor_b, folder deepseek = critic_deepseek),
one row per plan: simulated time (s), speed (m/s) and position (x, y in m). The rows keep the order of the raw logs.
The raw logs are not published: they are a tar archive of the run folders (runs/b2d/<folder>/<route>/accepted.json names the counted
attempt; runs/b2d/<folder>/<route>/<attempt>/.../plans.jsonl has one JSON line per plan). Usage: prep_b2d_plans.py <raw archive>"""
import gzip, json, sys, tarfile
from pathlib import Path
import pandas as pd

acc, plans = {}, {}
with tarfile.open(sys.argv[1]) as t_:
    for m in t_:
        if "/b2d/" not in m.name:
            continue
        q_ = m.name.split("/"); i = q_.index("b2d")
        if m.name.endswith("accepted.json"):
            acc[(q_[i + 1], q_[i + 2])] = json.load(t_.extractfile(m))["attempt"]
        elif m.name.endswith("plans.jsonl"):
            plans[(q_[i + 1], q_[i + 2], q_[i + 3])] = [json.loads(x) for x in t_.extractfile(m).read().decode().splitlines()]
rows = []
for (folder, route), attempt in acc.items():          # build_extra.py goes through the routes in this order
    for x in plans[(folder, route, attempt)]:
        assert len(x["pose_xy"]) == 2 and all(isinstance(v, float) for v in (x["sim_s"], x["speed_mps"], *x["pose_xy"]))
        rows.append(dict(folder=folder, route=route, attempt=attempt, sim_s=x["sim_s"], speed_mps=x["speed_mps"], pose_x=x["pose_xy"][0], pose_y=x["pose_xy"][1]))
out = Path(__file__).resolve().parent.parent / "inputs/h2/b2d_plans.csv.gz"
with open(out, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=4) as z:
    z.write(pd.DataFrame(rows).to_csv(index=False).encode())
print(len(acc), "attempts,", len(rows), "plans")
