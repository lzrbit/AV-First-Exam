#!/usr/bin/env python3
"""What share of the official test sets the 200 tests cover: the 220 Bench2Drive routes (the 220 records of H1) and the 345 HUGSIM scenarios released before the challenge (inputs/official_hugsim_345.txt, list taken from the official archive scenarios_pre345.zip).
Writes out/coverage.csv: for each type, how many are in the exam, how many are official, and the share."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
T = pd.read_csv(ROOT / "out/tests.csv", dtype=str)
rows = []
h = pd.read_csv(ROOT / "inputs/h1/high_b2d.csv", dtype={"route": str}); h = h[h.model == "Sol"].drop_duplicates("route")
ex = set(T[T.benchmark == "b2d"].route); assert len(h) == 220 and ex <= set(h.route)
for g, d in h.groupby("scenario_group"): rows.append(("b2d", g, d.route.isin(ex).sum(), len(d)))
rows.append(("b2d", "all", len(ex), len(h))); fam = h.groupby("scenario_family").route.apply(lambda r: r.isin(ex).any()); rows.append(("b2d", "families", int(fam.sum()), len(fam)))
rows.append(("b2d", "towns", h[h.route.isin(ex)].town.nunique(), h.town.nunique()))
a = [x.strip() for x in open(ROOT / "inputs/official_hugsim_345.txt") if x.strip()]; ex = set(T[T.benchmark == "hugsim"].route); assert len(a) == len(set(a)) == 345 and ex <= set(a)
o = pd.DataFrame({"name": a}); o["mode"] = o.name.str.extract(r"-(easy|medium|hard|extreme)-(\d\d)$").agg("_".join, axis=1); o["scene"] = o.name.str.replace(r"-(easy|medium|hard|extreme)-\d\d$", "", regex=True); o["exam"] = o.name.isin(ex)
for g, d in o.groupby("mode"): rows.append(("hugsim", g, d.exam.sum(), len(d)))
rows += [("hugsim", "all", len(ex), 345), ("hugsim", "scenes", o[o.exam].scene.nunique(), o.scene.nunique())]
R = pd.DataFrame(rows, columns=["benchmark", "type", "exam", "official"]); R["share"] = (100 * R.exam / R.official).round(3); R.to_csv(ROOT / "out/coverage.csv", index=False); print(R.to_string())
s = pd.read_csv(ROOT / "inputs/h1/high_b2d.csv", dtype={"route": str}); b = set(T[T.benchmark == "b2d"].route)
print(s.assign(exam=s.route.isin(b)).groupby(["model", "exam"]).ds.agg(["size", "mean"]).round(2))
