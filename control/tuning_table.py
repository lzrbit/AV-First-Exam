"""Mac side: the tuning scenarios and their scores. Usage: tuning_table.py <output of collect.py tuning> <output csv>

One row per tuning scenario; a column is <version>_<parameter set>_margin<metres>, "drivor" is DrivoR without the rule.
Prints the choice: mean over the two versions on the 41 scenarios with a car ahead (slow or standing)."""

import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
runs = pd.read_csv(sys.argv[1])
scenarios = pd.DataFrame(json.loads((HERE / "tuning_scenarios.json").read_text()))
margins = {path.name: json.loads(path.read_text())["rule"]["margin_m"] for path in (HERE / "params").glob("*.json")}
runs["column"] = ["drivor" if r.version == "off" else f"{r.version}_{r.params_file.split('.')[0].removesuffix('-m0')}_margin{margins[r.params_file]:g}"
                  for r in runs.itertuples()]
assert not runs.duplicated(["route", "column"]).any()
table = scenarios.rename(columns={"id": "scenario"}).merge(
    runs.pivot(index="route", columns="column", values="score").round(2), left_on="scenario", right_index=True, how="left")
first = ["scenario", "dataset", "scene", "type", "drivor", "image_treiber_margin0", "true_treiber_margin0"]
table = table[first + sorted(c for c in table if c not in first)].sort_values(["type", "scenario"])
table.to_csv(sys.argv[2], index=False)
slow, standing = table[table.type.isin(["medium_01", "medium_02"])], table[table.type == "medium_00"]
print(len(table), "scenarios,", table.scene.nunique(), "scenes;", len(slow), "slow car,", len(standing), "standing car")
for name in ("treiber", "pdm", "hugsim"):
    both = [pd.concat([slow[f"{v}_{name}_margin0.2"], standing[f"{v}_{name}_margin0"]]) for v in ("image", "true")]
    assert all(len(x) == 41 and x.notna().all() for x in both)
    print(f"{name:8s} image {both[0].mean():.2f}  true {both[1].mean():.2f}  mean {(both[0].mean() + both[1].mean()) / 2:.2f}")
print(f"DrivoR   {pd.concat([slow.drivor, standing.drivor]).mean():.2f}")
final = table[["drivor", "image_treiber_margin0", "true_treiber_margin0"]]
for label, pick in (("slow car", table.type.isin(["medium_01", "medium_02"])), ("other 88", ~table.type.isin(["medium_01", "medium_02"])), ("all", table.type.notna())):
    print(label, final[pick].mean().round(1).to_dict(), final[pick].notna().sum().to_dict())
