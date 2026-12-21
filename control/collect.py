"""Server side: one csv row per accepted run, written to stdout. collect.py exam|tuning"""

import csv
import json
import os
from pathlib import Path
import sys

root = Path(os.environ["DATA_ROOT"]) / "outputs/follow_rule" / sys.argv[1] / "runs"
rows = []
for path in sorted(root.glob("*/*/*/accepted.json")):
    bench, arm, route = path.parts[-4:-1]
    got = json.loads(path.read_text())
    rule = got["rule"]
    row = {"benchmark": bench, "arm": arm, "version": rule["version"], "params_file": rule["params_file"],
           "params_sha256": rule["params_sha256"][:12], "route": route, "attempt": got["attempt"],
           "attempts": len(list(path.parent.glob("attempt-*"))), "steps": rule["steps"],
           "steps_with_vehicle_ahead": rule["steps_with_vehicle_ahead"], "steps_limited": rule["steps_limited"],
           "first_limited_s": rule["first_limited_s"]}
    if bench == "hugsim":
        part = got["official"]
        row |= {"score": 100 * got["score"], "progress": 100 * part["rc"], "quality": 100 * part["pdms"],
                "no_collision": part["nc"], "drivable_area": part["dac"], "time_to_collision": part["ttc"],
                "comfort": part["c"], "score_realized": 100 * got["hdscore_realized"], "status": "",
                "sim_s": rule["steps"] * 0.25}
    else:
        folder = path.parent / got["attempt"] / f"standard_native_{route}"
        record = json.loads((folder / "result.json").read_text())["_checkpoint"]["records"][0]
        row |= {"score": got["score"], "progress": record["scores"]["score_route"],
                "quality": 100 * record["scores"]["score_penalty"], "status": got["status"],
                "sim_s": record["meta"]["duration_game"],
                "infractions": "; ".join(f"{key} {len(value)}" for key, value in record["infractions"].items()
                                         if value and key != "min_speed_infractions")}
    rows.append(row)
names = list(dict.fromkeys(name for row in rows for name in row))
writer = csv.DictWriter(sys.stdout, names, lineterminator="\n")
writer.writeheader()
writer.writerows(rows)
