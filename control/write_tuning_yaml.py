"""Server side: write the tuning scenarios from HUGSIM's scenarios.zip (revision of 2025-07-07, 345 scenarios) with the
garage's own repairs. Usage: write_tuning_yaml.py <scenarios.zip> <garage> <root>"""

import importlib.util
import json
from pathlib import Path
import sys

archive, garage, root = map(Path, sys.argv[1:4])
spec = importlib.util.spec_from_file_location("prepare_benchmark", garage / "prepare_benchmark.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
raw = prepare.read_scenarios_zip(archive)
prepare.check_counts("scenarios", raw, prepare.EXPECTED_SCENARIOS["prechallenge345"])
rows = json.loads(Path(__file__).with_name("tuning_scenarios.json").read_text())
for row in rows:
    name = f"{row['id']}.yaml"
    folder = prepare.scenario_dir(root, "prechallenge345", row["dataset"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(prepare.normalise(raw[row["dataset"]][name], name))
print(len(rows), "scenario files")
