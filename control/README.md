# Control: DrivoR with a simple car-following rule

The control asks how far a plain rule gets without any agent. It runs after the frozen DrivoR planner. If a vehicle stands or drives in the corridor of the planned path and the plan would come closer to it than the Intelligent Driver Model (IDM) allows, progress along the path is limited to what IDM allows. In every other case the plan is returned untouched. The path itself is never changed, and no language model or learned driving part is involved. In Bench2Drive the rule changes only the progress along the path of DrivoR's own choice.

There are two versions with the same code and parameters:

- **Front image** (on the leaderboard): other vehicles come from a public object detector, torchvision's Faster R-CNN (ResNet-50 FPN v2) with its released COCO weights, on the current front picture. The distance comes from the size of the box, the speed from the change of that distance.
- **True distances** (under "Other settings" on the website): the boxes that the simulator itself holds.

The parameters were chosen on 112 HUGSIM scenes that the exam does not use and frozen before the exam. [`frozen.txt`](frozen.txt) lists the SHA-256 of every frozen file (20 December 2026, 22:49 China Standard Time) and the one change made afterwards: `run_b2d_rule.py` waits longer for CARLA to load a map, which does not affect driving.

| File | Content |
|---|---|
| [`rule.py`](rule.py) | The rule: IDM and the tracking of the gap |
| [`perceive.py`](perceive.py) | Vehicles from the front picture |
| [`hugsim_rule.py`](hugsim_rule.py), [`b2d_rule_agent.py`](b2d_rule_agent.py) | DrivoR with the rule in HUGSIM and in Bench2Drive |
| [`run_rule.py`](run_rule.py), [`run_b2d_rule.py`](run_b2d_rule.py) | Run one test |
| [`rule_lane.py`](rule_lane.py), [`collect.py`](collect.py) | Worker process and collection of the results on the server |
| [`params/`](params) | Parameter sets tried during tuning; [`params/frozen.json`](params/frozen.json) is the one used in the exam |
| `tuning_*.txt`, [`tuning_scenarios.json`](tuning_scenarios.json), [`tuning_table.py`](tuning_table.py), [`write_tuning_yaml.py`](write_tuning_yaml.py), [`fetch_dev_assets.py`](fetch_dev_assets.py) | The tuning scenes, the order in which they were run, and the scripts that fetch them and compare parameter sets |

These files plug into the exam code of Reward Scoring (DrivoR, `run_hugsim.py`, `drivor_b2d_agent.py` and the worker scripts), which is not part of this repository. The scores of both versions are in [`results/scores/`](../results/scores) (`control_simple-rule*.csv`); the comparison with the agents is in [`analysis/`](../analysis).
