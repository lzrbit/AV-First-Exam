# Analysis

These scripts compute the numbers, tables and figure data of the Agentic AV First Exam paper from the results of every run. They write the CSV files in [`out/`](out); the files there were made this way and give the numbers in the paper.

## Run

We used Python 3.12.2 with numpy 2.4.1, pandas 3.0.3 and scipy 1.17.1.

```bash
pip install numpy==2.4.1 pandas==3.0.3 scipy==1.17.1
python3 analysis/scripts/build_paper_data.py   # first: the others read out/tests.csv and out/tests_long.csv
python3 analysis/scripts/build_extra.py
python3 analysis/scripts/build_endings.py
python3 analysis/scripts/build_stepin.py
python3 analysis/scripts/build_coverage.py
python3 analysis/scripts/build_review.py
python3 analysis/scripts/build_audit.py        # after build_endings.py
python3 analysis/scripts/build_blocked.py
python3 analysis/scripts/build_rule.py
python3 analysis/scripts/build_rule_extra.py   # after build_rule.py
```

The commands are written for the repository root, but each script finds its files relative to its own location, so any directory works. All resampling uses seed 0, so every run writes the same files. The whole set takes about a minute and a half on a laptop.

## Names in the files

| Name | Meaning |
|---|---|
| `h1`, `driver_*` | Direct Control |
| `h2`, `critic_*` | Reward Scoring |
| `h3`, `engineer_*` | System Orchestration |
| `drivor_a` to `drivor_e` | Five runs of DrivoR alone (`a` to `d` at 4 Hz, `e` at 20 Hz). Each Reward Scoring and System Orchestration arm is compared with the DrivoR run of the same protocol (`own_native`) |
| `sol`, `opus`, `deepseek`, `gemini` | GPT-6.2 Sol, Claude Opus 5.5, DeepSeek V4.1 Flash, Gemini 4 Carbon (`critic_gemini` has only 19 HUGSIM runs and is not in the main comparison) |
| `_high`, `_low` | The same model at another reasoning effort |
| `b2d`, `hugsim` | Bench2Drive (CARLA) and HUGSIM |

`out/arms.csv` lists every arm with its mode, model, effort, protocol, own DrivoR run and whether it is in the main comparison (`main`). The input tables keep the names used during the runs, and `build_paper_data.py` maps them to the names above. For example, `native_collab` and `native_ours` in `inputs/h2` are `drivor_a` and `drivor_b`; in `inputs/h3`, `native` is DrivoR alone and `harness` the orchestrated system.

## Scripts

| Script | Computes | Writes to `out/` |
|---|---|---|
| `build_paper_data.py` | One row per arm and test; the score of every arm with 95% intervals; paired comparisons with sign-flip tests and Holm correction; scores by test group; tests solved; model and simulated time; the gap between models in each mode; complementarity; variation between DrivoR runs; differences in the overall mark over all 200 tests; decisions per test; gain split into progress and quality; correlations of per-test scores; Bench2Drive infractions and endings; HUGSIM sub-scores | `arms`, `tests`, `tests_long`, `summary`, `paired`, `groups`, `group_diffs`, `solved_union`, `solved_matrix`, `thinking_time`, `model_spread`, `complementarity`, `drivor_repeats`, `overall_diffs`, `spread_by_role`, `decisions_by_kind`, `gain_decomposition`, `score_correlation`, `b2d_events`, `b2d_endings`, `hugsim_components` |
| `build_extra.py` | Tests never solved; how obstacle routes ended; totals; DeepSeek before and after its model version changed; share of the HUGSIM gain from slow-car scenarios; driver scores on subsets of tests; cars standing still; precision of the comparisons (the gain 100 tests can detect); one DrivoR run against the others; tests solved with equal numbers of runs; cut-in runs; obstacle families; driver reruns and dates; static obstacles | `never_solved`, `standstill_critic_deepseek`, `obstacle_waiting`, `totals`, `deepseek_versions`, `slow_car_share`, `driver_subsets`, `standing_by_route`, `standing`, `precision`, `drivor_single_vs_rest`, `solved_equal_runs`, `cut_in_runs`, `obstacle_families`, `driver_reruns`, `driver_first_attempts`, `driver_real_time_limits`, `driver_dates`, `static_obstacles`, `after_standstill` |
| `build_endings.py` | How the 100 + 100 runs of each arm ended | `run_endings` |
| `build_stepin.py` | Where the agents step in: plans rejected by the DeepSeek scorer and steps off DrivoR's plan in the system orchestrated by Sol, by test type and difficulty | `stepin_by_test`, `stepin_by_type`, `stepin_corr`, `stepin_by_time`, `stepin_gain` |
| `build_coverage.py` | Share of the official Bench2Drive and HUGSIM test sets that the 200 tests cover | `coverage` |
| `build_review.py` | Further single numbers (name, value) | `review_numbers` |
| `build_audit.py` | Further single numbers with interval, P value and number of tests | `audit_numbers` |
| `build_blocked.py` | What the DeepSeek scorer reviewed on the 23 blocked routes after the car stopped; reads the leftward shift and forward distance of each plan from the scorer's written reason | `blocked_reviews`, `blocked_summary` |
| `build_rule.py` | The control: DrivoR with a simple car-following rule, compared with DrivoR and the agents | `rule_runs`, `rule_compare`, `rule_diffs`, `rule_overall`, `rule_summary`, `rule_share` |
| `build_rule_extra.py` | Further single numbers of the control (name, value) | `rule_numbers` |

`prep_b2d_plans.py`, `prep_review_reasons.py` and `prep_rule_steps.py` made three of the input tables from data that are not in this repository (see below). They show how; they cannot be run from here.

## Inputs

| Path | Content |
|---|---|
| `inputs/h1/` | Direct Control: one row per run (`main_*` main setting, `high_*` high effort, `pilot_ab_*` pilot runs), the scores of every setting per test (`*_scores`), and every attempt with the reasons for reruns (`all_attempts`) |
| `inputs/h2/` | Reward Scoring: one row per run (`*_runs`) and per test (`*_by_route`); one row per review of the DeepSeek and Gemini scorers (`decisions`) and their totals (`decision_stats`); the server fingerprints in DeepSeek's replies, which date its model change (`deepseek_fingerprints`); two tables cut from unpublished data (below) |
| `inputs/h3/` | System Orchestration: one row per run of the orchestrated systems and of DrivoR alone (`*_runs`), and statistics of their logs (`leg_log_stats`) |
| `inputs/control/` | The control: one row per run (`runs_exam`), scores on the scenarios used to set the rule's parameters (`tuning_scores`), and a per-scenario summary of the rule's step logs (`rule_steps_by_scenario`) |
| `inputs/official_hugsim_345.txt` | The 345 HUGSIM scenarios released before the challenge |
| `inputs/hugsim_added_cars.csv` | The car that each HUGSIM test adds to its scene: position, heading, speed and behaviour, as set in the scenario files. No script here reads it. |

## Not published

Three sources are not in this repository. They are raw logs or large tables of which the analysis needs only a small part. The scripts read that part instead and give the same results.

- **Raw run logs of Reward Scoring** (25 MB of server logs). `build_extra.py` needs only the time, speed and position of each plan in the 200 counted Bench2Drive runs of DrivoR alone (`drivor_b`) and the DeepSeek scorer. They are in `inputs/h2/b2d_plans.csv.gz`, exactly as logged (made by `prep_b2d_plans.py`).
- **All written reasons of the scorers** (34,358 rows). `build_blocked.py` reads the 7,860 reviews of the DeepSeek scorer on the 23 blocked Bench2Drive routes, which are in `inputs/h2/decision_reasons_blocked.csv.gz` (made by `prep_review_reasons.py`).
- **Step logs of the control rule in HUGSIM** (one file per scenario and version). `build_rule_extra.py` reads their per-scenario summary `inputs/control/rule_steps_by_scenario.csv` (made by `prep_rule_steps.py`).
