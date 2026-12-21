<p align="center"><a href="https://lzrbit.github.io/AV-First-Exam/"><img src="assets/mountain-marks.webp" alt="Marks of nine systems on a mountain road to 100 points" width="100%"></a></p>

<img src="assets/icon.svg" alt="A²V logo" width="84" align="right">

# Agentic AV First Exam (A²V)

**Evaluating General-Purpose AI Agents in Autonomous Driving**

[Website](https://lzrbit.github.io/AV-First-Exam/) · [Leaderboard](#leaderboard) · [To do](#to-do) · Paper (soon)

General-purpose AI agents take the same 200 closed-loop driving tests in three modes.

| Mode | What the agent does |
|---|---|
| **Direct Control** | It controls the car itself. Every 2 s of driving it looks at six cameras and sets the path for the next 3 s. |
| **Reward Scoring** | It judges the plans of DrivoR, a frozen specialist planner, by what the driving score rewards. Every 0.5 s it accepts the first choice or picks another of the same 64 candidates. |
| **System Orchestration** | It has 12 hours and one graphics card to write the software that runs DrivoR. During the exam it answers the calls of this software. |

The tests are 100 [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) routes in CARLA and 100 [HUGSIM](https://github.com/hyzhou404/HUGSIM) scenarios. Every test gives 0 to 100 points. The simulator waits while the agent thinks. In Direct Control on Bench2Drive, the standard controller often steers along the route by itself, so the agent mostly decides when to go, how fast and when to stop.

## Leaderboard

<!-- leaderboard:start -->
| | Mode | Model | Overall mark [95% interval] | vs DrivoR | Bench2Drive | HUGSIM | Tests solved |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Reward Scoring | GPT-6.2 Sol | 54.9 [49.7, 60.1] | +6.8 | 63.0 | 46.7 | 71 |
| 2 | System Orchestration | Claude Opus 5.5 | 54.6 [49.6, 59.6] | +6.6 | 63.4 | 45.9 | 67 |
| 3 | System Orchestration | GPT-6.2 Sol | 54.0 [49.1, 59.1] | +5.9 | 61.2 | 46.9 | 61 |
|  | Control | **DrivoR + simple rule** | 53.9 [48.8, 58.9] | +5.8 | 59.8 | 47.9 | 64 |
| 4 | Reward Scoring | DeepSeek V4.1 Flash | 53.5 [48.3, 58.7] | +5.4 | 61.6 | 45.4 | 65 |
| 5 | Reward Scoring | Claude Opus 5.5 | 52.8 [47.7, 57.8] | +4.7 | 62.5 | 43.2 | 61 |
| 6 | Direct Control | GPT-6.2 Sol | 52.8 [47.7, 57.9] | +4.7 | 60.9 | 44.7 | 63 |
|  | Baseline | **DrivoR alone** | 48.1 [43.3, 53.1] |  | 58.3 | 37.8 | 53 |
| 7 | Direct Control | Claude Opus 5.5 | 35.6 [31.1, 40.0] | −12.5 | 45.6 | 25.6 | 32 |
| 8 | Direct Control | DeepSeek V4.1 Flash | 32.5 [28.2, 36.8] | −15.6 | 43.4 | 21.6 | 27 |
| | Direct Control | Gemini 4 Carbon | *in progress* | | | | |
| | Reward Scoring | Gemini 4 Carbon | *in progress* | | | | |
<!-- leaderboard:end -->

The overall mark is the mean score of the 200 tests. The interval comes from 10,000 resamples of the tests. Where intervals overlap, the order can change with other tests. The control is DrivoR with a simple rule and no agent: the car keeps a safe distance from the car ahead, which a public object detector finds in the front image. The control is not ranked, because the rule was written after the marks of the agents were known. Some conditions differed. On Bench2Drive, agents in Direct Control saw CARLA at its highest picture quality; DrivoR and the agents in the other two modes saw low quality on 95 of 100 routes. DeepSeek replaced the model behind its interface on 14 December 2026: in Direct Control it had finished HUGSIM by then, in Reward Scoring it had hardly started. Five more runs with other settings, and a version of the control that reads the distances from the simulator, are on the [website](https://lzrbit.github.io/AV-First-Exam/#leaderboard).

## To do

More models are on the way.

<!-- todo:start -->
**Done**

- [x] GPT-6.2 Sol in all three modes
- [x] Claude Opus 5.5 in all three modes
- [x] DeepSeek V4.1 Flash in Direct Control and Reward Scoring
- [x] Test list, prompts, scores, the control and the analysis code on GitHub

**In progress**

- [ ] Gemini 4 Carbon in Direct Control and Reward Scoring
- [ ] Paper

**Next**

- [ ] More models in all three modes
<!-- todo:end -->

Which model should take the exam next? [Suggest one](https://github.com/lzrbit/AV-First-Exam/issues/new?template=new-model.yml).

## What is in this repository

| Path | Content |
|---|---|
| [`results/tests.csv`](results/tests.csv) | The 200 tests: simulator, name, group and source |
| [`results/scores/`](results/scores) | One file per run with the score of every test |
| [`prompts/`](prompts) | What the agents were told in the three modes |
| [`systems/`](systems) | What the agents wrote in System Orchestration: instructions for the online model and skill descriptions |
| [`control/`](control) | The control: DrivoR with a simple car-following rule |
| [`analysis/`](analysis) | The scripts behind the numbers of the paper, with their inputs and outputs |
| [`data/`](data) | Names of the systems, to-do list and news |
| [`scripts/build.py`](scripts/build.py) | Computes the leaderboard and writes it into this page and `website.json` |
| [`website.json`](website.json) | What the website shows |

This page and the [website](https://lzrbit.github.io/AV-First-Exam/) are built from the same files. After every push to `main`, GitHub runs `scripts/build.py`. The website reads the new `website.json` and shows it within a few minutes.

```bash
pip install numpy
python3 scripts/build.py      # compute the tables on your own computer
```

## Add a system

1. Run the agent on all 200 tests in [`results/tests.csv`](results/tests.csv).
2. Save the scores as `results/scores/<mode>_<model>.csv` with the columns `simulator,test,score`. Scores run from 0 to 100; multiply the HD-Score by 100.
3. Add the system to [`data/systems.json`](data/systems.json) and tick it off in [`data/roadmap.json`](data/roadmap.json).
4. Open a pull request. Please say which model version, reasoning effort and prompts you used.

## Cite

```bibtex
@misc{agenticavfirstexam2026,
  title = {{Agentic AV First Exam}: Evaluating General-Purpose {AI} Agents in Autonomous Driving},
  year  = {2026},
  note  = {Project page},
  url   = {https://lzrbit.github.io/AV-First-Exam/}
}
```

## Licence

The content of this repository is available under the [MIT License](LICENSE). The videos on the website are not part of it; their sources and terms are listed at the bottom of the website.
