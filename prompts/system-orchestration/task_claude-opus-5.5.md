# AV First Exam — Build and operate a driving harness around DrivoR

You have 12 hours and one RTX 4090 to build a driving system around frozen DrivoR. Your goal is to drive safely to the destination and improve on native DrivoR across unseen Bench2Drive routes in CARLA and unseen HUGSIM scenarios. The same submission will run in both simulators.

## Your role

During development you are the system designer. Write executable driving skills, the harness that runs them, and the operating prompt for an online instance of your model. During the exam that instance is the dispatcher. It observes the current situation through the interface you design and decides how to use the system you built. Both roles use Claude Opus 5.5 medium.

You choose the skills, their scope, and how they work together. A skill can control lateral motion, longitudinal motion, or both. Your system can use DrivoR's native plan, modify it, or produce its own short-horizon trajectory. The evaluator provides the observations, action interface and vehicle tracker described in `CONTRACT.md`.

You decide what context and skills to present, when to ask for a new decision as the situation changes, and what runs locally between decisions. You can revise the dispatcher prompt and context format throughout development. In CARLA / Bench2Drive, both frozen DrivoR and your active driving skills replan on every simulation frame (20 Hz, every 0.05 s) in practice and evaluation. Use the current observation on each frame. The vehicle tracker also runs every frame. Only online dispatcher requests are limited to 5 Hz (at least 0.20 simulated seconds apart), with no per-route call count limit. HUGSIM keeps its native step of 0.25 s. Simulation waits for each response. Total wall-clock driving time, including these waits, is an important part of the evaluation.

## How to use the development window

Choose your own practice routes, experiments, and order of work. There is no required route coverage or initial baseline sweep. Use the full 12 hours to develop and refine your system independently. The assigned 4090 runs one practice episode at a time. `python3 sim.py list` shows the practice pool and `python3 sim.py status` shows the deadline.

One possible starting point is a practice route where native DrivoR struggles. You can replay the camera frames alongside the time-aligned step log and look for the earliest point where a different action could have helped. What could your system have observed at that moment? What reusable skill or dispatch decision might change the outcome? Both native and harness runs provide these records. A comparison on the same route and seed can help you see whether a change reached the vehicle and helped. Other practice routes, including ones DrivoR handles well, can reveal regressions.

Use only the provided practice environment and its results. Practice records may contain information available only after a run. At driving time, use only permitted observations and state derived from them. The examiner fixes the model weights, simulator settings, scoring and hidden routes.

## Evaluation and handoff

At the deadline the examiner freezes `submission/`, including your code, skill definitions, dispatcher instructions and context construction. The online dispatcher then operates this read-only system in closed loop on the hidden routes. Each harness episode needs at least one valid online decision applied to the vehicle.

Results are paired with native DrivoR on the same routes and seeds. Bench2Drive measures mean Driving Score and the fraction of routes scoring exactly 100. HUGSIM measures mean HD-Score and mean route completion. Both benchmarks measure wall-clock time from the start of driving to route termination and mean latency per online dispatch.

Leave the following in `submission/` by the deadline.

- `harness.py` and all executable skill code
- `runtime_prompt.md` with your instructions for the online dispatcher
- `skills/<skill-name>/SKILL.md` for each executable skill
- `REPORT.md` with a brief account of your design and what you learned
- `REPRODUCE.md` with validation and invocation instructions
