# Runtime and development tools

Submit `submission/harness.py` with `decide(observation, state)`. The sandbox supports Python 3 and Pillow. It has no network or persistent writable storage, a 1-second deadline per call, and a 256 MiB address-space limit. Carry state in the returned JSON, up to 16 KiB. The first call in an episode starts with null state. A frozen submission runs in both simulators. Place the instructions for your online scheduler in `submission/runtime_prompt.md` (UTF-8, up to 12,000 bytes).

## Observation

- `simulator`, `step`, `sim_time_s` identify the environment and causal time. In CARLA, step increases by one every 0.05 s. DrivoR, local planning, active skills and PID run every frame at 20 Hz in practice and evaluation. Use the current observation to replan each frame, including between online calls. HUGSIM steps every 0.25 s. `time_points_s` gives the required trajectory samples, every 0.5 seconds after the current observation, with six samples in CARLA and eight in HUGSIM.
- `ego` contains speed in m/s and available acceleration in the ego frame. Coordinates are `[forward_m, left_m]` relative to the ego now. `navigation` contains permitted local hints when available, and may be empty.
- `images` is a mapping from camera name to base64 JPEG. Current front cameras may be present. Validation can provide an empty mapping. Camera images are in memory during execution and are discarded after the decision.
- `native_plan` is normally null at the start of the step. It is populated only in the response to a request for a fresh plan. `previous_output` records the preceding step's output source and whether DrivoR was called. It is null on the first step.

## Return an action

Return an object with `action`, optional `state`, and optional `skills_used` (up to 16 skill names representing actual calls).

- `{"action":"request_native"}` exposes the current frame’s DrivoR plan and invokes your code once more on this same observation. In CARLA DrivoR has already run once on this frame. In HUGSIM the request runs it on demand. The returned state is passed to the second invocation. A step can request at most one model inference.
- `{"action":"native"}` executes the native plan, invoking DrivoR if it has not run on this step.
- `{"action":"speed","speed_mps":[...]}` supplies a longitudinal speed reference. Provide one value per half-second interval, in the range 0–50 m/s. The adapter applies it along DrivoR’s nominal geometry, invoking DrivoR if needed. The tracker holds the final point if the reference runs out.
- `{"action":"trajectory","trajectory":[[forward_m,left_m], ...]}` supplies the complete trajectory to the tracker. Supply one pair for each time in `time_points_s`, in the current ego frame with positive left. The first sample is at +0.5 s. Each coordinate must be a finite number between -150 and 150 metres. You can produce it directly or after requesting the native plan. This action controls both path geometry and progress along the path. No projection onto the native path or extra DrivoR call is performed.
- `{"action":"hold"}` requests a stationary reference for this step. DrivoR still runs on every CARLA frame, including during a hold.

A timeout or malformed output is logged as an invalid decision and falls back to native behavior. The score-side metadata distinguishes an explicit native action from an invalid fallback, and records model calls, skill use, trajectory, speed and hold outputs, and latency.

## Online scheduler

Return `{"action":"request_dispatch","event":"…","state":…}` when your system needs a high-level decision. Optional `context` is a causal JSON summary, at most 4 KiB. Optional `skills` maps up to eight available skill names to short descriptions. Offered skill names must match directories under `submission/skills/` containing a `SKILL.md`. Choose the runtime names and descriptions yourself. Optional `cameras` selects from `CAM_FRONT`, `CAM_FRONT_LEFT`, and `CAM_FRONT_RIGHT`, defaulting to the front view.

The harness defines the structure and meaning of its `context` and skill descriptions. Document that format in `runtime_prompt.md`. The evaluator adds the standard observation and supplies the fixed action schema for the online response.

The evaluator synchronously calls Claude Opus 5.5 medium with your frozen runtime prompt, the current observation, your event context, and the preceding online decision if any. There is no per-route call count limit. The maximum request rate is 5 Hz in simulated time, with a minimum interval of 0.20 s (four CARLA frames). A request may start on any frame when eligible. The native HUGSIM step permits up to 4 Hz. Each online call has a 30-second wall-clock deadline. The route clock includes online waits. The tool logs usage and actual execution. During the call, simulation time waits. The online instance receives a nominal DrivoR reference when the current step has already requested it.

The online response chooses native execution, hold, a longitudinal speed cap, or an offered skill. It sets a duration of one to eight scheduling intervals, starting on the request frame. One interval is four consecutive CARLA frames (0.20 s) or one HUGSIM frame (0.25 s). While a decision is active there is no new dispatch request. A selected skill receives each new frame and replans on every frame, including all four frames of a CARLA interval. A direct decision is applied by the evaluator and remains active for that interval. A skill decision re-enters your callback with `observation.online_decision` set to the structured instruction, so your code can execute the selected behavior against each current observation. It can request DrivoR if the native plan is still null, or emit a local runtime action. Only one native inference is allowed for the whole step, including before dispatch. The decision object contains `action`, `skill`, `speed_cm_s`, `steps` and `reason`. Skill names match `[a-z][a-z0-9_-]{0,63}`. Online calls use only the current permitted data and submitted skill names. Each submitted harness episode must execute at least one valid online decision to qualify as a main-version episode.

## Development runner

Use `python3 sim.py list` to see the allowed routes. Submit a native or harness closed-loop run with `python3 sim.py submit <carla|hugsim> <route> --variant <native|harness>`. Use `python3 sim.py status <run-id> --wait 120` to check completion. The runtime collects the official score, evaluator outcome details where available, and aggregate execution metrics.

## Practice episode record

Each completed practice episode, native or harness, returns `results/<run-id>/trace/steps.jsonl.gz` with one JSON row per local planning frame. In CARLA, episode/drivor_ticks.jsonl and episode/tick_audit.json also give the frame and inference counts. A row gives simulated time, ego speed and acceleration, the navigation hint, the executed output source and plan, the DrivoR reference when it was computed, your harness actions, skills and speed outputs, the returned state when it changed, and any error. The row also gives evaluator-side ground truth that the harness does not receive at runtime: the ego pose, agents and objects within 50 m in ego coordinates `[forward_m, left_m]`, the traffic-light state at the ego in CARLA, and the applied control in CARLA. Online decisions are in `online_score_metrics.json`, keyed by step. The record supports development analysis. The runtime observation is unchanged.

Camera frames stay on the development worker: one JPEG of the three front cameras every eight CARLA frames (0.40 s) or two HUGSIM frames (0.50 s), labelled with time, speed and output source. Run `python3 sim.py frames <run-id> --from-s A --to-s B` to copy up to 200 seconds of frames to `results/<run-id>/trace/frames/`, then `python3 sim.py status <request-id> --wait 120`. Fetched frames share a local cache of 1.5 GiB. When the cache is full, the frames fetched least recently are removed first and can be fetched again. Point clouds are not archived.

A submission is snapshotted for each harness request. Limit the submission to 128 regular files and 8 MiB in total. Keep scratch files outside it in /tmp. Use `python3 sim.py validate` to validate both simulator schemas. The development budget and final submission rules are in `SIM_STATUS.md`. If the examiner freezes at the deadline, leave the final version in `submission/` until the window closes.
