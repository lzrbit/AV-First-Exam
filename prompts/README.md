# Prompts

What the agents were told in the exam, word for word. The model names in the files are those of the exam.

## Direct Control

| File | Content |
|---|---|
| [`direct-control/bench2drive.txt`](direct-control/bench2drive.txt), [`direct-control/hugsim.txt`](direct-control/hugsim.txt) | Driving instructions. The two differ only where they describe the car, its state and the navigation command. |
| [`direct-control/waypoint_schema.json`](direct-control/waypoint_schema.json) | The reply: waypoints `{t, x, y}` |
| [`direct-control/example_bench2drive.json`](direct-control/example_bench2drive.json), [`direct-control/example_hugsim.json`](direct-control/example_hugsim.json) | One decision of GPT-6.2 Sol in each simulator: request and reply. The picture of the request, a 2 × 3 mosaic of the six cameras, is not included. |

At every decision the model receives the instructions, a short JSON (decision interval, decision number, simulation time, speed and acceleration, navigation command) and the camera mosaic, in a new session without earlier messages.

| Model | Interface | Instructions | Reply format | Tools |
|---|---|---|---|---|
| GPT-6.2 Sol | Codex app-server (codex-cli 0.167.0-alpha.4.1) | Developer instructions of the thread | Output schema | Read-only sandbox, no web search |
| Claude Opus 5.5 | Claude Code without interface (2.1.330) | Appended to the system prompt | `--json-schema` | None |
| DeepSeek V4.1 Flash | Chat completions API | System message | JSON mode, schema in the message | None |

## Reward Scoring

| File | Content |
|---|---|
| [`reward-scoring/bench2drive_1_review.txt`](reward-scoring/bench2drive_1_review.txt) | Review DrivoR's first choice: accept it, or reject it with a reason |
| [`reward-scoring/bench2drive_2_reselect.txt`](reward-scoring/bench2drive_2_reselect.txt) | After a rejection: choose one of the 64 candidates, the first choice included |
| [`reward-scoring/hugsim_1_review.txt`](reward-scoring/hugsim_1_review.txt), [`reward-scoring/hugsim_2_reselect.txt`](reward-scoring/hugsim_2_reselect.txt) | The same for HUGSIM. Only the paragraph about the score differs. |

With each prompt the model receives five views of the scene, with the footprint of DrivoR's first choice drawn in pink on a 5 m grid, and the timed poses of that choice, or of all candidates when it reselects. It replies with `accept`, `reason` and `inspected_images`, or with `candidate_id`, `reason` and `inspected_images`.

## System Orchestration

| File | Content |
|---|---|
| [`system-orchestration/task_gpt-6.2-sol.md`](system-orchestration/task_gpt-6.2-sol.md), [`system-orchestration/task_claude-opus-5.5.md`](system-orchestration/task_claude-opus-5.5.md) | The task for the 12 hours of development |
| [`system-orchestration/contract_gpt-6.2-sol.md`](system-orchestration/contract_gpt-6.2-sol.md), [`system-orchestration/contract_claude-opus-5.5.md`](system-orchestration/contract_claude-opus-5.5.md) | The interface and the rules of the exam: observation, actions, online calls and limits |

The two versions differ only in the name of the model. What the agents wrote is in [`systems/`](../systems).
