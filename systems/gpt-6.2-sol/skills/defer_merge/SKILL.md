---
name: defer_merge
description: Delay a lane change briefly when the adjacent gap is occupied.
---

Select only after confirming an occupied target gap and sufficient space to remain briefly in the current lane. The dispatcher receives the intended side and front-side camera during a lane-change review. On each frame, the skill uses the fresh native reference, curbs motion toward the intended adjacent lane and limits forward progress while honoring nominal braking. The harness asks for a follow-up if navigation continues to call for the lane change.
