---
name: creep
description: Advance about one metre after the dispatcher verifies the immediate corridor is clear.
---

The harness offers creep only during a CARLA standing review when the native plan requests very little progress and local route points are available. The dispatcher must confirm the immediate corridor in the front and relevant side views. On each active frame the skill requests a fresh DrivoR plan, estimates the distance advanced from ego speed and requests braking before the remaining distance falls below its stopping margin. It uses the immediate route heading, capped at a shallow angle, and a 1.4 m/s rolling reference to release the tracker brake. It returns to native when the fresh plan commands an ordinary restart.
