---
name: guarded
description: Track the current DrivoR path with a local speed limit on sharp bends.
---

The harness requests the fresh reference and invokes `driving.guarded` on each frame. It estimates bend curvature from spaced samples, limits progress according to the bend and available approach distance, and interpolates along the original polyline in the current ego frame. Stops and short nominal horizons are retained. When there is no significant change or the reference cannot be interpreted, the skill requests native execution.

In CARLA, when successive frames at road speed predict almost no immediate travel but a much longer later path, hold the reference at the current one-second waypoint through the remaining samples. This keeps later acceleration from overriding the near-term braking intent. The bound clears as the near-term trajectory resumes, or once speed is low and a brief braking margin has passed.
