---
name: center
description: Apply a gradual lateral correction in a visibly clear route lane.
---

Select for lane drift with a visible clear lane in the direction of the correction. The harness requests the fresh DrivoR plan and invokes `driving.RouteCenter.center` on every active frame. It projects the native points onto the permitted local route and blends toward their projections. The correction is limited to 0.85 m per waypoint and preserves stationary samples. The skill falls back to guarded driving when route hints are absent or the expected path is poorly aligned.
