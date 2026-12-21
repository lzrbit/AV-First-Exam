---
name: watch
description: Follow guarded driving and schedule one visual reassessment when the instruction expires.
---

Use for a developing conflict that warrants another look but does not yet warrant braking. The harness calls the guarded planner with the current nominal reference on every active frame. The first eligible frame after expiry can produce a visual_followup request. The follow-up request consumes the scheduled reassessment. A sequence of watch-only decisions can request up to two consecutive follow-ups.

After a recent merge deferral, watching preserves the deferral while navigation still requests that same lane change. The next review includes the relevant side view.
