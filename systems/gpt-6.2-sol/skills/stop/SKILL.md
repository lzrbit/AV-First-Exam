---
name: stop
description: Request a stationary reference for an immediate visible conflict.
---

The harness invokes this behavior on each frame of an active stop instruction. It returns the contract's hold action. CARLA continues to run the frozen model on every frame. After expiry the harness returns to current-frame local planning and its event scheduler.
