---
name: yield
description: Limit nominal approach speed to 2.5 m/s through a potential conflict.
---

The harness requests the fresh reference and invokes `driving.yield_to_traffic` on each frame. It applies a longitudinal upper bound to new nominal progress and follows the current DrivoR polyline. A nominal stop stays a stop. A missing or unusable reference produces a stationary reference until the next frame. Use the stop skill if any forward motion is unsafe.
