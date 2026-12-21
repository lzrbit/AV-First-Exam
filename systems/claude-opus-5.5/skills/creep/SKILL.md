# creep
CARLA only. Advance along the route path at `speed_cm_s` (default 150 cm/s, accel <= 1.5 m/s^2) even when DrivoR keeps a stationary plan. Used after a `stuck` event when the lane ahead is visibly clear (DrivoR frozen at a junction / after a stop). Cannot steer around obstacles.
