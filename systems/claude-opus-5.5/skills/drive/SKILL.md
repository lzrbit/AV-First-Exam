# drive
Default behaviour, executed every frame (20 Hz CARLA, 4 Hz HUGSIM).

**Longitudinal.** DrivoR's plan gives the progress profile (cumulative arc length at the 0.5 s samples). CARLA: the profile is the minimum over DrivoR plans of the last ~0.3 s (each shifted by the distance travelled since), which removes DrivoR's stop/go flicker in queues; the plan is refreshed every 2nd frame. Optional `speed_cm_s` > 0 caps every 0.5 s segment at cap*0.5 m.

**Lateral (CARLA).** Path = navigation route from the tracker's target point (`route_xy_m[1]`) onward, later lane jumps removed, 2 m smoothing, plus a cosine convergence from the ego's lateral offset over max(6 m, 1.2 s*v) (2.2 s*v for lane-change-sized offsets). The steering is then *commanded*: pure pursuit on this path (lookahead clamp(1.0 s*v, 5, 14) m) gives a desired steer; the harness inverts the evaluator's TCP-style turn PID (kp 0.75, ki 0.75 over 40 frames, kd 0.3, tracked in state) to the error angle that produces it, clips it to |target angle| (the tracker would otherwise switch to the target), rotates the aim waypoint (pair midpoint nearest 4 m) to that angle and aligns the last trajectory segment with the target (disables the tracker's outlier override). Result: no weaving, lane changes over ~2 s instead of a 30° swerve.

**Lateral (HUGSIM).** DrivoR's own geometry (forward-only, extended along its heading).
