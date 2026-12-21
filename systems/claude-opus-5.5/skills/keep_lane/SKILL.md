# keep_lane
CARLA only; offered to the dispatcher only when `CFG["lc_dispatch"]` is True (default False).
Postpones a commanded lane change. Holds the ego at a fixed lateral offset from the route's
final lane: the offset is measured when the skill starts, and lane jumps in `route_xy_m` are
summed, so the hold survives the route switching to the new lane. The path is shaped through
the tracker model like `drive`, and an optional `speed_cm_s` cap applies.
Practice result: it fixed the StaticCutIn collision (car alongside), but slowing down on
highway exits let faster cars from behind (invisible to the front cameras) hit the ego, so
the lane-change dispatch is off by default.
