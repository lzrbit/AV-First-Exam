"""A plain car-following rule around a frozen planner: no language model, no learned driving part.

The planner's path is never changed. If a vehicle stands or drives in the corridor of the planned path and the plan
would come closer to it than the desired gap of the Intelligent Driver Model (IDM), progress along the path is limited
to what IDM allows. In every other case the plan is returned untouched.

Frame: x forward, y left, in metres, origin at the vehicle's reference point. Plan points are DT apart, the first one
DT in the future. Both simulators and both versions (front picture, true distance) use this file and one parameter file.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

DT = 0.5  # s between two points of a plan, in both simulators


@dataclass(frozen=True)
class Params:
    # IDM
    gap_m: float           # gap that is kept at standstill
    headway_s: float       # time headway
    accel_mps2: float      # IDM acceleration
    decel_mps2: float      # IDM comfortable deceleration
    max_decel_mps2: float  # strongest deceleration that the rule asks for
    # which vehicle counts as "ahead in the same lane"
    margin_m: float        # added to half of the own width on both sides of the planned path
    range_m: float         # vehicles further ahead than this are ignored

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text())["rule"])


class PlannedPath:
    """The planned points as a line from the reference point, continued straight beyond the last point."""

    def __init__(self, points, range_m):
        points = np.vstack(([0.0, 0.0], np.asarray(points, dtype=np.float64)[:, :2]))
        line = [points[0]]
        for point in points[1:]:  # points that are almost on top of each other have no direction
            if np.linalg.norm(point - line[-1]) >= 0.1:
                line.append(point)
        line = np.array(line)
        travelled = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        self.travelled = travelled[1:]  # planned distance at each time
        length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        if length < 1.0:  # (almost) standing: look straight ahead
            line = np.array([[0.0, 0.0], [range_m, 0.0]])
        else:
            far = np.flatnonzero(np.linalg.norm(line[-1] - line, axis=1) >= min(1.0, length / 2))
            start = line[far[-1]] if len(far) else line[-2]  # a path that turns back on itself has no far point
            direction = (line[-1] - start) / np.linalg.norm(line[-1] - start)
            line = np.vstack((line, line[-1] + direction * range_m))
        self.line = line
        self.step = np.diff(line, axis=0)
        self.length = np.linalg.norm(self.step, axis=1)
        self.at_vertex = np.concatenate(([0.0], np.cumsum(self.length)))

    def project(self, points):
        """Distance along the path and signed distance from it (left positive) of each point."""
        points = np.asarray(points, dtype=np.float64)[:, None, :]
        along = np.einsum("pij,ij->pi", points - self.line[:-1], self.step) / self.length ** 2
        low = np.where(np.arange(len(self.step)) == 0, -np.inf, 0.0)  # points behind the reference point stay behind
        along = np.clip(along, low, 1.0)
        offset = points - (self.line[:-1] + along[..., None] * self.step)
        nearest = np.argmin(np.linalg.norm(offset, axis=-1), axis=1)
        rows = np.arange(len(points))
        offset, step = offset[rows, nearest], self.step[nearest]
        side = np.sign(step[:, 0] * offset[:, 1] - step[:, 1] * offset[:, 0])
        return self.at_vertex[nearest] + along[rows, nearest] * self.length[nearest], side * np.linalg.norm(offset, axis=1)

    def point(self, distance):
        i = np.clip(np.searchsorted(self.at_vertex, distance, side="right") - 1, 0, len(self.step) - 1)
        return self.line[i] + ((distance - self.at_vertex[i]) / self.length[i])[:, None] * self.step[i]

    def direction(self, distance):
        i = int(np.clip(np.searchsorted(self.at_vertex, distance, side="right") - 1, 0, len(self.step) - 1))
        return self.step[i] / self.length[i]


def outline(x, y, length, width, yaw, spacing=0.5):
    """Points along the edge of a vehicle box."""
    n, m = max(2, math.ceil(length / spacing) + 1), max(2, math.ceil(width / spacing) + 1)
    u, v = np.linspace(-length / 2, length / 2, n), np.linspace(-width / 2, width / 2, m)
    edge = np.vstack([np.column_stack((u, np.full(n, side * width / 2))) for side in (-1, 1)]
                     + [np.column_stack((np.full(m, end * length / 2), v)) for end in (-1, 1)])
    cos, sin = math.cos(yaw), math.sin(yaw)
    return edge @ np.array([[cos, sin], [-sin, cos]]) + [x, y]


def vehicle_ahead(path, outlines, front_m, half_width_m, params):
    """(index, gap) of the nearest vehicle in the corridor of the planned path, or None.

    ``front_m`` is the distance from the reference point to the own front bumper. A vehicle that is already beside
    the own one (its nearest point in the corridor lies behind the bumper) is not ahead.
    """
    best = None
    for index, points in enumerate(outlines):
        along, beside = path.project(points)
        inside = np.abs(beside) <= half_width_m + params.margin_m
        if not inside.any():
            continue
        gap = float(along[inside].min()) - front_m
        if -0.5 <= gap <= params.range_m and (best is None or gap < best[1]):
            best = index, gap
    return best


def desired_gap(speed, lead_speed, params):
    """IDM's desired gap."""
    closing = speed * (speed - lead_speed) / (2 * math.sqrt(params.accel_mps2 * params.decel_mps2))
    return params.gap_m + max(0.0, speed * params.headway_s + closing)


def idm_progress(gap, lead_speed, speed, horizon_s, params, dt=0.05):
    """Distance covered at each plan time by an IDM driver behind a vehicle that keeps its speed. The planner's own
    plan stands for the free road, so IDM's term for the desired speed is left out."""
    progress, out, per_point = 0.0, [], round(DT / dt)
    for k in range(round(horizon_s / dt)):
        room = max(gap + lead_speed * k * dt - progress, 0.1)
        accel = params.accel_mps2 * (1 - (desired_gap(speed, lead_speed, params) / room) ** 2)
        speed = max(0.0, speed + max(accel, -params.max_decel_mps2) * dt)
        progress += speed * dt
        if (k + 1) % per_point == 0:
            out.append(progress)
    return np.array(out)


def limit(points, path, speed, gap, lead_speed, params):
    """The plan with its progress limited behind a vehicle, or None when it keeps the desired gap by itself."""
    planned = path.travelled
    times = DT * np.arange(1, len(planned) + 1)
    speeds = np.diff(planned, prepend=0.0) / DT
    gaps = gap + lead_speed * times - planned
    if all(g >= desired_gap(v, lead_speed, params) for g, v in zip(gaps, speeds)):
        return None
    allowed = np.minimum(planned, idm_progress(gap, lead_speed, speed, times[-1], params))
    # Standing still: both simulators take headings from the points, so they stay 1 mm apart along the path.
    allowed = np.maximum(allowed, 0.001 * np.arange(1, len(planned) + 1))
    if (allowed >= planned - 1e-6).all():
        return None
    out = np.array(points, dtype=np.float64)
    out[:, :2] = path.point(allowed)
    return out


class Follower:
    """One episode: chooses the vehicle ahead and limits each plan. ``sense`` gives (outlines, speeds or None)."""

    def __init__(self, params, front_m, half_width_m):
        self.params, self.front_m, self.half_width_m = params, front_m, half_width_m

    def step(self, points, speed, outlines, velocities=None, tracker=None, dt=None):
        """``velocities``: true (vx, vy) of each vehicle in the current frame. Without them ``tracker`` estimates the
        speed of the vehicle ahead from the measured gaps. Returns (plan or None, log row)."""
        path = PlannedPath(points, self.params.range_m)
        ahead = vehicle_ahead(path, outlines, self.front_m, self.half_width_m, self.params)
        row = {"measured_gap": None if ahead is None else round(ahead[1], 3)}
        if tracker is not None:
            state = tracker.update(None if ahead is None else ahead[1], speed, dt)
            gap, lead_speed = state if state is not None else (None, None)
        elif ahead is not None:
            gap = ahead[1]
            lead_speed = max(0.0, float(np.dot(velocities[ahead[0]], path.direction(gap + self.front_m))))
        else:
            gap = None
        if gap is None:
            return None, row
        row.update(index=None if ahead is None else ahead[0], gap=round(float(gap), 3), lead_speed=round(float(lead_speed), 3))
        return limit(points, path, speed, gap, lead_speed, self.params), row


class GapTracker:
    """Constant-speed Kalman filter over the measured gap: it smooths the gap and estimates the lead vehicle's speed."""

    def __init__(self, noise_share, noise_floor_m, lead_accel_mps2, start_speed_sd, hold_s, jump_share, jump_floor_m,
                 camera_to_front_m, start_speed_share):
        self.noise_share, self.noise_floor_m = noise_share, noise_floor_m
        self.lead_accel, self.start_sd = lead_accel_mps2, start_speed_sd
        self.hold_s, self.jump_share, self.jump_floor = hold_s, jump_share, jump_floor_m
        self.camera_to_front, self.start_share = camera_to_front_m, start_speed_share
        self.state = None

    def noise(self, gap):
        return max(self.noise_floor_m, self.noise_share * (max(gap, 0.0) + self.camera_to_front)) ** 2

    def update(self, gap, speed, dt):
        if self.state is not None:
            move = np.array([[1.0, dt], [0.0, 1.0]])
            self.state = move @ self.state - [speed * dt, 0.0]
            push = np.array([dt ** 2 / 2, dt]) * self.lead_accel
            self.cov = move @ self.cov @ move.T + np.outer(push, push)
            self.unseen += dt
        if gap is None:
            if self.state is not None and self.unseen > self.hold_s + 1e-6:
                self.state = None
        elif self.state is None or abs(gap - self.state[0]) > max(
                self.jump_floor, self.jump_share * (max(gap, 0.0) + self.camera_to_front)):
            self.state = np.array([gap, speed * self.start_share])  # another vehicle: start again
            self.cov = np.diag([self.noise(gap), self.start_sd ** 2])
            self.unseen = 0.0
        else:
            gain = self.cov[:, 0] / (self.cov[0, 0] + self.noise(gap))
            self.state = self.state + gain * (gap - self.state[0])
            self.cov = self.cov - np.outer(gain, self.cov[0])
            self.unseen = 0.0
        if self.state is None:
            return None
        return float(self.state[0]), float(max(0.0, self.state[1]))
