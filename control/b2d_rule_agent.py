"""Bench2Drive: DrivoR as in the exam (drivor_b2d_agent.py, unchanged) with the car-following rule after it.

Only DrivoR's own choice among its 64 candidates is changed, and only its progress along the same path. Settings as in
hugsim_rule.py. The rule works about the planner's reference point, 0.39 m behind the vehicle's.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

from drivor_b2d_agent import CAMERA_MOUNTS, LIDAR_REAR_M, DrivoRStandardAgent, axes
import numpy as np
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perceive import Detector, focal_length, vehicle_outlines  # noqa: E402
from rule import Follower, GapTracker, Params, outline  # noqa: E402

VERSION = os.environ["FOLLOW_RULE_VERSION"]
PARAMS_FILE = Path(os.environ["FOLLOW_RULE_PARAMS"])
SETTINGS = json.loads(PARAMS_FILE.read_text())


def get_entry_point():
    return "DrivoRFollowAgent"


class DrivoRFollowAgent(DrivoRStandardAgent):
    def start_rule(self):
        if VERSION not in ("off", "true", "image"):
            raise ValueError(f"Unknown version {VERSION}")
        self.settings = Params.load(PARAMS_FILE)
        box = CarlaDataProvider.get_hero_actor().bounding_box
        self.front = LIDAR_REAR_M + box.location.x + box.extent.x
        self.camera_x = LIDAR_REAR_M + CAMERA_MOUNTS[0][0]
        self.follower = Follower(self.settings, self.front, box.extent.y)
        self.tracker = GapTracker(**SETTINGS["tracker"], camera_to_front_m=self.front - self.camera_x)
        self.detector = Detector(self.device) if VERSION == "image" else None
        (self.directory / "rule.json").write_text(json.dumps({
            "version": VERSION, "params_file": PARAMS_FILE.name,
            "params_sha256": hashlib.sha256(PARAMS_FILE.read_bytes()).hexdigest(), **SETTINGS}, indent=2) + "\n")

    def true_vehicles(self):
        """Every other vehicle actor near the own one: boxes and velocities in the planner's frame."""
        hero = CarlaDataProvider.get_hero_actor()
        pose = hero.get_transform()
        basis = axes(pose)  # right, forward
        origin = np.array([pose.location.x, pose.location.y, pose.location.z])
        boxes, velocities = [], []
        for actor in CarlaDataProvider.get_world().get_actors().filter("vehicle.*"):
            if actor.id == hero.id:
                continue
            where = actor.get_transform()
            centre = where.transform(actor.bounding_box.location)
            offset = np.array([centre.x, centre.y, centre.z]) - origin
            if np.linalg.norm(offset[:2]) > self.settings.range_m + 20 or abs(offset[2]) > 4:
                continue  # far away, or on a bridge above or a road below
            right, forward = basis @ offset
            extent, velocity = actor.bounding_box.extent, actor.get_velocity()
            turn = -math.radians(where.rotation.yaw + actor.bounding_box.rotation.yaw - pose.rotation.yaw)
            boxes.append((forward + LIDAR_REAR_M, -right, 2 * extent.x, 2 * extent.y, turn))
            v_right, v_forward = basis @ [velocity.x, velocity.y, velocity.z]
            velocities.append((v_forward, -v_right))
        return boxes, np.array(velocities).reshape(-1, 2)

    def predict(self, input_data, nav):
        candidates, native, forward_s = super().predict(input_data, nav)
        if not hasattr(self, "follower"):
            self.start_rule()
        plan = candidates[native]
        points = np.column_stack((plan[:, 1], -plan[:, 0])).astype(np.float64)  # (right, forward) -> x forward, y left
        speed = float(input_data["SPEED"][1]["speed"])
        boxes, velocities = self.true_vehicles()
        row = {"t": self.tick_index / self.physics_hz, "speed": round(speed, 3), "plan": points.round(3).tolist(),
               "boxes": np.round([(*box, *v) for box, v in zip(boxes, velocities)], 2).tolist()}
        if VERSION == "image":  # the boxes above are only written to the log
            rgb = input_data["CAM_FRONT"][1][:, :, 2::-1]
            found = self.detector(rgb)
            row["found"] = np.round(found, 2).tolist()
            seen = vehicle_outlines(found, focal_length(math.radians(CAMERA_MOUNTS[0][3]), rgb.shape[1]),
                                    rgb.shape[1] / 2, rgb.shape[1::-1], self.camera_x, SETTINGS["picture"])
            limited, extra = self.follower.step(points, speed, seen, tracker=self.tracker,
                                                dt=self.plan_ticks / self.physics_hz)
        else:
            limited, extra = self.follower.step(points, speed, [outline(*box) for box in boxes], velocities=velocities)
        row.update(extra)
        if limited is not None and VERSION != "off":
            row["limited"] = limited.round(3).tolist()
            candidates = candidates.copy()
            candidates[native, :, 0], candidates[native, :, 1] = -limited[:, 1], limited[:, 0]
        self.log("rule_steps", row)
        return candidates, native, forward_s
