"""HUGSIM: DrivoR as in the exam (run_hugsim.py --arm native, unchanged) with the car-following rule after it.

Same arguments as run_hugsim.py. FOLLOW_RULE_VERSION is "off" (DrivoR alone, log only), "true" (the simulator's own
boxes) or "image" (front picture only). FOLLOW_RULE_PARAMS is the parameter file.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
H2 = Path(os.environ["H2_REPO"]) / "h2"
sys.path[:0] = [str(H2 / "standard_100"), str(H2 / "sparse_b2d")]
import run_hugsim as R  # noqa: E402

sys.path.insert(0, str(HERE))
from perceive import Detector, focal_length, vehicle_outlines  # noqa: E402
from rule import Follower, GapTracker, Params, outline  # noqa: E402

VERSION = os.environ["FOLLOW_RULE_VERSION"]
PARAMS_FILE = Path(os.environ["FOLLOW_RULE_PARAMS"])
SETTINGS = json.loads(PARAMS_FILE.read_text())
LOG = int(os.environ.get("FOLLOW_RULE_LOG", 0))  # tuning scenes only. 1: detections in every version, 2: also the pictures
if VERSION not in ("off", "true", "image"):
    raise ValueError(f"Unknown version {VERSION}")


def true_vehicles(info):
    """The added cars in the own frame (x forward, y left): outlines, and rows of x, y, length, width, yaw, height."""
    ex, ey, _, _, _, _, eyaw = info["ego_box"]
    cos, sin = math.cos(eyaw), math.sin(eyaw)
    rows = []
    for x, y, _, w, l, h, yaw in info["obj_boxes"]:
        dx, dy = x - ex, y - ey
        rows.append((cos * dx + sin * dy, -sin * dx + cos * dy, l, w, yaw - eyaw, h))
    return [outline(*row[:5]) for row in rows], rows


def rule_policy(policy, to_plan, critic, folder, period_s, **kwargs):
    inner = wrap(policy, to_plan, critic, folder, period_s, **kwargs)
    params = Params.load(PARAMS_FILE)
    folder = Path(folder)
    (folder / "rule.json").write_text(json.dumps({
        "version": VERSION, "params_file": PARAMS_FILE.name,
        "params_sha256": hashlib.sha256(PARAMS_FILE.read_bytes()).hexdigest(), **SETTINGS}, indent=2) + "\n")
    steps = folder / "rule_steps.jsonl"
    steps.write_text("")
    detector = Detector() if VERSION == "image" or LOG else None
    memory = {}

    def drive(obs, info):
        plan = inner(obs, info)
        points = np.column_stack((plan[:, 1], -plan[:, 0])).astype(np.float64)  # (right, forward) -> x forward, y left
        speed, dt = float(info["ego_velo"]), float(info["dt"])
        _, _, _, width, length, _, _ = info["ego_box"]
        if not memory:
            memory["follower"] = Follower(params, length / 2, width / 2)
            memory["tracker"] = GapTracker(**SETTINGS["tracker"], camera_to_front_m=length / 2)
        outlines, boxes = true_vehicles(info)
        row = {"t": round(float(info["timestamp"]), 3), "speed": round(speed, 3),
               "plan": points.round(3).tolist(), "boxes": np.round(boxes, 3).tolist()}
        seen = None
        if detector is not None:  # the camera sits at the reference point of the own box
            rgb = policy.last_raw_imgs["CAM_FRONT"]
            camera = info["cam_params"]["CAM_FRONT"]["intrinsic"]
            found = detector(rgb)
            seen = vehicle_outlines(found, focal_length(camera["fovx"], rgb.shape[1]), camera["cx"],
                                    rgb.shape[1::-1], 0.0, SETTINGS["picture"])
            row["found"] = np.round(found, 2).tolist()
            if LOG > 1:
                Image.fromarray(rgb).save(folder / f"front_{len(list(folder.glob('front_*.jpg'))):04d}.jpg", quality=85)
        limited = None
        if VERSION == "image":
            limited, extra = memory["follower"].step(points, speed, seen, tracker=memory["tracker"], dt=dt)
        else:
            absolute = np.array([box[:2] for box in info["obj_boxes"]]).reshape(-1, 2)
            before = memory.get("absolute")
            moved = np.zeros_like(absolute) if before is None or len(before) != len(absolute) else (absolute - before) / dt
            memory["absolute"] = absolute
            eyaw = info["ego_box"][6]
            turn = np.array([[math.cos(eyaw), -math.sin(eyaw)], [math.sin(eyaw), math.cos(eyaw)]])
            limited, extra = memory["follower"].step(points, speed, outlines, velocities=moved @ turn)
        row.update(extra)
        if VERSION == "off":
            limited = None
        if limited is not None:
            row["limited"] = limited.round(3).tolist()
        with steps.open("a") as stream:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        if limited is None:
            return plan
        return np.column_stack((-limited[:, 1], limited[:, 0])).astype(plan.dtype)

    return drive


wrap = R.wrap_policy
R.wrap_policy = rule_policy
if __name__ == "__main__":
    R.main()
