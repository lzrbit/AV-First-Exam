"""What the rule knows about other vehicles.

Front picture: torchvision's Faster R-CNN (ResNet-50 FPN v2) with its released COCO weights, unchanged, on the same
current front picture that the critics receive. The distance comes from the size of the box and one assumed vehicle
size; the speed comes from the change of that distance (rule.GapTracker).
True distance: the boxes that the simulator itself holds (hugsim_rule.py, b2d_rule_agent.py).
"""

import math

import numpy as np

KINDS = {3: "car", 6: "car", 8: "car", 2: "cycle", 4: "cycle"}  # COCO: car, bus, truck; bicycle, motorcycle


class Detector:
    def __init__(self, device="cuda"):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

        self.torch, self.device = torch, torch.device(device)
        with self.own_random_state():  # HUGSIM's other cars draw from torch's generator: leave it alone
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            self.model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.3).to(self.device).eval()

    def own_random_state(self):
        devices = [self.torch.cuda.current_device()] if self.device.type == "cuda" else []
        return self.torch.random.fork_rng(devices=devices)

    def __call__(self, rgb):
        """Rows of (x1, y1, x2, y2, score, COCO class) for road vehicles."""
        torch = self.torch
        with self.own_random_state(), torch.inference_mode():
            image = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1).float() / 255
            found = self.model([image])[0]
        rows = torch.column_stack((found["boxes"], found["scores"], found["labels"].float())).cpu().numpy()
        return rows[[int(label) in KINDS for label in rows[:, 5]]] if len(rows) else rows.reshape(0, 6)


def vehicle_outlines(boxes, focal, centre_x, image_size, camera_x, params):
    """Where the vehicles in the picture stand: the edges that face the camera, as points (x forward, y left).

    Every vehicle is taken to have one assumed width, height and length (``params["car"]``, ``params["cycle"]``) and to
    stand parallel to the own one. Straight ahead it then shows only its rear, so distance = focal * width / box width.
    Beside the camera axis the box also holds the side that faces the axis, whose far end is one length further away;
    both unknowns, distance and lateral offset, still follow from the two ends of the box. The height of the box is used
    only where its width cannot be: for a vehicle that is cut off at the left or right edge of the picture, and for a
    box wider than any parallel vehicle (``across_ratio``), which stands across.
    """
    image_width, image_height = image_size
    edge = 0.01 * image_width  # boxes end a few pixels before the edge of the picture
    outlines = []
    for x1, y1, x2, y2, score, label in boxes:
        if score < params["min_score"]:
            continue
        width, height, length = params[KINDS[int(label)]]
        on_left = (x1 + x2) / 2 < centre_x
        inner, outer = (centre_x - x2, centre_x - x1) if on_left else (x1 - centre_x, x2 - centre_x)
        side = max(inner, 0.0)  # pixels between the camera axis and the box
        by_width = (focal * width + side * length) / (x2 - x1)
        by_height = focal * height / (y2 - y1)
        cut_at_side, cut_below = x1 <= edge or x2 >= image_width - edge, y2 >= image_height - edge
        across = (not cut_at_side and not cut_below and (x2 - x1) / (y2 - y1) * height / width
                  > params["across_ratio"] + side * length / (focal * width))
        if cut_at_side:  # what is visible is smaller than the vehicle, so both are upper limits
            depth = min(by_width, by_height) if cut_below else by_height
        else:
            depth = by_height if across else by_width
        if inner >= 0 and not across:
            offset = inner * (depth + length) / focal
            rear = np.linspace(offset, max(outer * depth / focal, offset + 0.2), 5)
            points = np.vstack((np.column_stack((np.full(5, depth), rear)),
                                np.column_stack((np.linspace(depth, depth + length, 10), np.full(10, offset)))))
        else:
            points = np.column_stack((np.full(7, depth), np.linspace(inner, outer, 7) * depth / focal))
        if not on_left:
            points[:, 1] *= -1
        outlines.append(points + [camera_x, 0.0])
    return outlines


def focal_length(field_of_view_rad, image_width):
    return image_width / (2 * math.tan(field_of_view_rad / 2))
