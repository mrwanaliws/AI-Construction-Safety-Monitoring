
# pipeline.py
# AI-Powered Construction Site Safety Monitoring & Near-Miss Detection

from __future__ import annotations

import os
import csv
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


# ============================================================
# 1. PATHS AND MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
PPE_WEIGHTS = WEIGHTS_DIR / "best.pt"

# Optional local fire model. Put best.pt in weights/fire_smoke/
FIRE_WEIGHTS = WEIGHTS_DIR / "fire_smoke" / "best.pt"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CFG = {
    "pred_conf": 0.25,
    "coco_conf": 0.30,
    "fire_conf": 0.40,
    "iou": 0.50,
    "imgsz": 960,
    "person_conf": 0.40,
    "object_conf": 0.30,
    "association": "region",
    "refine": True,
    "refine_conf_positive": 0.30,
    "refine_conf_negative": 0.50,
}

PERSON_NAME = "Person"
OBJECT_NAMES = {"machinery", "vehicle"}

PPE_PAIRS = {
    "Hardhat": ("Hardhat", "NO-Hardhat"),
    "Vest": ("Safety Vest", "NO-Safety Vest"),
    "Mask": ("Mask", "NO-Mask"),
}

REQUIRED_PPE = ["Hardhat", "Vest"]

ZONE_OF = {
    "Hardhat": "head",
    "NO-Hardhat": "head",
    "Mask": "head",
    "NO-Mask": "head",
    "Safety Vest": "torso",
    "NO-Safety Vest": "torso",
}

# Approximate assumptions used by the notebook.
PERSON_HEIGHT_M = 1.7
DEPTH_WEIGHT = 3.0

RISK = {
    "d_high": 1.5,
    "d_med": 2.5,
    "d_low": 4.0,
    "ttc_high": 2.0,
    "ttc_med": 4.0,
    "horizon": 5.0,
    "closing_min": 0.3,
    "smooth_frames": 5,
    "zone_level": 3,
    "ppe_escalates": True,
    "ev_level": 2,
    "ev_min_frames": 3,
    "ev_gap": 12,
}

LEVEL_NAMES = ["SAFE", "LOW", "MEDIUM", "HIGH"]

RISK_COLORS = {
    0: (60, 170, 60),
    1: (0, 200, 240),
    2: (0, 140, 255),
    3: (0, 0, 230),
}

PPE_COLORS = {
    "ok": (60, 190, 60),
    "missing": (0, 0, 230),
    "unknown": (150, 150, 150),
}


# ============================================================
# 2. MODEL LOADING
# ============================================================

def _valid_weights(path: Path) -> bool:
    return path.exists() and path.is_file()


def load_models(
    ppe_weights: str | Path | None = None,
    coco_weights: str = "yolov8m.pt",
    fire_weights: str | Path | None = None,
):
    """
    Load PPE, COCO and optional fire/smoke models.
    The fire model is optional; the app continues if it is absent.
    """

    ppe_path = Path(ppe_weights) if ppe_weights else PPE_WEIGHTS

    if not _valid_weights(ppe_path):
        raise FileNotFoundError(
            f"PPE weights not found or not a file: {ppe_path}\n"
            "Make sure weights/best.pt is a model file, not a folder."
        )

    print(f"Loading PPE model: {ppe_path}")
    ppe_model = YOLO(str(ppe_path))

    print(f"Loading COCO model: {coco_weights}")
    coco_model = YOLO(coco_weights)

    fire_model = None
    fire_path = Path(fire_weights) if fire_weights else FIRE_WEIGHTS

    if _valid_weights(fire_path):
        try:
            print(f"Loading fire/smoke model: {fire_path}")
            fire_model = YOLO(str(fire_path))
        except Exception as exc:
            print("Fire/smoke model could not be loaded:", str(exc)[:200])
    else:
        print("Optional fire/smoke model not found. Fire detection is disabled.")

    _validate_ppe_classes(ppe_model)

    return ppe_model, coco_model, fire_model


def _validate_ppe_classes(model):
    names = model.names
    names = set(names.values()) if isinstance(names, dict) else set(names)

    required = set()
    for positive, negative in PPE_PAIRS.values():
        required.add(positive)
        required.add(negative)

    missing = sorted(required - names)

    if missing:
        raise ValueError(
            "The PPE model is missing expected classes: "
            + ", ".join(missing)
            + "\nModel classes found: "
            + ", ".join(sorted(map(str, names)))
        )


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def box_area(box):
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_center(box):
    x1, y1, x2, y2 = map(float, box)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter

    return inter / union if union > 0 else 0.0


def point_inside(point, box):
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def box_gap(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)

    dx = max(bx1 - ax2, ax1 - bx2, 0)
    dy = max(by1 - ay2, ay1 - by2, 0)

    return math.hypot(dx, dy)


def ground_gap_m(person_box, object_box):
    """
    Approximate ground-plane distance using the person's bottom point
    and apparent person height. Requires camera calibration for accuracy.
    """

    px1, py1, px2, py2 = map(float, person_box)
    ox1, oy1, ox2, oy2 = map(float, object_box)

    foot_x = (px1 + px2) / 2.0
    foot_y = py2

    person_height_px = max(py2 - py1, 2.0 * (px2 - px1), 1.0)

    dx = max(ox1 - foot_x, foot_x - ox2, 0.0)
    dy = abs(foot_y - oy2)

    return (
        math.hypot(dx, DEPTH_WEIGHT * dy)
        * PERSON_HEIGHT_M
        / person_height_px
    )


def normalize_class_name(name):
    return str(name).strip().lower().replace("_", " ").replace("-", " ")


# ============================================================
# 4. DETECTION
# ============================================================

def _model_name(model, class_id):
    names = model.names
    if isinstance(names, dict):
        return str(names.get(int(class_id), class_id))
    return str(names[int(class_id)])


def run_model(model, image, conf=0.25, imgsz=960):
    results = model.predict(
        source=image,
        conf=conf,
        iou=CFG["iou"],
        imgsz=imgsz,
        device=DEVICE,
        verbose=False,
    )

    detections = []

    if not results:
        return detections

    result = results[0]

    if result.boxes is None:
        return detections

    for item in result.boxes:
        xyxy = item.xyxy[0].detach().cpu().numpy().astype(float).tolist()
        confidence = float(item.conf[0].detach().cpu().item())
        class_id = int(item.cls[0].detach().cpu().item())

        detections.append({
            "box": xyxy,
            "conf": confidence,
            "class_id": class_id,
            "name": _model_name(model, class_id),
        })

    return detections


def detect_frame(image, ppe_model, coco_model):
    """
    Run PPE model and COCO model.
    COCO person class is class 0. Other relevant classes are selected by name.
    """

    ppe_dets = run_model(
        ppe_model,
        image,
        conf=CFG["pred_conf"],
        imgsz=CFG["imgsz"],
    )

    coco_dets = run_model(
        coco_model,
        image,
        conf=CFG["coco_conf"],
        imgsz=CFG["imgsz"],
    )

    persons = []
    objects = []

    for det in coco_dets:
        name = normalize_class_name(det["name"])

        if name == "person" and det["conf"] >= CFG["person_conf"]:
            persons.append({
                "box": det["box"],
                "conf": det["conf"],
                "name": PERSON_NAME,
            })

        elif name in OBJECT_NAMES and det["conf"] >= CFG["object_conf"]:
            objects.append({
                "box": det["box"],
                "conf": det["conf"],
                "name": name,
            })

    ppe = []

    for det in ppe_dets:
        ppe.append({
            "box": det["box"],
            "conf": det["conf"],
            "name": det["name"],
        })

    return persons, objects, ppe


# ============================================================
# 5. PPE-TO-PERSON ASSOCIATION
# ============================================================

def person_regions(person_box):
    x1, y1, x2, y2 = map(float, person_box)

    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)

    if height >= 1.2 * width:
        head = [x1, y1, x2, y1 + 0.38 * height]
        torso = [x1, y1 + 0.25 * height, x2, y1 + 0.78 * height]
    else:
        head = [x1, y1, x2, y1 + 0.50 * height]
        torso = [x1, y1, x2, y2]

    return {"head": head, "torso": torso}


def _ppe_region_center(det):
    return box_center(det["box"])


def associate_ppe(persons, ppe_detections):
    """
    Associate PPE detections to the closest person's head or torso region.
    For each PPE pair, retain the highest-confidence associated detection.
    """

    output = []

    for person in persons:
        regions = person_regions(person["box"])
        assigned = defaultdict(list)

        for det in ppe_detections:
            zone = ZONE_OF.get(det["name"])
            if zone is None:
                continue

            center = _ppe_region_center(det)
            region = regions[zone]

            if point_inside(center, region):
                rx, ry = box_center(region)
                distance = math.hypot(center[0] - rx, center[1] - ry)
                assigned[det["name"]].append((det, distance))

        statuses = {}

        for label, (positive, negative) in PPE_PAIRS.items():
            candidates = assigned.get(positive, []) + assigned.get(negative, [])

            if not candidates:
                statuses[label] = {
                    "status": "unknown",
                    "class": None,
                    "conf": 0.0,
                }
                continue

            # Prefer stronger confidence; distance breaks close ties.
            candidates.sort(
                key=lambda item: (item[0]["conf"], -item[1]),
                reverse=True,
            )

            best = candidates[0][0]
            is_positive = best["name"] == positive

            statuses[label] = {
                "status": "ok" if is_positive else "missing",
                "class": best["name"],
                "conf": best["conf"],
            }

        person_copy = dict(person)
        person_copy["ppe"] = statuses
        output.append(person_copy)

    return output



def refine_unknown_ppe(image, persons, ppe_model):
    """
    Refine unknown PPE detections using person crops.
    Keep original detections if refinement finds nothing.
    """

    height, width = image.shape[:2]
    refined_detections = []

    for person in persons:
        ppe = person.get("ppe", {})

        unknown_labels = [
            label for label in REQUIRED_PPE
            if ppe.get(label, {}).get("status") == "unknown"
        ]

        if not unknown_labels:
            continue

        x1, y1, x2, y2 = map(int, person["box"])

        pad_x = int((x2 - x1) * 0.10)
        pad_y = int((y2 - y1) * 0.10)

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(width, x2 + pad_x)
        cy2 = min(height, y2 + pad_y)

        crop = image[cy1:cy2, cx1:cx2]

        if crop.size == 0:
            continue

        detections = run_model(
            ppe_model,
            crop,
            conf=0.25,
            imgsz=640,
        )

        for det in detections:
            name = det["name"]
            conf = det["conf"]

            if name not in ZONE_OF:
                continue

            threshold = (
                CFG["refine_conf_negative"]
                if name.startswith("NO-")
                else CFG["refine_conf_positive"]
            )

            if conf < threshold:
                continue

            bx1, by1, bx2, by2 = det["box"]

            refined_detections.append({
                "name": name,
                "conf": conf,
                "box": [
                    bx1 + cx1,
                    by1 + cy1,
                    bx2 + cx1,
                    by2 + cy1,
                ],
            })

    if not refined_detections:
        return persons

    refined_people = associate_ppe(persons, refined_detections)

    for original, refined in zip(persons, refined_people):
        for label in REQUIRED_PPE:
            old_status = original["ppe"][label]["status"]
            new_status = refined["ppe"][label]["status"]

            if old_status == "unknown" and new_status != "unknown":
                original["ppe"][label] = refined["ppe"][label]

    return persons



def analyze_frame(image, ppe_model, coco_model):
    persons, objects, ppe_dets = detect_frame(
        image,
        ppe_model,
        coco_model,
    )

    persons = associate_ppe(persons, ppe_dets)

    if CFG["refine"] and any(
        person.get("ppe", {}).get(label, {}).get("status") == "unknown"
        for person in persons
        for label in REQUIRED_PPE
    ):
        refined = refine_unknown_ppe(image, persons, ppe_model)

        # Keep the first association if refinement did not improve it.
        persons = refined

    return persons, objects


# ============================================================
# 6. SIMPLE IOU TRACKER
# ============================================================

class SimpleTracker:
    """
    Lightweight IoU tracker used when a dedicated tracker is unavailable.
    IDs are approximate and may change after occlusion or missed detections.
    """

    def __init__(self, max_age=30, iou_threshold=0.20):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.next_id = 1
        self.tracks = {}

    def update(self, detections):
        for track in self.tracks.values():
            track["missed"] += 1

        unmatched = set(range(len(detections)))
        assignments = []

        candidates = []

        for track_id, track in self.tracks.items():
            for det_index, det in enumerate(detections):
                score = box_iou(track["box"], det["box"])
                if score >= self.iou_threshold:
                    candidates.append((score, track_id, det_index))

        candidates.sort(reverse=True, key=lambda x: x[0])

        used_tracks = set()

        for score, track_id, det_index in candidates:
            if track_id in used_tracks or det_index not in unmatched:
                continue

            self.tracks[track_id]["box"] = detections[det_index]["box"]
            self.tracks[track_id]["missed"] = 0
            self.tracks[track_id]["hits"] += 1

            assignments.append((det_index, track_id))
            used_tracks.add(track_id)
            unmatched.remove(det_index)

        for det_index in list(unmatched):
            track_id = self.next_id
            self.next_id += 1

            self.tracks[track_id] = {
                "box": detections[det_index]["box"],
                "missed": 0,
                "hits": 1,
            }

            assignments.append((det_index, track_id))

        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track["missed"] > self.max_age
        ]

        for track_id in expired:
            del self.tracks[track_id]

        assignments.sort(key=lambda x: x[0])
        return assignments


# ============================================================
# 7. PERSON TRACK HISTORY AND SPEED
# ============================================================

class TrackHistory:
    def __init__(self, fps, max_history=150):
        self.fps = max(float(fps), 1.0)
        self.max_history = max_history
        self.history = defaultdict(
            lambda: deque(maxlen=max_history)
        )
        self.ppe_votes = defaultdict(
            lambda: defaultdict(lambda: deque(maxlen=15))
        )

    def update(self, track_id, person):
        box = person["box"]
        center = box_center(box)

        self.history[track_id].append(center)

        for label in REQUIRED_PPE:
            status = person.get("ppe", {}).get(
                label, {}
            ).get("status", "unknown")

            if status != "unknown":
                self.ppe_votes[track_id][label].append(status)

    def speed_px_s(self, track_id):
        points = list(self.history[track_id])

        if len(points) < 2:
            return 0.0

        p1 = np.array(points[-2], dtype=float)
        p2 = np.array(points[-1], dtype=float)

        return float(np.linalg.norm(p2 - p1) * self.fps)

    def movement(self, track_id):
        points = list(self.history[track_id])

        if len(points) < 3:
            return "unknown"

        first = np.array(points[0], dtype=float)
        last = np.array(points[-1], dtype=float)

        distance = float(np.linalg.norm(last - first))

        return "moving" if distance > 8 else "stationary"

    def ppe_status(self, track_id, label, current_status):
        votes = list(self.ppe_votes[track_id][label])

        if not votes:
            return current_status

        ok_count = votes.count("ok")
        missing_count = votes.count("missing")

        if ok_count > missing_count:
            return "ok"

        if missing_count > ok_count:
            return "missing"

        return current_status

    def summary(self):
        rows = []

        for track_id in self.history:
            points = list(self.history[track_id])

            row = {
                "track_id": track_id,
                "frames_tracked": len(points),
                "movement": self.movement(track_id),
                "speed_px_s": round(self.speed_px_s(track_id), 2),
            }

            for label in REQUIRED_PPE:
                votes = list(self.ppe_votes[track_id][label])
                row[f"{label}_status"] = (
                    max(set(votes), key=votes.count)
                    if votes else "unknown"
                )

            rows.append(row)

        return pd.DataFrame(rows)


# ============================================================
# 8. RESTRICTED ZONES
# ============================================================

def normalize_zones(zones, frame_width, frame_height):
    """
    Zones use normalized coordinates between 0 and 1.
    Example:
    [[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]]
    """

    normalized = []

    for polygon in zones or []:
        points = []

        for point in polygon:
            x, y = point

            if 0 <= x <= 1 and 0 <= y <= 1:
                points.append((
                    int(x * frame_width),
                    int(y * frame_height),
                ))
            else:
                points.append((int(x), int(y)))

        if len(points) >= 3:
            normalized.append(points)

    return normalized


def person_in_zone(person_box, zones):
    x1, y1, x2, y2 = map(float, person_box)
    foot = (int((x1 + x2) / 2), int(y2))

    for polygon in zones:
        contour = np.array(polygon, dtype=np.int32)
        result = cv2.pointPolygonTest(
            contour,
            foot,
            False,
        )

        if result >= 0:
            return True

    return False


# ============================================================
# 9. RISK ENGINE AND EVENT LOGGING
# ============================================================

class RiskEngine:
    def __init__(self, fps, zones=None, events_dir=None):
        self.fps = max(float(fps), 1.0)
        self.zones = zones or []
        self.frame_index = 0

        self.previous_distances = {}
        self.risk_history = defaultdict(
            lambda: deque(maxlen=RISK["smooth_frames"])
        )

        self.open_events = {}
        self.events = []

        self.events_dir = Path(events_dir) if events_dir else None

        if self.events_dir:
            self.events_dir.mkdir(parents=True, exist_ok=True)

    def _distance_rate(self, key, distance):
        previous = self.previous_distances.get(key)
        self.previous_distances[key] = distance

        if previous is None:
            return 0.0

        return (previous - distance) * self.fps

    def _risk_for_pair(self, distance, closing_speed):
        if distance <= RISK["d_high"]:
            level = 3
        elif distance <= RISK["d_med"]:
            level = 2
        elif distance <= RISK["d_low"]:
            level = 1
        else:
            level = 0

        ttc = (
            distance / closing_speed
            if closing_speed > RISK["closing_min"]
            else float("inf")
        )

        if ttc <= RISK["ttc_high"]:
            level = max(level, 3)
        elif ttc <= RISK["ttc_med"]:
            level = max(level, 2)

        return level, ttc

    def step(self, persons, objects, track_ids, track_history):
        self.frame_index += 1
        frame_results = []

        for person_index, person in enumerate(persons):
            track_id = track_ids.get(person_index, -1)

            closest_distance = float("inf")
            closest_object = None
            closest_ttc = float("inf")
            closing_speed = 0.0
            pair_level = 0

            for object_index, obj in enumerate(objects):
                distance = ground_gap_m(
                    person["box"],
                    obj["box"],
                )

                key = (track_id, object_index)
                rate = self._distance_rate(key, distance)

                level, ttc = self._risk_for_pair(
                    distance,
                    rate,
                )

                if distance < closest_distance:
                    closest_distance = distance
                    closest_object = obj
                    closest_ttc = ttc
                    closing_speed = rate
                    pair_level = level

            if closest_object is None:
                closest_distance = float("inf")
                pair_level = 0

            in_zone = person_in_zone(person["box"], self.zones)

            if in_zone:
                pair_level = max(
                    pair_level,
                    RISK["zone_level"],
                )

            missing_ppe = any(
                person.get("ppe", {}).get(label, {}).get("status")
                == "missing"
                for label in REQUIRED_PPE
            )

            if missing_ppe and RISK["ppe_escalates"]:
                if pair_level > 0:
                    pair_level = min(3, pair_level + 1)

            self.risk_history[track_id].append(pair_level)

            smoothed_level = max(
                self.risk_history[track_id]
            ) if self.risk_history[track_id] else 0

            result = {
                "track_id": track_id,
                "risk_level": smoothed_level,
                "risk_name": LEVEL_NAMES[smoothed_level],
                "distance_m": (
                    round(closest_distance, 2)
                    if math.isfinite(closest_distance)
                    else None
                ),
                "ttc_s": (
                    round(closest_ttc, 2)
                    if math.isfinite(closest_ttc)
                    else None
                ),
                "closing_speed_m_s": round(
                    max(0.0, closing_speed), 2
                ),
                "in_restricted_zone": in_zone,
                "missing_ppe": missing_ppe,
                "nearest_object": (
                    closest_object["name"]
                    if closest_object else None
                ),
            }

            frame_results.append(result)

            self._update_event(result)

        return frame_results

    def _update_event(self, result):
        track_id = result["track_id"]
        level = result["risk_level"]

        if level < RISK["ev_level"]:
            return

        event = self.open_events.get(track_id)

        if event is None:
            self.open_events[track_id] = {
                "track_id": track_id,
                "start_frame": self.frame_index,
                "last_frame": self.frame_index,
                "max_level": level,
                "frames": 1,
                "max_distance_m": result["distance_m"],
                "min_ttc_s": result["ttc_s"],
                "restricted_zone": result["in_restricted_zone"],
                "missing_ppe": result["missing_ppe"],
                "nearest_object": result["nearest_object"],
            }
        else:
            event["last_frame"] = self.frame_index
            event["max_level"] = max(event["max_level"], level)
            event["frames"] += 1
            event["restricted_zone"] |= result["in_restricted_zone"]
            event["missing_ppe"] |= result["missing_ppe"]

            distance = result["distance_m"]
            if distance is not None:
                old = event["max_distance_m"]
                event["max_distance_m"] = (
                    distance if old is None else min(old, distance)
                )

            ttc = result["ttc_s"]
            if ttc is not None:
                old_ttc = event["min_ttc_s"]
                event["min_ttc_s"] = (
                    ttc if old_ttc is None else min(old_ttc, ttc)
                )

        self._close_stale_events()

    def _close_stale_events(self):
        stale = []

        for track_id, event in self.open_events.items():
            if self.frame_index - event["last_frame"] > RISK["ev_gap"]:
                stale.append(track_id)

        for track_id in stale:
            self._finish_event(track_id)

    def _finish_event(self, track_id):
        event = self.open_events.pop(track_id, None)

        if event is None:
            return

        if event["frames"] < RISK["ev_min_frames"]:
            return

        duration = (
            event["last_frame"] - event["start_frame"] + 1
        ) / self.fps

        self.events.append({
            "track_id": event["track_id"],
            "start_frame": event["start_frame"],
            "end_frame": event["last_frame"],
            "duration_s": round(duration, 2),
            "risk_level": LEVEL_NAMES[event["max_level"]],
            "max_distance_m": event["max_distance_m"],
            "min_ttc_s": event["min_ttc_s"],
            "restricted_zone": event["restricted_zone"],
            "missing_ppe": event["missing_ppe"],
            "nearest_object": event["nearest_object"],
        })

    def finalize(self):
        for track_id in list(self.open_events):
            self._finish_event(track_id)

        return pd.DataFrame(self.events)


# ============================================================
# 10. OPTIONAL FIRE AND SMOKE DETECTION
# ============================================================

def detect_fire_smoke(image, fire_model):
    if fire_model is None:
        return []

    detections = run_model(
        fire_model,
        image,
        conf=CFG["fire_conf"],
        imgsz=640,
    )

    output = []

    for det in detections:
        name = normalize_class_name(det["name"])

        if name not in {"fire", "smoke"}:
            continue

        output.append({
            "name": name,
            "box": det["box"],
            "conf": det["conf"],
        })

    return output


# ============================================================
# 11. DRAWING AND ANNOTATION
# ============================================================

def draw_label(image, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2

    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        font,
        scale,
        thickness,
    )

    y = max(y, text_h + 8)

    cv2.rectangle(
        image,
        (x, y - text_h - 8),
        (x + text_w + 8, y + baseline),
        color,
        -1,
    )

    cv2.putText(
        image,
        text,
        (x + 4, y - 4),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_frame(
    image,
    persons,
    objects,
    risk_results,
    track_ids,
    zones,
    fire_detections=None,
):
    output = image.copy()

    # Restricted areas
    for polygon in zones:
        points = np.array(polygon, dtype=np.int32)
        cv2.polylines(
            output,
            [points],
            True,
            (0, 0, 255),
            2,
        )

        overlay = output.copy()
        cv2.fillPoly(overlay, [points], (0, 0, 180))
        output = cv2.addWeighted(
            overlay,
            0.12,
            output,
            0.88,
            0,
        )

    # Equipment and vehicles
    for obj in objects:
        x1, y1, x2, y2 = map(int, obj["box"])

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (255, 150, 0),
            2,
        )

        draw_label(
            output,
            obj["name"],
            x1,
            y1,
            (255, 120, 0),
        )

    risk_by_id = {
        item["track_id"]: item
        for item in risk_results
    }

    # People and PPE
    for person_index, person in enumerate(persons):
        track_id = track_ids.get(person_index, -1)
        risk = risk_by_id.get(track_id, {})

        level = risk.get("risk_level", 0)
        color = RISK_COLORS.get(level, (60, 170, 60))

        x1, y1, x2, y2 = map(int, person["box"])

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        draw_label(
            output,
            f"Person ID {track_id} | {LEVEL_NAMES[level]}",
            x1,
            y1,
            color,
        )

        y = y1 + 25

        for label in REQUIRED_PPE:
            status = person.get("ppe", {}).get(
                label, {}
            ).get("status", "unknown")

            ppe_color = PPE_COLORS.get(
                status,
                PPE_COLORS["unknown"],
            )

            draw_label(
                output,
                f"{label}: {status.upper()}",
                x1,
                y,
                ppe_color,
            )

            y += 25

        distance = risk.get("distance_m")
        ttc = risk.get("ttc_s")

        info = []

        if distance is not None:
            info.append(f"Distance: {distance} m")

        if ttc is not None:
            info.append(f"TTC: {ttc} s")

        if risk.get("in_restricted_zone"):
            info.append("RESTRICTED ZONE")

        if info:
            draw_label(
                output,
                " | ".join(info),
                x1,
                min(y2 + 22, output.shape[0] - 5),
                color,
            )

    # Fire and smoke
    for det in fire_detections or []:
        x1, y1, x2, y2 = map(int, det["box"])
        color = (0, 0, 255) if det["name"] == "fire" else (160, 160, 160)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        draw_label(
            output,
            f"{det['name'].upper()} {det['conf']:.2f}",
            x1,
            y1,
            color,
        )

    # High-risk banner
    if any(item["risk_level"] >= 3 for item in risk_results):
        cv2.rectangle(
            output,
            (0, 0),
            (output.shape[1], 42),
            (0, 0, 180),
            -1,
        )

        cv2.putText(
            output,
            "HIGH RISK ALERT",
            (15, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return output


# ============================================================
# 12. VIDEO PROCESSING
# ============================================================

def process_video_v2(
    path,
    out_path,
    max_sec=0,
    use_coco=True,
    zones=None,
    events_dir=None,
    ppe_model=None,
    coco_model=None,
    fire_model=None,
    progress_callback=None,
):
    """
    Process a video and return:
        person_summary, object_summary, risk_engine, events_dataframe

    max_sec=0 means process the complete video.
    progress_callback, if supplied, is called as callback(progress_0_to_1).
    """

    if ppe_model is None or coco_model is None:
        loaded_ppe, loaded_coco, loaded_fire = load_models()

        ppe_model = ppe_model or loaded_ppe
        coco_model = coco_model or loaded_coco
        fire_model = fire_model or loaded_fire

    video_path = str(path)
    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if max_sec and max_sec > 0:
        max_frames = int(max_sec * fps)
        if total_frames > 0:
            total_frames = min(total_frames, max_frames)
        else:
            total_frames = max_frames
    else:
        max_frames = None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read video dimensions.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    pixel_zones = normalize_zones(
        zones,
        width,
        height,
    )

    person_tracker = SimpleTracker(
        max_age=45,
        iou_threshold=0.20,
    )

    object_tracker = SimpleTracker(
        max_age=30,
        iou_threshold=0.15,
    )

    history = TrackHistory(fps)
    risk_engine = RiskEngine(
        fps,
        zones=pixel_zones,
        events_dir=events_dir,
    )

    object_track_history = defaultdict(int)

    frame_index = 0
    fire_history = deque(maxlen=8)

    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break

            ok, frame = cap.read()

            if not ok:
                break

            persons, objects = analyze_frame(
                frame,
                ppe_model,
                coco_model,
            )

            person_assignments = person_tracker.update(persons)
            object_assignments = object_tracker.update(objects)

            person_track_ids = {
                detection_index: track_id
                for detection_index, track_id in person_assignments
            }

            object_track_ids = {
                detection_index: track_id
                for detection_index, track_id in object_assignments
            }

            for person_index, person in enumerate(persons):
                track_id = person_track_ids.get(person_index, -1)

                if track_id >= 0:
                    history.update(track_id, person)

                    # Use the smoothed PPE vote for the display and risk checks.
                    for label in REQUIRED_PPE:
                        current = person.get("ppe", {}).get(
                            label, {}
                        ).get("status", "unknown")

                        person["ppe"][label]["status"] = (
                            history.ppe_status(
                                track_id,
                                label,
                                current,
                            )
                        )

            risk_results = risk_engine.step(
                persons,
                objects,
                person_track_ids,
                history,
            )

            fire_detections = detect_fire_smoke(
                frame,
                fire_model,
            )

            fire_present = bool(fire_detections)
            fire_history.append(fire_present)

            # Require at least 5 positive frames in the latest 8 frames.
            fire_alarm = sum(fire_history) >= 5

            annotated = draw_frame(
                frame,
                persons,
                objects,
                risk_results,
                person_track_ids,
                pixel_zones,
                fire_detections,
            )

            if fire_alarm:
                cv2.rectangle(
                    annotated,
                    (0, 45),
                    (annotated.shape[1], 88),
                    (0, 80, 220),
                    -1,
                )

                cv2.putText(
                    annotated,
                    "FIRE / SMOKE ALERT",
                    (15, 76),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            writer.write(annotated)

            for _, object_track_id in object_assignments:
                object_track_history[object_track_id] += 1

            frame_index += 1

            if progress_callback and total_frames > 0:
                progress_callback(
                    min(frame_index / total_frames, 1.0)
                )

    finally:
        cap.release()
        writer.release()

    events_df = risk_engine.finalize()
    person_summary = history.summary()

    object_summary = pd.DataFrame([
        {
            "object_track_id": track_id,
            "frames_tracked": frames,
        }
        for track_id, frames in object_track_history.items()
    ])

    # Save event CSV next to the output video by default.
    if events_dir:
        event_folder = Path(events_dir)
    else:
        event_folder = output_path.parent / "events"

    event_folder.mkdir(parents=True, exist_ok=True)

    events_csv = event_folder / "events.csv"
    persons_csv = event_folder / "person_summary.csv"
    objects_csv = event_folder / "object_summary.csv"

    events_df.to_csv(events_csv, index=False)
    person_summary.to_csv(persons_csv, index=False)
    object_summary.to_csv(objects_csv, index=False)

    if frame_index == 0:
        raise RuntimeError(
            "No frames were processed. Check the input video."
        )

    return (
        person_summary,
        object_summary,
        risk_engine,
        events_df,
    )


# ============================================================
# 13. SIMPLE IMAGE ANALYSIS HELPER
# ============================================================

def analyze_image(
    image_path,
    ppe_model=None,
    coco_model=None,
    fire_model=None,
):
    if ppe_model is None or coco_model is None:
        loaded_ppe, loaded_coco, loaded_fire = load_models()

        ppe_model = ppe_model or loaded_ppe
        coco_model = coco_model or loaded_coco
        fire_model = fire_model or loaded_fire

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    persons, objects = analyze_frame(
        image,
        ppe_model,
        coco_model,
    )

    fire_detections = detect_fire_smoke(
        image,
        fire_model,
    )

    tracker = SimpleTracker()
    assignments = tracker.update(persons)

    track_ids = {
        detection_index: track_id
        for detection_index, track_id in assignments
    }

    annotated = draw_frame(
        image,
        persons,
        objects,
        [],
        track_ids,
        [],
        fire_detections,
    )

    return {
        "annotated_image": annotated,
        "persons": persons,
        "objects": objects,
        "fire_detections": fire_detections,
    }
