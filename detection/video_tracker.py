"""Conservative one-to-one association across sampled video frames."""

from math import hypot

from scipy.optimize import linear_sum_assignment


def center(bbox):
    return [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]


def size(bbox):
    return max(1.0, bbox[2] - bbox[0]), max(1.0, bbox[3] - bbox[1])


def intersection_over_union(first, second):
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    a_width, a_height = size(first)
    b_width, b_height = size(second)
    return intersection / (a_width * a_height + b_width * b_height - intersection)


def predicted_box(observations, timestamp):
    last = observations[-1]
    if len(observations) == 1:
        return last["bbox"]
    earlier = observations[-2]
    elapsed = last["timestamp_seconds"] - earlier["timestamp_seconds"]
    if elapsed <= 0:
        return last["bbox"]
    ratio = (timestamp - last["timestamp_seconds"]) / elapsed
    dx, dy = [(a - b) * ratio for a, b in zip(last["center"], earlier["center"])]
    x1, y1, x2, y2 = last["bbox"]
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]


def association_cost(track, detection, timestamp):
    if track["class_id"] != detection["class_id"]:
        return None
    predicted = predicted_box(track["observations"], timestamp)
    candidate = detection["bbox"]
    predicted_size, candidate_size = size(predicted), size(candidate)
    if any(max(a / b, b / a) > 2.5 for a, b in zip(predicted_size, candidate_size)):
        return None
    distance = hypot(*(a - b for a, b in zip(center(predicted), center(candidate))))
    normalized_distance = distance / max(hypot(*predicted_size), hypot(*candidate_size))
    overlap = intersection_over_union(predicted, candidate)
    if overlap < 0.1 and normalized_distance > 0.75:
        return None
    return 0.6 * (1 - overlap) + 0.4 * min(normalized_distance, 1)


class SampledFrameTracker:
    """Link same-class boxes using motion prediction, gating and global assignment."""

    def __init__(self, max_missed=1):
        self.max_missed = max_missed
        self.sample_index = 0
        self.tracks = []
        self.active = {}

    def update(self, frame):
        self.sample_index += 1
        self.active = {
            track_id: last_sample for track_id, last_sample in self.active.items()
            if self.sample_index - last_sample <= self.max_missed + 1
        }
        detections = frame["detections"]
        timestamp = frame["timestamp_seconds"]
        candidates = list(self.active)
        assigned = {}
        if candidates and detections:
            invalid_cost = 1_000_000
            costs = []
            for track_id in candidates:
                track = self.tracks[track_id - 1]
                row = []
                for detection in detections:
                    cost = association_cost(track, detection, timestamp)
                    row.append(invalid_cost if cost is None else cost)
                costs.append(row)
            rows, columns = linear_sum_assignment(costs)
            assigned = {
                int(column): candidates[int(row)]
                for row, column in zip(rows, columns)
                if costs[row][column] < invalid_cost
            }

        for index, detection in enumerate(detections):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = len(self.tracks) + 1
                self.tracks.append({
                    "track_id": track_id,
                    "class_id": detection["class_id"],
                    "class_name": detection["class_name"],
                    "observations": [],
                })
            detection["track_id"] = track_id
            self.active[track_id] = self.sample_index
            bbox = detection["bbox"]
            self.tracks[track_id - 1]["observations"].append({
                "frame_index": frame["frame_index"],
                "timestamp_seconds": timestamp,
                "detection_id": detection["detection_id"],
                "bbox": bbox,
                "center": center(bbox),
            })
