"""Validation of image-space zones; this is not metric camera calibration."""
import math

ZONE_KEYS = ("rack_home_polygon", "floor_drop_polygon", "active_use_polygon")


def polygon_error(points):
    if not isinstance(points, list) or len(points) < 3:
        return "needs at least three points"
    if any(not isinstance(p, (list, tuple)) or len(p) != 2 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
        for v in p) for p in points):
        return "needs finite normalized coordinates between 0 and 1"
    if len(set(tuple(p) for p in points)) != len(points):
        return "contains repeated vertices"
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2
    if area < 0.0001:
        return "has zero or negligible area"
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    edges = list(zip(points, points[1:] + points[:1]))
    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges):
            if j <= i + 1 or (i == 0 and j == len(edges)-1):
                continue
            if cross(a, b, c) * cross(a, b, d) <= 0 and cross(c, d, a) * cross(c, d, b) <= 0:
                if (max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
                        and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))):
                    return "has intersecting edges"
    return None


def calibration_status(zones, camera_id=None, source_video=None, frame_size=None):
    errors = []
    if not zones or zones.get("calibrated") is not True:
        errors.append("Draw and save rack, floor, and workout zones before enabling calibrated rules.")
    else:
        for key in ZONE_KEYS:
            error = polygon_error(zones.get(key))
            if error:
                errors.append(f"{key} {error}.")
        for key in ("reference_width", "reference_height"):
            value = zones.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                errors.append(f"Missing or invalid {key}; save zones against a readable video frame.")
        if not isinstance(zones.get("reference_video"), str) or not zones["reference_video"]:
            errors.append("Saved zones have no reference video; review and save them against this video.")
        elif source_video and zones["reference_video"] != source_video:
            errors.append("Saved zones belong to another video; review them on this frame and save again.")
        if camera_id and zones.get("camera_id") not in (None, camera_id):
            errors.append("Saved zones belong to another camera.")
        if frame_size and (zones.get("reference_width"), zones.get("reference_height")) != tuple(frame_size):
            errors.append("Video dimensions differ from the saved reference frame; recalibrate this video.")
    return {"valid": not errors, "errors": errors, "reference_video": (zones or {}).get("reference_video")}
