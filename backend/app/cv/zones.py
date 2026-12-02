import math
from typing import Dict, List, Sequence, Tuple

Point = Tuple[float, float]
Polygon = Sequence[Sequence[float]]


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting point-in-polygon check for normalized [0..1] coordinates."""
    if not polygon or len(polygon) < 3:
        return False
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-9 else 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def bbox_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Intersection-over-Union for two [x1, y1, x2, y2] boxes."""
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    inter_area = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    if union_area <= 1e-9:
        return 0.0
    return inter_area / union_area


def euclidean_distance(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def evaluate_equipment_zones(
    bbox_center: Point,
    polygon_zones: Dict[str, List[List[float]]],
) -> Dict[str, bool]:
    """Evaluate whether a detected piece of equipment or person is inside configured station polygons."""
    rack_home = polygon_zones.get(
        "rack_home_polygon",
        [[0.10, 0.40], [0.85, 0.40], [0.85, 0.80], [0.10, 0.80]],
    )
    active_use = polygon_zones.get(
        "active_use_polygon",
        [[0.05, 0.15], [0.95, 0.15], [0.95, 0.95], [0.05, 0.95]],
    )
    walk_away = polygon_zones.get(
        "walk_away_boundary",
        [[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]],
    )
    return {
        "in_rack_home": point_in_polygon(bbox_center, rack_home),
        "in_floor_drop": point_in_polygon(bbox_center, polygon_zones.get("floor_drop_polygon", [])),
        "in_active_use": point_in_polygon(bbox_center, active_use),
        "in_walk_away_boundary": point_in_polygon(bbox_center, walk_away),
    }
