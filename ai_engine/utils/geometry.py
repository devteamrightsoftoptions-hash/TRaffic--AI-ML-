import numpy as np

def point_in_polygon(point, polygon):
    """
    Checks if a point (x, y) is inside a polygon [(x1,y1), (x2,y2), ...].
    Uses the ray casting algorithm or cross product.
    """
    x, y = point
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xints:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def centroid(bbox):
    """Returns (cx, cy) of a bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2

def movement_vector(trajectory):
    """Returns (dx, dy) between the last two points of a trajectory."""
    if len(trajectory) < 2:
        return (0, 0)
    p1, p2 = trajectory[-2], trajectory[-1]
    return (p2[0] - p1[0], p2[1] - p1[1])

def compute_iou(bbox1, bbox2):
    """Computes Intersection over Union (IoU) of two boxes [x1, y1, x2, y2]."""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    union_area = box1_area + box2_area - inter_area
    if union_area == 0:
        return 0
    return inter_area / union_area
