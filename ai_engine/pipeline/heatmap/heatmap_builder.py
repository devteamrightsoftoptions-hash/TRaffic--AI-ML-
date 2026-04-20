"""
heatmap_builder.py
------------------
Spatial traffic density accumulator for Heatmap generation.

Stores vehicle positions over time and exports a weighted JSON
structure for Leaflet.js visualization.
"""

import json
from typing import List, Dict, Any

class HeatmapBuilder:
    """Consolidates vehicle detections into a weighted spatial grid."""

    def __init__(self, res_w=640, res_h=480):
        self.points = [] # List of [x, y, weight]
        self.resolution = (res_w, res_h)

    def update(self, tracked_objs: List[Any]):
        """Accumulates track centers into the global heatmap data."""
        for obj in tracked_objs:
            # Centroid point from bbox [x1, y1, x2, y2]
            bbox = obj.get("bbox", [0, 0, 0, 0])
            x = int(bbox[0] + bbox[2]) // 2
            y = int(bbox[1] + bbox[3]) // 2
            
            # Weighted point [x, y, intensity]
            self.points.append([x, y, 0.5]) # Initial intensity

    def export(self) -> List[List[float]]:
        """Returns the accumulated heatmap data points."""
        # Optional: Normalize or downsample if points count > 10,000
        return self.points[:5000] # Limit for performant JSON transfer

    def clear(self):
        self.points = []
