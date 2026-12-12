"""Zone geometry. Pure-Python point-in-polygon (ray casting) so it is easy to explain and test."""
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Set, Tuple

Point = Tuple[float, float]


def _on_segment(p: Point, a: Point, b: Point, eps: float = 1e-9) -> bool:
    (px, py), (ax, ay), (bx, by) = p, a, b
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > eps:
        return False
    return min(ax, bx) - eps <= px <= max(ax, bx) + eps and min(ay, by) - eps <= py <= max(ay, by) + eps


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    """Ray casting: cast a ray to +x from p and count edge crossings; odd = inside.
    Points exactly on an edge or vertex count as INSIDE (documented boundary rule).
    Works for concave polygons."""
    x, y = p
    n = len(poly)
    inside = False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if _on_segment(p, a, b):
            return True
        (x1, y1), (x2, y2) = a, b
        if (y1 > y) != (y2 > y):                      # edge straddles the ray's y
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x_cross > x:
                inside = not inside
    return inside


@dataclass
class Zone:
    name: str
    polygon: List[Point]

    def contains(self, p: Point) -> bool:
        return point_in_polygon(p, self.polygon)


class ZoneManager:
    def __init__(self, zones: Iterable[Zone]):
        self.zones = list(zones)
        if not self.zones:
            raise ValueError("At least one zone is required")

    @classmethod
    def from_config(cls, zone_cfg: list) -> "ZoneManager":
        zones = []
        for z in zone_cfg:
            poly = [(float(x), float(y)) for x, y in z["polygon"]]
            if len(poly) < 3:
                raise ValueError(f"Zone '{z['name']}' needs at least 3 points")
            zones.append(Zone(z["name"], poly))
        return cls(zones)

    @property
    def names(self) -> List[str]:
        return [z.name for z in self.zones]

    def zones_containing(self, p: Point) -> Set[str]:
        """All zones whose polygon contains the point (zones may overlap)."""
        return {z.name for z in self.zones if z.contains(p)}


def default_zones(width: int, height: int) -> list:
    """Two placeholder zones (left / right of the lower-middle frame) so a brand-new video
    produces a full annotated output immediately. Redraw proper zones with tools/draw_zones.py."""
    def rect(x0, y0, x1, y1):
        return [[int(width * x0), int(height * y0)], [int(width * x1), int(height * y0)],
                [int(width * x1), int(height * y1)], [int(width * x0), int(height * y1)]]
    return [
        {"name": "Zone A - Left Area", "polygon": rect(0.08, 0.30, 0.47, 0.92)},
        {"name": "Zone B - Right Area", "polygon": rect(0.53, 0.30, 0.92, 0.92)},
    ]
