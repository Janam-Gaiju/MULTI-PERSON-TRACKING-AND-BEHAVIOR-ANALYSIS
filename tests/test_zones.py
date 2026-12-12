from app.analytics.zone_manager import ZoneManager, point_in_polygon

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
L_SHAPE = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]   # concave


def test_inside_outside():
    assert point_in_polygon((5, 5), SQUARE)
    assert not point_in_polygon((15, 5), SQUARE)
    assert not point_in_polygon((-1, 5), SQUARE)


def test_boundary_counts_as_inside():
    assert point_in_polygon((0, 5), SQUARE)       # on edge
    assert point_in_polygon((10, 10), SQUARE)     # on vertex


def test_concave_polygon():
    assert point_in_polygon((2, 8), L_SHAPE)      # in the vertical arm
    assert not point_in_polygon((8, 8), L_SHAPE)  # in the notch


def test_zone_manager_overlap_and_names():
    zm = ZoneManager.from_config([
        {"name": "A", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]},
        {"name": "B", "polygon": [[5, 5], [15, 5], [15, 15], [5, 15]]},
    ])
    assert zm.zones_containing((7, 7)) == {"A", "B"}
    assert zm.zones_containing((2, 2)) == {"A"}
    assert zm.zones_containing((50, 50)) == set()


def test_default_zones_valid_and_non_overlapping():
    from app.analytics.zone_manager import default_zones
    zs = default_zones(1280, 720)
    zm = ZoneManager.from_config(zs)
    assert len(zs) == 2
    for z in zs:
        for x, y in z["polygon"]:
            assert 0 <= x <= 1280 and 0 <= y <= 720
    assert zm.zones_containing((300, 500)) == {"Zone A - Left Area"}
    assert zm.zones_containing((900, 500)) == {"Zone B - Right Area"}
    assert zm.zones_containing((640, 500)) == set()          # gap between the zones
