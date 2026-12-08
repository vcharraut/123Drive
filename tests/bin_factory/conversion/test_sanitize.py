import numpy as np

from bin_factory import puffer_types, schema
from bin_factory.conversion.sanitize import (
    cap_dropped_streets,
    clean_map,
    drop_dead_end_lanes,
    prune_invalid_map_elements,
)


def _road(points, layer=puffer_types.MapLayer.LANE, kind=puffer_types.LaneType.SURFACE_STREET, **fields):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polyline = np.column_stack([points, np.zeros(len(points))])
    return schema.RoadPolyline(layer=int(layer), type=int(kind), polyline=polyline, **fields)


def _lane(points, exit_lanes=()):
    """A lane of `points` points at the origin."""
    return _road(np.zeros((points, 2)), exit_lanes=list(exit_lanes))


def _scenario(map_):
    return schema.PufferScenario(
        agents={},
        objects={},
        polylines=map_,
        metadata=schema.ScenarioMetadata(id="x", dataset="d", scenario_length=0, dt=0.0),
    )


def test_prune_drops_undersized_polylines_and_filters_dangling_refs():
    scenario = _scenario({1: _lane(2, exit_lanes=(2,)), 2: _lane(1)})  # lane 2 has < 2 points

    prune_invalid_map_elements(scenario, schema.ExtractionExtras())

    assert set(scenario.polylines) == {1}
    assert scenario.polylines[1].exit_lanes == []  # ref to pruned lane removed


def test_prune_filters_extras_against_surviving_lanes():
    scenario = _scenario({1: _lane(2), 2: _lane(1)})
    extras = schema.ExtractionExtras(
        traffic_lights={
            7: schema.TrafficLightTrack(position=np.zeros(3), states=[], controlled_lane=2),
            8: schema.TrafficLightTrack(position=np.zeros(3), states=[], controlled_lane=1),
        },
        stop_zones=[
            schema.StopZone(type=int(puffer_types.TCType.STOP_SIGN), polygon=np.zeros((4, 3)), controlled_lanes=[1, 2])
        ],
    )

    prune_invalid_map_elements(scenario, extras)

    assert set(extras.traffic_lights) == {8}  # TL on pruned lane 2 dropped
    assert extras.stop_zones[0].controlled_lanes == [1]


def test_drop_dead_end_lanes_keeps_the_largest_loop_without_dead_ends():
    bike = _road(np.zeros((2, 2)), kind=puffer_types.LaneType.BIKE_LANE, exit_lanes=[9])
    map_ = {
        # A loop of three lanes; lane 3 runs beside lane 2 and also leads into lane 1.
        1: _lane(2, exit_lanes=(2, 4)),
        2: _road(np.zeros((2, 2)), exit_lanes=[1], right_neighbor=[3, 7]),
        3: _road(np.zeros((2, 2)), exit_lanes=[1], left_neighbor=[2]),
        4: _lane(2, exit_lanes=(5,)),  # leaves the loop and leads to a lane without successor
        5: _lane(2),
        6: _lane(2, exit_lanes=(1,)),  # leads into the loop, but no kept lane reaches it
        7: _lane(2),  # beside lane 2, without successor
        8: _lane(2, exit_lanes=(9,)),  # a smaller loop
        9: _lane(2, exit_lanes=(8,)),
        10: bike,  # not a drivable lane: it stays, without its link to a dropped lane
        11: _road(
            [[0, 0], [1, 0]], layer=puffer_types.MapLayer.ROAD_EDGE, kind=puffer_types.RoadEdgeType.ROAD_EDGE_BOUNDARY
        ),
    }

    assert set(drop_dead_end_lanes(map_)) == {4, 5, 6, 7, 8, 9}

    assert set(map_) == {1, 2, 3, 10, 11}
    assert map_[1].exit_lanes == [2]
    assert map_[2].right_neighbor == [3]
    assert map_[10].exit_lanes == []


def test_cap_dropped_streets_cuts_the_kerbs_and_lines_of_a_dropped_side_street_and_closes_it():
    def kerb(points):
        points = np.asarray(points, dtype=np.float64)
        return _road(
            points[:, :2], layer=puffer_types.MapLayer.ROAD_EDGE, kind=puffer_types.RoadEdgeType.ROAD_EDGE_BOUNDARY
        )

    def surface(x0, y0, x1, y1):
        corners = [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], [x0, y0, 0]]
        return schema.RoadSurface(layer=int(puffer_types.MapLayer.LANE_GROUP), polygon=np.array(corners, dtype=float))

    # A main road along y = 0 that loops on itself, a side street north from x = 50 that ends nowhere, and beyond the
    # median kerb at y = -5 a dropped carriageway: the median already closes it, so it gets no cap.
    map_ = {
        1: _road([[0, 0], [100, 0]], exit_lanes=[1]),
        2: _road([[50, 5], [50, 60]]),
        3: kerb([[100, -5], [0, -5]]),  # kerbs run with the road on their left
        4: kerb([[0, 5], [45, 5]]),
        5: kerb([[55, 5], [100, 5]]),
        6: kerb([[45, 5], [45, 60]]),
        7: kerb([[55, 60], [55, 5]]),
        8: kerb([[0, 200], [10, 200]]),  # far from every lane: stays
        11: _road([[100, -20], [0, -20]]),
        12: kerb([[0, -30], [100, -30]]),
        14: _road(
            [[50, 5], [50, 60]], layer=puffer_types.MapLayer.ROAD_LINE, kind=puffer_types.RoadLineType.DASHED_YELLOW
        ),
        15: _road(
            [[0, -25], [100, -25]], layer=puffer_types.MapLayer.ROAD_LINE, kind=puffer_types.RoadLineType.DASHED_WHITE
        ),
    }
    scenario = _scenario(map_)
    scenario.surfaces = {9: surface(0, -5, 100, 5), 10: surface(45, 5, 55, 60), 13: surface(0, -30, 100, -5)}

    dropped = drop_dead_end_lanes(map_)
    original = dict(map_)  # dropping rebuilds the kept elements
    assert cap_dropped_streets(scenario, list(dropped.values()), step=1.0) == 1

    assert set(dropped) == {2, 11}
    remaining = [id(element) for element in map_.values()]
    assert all(id(original[i]) in remaining for i in (3, 4, 5, 8))
    assert not any(id(original[i]) in remaining for i in (6, 7, 12, 14, 15))  # cut or gone
    added = [element for element in map_.values() if id(element) not in {id(e) for e in original.values()}]
    (line,) = (element for element in added if element.is_line)  # the side street's line, up to the cap
    assert line.type == puffer_types.RoadLineType.DASHED_YELLOW
    assert line.polyline[:, :2].tolist() == [[50, 5], [50, 15]]
    new = [element.polyline for element in added if element.is_edge]
    kerbs = sorted((p for p in new if np.ptp(p[:, 0]) < 1e-6), key=lambda p: p[0, 0])
    assert [(p[0, 0], p[:, 1].min(), p[:, 1].max()) for p in kerbs] == [(45, 5, 15), (55, 5, 15)]
    (cap,) = (p for p in new if np.ptp(p[:, 0]) > 1e-6)
    assert np.allclose(cap[:, 1], 15)
    assert cap[0, 0] > cap[-1, 0]  # heading west, the kept road lies on its left
    assert cap[:, 0].min() <= 45
    assert cap[:, 0].max() >= 55
    assert np.abs(np.diff(cap[:, 0])).max() <= 1.0 + 1e-9


def test_clean_map_drops_distant_or_unknown_links_and_infers_undefined_types():
    polylines = {
        1: _road([[0, 0], [20, 0]], exit_lanes=[2, 3, 99]),
        2: _road([[21, 0], [40, 0]], kind=puffer_types.LaneType.UNDEFINED, entry_lanes=[1]),
        3: _road([[120, 0], [140, 0]], entry_lanes=[1]),  # a WOMD link to a lane 100 m away
    }

    clean_map(polylines)

    assert polylines[1].exit_lanes == [2]
    assert polylines[3].entry_lanes == []
    assert polylines[2].type == puffer_types.LaneType.SURFACE_STREET


def test_clean_map_keeps_only_neighbours_that_run_alongside():
    polylines = {
        1: _road([[0, 0], [40, 0]], left_neighbor=[2], right_neighbor=[3]),
        2: _road([[0, 3.5], [40, 3.5]]),
        3: _road([[0, -3.5], [3, -3.5], [40, -40.5]]),  # alongside for 3 m, then diverging
    }

    clean_map(polylines)

    assert polylines[1].left_neighbor == [2]
    assert polylines[1].right_neighbor == []


def test_clean_map_spreads_speed_limits_along_lane_links():
    polylines = {
        1: _road([[0, 0], [20, 0]], exit_lanes=[2], speed_limit_mps=13.9),
        2: _road([[20, 0], [40, 0]], entry_lanes=[1], exit_lanes=[3]),
        3: _road([[40, 0], [60, 0]], entry_lanes=[2]),
    }

    clean_map(polylines)

    assert [lane.speed_limit_mps for lane in polylines.values()] == [13.9, 13.9, 13.9]


def test_clean_map_trims_a_lane_end_hook_and_keeps_the_endpoints():
    hooked = [[0, 0], [0.2, 0.15], [0.4, 0], [5, 0], [10, 0]]
    polylines = {1: _road(hooked)}

    clean_map(polylines)

    np.testing.assert_array_equal(polylines[1].polyline[:, :2], np.array(hooked)[[0, 3, 4]])


def test_clean_map_drops_duplicate_road_lines_even_reversed_across_dash_solid_pairs():
    line = [[0, 5], [10, 5]]
    road_line, types = puffer_types.MapLayer.ROAD_LINE, puffer_types.RoadLineType
    polylines = {
        10: _road(line, layer=road_line, kind=types.DASH_SOLID_WHITE),
        11: _road(line[::-1], layer=road_line, kind=types.SOLID_DASH_WHITE),
        12: _road(line, layer=road_line, kind=types.SOLID_WHITE),
    }

    clean_map(polylines)

    assert list(polylines) == [10, 12]
