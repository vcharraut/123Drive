"""Tests for the traffic-controls processor.

Focus: a traffic light whose controlled lane is a bike lane must not be emitted as a
traffic control. In the py123d data a signal detection can reference a bike lane, which
`_extract_traffic_lights` keeps; rendered, its stop line lands at the bike lane's first
point ("the beginning of the bike lane"). Those signals are irrelevant to the vehicle
sim and are dropped here. Vehicle/bus-lane signals are kept.
"""

import dataclasses

import numpy as np
import pytest

from bin_factory import puffer_types, schema
from bin_factory.conversion.traffic_controls import process_traffic_controls


def _lane(lane_type, polyline):
    return schema.RoadPolyline(
        layer=int(puffer_types.MapLayer.LANE), type=int(lane_type), polyline=np.array(polyline, dtype=np.float64)
    )


def _scenario(lanes, length=5):
    return schema.PufferScenario(
        agents={},
        objects={},
        polylines=lanes,
        metadata=schema.ScenarioMetadata(id="t", dataset="d", scenario_length=length, dt=0.1),
    )


def _tl(controlled_lane, length=5):
    return schema.TrafficLightTrack(
        position=np.zeros(3, dtype=np.float64),
        states=[puffer_types.TLState.GREEN] * length,
        controlled_lane=controlled_lane,
    )


def test_bike_lane_traffic_light_is_dropped():
    # lane 1 = vehicle approach, lane 2 = parallel bike lane; both carry an input signal.
    scenario = _scenario(
        {
            1: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]]),
            2: _lane(puffer_types.LaneType.BIKE_LANE, [[0, 5, 0], [10, 5, 0]]),
        }
    )
    extras = schema.ExtractionExtras(traffic_lights={1: _tl(1), 2: _tl(2)})

    process_traffic_controls(scenario, extras)

    controlled = {lid for tc in scenario.traffic_controls for lid in tc.controlled_lanes}
    assert controlled == {1}  # the bike-lane signal (lane 2) is dropped
    assert all(tc.type == puffer_types.TCType.TRAFFIC_LIGHT for tc in scenario.traffic_controls)
    assert 2 in scenario.polylines  # the bike lane itself stays in the map


@pytest.mark.parametrize(
    ("lane_type", "kept"),
    [
        (puffer_types.LaneType.SURFACE_STREET, True),
        (puffer_types.LaneType.BUS_LANE, True),  # scope is bike-lane only: bus-lane signals are not dropped
        (puffer_types.LaneType.BIKE_LANE, False),
    ],
)
def test_lane_traffic_light_is_kept_at_lane_start_unless_on_a_bike_lane(lane_type, kept):
    scenario = _scenario({1: _lane(lane_type, [[0, 0, 0], [10, 0, 0]])})
    extras = schema.ExtractionExtras(traffic_lights={1: _tl(1)})

    process_traffic_controls(scenario, extras)

    assert [tc.controlled_lanes for tc in scenario.traffic_controls] == ([[1]] if kept else [])
    for tc in scenario.traffic_controls:  # stop line straddles the controlled lane's first point
        np.testing.assert_allclose(np.asarray(tc.stop_line, dtype=np.float64).mean(axis=0), [0.0, 0.0, 0.0], atol=1e-9)


def test_static_traffic_light_keeps_only_uncovered_lanes():
    scenario = _scenario(
        {
            1: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]]),
            2: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 5, 0], [10, 5, 0]]),
        }
    )
    zone = schema.StopZone(
        type=int(puffer_types.TCType.TRAFFIC_LIGHT),
        polygon=np.array([[0, -1, 0], [0, 6, 0], [1, 6, 0], [1, -1, 0]], dtype=np.float64),
        controlled_lanes=[1, 2],
    )
    extras = schema.ExtractionExtras(traffic_lights={1: _tl(1)}, stop_zones=[zone])

    process_traffic_controls(scenario, extras)

    assert [control.controlled_lanes for control in scenario.traffic_controls] == [[1], [2]]
    assert scenario.traffic_controls[1].states == [puffer_types.TLState.UNKNOWN] * 5


def test_static_traffic_light_leaves_out_bike_lanes():
    scenario = _scenario(
        {
            1: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]]),
            2: _lane(puffer_types.LaneType.BIKE_LANE, [[0, 5, 0], [10, 5, 0]]),
            3: _lane(puffer_types.LaneType.BIKE_LANE, [[0, 20, 0], [10, 20, 0]]),
        }
    )
    light = int(puffer_types.TCType.TRAFFIC_LIGHT)
    shared = np.array([[0, -1, 0], [0, 6, 0], [1, 6, 0], [1, -1, 0]], dtype=np.float64)
    bike_only = np.array([[0, 19, 0], [0, 21, 0], [1, 21, 0], [1, 19, 0]], dtype=np.float64)
    zones = [schema.StopZone(light, shared, controlled_lanes=[1, 2]), schema.StopZone(light, bike_only, [3])]
    stop_sign = schema.StopZone(int(puffer_types.TCType.STOP_SIGN), bike_only, controlled_lanes=[3])

    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=[*zones, stop_sign]))

    controls = [(control.type, control.controlled_lanes) for control in scenario.traffic_controls]
    assert controls == [(light, [1]), (int(puffer_types.TCType.STOP_SIGN), [3])]  # signs keep their bike lanes


def _approach_light_scenario(zone_x0):
    """nuPlan: the light is detected on connector 2, its stop polygon spans x0..x0+1 across approach lane 1."""
    approach = _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]])
    connector = _lane(puffer_types.LaneType.SURFACE_STREET, [[10, 0, 0], [20, 0, 0]])
    approach.exit_lanes, connector.entry_lanes = [2], [1]
    scenario = _scenario({1: approach, 2: connector})
    zone = schema.StopZone(
        type=int(puffer_types.TCType.TRAFFIC_LIGHT),
        polygon=np.array(
            [[zone_x0, -2, 0], [zone_x0, 2, 0], [zone_x0 + 1, 2, 0], [zone_x0 + 1, -2, 0]], dtype=np.float64
        ),
        controlled_lanes=[1],
    )
    process_traffic_controls(scenario, schema.ExtractionExtras(traffic_lights={2: _tl(2)}, stop_zones=[zone]))
    return scenario


# The polygon lies on the approach lane or up to 9 m into the connector; the line sits at its far edge, since
# vehicles stop before the polygon. A zone just short of the approach start counts too.
@pytest.mark.parametrize(("zone_x0", "expected_x"), [(4.0, 5.0), (13.0, 14.0), (-1.2, 0.0)])
def test_light_stop_line_lies_on_its_approach_stop_zone(zone_x0, expected_x):
    scenario = _approach_light_scenario(zone_x0)

    assert [tc.controlled_lanes for tc in scenario.traffic_controls] == [[2]]
    np.testing.assert_allclose(scenario.traffic_controls[0].stop_line.mean(axis=0), [expected_x, 0, 0], atol=1e-9)


def _junction_light_scenario(length):
    """nuPlan: light stop polygons on three approaches of junction 7 and on one of no junction, with no IDs."""
    ends = {1: [[-20, 0], [-10, 0]], 2: [[20, 3], [10, 3]], 3: [[0, -20], [0, -10]], 4: [[50, 0], [60, 0]]}
    lanes = {}
    for lane_id, (start, end) in ends.items():
        ahead = np.subtract(end, start)
        lanes[lane_id] = _lane(puffer_types.LaneType.SURFACE_STREET, [[*start, 0], [*end, 0]])
        lanes[lane_id + 10] = _lane(puffer_types.LaneType.SURFACE_STREET, [[*end, 0], [*(end + ahead), 0]])
        lanes[lane_id].exit_lanes, lanes[lane_id + 10].entry_lanes = [lane_id + 10], [lane_id]
        lanes[lane_id + 10].intersection_id = 7 if lane_id < 4 else -1
    light, square = int(puffer_types.TCType.TRAFFIC_LIGHT), np.array([[-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0]])
    zones = [schema.StopZone(light, square + np.array([*end, 0]), [i]) for i, (_, end) in ends.items()]
    scenario = _scenario(lanes, length)
    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=zones))
    return [(tc.controlled_lanes, tc.intersection_id, tc.phase_idx) for tc in scenario.traffic_controls]


def test_static_map_lights_take_the_junction_after_their_approach_and_scene_lights_keep_none():
    # Facing approaches 1 and 2 share a phase and the crossing approach 3 gets the next one.
    assert _junction_light_scenario(0) == [([1], 7, 0), ([2], 7, 0), ([3], 7, 1), ([4], -1, -1)]
    assert _junction_light_scenario(5) == [([1], -1, -1), ([2], -1, -1), ([3], -1, -1), ([4], -1, -1)]


def test_light_line_that_misses_its_lanes_is_rebuilt_across_them_at_their_stop_zone():
    # Lanes 1 and 2 run east into lanes 3 and 4. Their light has two stop polygons naming both lanes: the first lies on
    # another approach, the second across the next lanes. The line lies where the lanes leave the second polygon.
    street = puffer_types.LaneType.SURFACE_STREET
    lanes = {
        1: _lane(street, [[0, 0, 0], [10, 0, 0]]),
        2: _lane(street, [[0, 4, 0], [10, 4, 0]]),
        3: _lane(street, [[10, 0, 0], [30, 0, 0]]),
        4: _lane(street, [[10, 4, 0], [30, 4, 0]]),
    }
    lanes[1].exit_lanes, lanes[2].exit_lanes = [3], [4]
    scenario = _scenario(lanes, length=0)

    def zone(corners):
        polygon = np.array([[x, y, 0] for x, y in corners], dtype=np.float64)
        return schema.StopZone(type=int(puffer_types.TCType.TRAFFIC_LIGHT), polygon=polygon, controlled_lanes=[1, 2])

    elsewhere = zone([[50, 20], [52, 20], [52, 30], [50, 30]])
    across = zone([[13, -2], [15, -2], [15, 6], [13, 6]])
    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=[elsewhere, across]))

    (light,) = scenario.traffic_controls
    assert light.controlled_lanes == [1, 2]
    assert light.heading == pytest.approx(0.0)
    assert np.allclose(light.stop_line[:, :2], [[15, -1.75], [15, 5.75]])

    # A scene keeps the line through the first polygon, for now.
    scene = _scenario({i: dataclasses.replace(lane) for i, lane in lanes.items()}, length=5)
    process_traffic_controls(scene, schema.ExtractionExtras(stop_zones=[elsewhere, across]))
    assert scene.traffic_controls[0].stop_line[:, 0].min() >= 50


def test_light_line_on_entry_lane_upstream_of_junction_connectors_is_kept():
    # OpenDRIVE/CARLA lights name the junction connector lanes (straight, left, right) while the stop polygon sits on
    # the approach lane just upstream. Paths through entry -> connector cross the polygon, so the line is not rebuilt
    # across the diverging connector exits.
    street = puffer_types.LaneType.SURFACE_STREET
    lanes = {
        1: _lane(street, [[0, 0, 0], [10, 0, 0]]),
        2: _lane(street, [[10, 0, 0], [30, 0, 0]]),
        3: _lane(street, [[10, 0, 0], [20, 20, 0]]),
        4: _lane(street, [[10, 0, 0], [20, -20, 0]]),
    }
    lanes[1].exit_lanes = [2, 3, 4]
    for cid in (2, 3, 4):
        lanes[cid].entry_lanes = [1]
    scenario = _scenario(lanes, length=0)
    zone = schema.StopZone(
        type=int(puffer_types.TCType.TRAFFIC_LIGHT),
        polygon=np.array([[8, -2, 0], [10, -2, 0], [10, 2, 0], [8, 2, 0]], dtype=np.float64),
        controlled_lanes=[2, 3, 4],
    )
    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=[zone]))

    (light,) = scenario.traffic_controls
    assert light.stop_line[:, 0] == pytest.approx([9.0, 9.0])
    assert np.hypot(*(light.stop_line[1, :2] - light.stop_line[0, :2])) == pytest.approx(4.0)


@pytest.mark.parametrize(("link_length", "kept"), [(5.0, True), (7.0, False)])
def test_light_line_behind_a_short_link_between_junctions_is_kept(link_length, kept):
    # CARLA scores a red light before the first of two back-to-back junctions: the line lies on approach 1, before
    # link 2 (between the junctions) and connector 3 (the controlled lane). A line before a long link is rebuilt.
    street = puffer_types.LaneType.SURFACE_STREET
    lanes = {
        1: _lane(street, [[-30, 0, 0], [-link_length, 0, 0]]),
        2: _lane(street, [[-link_length, 0, 0], [0, 0, 0]]),
        3: _lane(street, [[0, 0, 0], [20, 0, 0]]),
    }
    lanes[1].exit_lanes, lanes[2].entry_lanes, lanes[2].exit_lanes, lanes[3].entry_lanes = [2], [1], [3], [2]
    scenario = _scenario(lanes, length=0)
    x0 = -link_length - 2
    polygon = np.array([[x0, -2, 0], [x0 + 1, -2, 0], [x0 + 1, 2, 0], [x0, 2, 0]], dtype=np.float64)
    zone = schema.StopZone(type=int(puffer_types.TCType.TRAFFIC_LIGHT), polygon=polygon, controlled_lanes=[3])
    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=[zone]))

    (light,) = scenario.traffic_controls
    assert (light.stop_line[:, 0] == pytest.approx([x0 + 0.5, x0 + 0.5])) == kept


def test_static_map_stop_sign_also_holds_on_a_light_lane():
    # CARLA scores a stop sign on a lane that a light also controls; scenes keep one control per lane.
    lanes = {1: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]])}
    square = np.array([[-1, -2, 0], [0, -2, 0], [0, 2, 0], [-1, 2, 0]], dtype=np.float64)
    light, stop = int(puffer_types.TCType.TRAFFIC_LIGHT), int(puffer_types.TCType.STOP_SIGN)
    zones = [schema.StopZone(light, square, [1]), schema.StopZone(stop, square, [1])]
    for length, types in ((0, [light, stop]), (5, [light])):
        scenario = _scenario({1: dataclasses.replace(lanes[1])}, length)
        process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=zones))
        assert [control.type for control in scenario.traffic_controls] == types


def test_closed_stop_zone_polygon_uses_unbiased_centroid_for_heading():
    # A closed 5-vertex stop strip on lane 1 (heading 0) near diverging lane 2 (heading 30 deg) must not weight
    # vertex 0 twice and drift its centroid onto lane 2, which would slice the 0.5 m strip diagonally into a stub.
    street = puffer_types.LaneType.SURFACE_STREET
    lanes = {
        1: _lane(street, [[0, 0, 0], [10, 0, 0]]),
        2: _lane(street, [[0, 0.4, 0], [10, 6.2, 0]]),
    }
    # Closed rectangle centred on (0, 0): 0.5 m along x, 3.5 m across y, repeated corner at y=+1.75 (toward lane 2).
    closed_strip = np.array(
        [[-0.25, 1.75, 0], [0.25, 1.75, 0], [0.25, -1.75, 0], [-0.25, -1.75, 0], [-0.25, 1.75, 0]],
        dtype=np.float64,
    )
    zone = schema.StopZone(int(puffer_types.TCType.STOP_SIGN), closed_strip, controlled_lanes=[1, 2])
    scenario = _scenario(lanes, length=0)
    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=[zone]))

    (stop,) = scenario.traffic_controls
    assert stop.heading == pytest.approx(0.0, abs=1e-6)
    assert np.hypot(*(stop.stop_line[1, :2] - stop.stop_line[0, :2])) == pytest.approx(3.5, abs=1e-6)


def test_stop_line_inside_a_junction_faces_its_approach_where_the_lane_turns():
    # The strip is square to the approach (heading 0); the junction lane under it already turns by 30 deg.
    street = puffer_types.LaneType.SURFACE_STREET
    lanes = {1: _lane(street, [[-10, 0, 0], [0, 0, 0]]), 2: _lane(street, [[0, 0, 0], [8.66, 5, 0]])}
    lanes[2].entry_lanes, lanes[2].intersection_id = [1], 7
    strip = np.array([[2.75, 0, 0], [3.25, 0, 0], [3.25, 3.5, 0], [2.75, 3.5, 0], [2.75, 0, 0]], dtype=np.float64)
    zone = schema.StopZone(int(puffer_types.TCType.STOP_SIGN), strip, controlled_lanes=[2], intersection_id=7)
    scenario = _scenario(lanes, length=0)
    process_traffic_controls(scenario, schema.ExtractionExtras(stop_zones=[zone]))

    (stop,) = scenario.traffic_controls
    assert stop.heading == pytest.approx(0.0, abs=1e-6)
    assert stop.stop_line[:, 0] == pytest.approx([3.0, 3.0])
    assert sorted(stop.stop_line[:, 1]) == pytest.approx([0.0, 3.5])
