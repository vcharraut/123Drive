"""Tests for the traffic-controls processor.

Focus: a traffic light whose controlled lane is a bike lane must not be emitted as a
traffic control. In the py123d data a signal detection can reference a bike lane, which
`_extract_traffic_lights` keeps; rendered, its stop line lands at the bike lane's first
point ("the beginning of the bike lane"). Those signals are irrelevant to the vehicle
sim and are dropped here. Vehicle/bus-lane signals are kept.
"""

import numpy as np

from bin_factory import puffer_types, schema
from bin_factory.transforms.traffic_controls import process_traffic_controls


def _lane(lane_type, polyline):
    return schema.MapElement(type=int(lane_type), polyline=np.array(polyline, dtype=np.float64))


def _scenario(lanes, length=5):
    return schema.PufferScenario(
        agents={},
        objects={},
        map=lanes,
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

    controlled = {lid for tc in scenario.traffic_controls for lid in tc["controlled_lanes"]}
    assert controlled == {1}  # the bike-lane signal (lane 2) is dropped
    assert all(tc["type"] == puffer_types.TCType.TRAFFIC_LIGHT for tc in scenario.traffic_controls)
    assert 2 in scenario.map  # the bike lane itself stays in the map


def test_vehicle_lane_traffic_light_is_kept_at_lane_start():
    scenario = _scenario({1: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]])})
    extras = schema.ExtractionExtras(traffic_lights={1: _tl(1)})

    process_traffic_controls(scenario, extras)

    assert [tc["controlled_lanes"] for tc in scenario.traffic_controls] == [[1]]
    # stop line straddles the controlled lane's first point
    stop_line = np.asarray(scenario.traffic_controls[0]["stop_line"], dtype=np.float64)
    np.testing.assert_allclose(stop_line.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-9)


def test_bus_lane_traffic_light_is_kept():
    # scope is bike-lane only: bus-lane signals are not dropped
    scenario = _scenario({1: _lane(puffer_types.LaneType.BUS_LANE, [[0, 0, 0], [10, 0, 0]])})
    extras = schema.ExtractionExtras(traffic_lights={1: _tl(1)})

    process_traffic_controls(scenario, extras)

    assert [tc["controlled_lanes"] for tc in scenario.traffic_controls] == [[1]]


def test_only_bike_lane_signal_yields_no_traffic_controls():
    scenario = _scenario({2: _lane(puffer_types.LaneType.BIKE_LANE, [[0, 0, 0], [10, 0, 0]])})
    extras = schema.ExtractionExtras(traffic_lights={2: _tl(2)})

    process_traffic_controls(scenario, extras)

    assert scenario.traffic_controls == []


def _stop_zone(controlled_lane, junction_id=-1, phase_idx=-1):
    return schema.StopZone(
        type=int(puffer_types.TCType.TRAFFIC_LIGHT),
        polygon=np.array([[0.0, -1.0, 0.0], [0.5, -1.0, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        controlled_lanes=[controlled_lane],
        junction_id=junction_id,
        phase_idx=phase_idx,
    )


def test_stop_zone_phases_are_compacted_per_junction():
    lanes = {
        lane_id: _lane(puffer_types.LaneType.SURFACE_STREET, [[0.0, float(lane_id), 0.0], [5.0, float(lane_id), 0.0]])
        for lane_id in range(4)
    }
    scenario = _scenario(lanes, length=0)
    extras = schema.ExtractionExtras(
        stop_zones=[_stop_zone(0, 7, 1), _stop_zone(1, 7, 3), _stop_zone(2, 7, 3), _stop_zone(3)],
    )
    process_traffic_controls(scenario, extras)

    phases = [(tc["junction_id"], tc["phase_idx"]) for tc in scenario.traffic_controls]
    assert phases == [(7, 0), (7, 1), (7, 1), (-1, -1)]


def test_log_traffic_lights_carry_no_phase():
    lanes = {0: _lane(puffer_types.LaneType.SURFACE_STREET, [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])}
    scenario = _scenario(lanes)
    process_traffic_controls(scenario, schema.ExtractionExtras(traffic_lights={0: _tl(0)}))
    assert [(tc["junction_id"], tc["phase_idx"]) for tc in scenario.traffic_controls] == [(-1, -1)]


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

    assert [control["controlled_lanes"] for control in scenario.traffic_controls] == [[1], [2]]
    assert scenario.traffic_controls[1]["states"] == [puffer_types.TLState.UNKNOWN] * 5


def _light_zone(polygon, controlled_lanes):
    return schema.StopZone(
        type=int(puffer_types.TCType.TRAFFIC_LIGHT),
        polygon=np.array(polygon, dtype=np.float64),
        controlled_lanes=controlled_lanes,
    )


def test_stop_zone_inside_a_curved_connector_takes_the_local_heading():
    # lane 1 runs east, lane 2 is a quarter-circle connector (radius 20) turning north; the zone sits 45 degrees in,
    # where the connector heads north-east, as a 0.5 m band across the lane there.
    angles = np.linspace(-np.pi / 2, 0.0, 30)
    connector = np.column_stack([20 * np.cos(angles), 20 + 20 * np.sin(angles), np.zeros_like(angles)])
    lanes = {
        1: _lane(puffer_types.LaneType.SURFACE_STREET, [[-10, 0, 0], [0, 0, 0]]),
        2: _lane(puffer_types.LaneType.SURFACE_STREET, connector),
    }
    lanes[1].exit_lanes, lanes[2].entry_lanes = [2], [1]
    mid = np.array([20 * np.cos(-np.pi / 4), 20 + 20 * np.sin(-np.pi / 4)])
    along, across = np.array([1.0, 1.0]) / np.sqrt(2), np.array([-1.0, 1.0]) / np.sqrt(2)
    corners = [
        mid - 0.25 * along - 1.75 * across,
        mid + 0.25 * along - 1.75 * across,
        mid + 0.25 * along + 1.75 * across,
        mid - 0.25 * along + 1.75 * across,
    ]
    scenario = _scenario(lanes)
    extras = schema.ExtractionExtras(stop_zones=[_light_zone([[x, y, 0.0] for x, y in corners], [2])])

    process_traffic_controls(scenario, extras)

    (control,) = scenario.traffic_controls
    assert abs(control["heading"] - np.pi / 4) < 0.05  # the local tangent, not the eastbound entry direction
    stop_line = np.asarray(control["stop_line"], dtype=np.float64)
    assert abs(np.linalg.norm(stop_line[1, :2] - stop_line[0, :2]) - 3.5) < 0.1  # spans the whole band
    np.testing.assert_allclose(stop_line[:, :2].mean(axis=0), mid, atol=0.05)


def test_stop_zone_at_the_lane_entry_keeps_the_entry_heading():
    lanes = {
        1: _lane(puffer_types.LaneType.SURFACE_STREET, [[-10, 0, 0], [0, 0, 0]]),
        2: _lane(puffer_types.LaneType.SURFACE_STREET, [[0, 0, 0], [10, 0, 0]]),
    }
    lanes[1].exit_lanes, lanes[2].entry_lanes = [2], [1]
    scenario = _scenario(lanes)
    extras = schema.ExtractionExtras(
        stop_zones=[_light_zone([[0, -1.75, 0], [0.5, -1.75, 0], [0.5, 1.75, 0], [0, 1.75, 0]], [2])]
    )

    process_traffic_controls(scenario, extras)

    (control,) = scenario.traffic_controls
    assert abs(control["heading"]) < 1e-6
    np.testing.assert_allclose(np.asarray(control["stop_line"])[:, :2].mean(axis=0), [0.25, 0.0], atol=1e-6)
