import numpy as np
import pytest

from bin_factory import puffer_types, schema
from bin_factory.conversion.geometry import (
    _simplify_polyline,
    interpolate_all_polygons,
    locate_on_polyline,
    process_polylines,
)
from bin_factory.schema import arc_length


def test_arc_length_cumulative():
    line = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
    np.testing.assert_allclose(arc_length(line), [0.0, 3.0, 7.0])


def test_arc_length_uses_all_columns():
    line = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])  # vertical segment
    np.testing.assert_allclose(arc_length(line), [0.0, 5.0])


def test_arc_length_degenerate():
    np.testing.assert_array_equal(arc_length(np.zeros((1, 3))), [0.0])
    assert arc_length(np.zeros((0, 3))).shape == (0,)


def test_simplification_recovers_z_from_original_station():
    line = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.1], [2.0, 0.0, 0.2], [3.0, 0.0, 0.3], [3.0, 1.0, 0.4]])

    simplified = _simplify_polyline(line, 0.5)

    np.testing.assert_allclose(simplified[:, 2], [0.0, 0.1, 0.3, 0.4])


def test_simplification_preserves_z_when_xy_revisits():
    line = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 10.0], [2.0, 0.0, 20.0], [1.0, 1.0, 30.0], [0.0, 2.0, 40.0]])

    simplified = _simplify_polyline(line, 0.1)

    np.testing.assert_array_equal(simplified, line)


S = np.arange(0.0, 400.5, 2.0)
ROADS = {
    "hill": np.column_stack([S, np.zeros_like(S), 8.0 * np.sin(np.pi * S / 400.0) ** 2]),
    "ramp": np.column_stack([S, np.zeros_like(S), np.interp(S, [100.0, 200.0], [0.0, 6.0])]),
    "curved_hill": np.column_stack([300.0 * np.sin(S / 300.0), 300.0 * np.cos(S / 300.0), 4.0 * np.cos(S / 40.0)]),
}


def _static_map(**elements):
    metadata = schema.ScenarioMetadata(id="x", dataset="d", scenario_length=0, dt=0.0)
    return schema.PufferScenario(agents={}, objects={}, metadata=metadata, **elements)


@pytest.mark.parametrize("layer", [puffer_types.MapLayer.LANE, puffer_types.MapLayer.ROAD_EDGE])
@pytest.mark.parametrize("road", ROADS)
def test_processed_polylines_keep_the_height_of_hills(road, layer):
    """Simplifying in 2D alone flattens a hill on a straight road: 8 m here, 3.6 m on CARLA Town13."""
    line = ROADS[road]
    scenario = _static_map(polylines={1: schema.RoadPolyline(layer=int(layer), type=1, polyline=line.copy())})

    process_polylines(scenario)

    processed = scenario.polylines[1].polyline
    gap, _, _, height = locate_on_polyline(line[:, :2], processed)
    assert gap.max() <= 0.101
    assert np.abs(height - line[:, 2]).max() <= 0.101


def test_simplification_adds_no_vertex_to_a_constant_slope():
    line = np.column_stack([S, np.zeros_like(S), 0.08 * S])

    np.testing.assert_array_equal(_simplify_polyline(line, 0.1), line[[0, -1]])


def test_surface_outlines_keep_the_height_of_hills():
    left = ROADS["hill"]
    outline = np.vstack([left, left[::-1] + np.array([0.0, 4.0, 0.0])])
    scenario = _static_map(polylines={}, surfaces={1: schema.RoadSurface(layer=1, polygon=outline)})

    interpolate_all_polygons(scenario, tolerance=0.1)

    polygon = scenario.surfaces[1].polygon
    np.testing.assert_array_equal(polygon[0], polygon[-1])
    assert np.abs(locate_on_polyline(left[:, :2], polygon)[3] - left[:, 2]).max() <= 0.101
