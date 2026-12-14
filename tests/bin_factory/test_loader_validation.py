from types import SimpleNamespace

import numpy as np
from py123d.datatypes import detections, map_objects

from bin_factory import puffer_types, schema
from bin_factory.loader import extractor, mapping, validate_scenario


def _track(position, valid):
    length = len(valid)
    return schema.Track(
        type=int(puffer_types.AgentType.VEHICLE),
        position=np.asarray(position, dtype=np.float64),
        heading=np.zeros(length),
        velocity=np.zeros((length, 2)),
        valid=np.asarray(valid, dtype=np.int32),
        length=np.ones(length),
        width=np.ones(length),
        height=np.ones(length),
    )


def test_other_dynamic_labels_are_preserved_as_agents():
    assert mapping.AGENT_TYPE_MAP[detections.DefaultBoxDetectionLabel.TRAIN] == puffer_types.AgentType.OTHER
    assert mapping.AGENT_TYPE_MAP[detections.DefaultBoxDetectionLabel.ANIMAL] == puffer_types.AgentType.OTHER
    assert mapping.AGENT_TYPE_MAP[detections.DefaultBoxDetectionLabel.OTHER] == puffer_types.AgentType.OTHER


def test_missing_velocity_uses_real_frame_gap_and_keeps_observed():
    track = extractor._make_empty_track(5)
    track.position[:, 0] = [0, 0, 2, 0, 8]
    track.valid[:] = [1, 0, 1, 0, 1]
    track.velocity[2] = [9, 3]

    extractor._fill_missing_velocities(track, 0.5)

    np.testing.assert_allclose(track.velocity[0], [2, 0])
    np.testing.assert_allclose(track.velocity[2], [9, 3])
    np.testing.assert_allclose(track.velocity[4], [6, 0])
    np.testing.assert_array_equal(track.velocity[[1, 3]], 0)


def test_womd_prediction_targets_resolve_track_ids_and_ego():
    # Tracks 0..2 have WOMD ids 141, 5 and 7; track 2 is the ego.
    meta = {
        "timestamps_are_relative": True,
        "track_index_to_token": {0: "141", 1: "5", 2: "7"},
        "sdc_track_index": 2,
        "objects_of_interest": [141, 7],
        "tracks_to_predict": [{"track_index": 2}, {"track_index": 1}],
    }
    scene_api = SimpleNamespace(get_all_custom_modality_metadatas=lambda: {"aux": SimpleNamespace(metadata=meta)})
    agents = {i: extractor._make_empty_track(1) for i in range(3)}
    metadata = schema.ScenarioMetadata(id="s", dataset="wod-motion", scenario_length=1, dt=0.1)

    extractor._extract_prediction_targets(scene_api, {"141": 1, "5": 2}, agents, metadata)  # ty: ignore[invalid-argument-type]

    assert metadata.objects_of_interest == [1, 0]
    assert metadata.tracks_to_predict == [0, 2]


def test_static_map_in_a_global_frame_is_centred_and_a_map_near_the_origin_keeps_its_frame():
    def origin(points):
        lane = SimpleNamespace(centerline_3d=SimpleNamespace(array=np.array(points, dtype=np.float64)))
        return extractor._static_map_origin(SimpleNamespace(get_all_map_objects_in_layers=lambda layers: [lane]))  # ty: ignore[invalid-argument-type]

    # UTM at 4,690 km north: float32 steps are 0.5 m there.
    assert origin([[330654.2, 4689300.7, 3.0], [333453.4, 4691240.1, 5.0]]).tolist() == [332054.0, 4690270.0, 0.0]
    assert origin([[-16381.0, -9000.0, 0.0], [12000.0, 9000.0, 0.0]]).tolist() == [0.0, 0.0, 0.0]


def test_singleton_ego_corridor_is_valid():
    state = SimpleNamespace(center_se3=SimpleNamespace(x=1.0, y=2.0))
    map_api = SimpleNamespace(
        available_map_layers=[],
        map_is_per_log=False,
        query=lambda corridor, layers, predicate: {},
    )

    corridor = extractor._ego_corridor([state])
    polylines, surfaces, stop_zones, lane_ids = extractor._extract_map(map_api, np.zeros(3), corridor)  # ty: ignore[invalid-argument-type]

    assert polylines == {}
    assert surfaces == {}
    assert stop_zones == []
    assert lane_ids == set()


def test_stop_zones_drop_lanes_outside_corridor():
    state = SimpleNamespace(center_se3=SimpleNamespace(x=1.0, y=2.0))
    zone = SimpleNamespace(
        layer=map_objects.MapLayer.STOP_ZONE,
        stop_zone_type=map_objects.StopZoneType.STOP_SIGN,
        outline_3d=SimpleNamespace(array=np.zeros((4, 3))),
        lane_ids=[42],
    )
    map_api = SimpleNamespace(
        available_map_layers=[map_objects.MapLayer.STOP_ZONE],
        map_is_per_log=False,
        query=lambda corridor, layers, predicate: {map_objects.MapLayer.STOP_ZONE: [zone]},
    )

    corridor = extractor._ego_corridor([state])
    _polylines, _surfaces, stop_zones, _lane_ids = extractor._extract_map(map_api, np.zeros(3), corridor)  # ty: ignore[invalid-argument-type]

    assert stop_zones == []


def test_validation_rejects_non_xyz_geometry_and_nonfinite_dt():
    scenario = schema.PufferScenario(
        agents={},
        objects={},
        polylines={
            1: schema.RoadPolyline(
                layer=int(puffer_types.MapLayer.LANE),
                type=int(puffer_types.LaneType.SURFACE_STREET),
                polyline=np.zeros((2, 2)),
            )
        },
        metadata=schema.ScenarioMetadata(id="x", dataset="d", scenario_length=0, dt=np.nan),
    )

    errors = validate_scenario(scenario, level=1)

    assert "metadata.dt must be finite" in errors
    assert any("invalid shape" in error for error in errors)


def test_validation_rejects_converter_bugs_and_keeps_odd_data():
    def scene(track):
        return schema.PufferScenario(
            agents={0: track},
            objects={},
            polylines={},
            metadata=schema.ScenarioMetadata(id="x", dataset="d", scenario_length=2, dt=0.1),
        )

    # A 6 m jump in 0.1 s and a negative box size are data quality: Macadam decides at init
    odd = _track([[0, 0, 0], [6, 0, 0]], [1, 1])
    odd.height = np.array([1.0, -0.1])
    assert validate_scenario(scene(odd)) == []

    nan = _track([[0, 0, 0], [np.nan, 0, 0]], [1, 1])
    assert validate_scenario(scene(nan)) == ["Agent 0 position contains NaN or Inf"]

    routed = _track([[0, 0, 0], [1, 0, 0]], [1, 1])
    routed.route, routed.route_entry_s, routed.route_exit_s = [7], [0.0], [1.0]
    assert validate_scenario(scene(routed)) == ["Track 0 route references non-lane element 7"]
