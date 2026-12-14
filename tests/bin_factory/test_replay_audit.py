"""Replay audit: one hand-built scene per infraction, the fix loop, and parity with Macadam's replay_audit.py.

The parity test runs Macadam's script, so it needs a Macadam checkout with a built simulator: set MACADAM_DIR.
"""

import json
import os
import pathlib
import subprocess

import numpy as np
import pytest

from bin_factory import loader, puffer_types, replay_audit, schema, serialize
from bin_factory.preparation import ConversionSettings, prepare_scenario


DT = 0.1
FRAMES = 60
LANE_ID = 1
LANE_LENGTH = 200.0
STOP_LINE_X = 30.0


def _lane():
    x = np.linspace(0.0, LANE_LENGTH, 41)
    return schema.RoadPolyline(
        layer=int(puffer_types.MapLayer.LANE),
        type=int(puffer_types.LaneType.SURFACE_STREET),
        polyline=np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]),
        speed_limit_mps=13.9,
    )


def _edge(y):
    x = np.linspace(-20.0, LANE_LENGTH + 20.0, 49)
    return schema.RoadPolyline(
        layer=int(puffer_types.MapLayer.ROAD_EDGE),
        type=int(puffer_types.RoadEdgeType.ROAD_EDGE_BOUNDARY),
        polyline=np.column_stack([x, np.full_like(x, y), np.zeros_like(x)]),
    )


def _vehicle(x, y=None, route_from=None):
    """A logged vehicle at x[t], y[t] on the lane, routed along the lane from route_from (its first x by default)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x) if y is None else np.asarray(y, dtype=np.float64)
    velocity = np.column_stack([np.gradient(x, DT), np.gradient(y, DT)])
    moving = np.hypot(velocity[:, 0], velocity[:, 1]) > 0
    heading = np.where(moving, np.arctan2(velocity[:, 1], velocity[:, 0]), 0.0)
    entry_s = float(x[0] if route_from is None else route_from)
    return schema.Track(
        type=int(puffer_types.AgentType.VEHICLE),
        position=np.column_stack([x, y, np.zeros_like(x)]),
        heading=heading,
        velocity=velocity,
        valid=np.ones(len(x), dtype=np.int32),
        length=np.full(len(x), 4.5),
        width=np.full(len(x), 2.0),
        height=np.full(len(x), 1.6),
        route=[LANE_ID],
        route_entry_s=[entry_s],
        route_exit_s=[LANE_LENGTH],
    )


def _drive(x0, speed=10.0):
    return _vehicle(x0 + speed * DT * np.arange(FRAMES))


def _stop_line(tc_type, state):
    return schema.TrafficControl(
        id=9,
        type=int(tc_type),
        stop_line=np.array([[STOP_LINE_X, -4.0, 0.0], [STOP_LINE_X, 4.0, 0.0]]),
        heading=0.0,
        states=[int(state)] * FRAMES if tc_type == puffer_types.TCType.TRAFFIC_LIGHT else [],
        controlled_lanes=[LANE_ID],
    )


def _scene(agents, traffic_controls=()):
    return schema.PufferScenario(
        agents=dict(enumerate(agents)),
        objects={},
        polylines={LANE_ID: _lane(), 2: _edge(4.0), 3: _edge(-4.0)},
        surfaces={},
        traffic_controls=list(traffic_controls),
        metadata=schema.ScenarioMetadata(id="audit", dataset="test", scenario_length=FRAMES, dt=DT),
    )


def _write(directory, name, scenario):
    path = pathlib.Path(directory) / f"{name}.bin"
    path.write_bytes(serialize.scenario_to_binary(scenario))
    return str(path)


def _events(path):
    return {(event["id"], event["kind"]) for event in replay_audit.audit(path)["events"]}


def _stopping_vehicle():
    # Front bumper 0.75 m short of the line, held 1.5 s, then on through the junction
    approach = np.linspace(5.0, STOP_LINE_X - 3.0, 20)
    hold = np.full(15, STOP_LINE_X - 3.0)
    leave = STOP_LINE_X - 3.0 + 1.0 * DT * np.arange(1, FRAMES - 34) ** 1.5
    return _vehicle(np.concatenate([approach, hold, leave]))


HAND_BUILT = {
    "clean": _scene([_drive(10.0), _drive(0.0)]),
    "offroad": _scene([_drive(10.0), _vehicle(60.0 + np.arange(FRAMES), np.linspace(0.0, 6.0, FRAMES))]),
    "collision": _scene([_drive(10.0), _vehicle(np.full(FRAMES, 40.0))]),
    "red_light": _scene([_drive(10.0)], [_stop_line(puffer_types.TCType.TRAFFIC_LIGHT, puffer_types.TLState.RED)]),
    "green_light": _scene([_drive(10.0)], [_stop_line(puffer_types.TCType.TRAFFIC_LIGHT, puffer_types.TLState.GREEN)]),
    "stop_sign_run": _scene([_drive(10.0)], [_stop_line(puffer_types.TCType.STOP_SIGN, 0)]),
    "stop_sign_stop": _scene([_stopping_vehicle()], [_stop_line(puffer_types.TCType.STOP_SIGN, 0)]),
    "route_too_short": _scene([_drive(10.0), _vehicle(np.full(FRAMES, 190.0))]),
}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("clean", set()),
        ("offroad", {(1, "offroad")}),
        ("collision", {(0, "collision"), (1, "collision")}),
        ("red_light", {(0, "red_light")}),
        ("green_light", set()),
        ("stop_sign_run", {(0, "stop_sign")}),
        ("stop_sign_stop", set()),
        ("route_too_short", {(1, "removed_at_reset")}),  # 10 m of route left is within the 12 m goal radius
    ],
)
def test_audit_flags_each_infraction(tmp_path, name, expected):
    assert _events(_write(tmp_path, name, HAND_BUILT[name])) == expected


def test_audit_rejects_a_binary_macadam_cannot_load(tmp_path):
    scenario = _scene([_drive(10.0), _drive(-5.0)])  # The second route starts 5 m before its lane

    with pytest.raises(ValueError, match="Macadam cannot load"):
        replay_audit.audit(_write(tmp_path, "scene", scenario))


def test_audit_replays_only_vehicles_with_a_route(tmp_path):
    background = _drive(-5.0)
    background.route, background.route_entry_s, background.route_exit_s = [], [], []

    assert replay_audit.audit(_write(tmp_path, "scene", _scene([_drive(10.0), background])))["active"] == 1


def test_fix_hands_non_ego_offenders_to_replay_and_keeps_the_ego(tmp_path):
    scenario = _scene(
        [_drive(10.0), _vehicle(np.full(FRAMES, 40.0)), _vehicle(60.0 + np.arange(FRAMES), np.linspace(0, 6, FRAMES))]
    )
    path = _write(tmp_path, "scene", scenario)

    (result,) = replay_audit.audit_and_fix([path], workers=1)

    agents = serialize.binary_to_scenario(pathlib.Path(path).read_bytes()).agents
    assert [agents[agent_id].route for agent_id in range(3)] == [[LANE_ID], [], []]
    # The parked car still blocks the ego, now as background
    assert {(event["id"], event["kind"]) for event in result["events"]} == {(0, "collision")}
    assert result["active"] == 1


@pytest.mark.skipif(not os.environ.get("MACADAM_DIR"), reason="set MACADAM_DIR to a Macadam checkout with a built sim")
def test_audit_matches_macadam(tmp_path):
    for name, scenario in HAND_BUILT.items():
        _write(tmp_path, name, scenario)
    fixtures = pathlib.Path(__file__).parent.parent / "py123d_data"
    for scene in loader.discover_scenes(py123d_data_root=str(fixtures), workers=1, split_names=["wod-motion_train"]):
        _write(tmp_path, scene.log_name, prepare_scenario(scene, ConversionSettings(validate_level=2)))
    macadam = pathlib.Path(os.environ["MACADAM_DIR"])
    subprocess.run(
        [macadam / ".venv/bin/python", "scripts/replay_audit.py", tmp_path, "--out", tmp_path / "macadam.json"],
        cwd=macadam,
        env={**os.environ, "PYTHONPATH": str(macadam)},
        check=True,
    )

    expected = json.loads((tmp_path / "macadam.json").read_text())
    assert [replay_audit.audit(result["path"]) for result in expected] == expected


def test_clean_split_fixes_copies_drops_ego_infractions_and_keeps_the_source(tmp_path):
    raw = tmp_path / "train"
    raw.mkdir()
    names = ["clean", "offroad", "collision", "stop_sign_run"]
    paths = [_write(raw, name, HAND_BUILT[name]) for name in names]
    before = {path: pathlib.Path(path).read_bytes() for path in paths}

    replay_audit.write_clean(paths, tmp_path / "train_clean", workers=1)

    assert {path: pathlib.Path(path).read_bytes() for path in paths} == before
    clean = tmp_path / "train_clean"
    # The ego collides with a parked car: dropped. The ego runs a stop sign: kept, as in nuplan/val_clean
    assert sorted(path.stem for path in clean.glob("*.bin")) == ["clean", "offroad", "stop_sign_run"]
    assert serialize.binary_to_scenario((clean / "offroad.bin").read_bytes()).agents[1].route == []
    (failure,) = [json.loads(line) for line in (clean / "failures.jsonl").read_text().splitlines()]
    assert failure["error"] == "replay audit: ego collision"
    assert len(json.loads((clean / "replay_audit.json").read_text())) == 4
