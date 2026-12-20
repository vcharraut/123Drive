"""Median barrier of a divided highway, from OpenDRIVE through py123d to the road edges of the binary."""

import numpy as np
import shapely
from py123d.api.map.arrow.arrow_map_writer import ArrowMapWriter
from py123d.parser.opendrive.opendrive_map_parser import OpenDriveMapParser

from bin_factory import loader, serialize
from bin_factory.preparation import ConversionSettings, prepare_scenario


# CARLA Town13's highways: the two shoulders between the carriageways (lanes 1 and 2) are paved, with a concrete wall
# on their border, y = 3.5. The road climbs a straight 8% ramp from x = 100 to x = 200.
LANES = {4: "shoulder", 3: "driving", 2: "shoulder", 1: "shoulder", -1: "driving", -2: "shoulder"}
BARRIER = """<object id="1" name="JerseyBarrier" s="0" t="3.5" zOffset="0" hdg="0" type="-1"><outline>
  <cornerLocal u="0" v="0" z="0"/><cornerLocal u="100" v="0" z="0"/><cornerLocal u="200" v="0" z="8"/>
  <cornerLocal u="300" v="0" z="8"/></outline></object>"""


def _convert_highway(root, objects):
    def side(lane_ids):
        width = '<width sOffset="0" a="3.5" b="0" c="0" d="0"/>'
        return "".join(f'<lane id="{i}" type="{LANES[i]}">{width}</lane>' for i in lane_ids)

    path = root / "Highway.xodr"
    path.write_text(f"""<OpenDRIVE><header/><road id="1" length="300" junction="-1">
      <planView><geometry s="0" x="0" y="0" hdg="0" length="300"><line/></geometry></planView>
      <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/><elevation s="100" a="0" b="0.08" c="0" d="0"/>
        <elevation s="200" a="8" b="0" c="0" d="0"/></elevationProfile>
      <lanes><laneSection s="0"><left>{side([4, 3, 2, 1])}</left><center><lane id="0" type="none"/></center>
        <right>{side([-1, -2])}</right></laneSection></lanes><objects>{objects}</objects></road></OpenDRIVE>""")
    parser = OpenDriveMapParser(path)
    writer = ArrowMapWriter(force_map_conversion=True, maps_root=root / "maps", logs_root=root / "logs")
    writer.reset(parser.get_map_metadata())
    for map_object in parser.iter_map_objects():
        writer.write_map_object(map_object)
    writer.close()
    (map_api,) = loader.discover_scenes(py123d_data_root=str(root), workers=1, map_only=True, datasets=["opendrive"])
    scenario = prepare_scenario(map_api, ConversionSettings(reverse_road_edges=True))
    return serialize.binary_to_scenario(serialize.scenario_to_binary(scenario))


def _median_segments(scenario):
    edges = [element.polyline for element in scenario.polylines.values() if element.is_edge]
    segments = np.concatenate([np.stack([edge[:-1], edge[1:]], axis=1) for edge in edges])
    middle_y = segments[:, :, 1].mean(axis=1)
    along = np.abs(np.diff(segments[:, :, 0], axis=1)[:, 0]) > 0.1
    return segments[along & (middle_y > 0.1) & (middle_y < 6.9)]


def test_median_barrier_has_road_edges_with_the_road_on_the_left(tmp_path):
    segments = _median_segments(_convert_highway(tmp_path, BARRIER))

    for y, direction in ((3.1, -1.0), (3.9, 1.0)):  # the carriageway of lane -1 is below the wall, lane 3 above
        face = segments[np.abs(segments[:, :, 1].mean(axis=1) - y) < 0.05]
        assert shapely.MultiLineString(list(face[:, :, :2])).length > 299.0
        assert np.all(np.sign(np.diff(face[:, :, 0], axis=1)) == direction)
        assert np.abs(face[:, :, 2] - np.interp(face[:, :, 0], [100.0, 200.0], [0.0, 8.0])).max() < 0.2


def test_paved_median_without_barrier_has_no_road_edge(tmp_path):
    """CARLA Town04 has this lane layout without the wall; an edge there would be false."""
    assert len(_median_segments(_convert_highway(tmp_path, ""))) == 0
