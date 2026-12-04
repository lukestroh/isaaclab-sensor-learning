"""Genome <-> rig encoding for the NSGA-II search (scripts/moo/rig_codec.py)."""

import os
import re
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from moo import rig_codec as rc  # noqa: E402

SPACE_YAML = """\
name: test_space
attachment:
  type: spherical
  radii_m: [0.10, 0.20]
  colatitudes_deg: [10, 40]
sensors:
  allowed: ['small', 'big']
  min_total: 1
  max_total: 4
constraints:
  mesh_points: 2000
"""


@pytest.fixture
def catalog(tmp_path):
    tof = tmp_path / "sensors" / "tof"
    tof.mkdir(parents=True)
    (tof / "small.yaml").write_text(yaml.safe_dump({"model": "small", "dimensions": {"x": 0.01, "y": 0.01}, "cost": 10.0,
                                                    "data_type": "depth", "depth": {"width": 8, "height": 8},
                                                    "data_rate_hz": 15}))
    (tof / "big.yaml").write_text(yaml.safe_dump({"model": "big", "dimensions": {"x": 0.06, "y": 0.08}, "cost": 100.0,
                                                  "data_type": "depth", "depth": {"width": 16, "height": 16},
                                                  "data_rate_hz": 30}))
    (tof / "nodims.yaml").write_text(yaml.safe_dump({"model": "nodims", "cost": 1.0}))
    (tof / "empty.yaml").write_text("")
    return rc.SensorCatalog(str(tmp_path / "sensors"))


@pytest.fixture
def space(tmp_path):
    path = tmp_path / "space.yaml"
    path.write_text(SPACE_YAML)
    return rc.SearchSpace.from_yaml(str(path))


def test_bounds(space):
    assert space.n_var == 3 + 4
    assert space.xl.tolist() == [0, 0, 1, 0, 0, 0, 0]
    assert space.xu.tolist() == [1, 1, 4, 1, 1, 1, 1]
    return


def test_genome_round_trip_and_clipping(space):
    g = rc.Genome.from_x([1, 0, 3, 1, 0, 1, 0], space)
    assert g.to_x().tolist() == [1, 0, 3, 1, 0, 1, 0]
    clipped = rc.Genome.from_x([9, -1, 0, 5, 0, 0, 0], space)  # out of bounds -> clipped to [xl, xu]
    assert clipped.to_x().tolist() == [1, 0, 1, 1, 0, 0, 0]
    return


def test_unused_model_genes_do_not_change_the_rig(space):
    a = rc.Genome(0, 1, 2, (1, 0, 0, 0))
    b = rc.Genome(0, 1, 2, (1, 0, 1, 1))  # differs only after n_sensors
    c = rc.Genome(0, 1, 2, (0, 1, 0, 0))  # same models, swapped sites -> a different rig
    assert a.canonical() == b.canonical() and rc.rig_id(a, space) == rc.rig_id(b, space)
    assert rc.rig_id(a, space) != rc.rig_id(c, space)
    return


def test_rig_id_depends_on_search_space(space, tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text(SPACE_YAML.replace("0.20]", "0.25]"))  # same genome indexes a different radius
    g = rc.Genome(1, 1, 2, (0, 0, 0, 0))
    assert rc.rig_id(g, space) != rc.rig_id(g, rc.SearchSpace.from_yaml(str(other)))
    return


def test_decode_matches_lloyd_and_lists_sensors_in_site_order(space, catalog):
    g = rc.Genome(1, 1, 3, (0, 1, 0, 1))
    d = rc.decode(g, space, catalog)
    assert (d.radius, d.colatitude) == (0.20, 40.0)
    assert d.models == ["small", "big", "small"]
    assert d.sensor_names == ["small_s00", "big_s01", "small_s02"]
    assert d.site_poses.shape == (3, 7)
    np.testing.assert_allclose(d.site_poses[0, :3], [0, 0, 0.20], atol=1e-9)  # site 0 is the Lloyd pole
    np.testing.assert_allclose(np.linalg.norm(d.site_poses[:, :3], axis=1), 0.20, atol=1e-6)  # all on the sphere
    assert d.cost == 120.0
    assert d.samples_per_s == 8 * 8 * 15 + 16 * 16 * 30 + 8 * 8 * 15  # F3: width x height x rate, summed
    return


def test_spacing_feasibility(space, catalog):
    roomy = rc.decode(rc.Genome(1, 1, 2, (0, 0, 0, 0)), space, catalog)  # 2 small sensors on a wide platform
    cramped = rc.decode(rc.Genome(0, 0, 4, (1, 1, 1, 1)), space, catalog)  # 4 big sensors on a tiny cap
    single = rc.decode(rc.Genome(0, 0, 1, (1, 0, 0, 0)), space, catalog)
    assert roomy.feasible and roomy.spacing_violation < 0
    assert not cramped.feasible and cramped.spacing_violation > 0
    assert single.feasible and np.isinf(single.min_spacing)
    # required distance is the mean of the two footprint diagonals
    small_big = rc.decode(rc.Genome(1, 1, 2, (0, 1, 0, 0)), space, catalog)
    required = 0.5 * (np.hypot(0.01, 0.01) + np.hypot(0.06, 0.08))
    assert small_big.spacing_violation == pytest.approx(required - small_big.min_spacing)
    return


def test_missing_footprint_raises(catalog):
    with pytest.raises(ValueError, match="no footprint"):
        catalog.footprint("nodims")
    with pytest.raises(ValueError, match="empty"):
        catalog.footprint("empty")
    with pytest.raises(KeyError):
        catalog.footprint("unknown")
    return


def test_rig_yaml(space, catalog, tmp_path):
    d = rc.decode(rc.Genome(1, 1, 2, (1, 0, 0, 0)), space, catalog)
    rig = rc.rig_yaml_dict(d, space, catalog, run_id="nsga_x", generation=3, parents=["rig_a", "rig_b"])
    path = rc.write_rig_yaml(str(tmp_path / "rigs" / f"{d.rig_id}.yaml"), rig)
    with open(path) as f:
        loaded = yaml.safe_load(f)
    assert loaded["name"] == d.rig_id and loaded["generation"] == 3 and loaded["parents"] == ["rig_a", "rig_b"]
    assert loaded["layout"] == {"type": "spherical", "radius": 0.2, "colatitude": 40.0}
    assert [s["name"] for s in loaded["sensors"]] == ["big_s00", "small_s01"]
    assert [s["site"] for s in loaded["sensors"]] == [0, 1]
    assert loaded["sensors"][0]["sensor_type"] == "tof"
    assert loaded["genome"] == {"radius_idx": 1, "colat_idx": 1, "n_sensors": 2, "models": [1, 0]}
    assert loaded["derived"]["cost_usd"] == 110.0 and len(loaded["derived"]["site_poses"]) == 2
    assert loaded["derived"]["samples_per_s"] == 16 * 16 * 30 + 8 * 8 * 15
    return


def test_project_search_space_and_catalog_load():
    space = rc.SearchSpace.from_yaml(os.path.join(rc.PROJECT_DIR, "scripts", "moo", "config", "spherical_search_space.yaml"))
    catalog = rc.SensorCatalog()
    assert space.allowed_models  # whichever models the project allows must all load
    for model in space.allowed_models:
        catalog.check(model)
        assert catalog.footprint(model) > 0 and catalog.cost(model) > 0
    return


def test_samples_per_s_needs_resolution_and_rate(catalog):
    with pytest.raises(ValueError, match="nodims.*missing"):
        catalog.samples_per_s("nodims")
    return


def test_project_vl53l8cx_samples_per_s():
    assert rc.SensorCatalog().samples_per_s("vl53l8cx") == 8 * 8 * 15  # 8x8 zones at 15 Hz
    return


def _write_sensor(tmp_path, name: str, depth: dict, cost="10.0") -> rc.SensorCatalog:
    tof = tmp_path / "check" / "tof"
    tof.mkdir(parents=True, exist_ok=True)
    block = {"width": 24, "height": 24, "z_near": 0.05, "z_far": 2.0, **depth}
    (tof / f"{name}.yaml").write_text(
        f"model: {name}\ndata_type: depth\ndata_rate_hz: 30\ncost: {cost}\n"
        f"dimensions: {{x: 0.03, y: 0.03}}\ndepth: {yaml.safe_dump(block, default_flow_style=True)}"
    )
    return rc.SensorCatalog(str(tmp_path / "check"))


def test_catalog_check_accepts_dfov_or_hvfov(tmp_path):
    _write_sensor(tmp_path, "diag", {"dfov": 65.0}).check("diag")
    _write_sensor(tmp_path, "hv", {"hfov": 35.5, "vfov": 28.2}).check("hv")
    return


@pytest.mark.parametrize(
    "depth, cost, match",
    [
        ({"dfov": 65.0}, "1,745.00", "could not convert"),  # YAML reads "1,745.00" as a string
        ({}, "10.0", "either 'dfov' or both"),
        ({"dfov": 65.0, "hfov": 30.0, "vfov": 20.0}, "10.0", "either 'dfov' or both"),
        ({"hfov": 30.0}, "10.0", "missing \\['vfov'\\]"),
        ({"hfov": 190.0, "vfov": 20.0}, "10.0", "below 180"),
    ],
)
def test_catalog_check_rejects_bad_yamls(tmp_path, depth, cost, match):
    catalog = _write_sensor(tmp_path, "bad", depth, cost)
    with pytest.raises(ValueError, match=match):
        catalog.check("bad")
    return


def test_catalog_check_needs_the_depth_range(tmp_path):
    catalog = _write_sensor(tmp_path, "norange", {"dfov": 65.0})
    path = tmp_path / "check" / "tof" / "norange.yaml"
    path.write_text(path.read_text().replace("z_far: 2.0, ", ""))
    with pytest.raises(ValueError, match="missing 'z_far'"):
        catalog.check("norange")
    return


def test_hvfov_intrinsics():
    K = rc._camera_utils.get_intrinsic_matrix_from_hvfov(width=640, height=480, hfov=90.0, vfov=60.0)
    assert K[0, 0] == pytest.approx(320.0) and K[1, 1] == pytest.approx(240.0 / np.tan(np.deg2rad(30.0)))
    assert (K[0, 2], K[1, 2]) == (320.0, 240.0)
    # a dfov sensor gives the same matrix through the metadata entry point
    meta = {"width": 8, "height": 8, "dfov": 65.0}
    np.testing.assert_allclose(rc._camera_utils.get_intrinsic_matrix_from_metadata(meta),
                               rc._camera_utils.get_intrinsic_matrix_from_dfov(width=8, height=8, dfov=65.0))
    return


def test_sensor_names_are_usd_prim_names(tmp_path):
    """Model 'as-dt1': the '-' is not allowed in a USD prim name (the camera spawn failed with an empty path)."""
    tof = tmp_path / "hy" / "tof"
    tof.mkdir(parents=True)
    for name in ("as-dt1", "helios2-narrow"):
        (tof / f"{name}.yaml").write_text(yaml.safe_dump({"model": name, "dimensions": {"x": 0.01, "y": 0.01},
                                                          "cost": 1.0, "data_type": "depth",
                                                          "depth": {"width": 8, "height": 8}, "data_rate_hz": 15}))
    catalog = rc.SensorCatalog(str(tmp_path / "hy"))
    path = tmp_path / "space_hy.yaml"
    path.write_text(SPACE_YAML.replace("allowed: ['small', 'big']", "allowed: ['as-dt1', 'helios2-narrow']"))
    space = rc.SearchSpace.from_yaml(str(path))
    assert space.allowed_models == ("as-dt1", "helios2-narrow")
    d = rc.decode(rc.Genome(1, 1, 2, (0, 1) + (0,) * (space.max_total - 2)), space, catalog)
    assert d.sensor_names == ["as_dt1_s00", "helios2_narrow_s01"]
    rig = rc.rig_yaml_dict(d, space, catalog)
    assert [s["model"] for s in rig["sensors"]] == ["as-dt1", "helios2-narrow"]  # the yaml keeps the model name
    return


def _rig(**overrides) -> dict:
    rig = {"name": "seed", "layout": {"type": "spherical", "radius": 0.15, "colatitude": 25},
           "sensors": [{"name": "s0", "model": "small", "sensor_type": "tof"},
                       {"name": "s1", "model": "big", "sensor_type": "tof"}]}  # fmt: skip
    rig.update(overrides)
    return rig


def test_check_rig_yaml_accepts_a_well_formed_rig(space, catalog, tmp_path):
    path = tmp_path / "rig.yaml"
    path.write_text(yaml.safe_dump(_rig(description="extra keys are fine")))
    assert rc.check_rig_yaml(str(path), space, catalog)["sensors"][1]["model"] == "big"
    # values between grid points are fine (they snap); the project's own seed rig passes against the project's space
    project_space = rc.SearchSpace.from_yaml(os.path.join(rc.PROJECT_DIR, "scripts", "moo", "config",
                                                          "spherical_search_space.yaml"))  # fmt: skip
    rc.check_rig_yaml(os.path.join(rc.PROJECT_DIR, "data", "rigs", "test_rig0.yaml"), project_space, rc.SensorCatalog())
    return


@pytest.mark.parametrize("rig, expected", [
    (_rig(layout={"type": "planar", "radius": 0.15, "colatitude": 25}), "layout.type must be 'spherical'"),
    (_rig(layout={"type": "spherical", "radius": "0.15", "colatitude": 25}), "layout.radius must be a number"),
    (_rig(layout={"type": "spherical", "radius": 0.5, "colatitude": 25}), "layout.radius 0.5 m is outside"),
    (_rig(layout={"type": "spherical", "radius": 0.15}), "layout.colatitude must be a number"),
    (_rig(sensors=[]), "'sensors' must be a non-empty list"),
    (_rig(sensors=[{"name": f"s{i}", "model": "small", "sensor_type": "tof"} for i in range(5)]),
     "5 sensors is outside the search space's 1 ... 4"),
    (_rig(sensors=[{"name": "s0", "model": "small"}]), "sensors[0] is missing ['sensor_type']"),
    (_rig(sensors=[{"name": "as-dt1_s00", "model": "small", "sensor_type": "tof"}]), "not a valid USD prim name"),
    (_rig(sensors=[{"name": "s0", "model": "tiny", "sensor_type": "tof"}]), "model 'tiny' is not allowed"),
    (_rig(sensors=[{"name": "s0", "model": "small", "sensor_type": "camera"}]), "does not match model 'small'"),
    (_rig(sensors=[{"name": "s0", "model": "small", "sensor_type": "tof"}] * 2), "repeated: ['s0']"),
    (["not", "a", "mapping"], "expected a mapping"),
])  # fmt: skip
def test_check_rig_yaml_rejects(space, catalog, tmp_path, rig, expected):
    path = tmp_path / "rig.yaml"
    path.write_text(yaml.safe_dump(rig))
    with pytest.raises(ValueError, match=re.escape(expected)):
        rc.check_rig_yaml(str(path), space, catalog)
    return


def test_check_rig_yaml_lists_every_problem_and_missing_files(space, catalog, tmp_path):
    path = tmp_path / "rig.yaml"
    path.write_text(yaml.safe_dump(_rig(layout={"type": "spherical", "radius": 9, "colatitude": 99},
                                        sensors=[{"name": "0bad", "model": "tiny", "sensor_type": "tof"}])))  # fmt: skip
    with pytest.raises(ValueError) as err:
        rc.check_rig_yaml(str(path), space, catalog)
    assert str(err.value).count("\n  - ") == 4  # radius, colatitude, name, model
    with pytest.raises(ValueError, match="no such file"):
        rc.check_rig_yaml(str(tmp_path / "missing.yaml"), space, catalog)
    (tmp_path / "broken.yaml").write_text("layout: [unclosed")
    with pytest.raises(ValueError, match="not valid YAML"):
        rc.check_rig_yaml(str(tmp_path / "broken.yaml"), space, catalog)
    return
