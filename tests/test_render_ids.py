"""Incremental render-id table (table 2) and its lookup into the custom instance map (table 1)."""

import os
import sys
from types import SimpleNamespace

import h5py
import pytest
import torch

from isaaclab_sensor_learning.nbv.render_ids import RenderIdConflictError, RenderIdTable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from data_utils import capture_data_logger  # noqa: E402

TREE = "/World/envs/env_{}/tree/trunkId_0"
PRIMS = {
    f"env_{e}": {TREE.format(e): 0, TREE.format(e) + "/branchL_0_Id_000": 1, TREE.format(e) + "/spurId_0000": 2}
    for e in range(2)
}


def frame(*entries):
    """idToLabels as Replicator gives it: string keys -> prim path labels."""
    return {str(rid): label for rid, label in entries}


def test_lookup_per_env():
    table = RenderIdTable(PRIMS)
    table.update(frame((0, "BACKGROUND"), (1, "UNLABELLED"), (7, TREE.format(0)), (9, TREE.format(1) + "/spurId_0000")))
    lut0, lut1 = table.env_lut(0), table.env_lut(1)
    assert lut0[7] == 0 and lut0[9] == -1  # id 9 is env 1's spur
    assert lut1[9] == 2 and lut1[7] == -1
    assert lut0[0] == -1 and lut0[1] == -1  # background / unlabelled never map to an instance
    return


def test_only_new_ids_are_processed_and_lookups_are_cached():
    table = RenderIdTable(PRIMS)
    assert table.update(frame((7, TREE.format(0)))) == 1
    lut_before, version = table.env_lut(0), table.version
    assert table.update(frame((7, TREE.format(0)))) == 0  # nothing new: no work, same cached lookup
    assert table.env_lut(0) is lut_before and table.version == version
    assert table.update(frame((7, TREE.format(0)), (8, TREE.format(0) + "/spurId_0000"))) == 1
    assert table.version == version + 1 and table.env_lut(0)[8] == 2
    return


def test_table_grows_for_large_render_ids():
    table = RenderIdTable(PRIMS)
    table.update(frame((3, TREE.format(0))))
    table.update(frame((40_000, TREE.format(1) + "/branchL_0_Id_000")))
    assert table.env_lut(1)[40_000] == 1 and table.env_lut(0)[3] == 0
    return


def test_unknown_prims_are_recorded_but_not_mapped():
    table = RenderIdTable(PRIMS)
    table.update(frame((5, "/World/envs/env_0/ground")))
    lut = table.env_lut(0)
    assert table.labels[5] == "/World/envs/env_0/ground"
    assert lut.numel() <= 5 or lut[5] == -1  # ids past the end are out of range; nbv bounds-checks them as -1
    return


def test_conflicting_id_raises():
    table = RenderIdTable(PRIMS, validate_every=0)
    table.update(frame((7, TREE.format(0))))
    table._seen_keys.discard("7")  # simulate the same id arriving again as "new" with a different prim
    with pytest.raises(RenderIdConflictError, match="render id 7"):
        table.update(frame((7, TREE.format(1))))
    return


def test_periodic_validation_catches_a_changed_known_id():
    table = RenderIdTable(PRIMS, validate_every=2)
    table.update(frame((7, TREE.format(0))))  # update 1
    with pytest.raises(RenderIdConflictError):
        table.update(frame((7, TREE.format(1))))  # update 2: full check of known ids
    return


def test_env_labels_and_logger_saves_them(tmp_path):
    table = RenderIdTable({})  # the capture logger only needs labels, not table 1
    table.update(frame((0, "BACKGROUND"), (7, TREE.format(0)), (9, TREE.format(1) + "/spurId_0000")))
    assert table.env_labels(0) == {7: TREE.format(0)} and table.env_labels(1) == {9: TREE.format(1) + "/spurId_0000"}

    path = tmp_path / "c.h5"
    logger = SimpleNamespace(render_ids=table, n_envs=2, datafile_path=str(path), _metadata_paths=lambda: [str(path)])
    capture_data_logger.CaptureDataLogger.save_labels_dict(logger)
    with h5py.File(path, "r") as f:
        assert dict(f["trees/env_0/instance_labels"].attrs) == {"7": TREE.format(0)}
        assert dict(f["trees/env_1/instance_labels"].attrs) == {"9": TREE.format(1) + "/spurId_0000"}
    return


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_lookup_on_gpu():
    table = RenderIdTable(PRIMS, device="cuda:0")
    table.update(frame((7, TREE.format(0))))
    assert table.env_lut(0).device.type == "cuda" and int(table.env_lut(0)[7]) == 0
    return


class _CountingDict(dict):
    """idToLabels that counts how often its keys are read."""

    reads = 0

    def keys(self):
        _CountingDict.reads += 1
        return super().keys()


def test_same_label_dict_is_not_diffed_again():
    """Newton returns the same (scene-wide) idToLabels dict every frame: it must be skipped, not re-diffed."""
    table = RenderIdTable(PRIMS, validate_every=0)
    labels = _CountingDict(frame((7, TREE.format(0)), (8, TREE.format(1))))
    assert table.update(labels) == 2
    reads = _CountingDict.reads
    for _ in range(50):
        assert table.update(labels) == 0
    assert _CountingDict.reads == reads  # no key diffing for an already processed dict
    labels["9"] = TREE.format(0) + "/spurId_0000"  # the same dict grown in place is processed again
    assert table.update(labels) == 1 and table.env_lut(0)[9] == 2
    return


def test_skipped_dicts_are_still_validated_periodically():
    table = RenderIdTable(PRIMS, validate_every=3)
    labels = frame((7, TREE.format(0)))
    table.update(labels)  # update 1
    table.update(labels)  # update 2: skipped
    labels["7"] = TREE.format(1)  # changed in place, same size
    with pytest.raises(RenderIdConflictError):
        table.update(labels)  # update 3: periodic full check
    return


def test_processed_cache_is_bounded():
    table = RenderIdTable(PRIMS, validate_every=0)
    for i in range(100):  # Isaac RTX: a new dict every frame
        table.update(frame((7, TREE.format(0))))
    assert len(table._processed) <= table._max_processed
    return
